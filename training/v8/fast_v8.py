"""
Speed paths for the V8 TPU trainer. Every one computes the SAME objective as the plain path; only memory traffic,
graph count and host work change. The plain path in train_v8_tpu.py stays untouched (flags off = old behaviour).

  * head_ce:        the 128k-vocab output layer + cross-entropy (+ z-loss) in sequence chunks, with the gradient
                    made in the forward pass (softmax - onehot is known there). The (B, T, 128k) logits never sit in
                    memory and nothing is recomputed. Same casts as autocast: bf16 matmul -> bf16 logits -> fp32 loss.
  * group weights:  a micro-batch of G sampler draws is scored as the mean of the G per-draw means, which is exactly
                    the old objective (each draw was one micro-batch, averaged over grad-accum steps).
  * block_forward:  Block.forward + Attention.forward line for line, with the attention core swappable
                    (SDPA with the boolean mask, or the Pallas flash kernel with causal + document segment ids).
  * Prefetcher:     the sampler runs on a background thread in the same order, so the data stream is identical.
"""
from __future__ import annotations

import math
import queue
import threading

import torch
import torch.nn.functional as F

from model_v8 import apply_rope  # noqa: E402  (model/v8 is on sys.path via train_v8)


# ---------------------------------------------------------------- loss weights
def group_weights(targets: torch.Tensor, groups: int, scale: float = 1.0) -> torch.Tensor:
    """(B, T) float weights so that sum(w * loss_tok) == scale * mean over the `groups` row-groups of each group's
    mean over its valid tokens (-100 = ignored). groups == 1 gives the plain mean over valid tokens."""
    b = targets.size(0)
    if b % groups:
        raise ValueError(f"batch {b} not divisible into {groups} groups")
    valid = (targets != -100).float()
    per_group = valid.view(groups, -1).sum(1).clamp(min=1)              # (G,)
    row_n = per_group.repeat_interleave(b // groups)                     # (B,)
    return valid * (scale / groups) / row_n[:, None]


def mtp_slice(x: torch.Tensor, targets: torch.Tensor, k: int, stride: int = 1):
    """Hidden states + targets for MTP head k. stride > 1 keeps every stride-th position from a random offset
    (one draw per call, on the device: no recompiles). The per-token mean over that subset is an unbiased
    estimate of the full MTP loss, at 1/stride of the head + cross-entropy cost."""
    xk, tk = x[:, :-k], targets[:, k:]
    if stride <= 1:
        return xk, tk
    n = (x.size(1) - k) // stride
    off = torch.randint(0, stride, (1,), device=x.device)
    idx = torch.arange(n, device=x.device) * stride + off
    return xk.index_select(1, idx), tk.index_select(1, idx)


# ---------------------------------------------------------------- fused head + cross-entropy
class HeadCE(torch.autograd.Function):
    """sum_i w_i * (ce_i + zw * lse_i^2) for logits = bf16(h) @ bf16(W)^T, chunked over the sequence.
    Returns (loss, ce_sum, lse2_sum) where ce_sum / lse2_sum are the w-weighted sums (for logging)."""

    @staticmethod
    def forward(ctx, h, W, targets, w, zw: float, chunk: int, spec=None, wspec=None):
        b, t, d = h.shape
        v = W.size(0)
        wb = W.to(torch.bfloat16)
        ids = torch.arange(v, device=h.device)
        loss = torch.zeros((), dtype=torch.float32, device=h.device)
        ce_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        z_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        gh_parts = []
        gw = None
        for t0 in range(0, t, chunk):
            hc = h[:, t0:t0 + chunk].to(torch.bfloat16)                   # autocast would cast h the same way
            logits = (hc @ wb.t()).float()                                # bf16 logits, then fp32 maths (as before)
            if spec is not None:
                logits = spec(logits)
            lse = torch.logsumexp(logits, dim=-1)                         # (B, c)
            tc = targets[:, t0:t0 + chunk]
            wc = w[:, t0:t0 + chunk]
            hit = ids[None, None, :] == tc.clamp(min=0)[..., None]       # one-hot as a fused compare
            picked = torch.where(hit, logits, torch.zeros((), dtype=logits.dtype, device=h.device)).sum(-1)
            ce_tok = lse - picked
            ce_sum = ce_sum + (wc * ce_tok).sum()
            z_sum = z_sum + (wc * lse * lse).sum()
            # d/dlogits of w*(lse - logit_y) + zw*w*lse^2 = w*(1 + 2*zw*lse)*softmax - w*onehot
            p = torch.exp(logits - lse[..., None])
            g = p * (wc * (1.0 + 2.0 * zw * lse))[..., None] - torch.where(hit, wc[..., None], torch.zeros((), dtype=logits.dtype, device=h.device))
            gb = g.to(torch.bfloat16)                                      # the old backward cast dlogits to bf16 too
            if spec is not None:
                gb = spec(gb)
            gh_parts.append((gb @ wb).float())
            part = (gb.reshape(-1, v).t() @ hc.reshape(-1, d)).float()
            gw = part if gw is None else gw + part
            if wspec is not None:
                gw = wspec(gw)
        loss = ce_sum + zw * z_sum
        ctx.save_for_backward(torch.cat(gh_parts, 1), gw)
        ce_out, z_out = ce_sum.detach(), z_sum.detach()
        ctx.mark_non_differentiable(ce_out, z_out)
        return loss, ce_out, z_out

    @staticmethod
    def backward(ctx, g_loss, _g_ce, _g_z):
        gh, gw = ctx.saved_tensors
        return gh * g_loss, gw * g_loss, None, None, None, None, None, None


def head_ce(h, W, targets, w, zw=0.0, chunk=256, spec=None, wspec=None):
    return HeadCE.apply(h, W, targets, w, float(zw), int(chunk), spec, wspec)


class EmbLookup(torch.autograd.Function):
    """--emb-bwd rep|chunk (2027-01-02): F.embedding forward with a hand-written backward, the same sum
    grad[v] = sum of the upstream rows at every position holding token v, computed in float32.

    s10-s12 gates: every batch-64 path gave a tok_emb gradient 1.56-2.35x off the s1-s11 path on TPU only (CPU-XLA
    equal), i.e. the TPU's own partitioning of the autograd scatter-add. Here the scatter is laid out by hand:
      rep   : ids + upstream gradient replicated on every core, ONE index_add into the (sharded) table gradient:
              each core adds only into the rows/columns it owns, so no cross-core duplicate handling is left to XLA
      chunk : index_add per `chunk` sequences, each batch-sharded like an s1-s11 micro-batch, with an optimization
              barrier between chunks so XLA cannot fuse them back into one big scatter
    The hooks (replicate / shard_w / shard_rows / barrier) are the caller's sharding calls; None = plain tensors."""

    @staticmethod
    def forward(ctx, w, idx, mode, chunk, replicate, shard_w, shard_rows, barrier):
        ctx.save_for_backward(idx)
        ctx.cfg = (w.shape, w.dtype, mode, chunk, replicate, shard_w, shard_rows, barrier)
        return F.embedding(idx, w)

    @staticmethod
    def backward(ctx, gout):
        (idx,) = ctx.saved_tensors
        shape, dtype, mode, chunk, replicate, shard_w, shard_rows, barrier = ctx.cfg
        keep = shard_w or (lambda t: t)
        d = gout.size(-1)
        gw = keep(torch.zeros(shape, dtype=torch.float32, device=gout.device))
        if mode == "rep":
            gf, ii = gout.reshape(-1, d).float(), idx.reshape(-1)
            if replicate is not None:
                gf, ii = replicate(gf), replicate(ii)
            gw = keep(gw.index_add(0, ii, gf))
        elif mode == "chunk":
            for c0 in range(0, idx.size(0), chunk):
                gc, ic = gout[c0:c0 + chunk].float().contiguous(), idx[c0:c0 + chunk].contiguous()
                if shard_rows is not None:
                    gc, ic = shard_rows(gc), shard_rows(ic)
                gw = keep(gw.index_add(0, ic.reshape(-1), gc.reshape(-1, d)))
                if barrier is not None:
                    barrier([gw])
        else:
            raise ValueError(f"unknown --emb-bwd {mode}")
        return gw.to(dtype), None, None, None, None, None, None, None


def emb_lookup(w, idx, mode: str, chunk: int = 16, replicate=None, shard_w=None, shard_rows=None, barrier=None):
    return EmbLookup.apply(w, idx, mode, int(chunk), replicate, shard_w, shard_rows, barrier)


def fused_losses(m, x, targets, groups: int, chunk: int, spec=None, wspec=None, mtp_stride: int = 1):
    """Main CE + z-loss + MTP, the exact objective of ZyrnexaModelV8.forward (per-draw means averaged over groups).
    x = last hidden state (B, T, d) before norm_f. Returns (loss, parts)."""
    cfg = m.config
    w = group_weights(targets, groups)
    loss, ce, z = head_ce(m.norm_f(x), m.head.weight, targets, w, cfg.z_loss, chunk, spec, wspec)
    parts = {"ce": ce, "z": z} if cfg.z_loss > 0 else {"ce": ce}
    if len(m.mtp) and cfg.mtp_weight > 0:
        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for k, adapter in enumerate(m.mtp, start=1):
            xk, tk = mtp_slice(x, targets, k, mtp_stride)
            hk = m.norm_f(xk + adapter(xk))
            wk = group_weights(tk, groups, scale=cfg.mtp_weight / len(m.mtp))
            lk, _, _ = head_ce(hk, m.head.weight, tk, wk, 0.0, chunk, spec, wspec)
            total = total + lk
        loss = loss + total
        parts["mtp"] = (total / cfg.mtp_weight).detach()
    return loss, parts


# ---------------------------------------------------------------- attention cores + block
def sdpa_core(q, k, v, mask, seg):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)


def make_flash_core(mesh, batch_axis: str = "fsdp"):
    from torch_xla.experimental.custom_kernel import flash_attention  # noqa: PLC0415  (TPU + JAX only)

    def core(q, k, v, mask, seg):
        return flash_attention(q, k, v, causal=True, q_segment_ids=seg, kv_segment_ids=seg,
                               sm_scale=1.0 / math.sqrt(q.size(-1)), partition_spec=(batch_axis, None, None, None),
                               mesh=mesh)
    return core


def segment_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Document ids made small per row (int32 for the kernel); equality, so the masking, is unchanged."""
    return (doc_ids - doc_ids[:, :1]).to(torch.int32)


def flash_matches_masks(cfg, ctx: int) -> bool:
    """The flash core applies causal + same-document only. That equals the model's masks only if the sliding window
    never cuts inside the context (window >= ctx, or no window)."""
    return cfg.window <= 0 or cfg.window >= ctx


def block_forward(block, x, mask, seg, cos, sin, core):
    """Block.forward + Attention.forward (model_v8.py) with `core` doing softmax(qk^T)v. dropout must be 0."""
    a = block.attn
    hdn = block.norm1(x)
    b, t, _ = hdn.shape
    q = a.q(hdn).view(b, t, a.h, a.hd).transpose(1, 2)
    k, v = a.kvp(hdn).view(b, t, 2, a.kv, a.hd).unbind(2)
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    q, k = apply_rope(a.q_norm(q), cos, sin), apply_rope(a.k_norm(k), cos, sin)
    rep = a.h // a.kv
    if rep > 1:
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    q, k = q.to(v.dtype), k.to(v.dtype)
    y = core(q, k, v, mask, seg)
    x = x + a.proj(y.transpose(1, 2).reshape(b, t, a.h * a.hd))
    return x + block.mlp(block.norm2(x))


# ---------------------------------------------------------------- scan over layers
def blocks_uniform(cfg, ctx: int) -> bool:
    """scan needs every block to do the same maths: local attention == global attention at this context"""
    return cfg.window <= 0 or cfg.window >= ctx


class _BlockCall(torch.nn.Module):
    """one block as a module whose parameters functional_call can swap (the template lives on the meta device)"""

    def __init__(self, block, core):
        super().__init__()
        self.b, self.core = block, core

    def forward(self, x, mask, cos, sin):
        return block_forward(self.b, x, mask, None, cos, sin, core=self.core)


class LayerScan:
    """The model's identical blocks as ONE loop on the device (torch_xla.experimental.scan, an XLA While op).

    Why: the host then traces one block per step instead of n_layers (s11: 1.94 s of host tracing per step vs 1.20 s
    of TPU work), and AOTAutograd's partitioner picks what the backward keeps:
      "save"   = keep everything the backward needs (no recompute: like --remat-layers 0)
      "mincut" = min-cut rematerialisation: keeps matmul results, recomputes the cheap element-wise ops
                 (norms, RoPE, SiLU, masks) - most of the memory saving of full recompute for a few % of its cost
    Everything that changes per batch (document ids) and the RoPE tables enter as per-layer inputs (xs), never as
    closures: scan caches the traced block, and a captured tensor would stay the first step's tensor forever.
    The masks are rebuilt inside each layer from the document ids (cheap compares; no T x T tensor per layer kept).
    """

    MODES = ("save", "mincut")

    def __init__(self, model, core, mode: str, scan_fn=None, partition_fn=None):
        if mode not in self.MODES:
            raise ValueError(f"unknown scan mode {mode!r}")
        from model_v8 import Block  # noqa: PLC0415
        if any(True for b in model.blocks for _ in b.buffers()):
            raise ValueError("scan: the blocks must have no buffers")
        with torch.device("meta"):
            self.call = _BlockCall(Block(model.config, 0), core)
        self.names = [n for n, _ in model.blocks[0].named_parameters()]
        self.mode, self.scan_fn, self.partition_fn = mode, scan_fn, partition_fn
        masks = model.masks

        def body(carry, xs):
            params, docs, cos, sin = xs
            _, glob = masks(docs.size(-1), docs.device, docs)
            out = torch.func.functional_call(self.call, {"b." + k: v for k, v in params.items()}, (carry, glob, cos, sin))
            return out, None
        self.body = body          # one function object for the whole run: scan's trace cache is keyed by it

    def _resolve(self):
        if self.scan_fn is None:
            from functorch.compile import default_partition, min_cut_rematerialization_partition  # noqa: PLC0415
            from torch_xla.experimental.scan import scan  # noqa: PLC0415
            self.scan_fn = scan
            self.partition_fn = min_cut_rematerialization_partition if self.mode == "mincut" else default_partition

    def __call__(self, blocks, x, docs, cos, sin, spec=None):
        """spec(stacked, per_block_param): optional sharding hint for each stacked (n_layers, ...) weight"""
        self._resolve()
        n = len(blocks)
        per = [dict(b.named_parameters()) for b in blocks]
        params = {}
        for name in self.names:
            st = torch.stack([p[name] for p in per])
            if spec is not None:
                spec(st, per[0][name])
            params[name] = st
        rep = lambda t: t.unsqueeze(0).expand(n, *t.shape)  # noqa: E731
        out, _ = self.scan_fn(self.body, x, (params, rep(docs), rep(cos), rep(sin)),
                              partition_fn=self.partition_fn, is_fn_pure=True)
        return out


# ---------------------------------------------------------------- data prefetch
class Prefetcher:
    """Runs sampler.next() on a background thread, in order: the batches are exactly the ones the sampler would give."""

    def __init__(self, sampler, depth: int = 8):
        self.q: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self.err: BaseException | None = None
        self.thread = threading.Thread(target=self._run, args=(sampler,), daemon=True)
        self.thread.start()

    def _run(self, sampler):
        try:
            while True:
                self.q.put(sampler.next())
        except BaseException as e:  # noqa: BLE001
            self.err = e
            self.q.put(None)

    def next(self):
        item = self.q.get()
        if item is None:
            raise RuntimeError(f"data prefetch thread failed: {self.err!r}")
        return item


def take(source, draws: int):
    """One micro-batch = `draws` consecutive sampler draws stacked on the batch dim (same order as one-by-one)."""
    got = [source.next() for _ in range(draws)]
    if draws == 1:
        return got[0]
    return tuple(torch.cat(parts, 0) for parts in zip(*got))


# ---------------------------------------------------------------- data mix steering (selfimprove/steer.py)
def source_topics(roots) -> dict:
    """data source name -> its topic (the manifest's "source" field: code_python, enwiki ...)"""
    import json
    from pathlib import Path
    out = {}
    for mf in sorted(p for r in roots for p in Path(r).rglob("manifest_v8_*.json")):
        for name, e in json.loads(mf.read_text()).get("sources", {}).items():
            out[name] = e.get("source", name)
    return out


def apply_hq_share(weights: dict, sizes: dict, prefixes, share: float):
    """Scale the weights of the high-quality sources (names starting with one of `prefixes`) by one factor so that
    they get exactly `share` of the sampling mass (size x weight); every other source keeps its relative weight, and
    inside each group the relative weights stay as they were. Returns (new weights, info for the log)."""
    if not 0.0 < share < 1.0:
        raise ValueError(f"hq share must be in (0, 1), got {share}")
    pre = tuple(p for p in prefixes if p)
    hq = {n for n in weights if n in sizes and n.startswith(pre)}
    mass = lambda ws, names: sum(sizes[n] * ws[n] for n in names)
    others = [n for n in weights if n in sizes and n not in hq]
    H, O = mass(weights, hq), mass(weights, others)
    if not hq or H <= 0 or O <= 0:
        return dict(weights), {"hq_share": share, "hq_sources": sorted(hq), "applied": False,
                               "why": "no high-quality sources in the data" if not hq else "empty group"}
    f = share * O / ((1.0 - share) * H)
    new = {n: (w * f if n in hq else w) for n, w in weights.items()}
    got = mass(new, hq) / (mass(new, hq) + O)
    return new, {"hq_share": share, "applied": True, "factor": round(f, 6), "share_before": round(H / (H + O), 6),
                 "share_after": round(got, 6), "hq_sources": sorted(hq),
                 "hq_tokens": int(sum(sizes[n] for n in hq)), "other_tokens": int(sum(sizes[n] for n in others))}


def apply_mix(weights: dict, sizes: dict, topics: dict, mix: dict, lo: float = 0.1, hi: float = 10.0):
    """Multiply every source's manifest weight by its topic's multiplier ({"multipliers": {topic: m}}; topics not
    listed keep 1.0). The sampler draws a source with probability size x weight, so the share of each topic moves
    by its multiplier (renormalised). Returns (new weights, info for the log)."""
    mult = mix.get("multipliers", {})
    bad = {t: m for t, m in mult.items()
           if not (isinstance(m, (int, float)) and math.isfinite(float(m)) and lo <= float(m) <= hi)}
    if bad:
        raise ValueError(f"mix multipliers outside [{lo}, {hi}]: {bad}")
    known = set(topics.values())
    new = {n: w * float(mult.get(topics.get(n, n), 1.0)) for n, w in weights.items()}

    def shares(ws):
        tot = sum(sizes[n] * ws[n] for n in ws if n in sizes) or 1.0
        acc: dict = {}
        for n in ws:
            if n in sizes:
                t = topics.get(n, n)
                acc[t] = acc.get(t, 0.0) + sizes[n] * ws[n] / tot
        return acc

    s0, s1 = shares(weights), shares(new)
    info = {"session_mix": mix.get("session"), "multipliers": {t: float(m) for t, m in mult.items() if t in known},
            "unknown_topics": sorted(set(mult) - known),
            "share_before": {t: round(v, 6) for t, v in sorted(s0.items())},
            "share_after": {t: round(v, 6) for t, v in sorted(s1.items())}}
    return new, info
