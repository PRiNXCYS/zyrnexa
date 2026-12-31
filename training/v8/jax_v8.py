"""
ZYRNEXA V8 in JAX (2026-12-30): the model of model/v8/model_v8.py and the training step of train_v8_tpu.py,
written the TPU-native way: one compiled step (micro-batches looped on the device), the blocks as one scanned
layer, rematerialisation policies, splash attention (Pallas) and FSDP sharding over all cores.

Same maths as the torch path:
  * parameter names and layouts are torch's state_dict keys and shapes ([out, in] weights), so a checkpoint
    converts tensor by tensor with no reshaping (blocks.{i}.* are stacked into one (n_layers, ...) array)
  * casts follow torch.autocast(bf16) on XLA: fp32 residual stream and norms, bf16 matmuls (bf16 out),
    fp32 cross-entropy; the head + cross-entropy is fast_v8.HeadCE (gradient made in the forward pass)
  * the objective is the mean over sampler draws of each draw's token mean (fast_v8.group_weights),
    main CE + z-loss + MTP, then torch's ShardedAdamW step (decoupled decay, bias correction, clip 1.0)
tests_jax_v8.py checks the loss and every gradient against the torch model.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

BF16, F32 = jnp.bfloat16, jnp.float32
AXIS = "fsdp"
COMPUTE = {"dtype": BF16}   # matmul dtype (autocast bf16). tests_jax_v8.py sets float32 to compare with torch fp32

try:                                       # jax >= 0.6: jax.shard_map; older: jax.experimental.shard_map
    from jax import shard_map as _shard_map
except ImportError:  # pragma: no cover
    from jax.experimental.shard_map import shard_map as _shard_map
_SM_CHECK = next((k for k in ("check_vma", "check_rep") if k in inspect.signature(_shard_map).parameters), None)


def shard_map(f, mesh, in_specs, out_specs):
    kw = {_SM_CHECK: False} if _SM_CHECK else {}
    return _shard_map(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **kw)


@dataclass(frozen=True)
class Cfg:
    vocab_size: int = 128000
    context_length: int = 2048
    d_model: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    ff_hidden: int = 5120
    rope_theta: float = 500000.0
    qk_norm: bool = True
    window: int = 1024
    global_every: int = 4
    mtp_heads: int = 2
    mtp_weight: float = 0.3
    z_loss: float = 1e-4

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def is_global(self, layer: int) -> bool:
        return self.window <= 0 or (layer + 1) % self.global_every == 0


PRESETS = {
    "tiny": Cfg(vocab_size=512, context_length=64, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, ff_hidden=128,
                window=16, global_every=2),                       # = model_v8 PRESETS["tiny"]
    "small": Cfg(vocab_size=1024, context_length=256, d_model=256, n_layers=2, n_heads=2, n_kv_heads=1,
                 ff_hidden=512, window=256),                      # head_dim 128: splash runs on it (CPU interpret)
    "1B": Cfg(),
}


def cfg_from_torch(d: dict) -> Cfg:
    keys = {f for f in Cfg.__dataclass_fields__}
    return Cfg(**{k: v for k, v in d.items() if k in keys})


# ---------------------------------------------------------------- parameters
BLOCK_KEYS = ("norm1.weight", "attn.q.weight", "attn.kvp.weight", "attn.proj.weight", "attn.q_norm.weight",
              "attn.k_norm.weight", "norm2.weight", "mlp.w_gate.weight", "mlp.w_up.weight", "mlp.w_down.weight")


def param_shapes(cfg: Cfg):
    d, h, kv, hd, ff, v = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ff_hidden, cfg.vocab_size
    blk = {"norm1.weight": (d,), "attn.q.weight": (h * hd, d), "attn.kvp.weight": (2 * kv * hd, d),
           "attn.proj.weight": (d, h * hd), "attn.q_norm.weight": (hd,), "attn.k_norm.weight": (hd,),
           "norm2.weight": (d,), "mlp.w_gate.weight": (ff, d), "mlp.w_up.weight": (ff, d), "mlp.w_down.weight": (d, ff)}
    if not cfg.qk_norm:
        blk.pop("attn.q_norm.weight"), blk.pop("attn.k_norm.weight")
    top = {"tok_emb.weight": (v, d), "norm_f.weight": (d,), "head.weight": (v, d)}
    for k in range(cfg.mtp_heads):
        top[f"mtp.{k}.0.weight"] = (d,)
        top[f"mtp.{k}.1.weight"] = (d, d)
    return top, blk


def decays(params) -> dict:
    """torch ShardedAdamW: weight decay on every >= 2-D parameter except the embedding table"""
    top = {n: (len(a.shape) >= 2 and not n.startswith("tok_emb")) for n, a in params["top"].items()}
    blk = {n: len(a.shape) >= 3 for n, a in params["blocks"].items()}      # stacked: (L, out, in) = a matrix
    return {"top": top, "blocks": blk}


def _spec2(shape, n: int, cols: bool = False) -> P:
    if len(shape) < 2:
        return P()
    first, second = (1, 0) if cols else (0, 1)
    if shape[first] % n == 0:
        return P(*[AXIS if i == first else None for i in range(len(shape))])
    if shape[second] % n == 0:
        return P(*[AXIS if i == second else None for i in range(len(shape))])
    return P()


def param_specs(cfg: Cfg, n: int, emb_cols: bool = True) -> dict:
    """FSDP: every matrix split over the cores on its first dim (stacked block weights: on the dim after the
    layer dim); the embedding table by columns (its lookup and scatter-add backward then stay on each core);
    vectors replicated."""
    top, blk = param_shapes(cfg)
    ts = {k: _spec2(s, n, cols=(k == "tok_emb.weight" and emb_cols)) for k, s in top.items()}
    bs = {k: (P(None, *_spec2(s, n)) if len(s) >= 2 else P()) for k, s in blk.items()}
    return {"top": ts, "blocks": bs}


def init_params(cfg: Cfg, key) -> dict:
    """torch's init (normal 0.02, residual projections 0.02/sqrt(2L), norms 1, MTP adapters 0): for benches and
    tests; training starts from a converted torch checkpoint instead."""
    top, blk = param_shapes(cfg)
    keys = iter(jax.random.split(key, 64))
    res = 0.02 / math.sqrt(2 * cfg.n_layers)
    out = {"top": {}, "blocks": {}}
    for k, s in top.items():
        if len(s) == 1:
            out["top"][k] = jnp.ones(s, F32)
        elif k.startswith("mtp."):
            out["top"][k] = jnp.zeros(s, F32)
        else:
            out["top"][k] = 0.02 * jax.random.normal(next(keys), s, F32)
    for k, s in blk.items():
        full = (cfg.n_layers, *s)
        if len(s) == 1:
            out["blocks"][k] = jnp.ones(full, F32)
        else:
            std = res if k in ("attn.proj.weight", "mlp.w_down.weight") else 0.02
            out["blocks"][k] = std * jax.random.normal(next(keys), full, F32)
    return out


def from_torch_state(sd: dict, cfg: Cfg) -> dict:
    """torch state_dict (tensors or numpy) -> params pytree of numpy fp32 (blocks stacked)."""
    conv = lambda t: np.asarray(t.float().numpy() if hasattr(t, "float") else t, dtype=np.float32)  # noqa: E731
    top, blk = param_shapes(cfg)
    out = {"top": {k: conv(sd[k]) for k in top},
           "blocks": {k: np.stack([conv(sd[f"blocks.{i}.{k}"]) for i in range(cfg.n_layers)]) for k in blk}}
    return out


def to_torch_names(params, cfg: Cfg) -> dict:
    """params pytree -> {torch name: numpy fp32}: the inverse of from_torch_state"""
    out = {k: np.asarray(v) for k, v in params["top"].items()}
    for k, v in params["blocks"].items():
        v = np.asarray(v)
        for i in range(cfg.n_layers):
            out[f"blocks.{i}.{k}"] = v[i]
    return out


# ---------------------------------------------------------------- model pieces (casts = torch autocast bf16)
def rms(x, w, eps: float = 1e-6):
    """model_v8.RMSNorm: rsqrt(mean(x.float()^2) + eps).to(x.dtype); x * norm * w.to(x.dtype)"""
    xf = x.astype(F32)
    nrm = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps).astype(x.dtype)
    return x * nrm * w.astype(x.dtype)


def linear(x, w, name: str | None = None):
    """nn.Linear under autocast: bf16 inputs, bf16 output (fp32 accumulation inside the MXU). w = [out, in]."""
    c = COMPUTE["dtype"]
    y = jnp.einsum("...i,oi->...o", x.astype(c), w.astype(c))
    return checkpoint_name(y, name) if name else y


def rope_tables(hd: int, t: int, theta: float):
    """model_v8.precompute_rope_cis, float32 like torch: (cos, sin) of shape (t, hd), pairs interleaved"""
    inv = (np.float32(1.0) / (np.float32(theta) ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))).astype(np.float32)
    f = np.outer(np.arange(t, dtype=np.float32), inv).astype(np.float32)
    return np.repeat(np.cos(f), 2, axis=-1), np.repeat(np.sin(f), 2, axis=-1)


def rotate_half(x):
    return jnp.stack((-x[..., 1::2], x[..., 0::2]), axis=-1).reshape(x.shape)


def apply_rope(x, cos, sin):
    """x (B, T, H, hd); cos/sin (T, hd) cast to x.dtype as in model_v8.apply_rope"""
    c, s = cos[:, None, :].astype(x.dtype), sin[:, None, :].astype(x.dtype)
    return (x * c + rotate_half(x) * s).astype(x.dtype)


def masks(t: int, window: int, docs):
    """(local, global) boolean masks (B, 1, T, T): causal [& window] & same document (model_v8.masks)."""
    i = jnp.arange(t)
    causal = i[:, None] >= i[None, :]
    local = causal & ((i[:, None] - i[None, :]) < window) if window > 0 else causal
    same = (docs[:, :, None] == docs[:, None, :])[:, None]
    return local[None, None] & same, causal[None, None] & same


def attn_xla(q, k, v, mask):
    """softmax(q k^T / sqrt(hd)) v with a boolean mask; GQA without repeating k/v (q head j uses kv head j // R,
    as repeat_interleave does). q (B, T, H, hd), k/v (B, T, KV, hd), mask (B|1, 1, T, T)."""
    b, t, h, hd = q.shape
    kv = k.shape[2]
    qg = q.reshape(b, t, kv, h // kv, hd)
    s = jnp.einsum("btgrd,bsgd->bgrts", qg, k).astype(F32) * (1.0 / math.sqrt(hd))
    s = jnp.where(mask[:, :, None], s, -jnp.inf)
    p = jax.nn.softmax(s, axis=-1).astype(v.dtype)
    return jnp.einsum("bgrts,bsgd->btgrd", p, v).reshape(b, t, h, hd)


def make_splash_core(cfg: Cfg, t: int, mesh: Mesh, block: int = 512, fused_bwd: bool = False, interpret: bool = False):
    """Pallas splash attention: causal + same document (segment ids), GQA native, on each core's batch shard.
    Equals the model's masks only if the sliding window never cuts inside the context (window >= t)."""
    from jax.experimental.pallas.ops.tpu import splash_attention as sa  # noqa: PLC0415
    if not (cfg.window <= 0 or cfg.window >= t):
        raise ValueError(f"splash core: window {cfg.window} < context {t} (the kernel here has no window)")
    bq = min(block, t)
    sizes = dict(block_q=bq, block_kv=bq, block_kv_compute=bq, block_q_dkv=bq, block_kv_dkv=bq,
                 block_kv_dkv_compute=bq, use_fused_bwd_kernel=fused_bwd)
    if not fused_bwd:
        sizes.update(block_q_dq=bq, block_kv_dq=bq)
    mask = sa.MultiHeadMask([sa.CausalMask((t, t)) for _ in range(cfg.n_heads)])
    kernel = sa.make_splash_mha(mask, block_sizes=sa.BlockSizes(**sizes), head_shards=1, q_seq_shards=1,
                                interpret=interpret)
    scale = 1.0 / math.sqrt(cfg.head_dim)

    def local(q, k, v, seg):                       # one core: (b, T, H, hd) etc.
        qh = (jnp.swapaxes(q, 1, 2).astype(F32) * scale).astype(q.dtype)
        kh, vh = jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2)
        o = jax.vmap(lambda a, b_, c, s: kernel(a, b_, c, segment_ids=sa.SegmentIds(q=s, kv=s)))(qh, kh, vh, seg)
        return jnp.swapaxes(o, 1, 2).astype(q.dtype)

    spec = P(AXIS)
    return shard_map(local, mesh, in_specs=(spec, spec, spec, spec), out_specs=spec)


def block(p, x, cos, sin, mask, seg, cfg: Cfg, core):
    """Block.forward + Attention.forward of model_v8.py"""
    b, t, _ = x.shape
    h, kv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    hn = rms(x, p["norm1.weight"])
    q = linear(hn, p["attn.q.weight"], "q").reshape(b, t, h, hd)
    kvx = linear(hn, p["attn.kvp.weight"], "kv").reshape(b, t, 2, kv, hd)
    k, v = kvx[:, :, 0], kvx[:, :, 1]
    if cfg.qk_norm:
        q, k = rms(q, p["attn.q_norm.weight"]), rms(k, p["attn.k_norm.weight"])
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    y = core(q, k, v, mask, seg)
    x = x + linear(y.reshape(b, t, h * hd), p["attn.proj.weight"], "proj")
    hn = rms(x, p["norm2.weight"])
    g = linear(hn, p["mlp.w_gate.weight"], "gate")
    u = linear(hn, p["mlp.w_up.weight"], "up")
    return x + linear(jax.nn.silu(g) * u, p["mlp.w_down.weight"], "down")


REMAT = {
    "none": None,
    "full": jax.checkpoint_policies.nothing_saveable,
    "dots": jax.checkpoint_policies.dots_with_no_batch_dims_saveable,      # keep every weight-matmul output
    "ffn": jax.checkpoint_policies.save_only_these_names("gate", "up"),   # keep the two big FFN matmuls
    "ffnkv": jax.checkpoint_policies.save_only_these_names("gate", "up", "q", "kv"),
}


# ---------------------------------------------------------------- embedding + head (explicit per-core maths)
def make_embed(mesh: Mesh, emb_cols: bool):
    if not emb_cols:
        return lambda table, idx: jnp.take(table, idx, axis=0)

    def local(table, idx):                         # table (V, d/n) on this core, idx (b, T) of this core
        allidx = jax.lax.all_gather(idx, AXIS, axis=0, tiled=True)            # (B, T) every row
        part = jnp.take(table, allidx, axis=0)                                 # (B, T, d/n)
        return jax.lax.all_to_all(part, AXIS, 0, 2, tiled=True)               # (b, T, d): rows back, columns joined
    return shard_map(local, mesh, in_specs=(P(None, AXIS), P(AXIS)), out_specs=P(AXIS))


def group_weights(tgt, groups: int, scale: float = 1.0):
    """fast_v8.group_weights: sum(w * loss_tok) = scale * mean over row-groups of each group's token mean"""
    b = tgt.shape[0]
    valid = (tgt != -100).astype(F32)
    per = jnp.maximum(valid.reshape(groups, -1).sum(1), 1.0)
    return valid * (scale / groups) / jnp.repeat(per, b // groups)[:, None]


def _head_ce_local(h, wfull, tgt, w, zw, chunk):
    """sum_i w_i (ce_i + zw_i lse_i^2) for logits = bf16(h) @ bf16(W)^T in sequence chunks, with the gradients
    made in the forward pass (fast_v8.HeadCE). h (b, T, d) fp32, tgt/w/zw (b, T). Returns
    (loss, w*ce per token (b, T), w*zw*lse^2 per token (b, T), grad_h (b, T, d) fp32, grad_W partial (V, d) fp32)."""
    b, t, d = h.shape
    v = wfull.shape[0]
    n = -(-t // chunk)
    pad = n * chunk - t
    if pad:
        h = jnp.pad(h, ((0, 0), (0, pad), (0, 0)))
        tgt, w, zw = (jnp.pad(a, ((0, 0), (0, pad))) for a in (tgt, w, zw))   # padded tokens: weight 0
    c = COMPUTE["dtype"]
    wb = wfull.astype(c)
    split = lambda a: jnp.swapaxes(a.reshape(b, n, chunk, *a.shape[2:]), 0, 1)  # noqa: E731
    join = lambda a: jnp.swapaxes(a, 0, 1).reshape(b, n * chunk, *a.shape[3:])[:, :t]  # noqa: E731
    hs, ts, ws, zs = split(h.astype(c)), split(tgt), split(w), split(zw)
    ids = jnp.arange(v, dtype=jnp.int32)

    def step(gw, xs):
        hc, tc, wc, zc = xs
        logits = jnp.einsum("bcd,vd->bcv", hc, wb).astype(F32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        hit = ids[None, None, :] == jnp.maximum(tc, 0)[..., None]
        picked = jnp.where(hit, logits, 0.0).sum(-1)
        p = jnp.exp(logits - lse[..., None])
        g = p * (wc * (1.0 + 2.0 * zc * lse))[..., None] - jnp.where(hit, wc[..., None], 0.0)
        gb = g.astype(c)
        gh = jnp.einsum("bcv,vd->bcd", gb, wb).astype(F32)
        gw = gw + jnp.einsum("bcv,bcd->vd", gb, hc).astype(F32)
        return gw, (gh, wc * (lse - picked), wc * zc * lse * lse)

    gw, (gh, cet, zt) = jax.lax.scan(step, jnp.zeros((v, d), F32), (hs, ts, ws, zs))
    cet, zt = join(cet), join(zt)
    return cet.sum() + zt.sum(), cet, zt, join(gh), gw


def make_head_ce(mesh: Mesh, chunk: int):
    """head + cross-entropy over all cores: each core scores its own rows against the full head (gathered once,
    bf16); the head gradient is reduce-scattered once. Returns (loss = global sum, w*ce per token, w*zw*lse^2 per
    token); only loss carries a gradient (the per-token parts are for the log, like torch's detached parts)."""
    def local_fwd(h, W, tgt, w, zw):
        wfull = jax.lax.all_gather(W, AXIS, axis=0, tiled=True)
        loss, cet, zt, gh, gw = _head_ce_local(h, wfull, tgt, w, zw, chunk)
        gw = jax.lax.psum_scatter(gw, AXIS, scatter_dimension=0, tiled=True)
        return jax.lax.psum(loss, AXIS), cet, zt, gh, gw

    row, wsp = P(AXIS), P(AXIS, None)
    fwd_sm = shard_map(local_fwd, mesh, in_specs=(row, wsp, row, row, row), out_specs=(P(), row, row, row, wsp))

    @jax.custom_vjp
    def head_ce(h, W, tgt, w, zw):
        loss, cet, zt, _, _ = fwd_sm(h, W, tgt, w, zw)
        return loss, cet, zt

    def fwd(h, W, tgt, w, zw):
        loss, cet, zt, gh, gw = fwd_sm(h, W, tgt, w, zw)
        return (loss, cet, zt), (gh, gw, tgt, w, zw)

    def bwd(res, cts):
        gh, gw, tgt, w, zw = res
        g = cts[0]
        return (gh * g, gw * g, np.zeros(tgt.shape, dtype=jax.dtypes.float0), jnp.zeros_like(w), jnp.zeros_like(zw))

    head_ce.defvjp(fwd, bwd)
    return head_ce


# ---------------------------------------------------------------- the model's loss
@dataclass(frozen=True)
class Opts:
    attn: str = "xla"           # xla | splash
    remat: str = "full"         # none | full | dots | ffn | ffnkv
    chunk: int = 256            # head + CE sequence chunk
    mtp_stride: int = 1         # MTP loss on every N-th position from a random offset (1 = every position)
    emb_cols: bool = True
    splash_block: int = 512
    splash_fused_bwd: bool = False
    interpret: bool = False     # Pallas interpret mode (CPU tests)


def make_loss(cfg: Cfg, mesh: Mesh, opts: Opts, t: int):
    """loss_fn(params, idx, tgt, docs, groups, key) -> (loss, parts) for one micro-batch (B, T)."""
    cos_np, sin_np = rope_tables(cfg.head_dim, t, cfg.rope_theta)
    embed = make_embed(mesh, opts.emb_cols)
    head_ce = make_head_ce(mesh, opts.chunk)
    row3 = NamedSharding(mesh, P(AXIS, None, None))
    flags = np.array([cfg.is_global(i) for i in range(cfg.n_layers)])
    uniform = bool(flags.all() or not flags.any() or cfg.window >= t)
    if opts.attn == "splash":
        score = make_splash_core(cfg, t, mesh, opts.splash_block, opts.splash_fused_bwd, opts.interpret)
        core = lambda q, k, v, mask, seg: score(q, k, v, seg)  # noqa: E731
    else:
        core = lambda q, k, v, mask, seg: attn_xla(q, k, v, mask)  # noqa: E731
    pol = REMAT[opts.remat]

    def layer(p, x, mask, seg, cos, sin):
        x = jax.lax.with_sharding_constraint(x, row3)
        return block(p, x, cos, sin, mask, seg, cfg, core)

    if opts.remat != "none":
        layer = jax.checkpoint(layer, policy=pol)

    def loss_fn(params, idx, tgt, docs, groups: int, key):
        top, blk = params["top"], params["blocks"]
        cos, sin = jnp.asarray(cos_np), jnp.asarray(sin_np)
        x = jax.lax.with_sharding_constraint(embed(top["tok_emb.weight"], idx), row3)
        seg = (docs - docs[:, :1]).astype(jnp.int32)
        if opts.attn == "splash":
            loc = glob = None
        else:
            loc, glob = masks(t, cfg.window, docs)

        def body(x, xs):
            p, is_g = xs
            m = glob if (uniform or opts.attn == "splash") else jnp.where(is_g, glob, loc)
            return layer(p, x, m, seg, cos, sin), None

        x, _ = jax.lax.scan(body, x, (blk, jnp.asarray(flags)))
        hs, ts, ws = [rms(x, top["norm_f.weight"])], [tgt], [group_weights(tgt, groups)]
        zs = [jnp.full(tgt.shape, cfg.z_loss, F32)]
        if cfg.mtp_heads and cfg.mtp_weight > 0:
            keys = jax.random.split(key, cfg.mtp_heads)
            for k in range(1, cfg.mtp_heads + 1):
                xk, tk = x[:, :-k], tgt[:, k:]
                if opts.mtp_stride > 1:
                    n = (t - k) // opts.mtp_stride
                    off = jax.random.randint(keys[k - 1], (), 0, opts.mtp_stride)
                    sel = jnp.arange(n) * opts.mtp_stride + off
                    xk, tk = jnp.take(xk, sel, axis=1), jnp.take(tk, sel, axis=1)
                ad = linear(rms(xk, top[f"mtp.{k - 1}.0.weight"]), top[f"mtp.{k - 1}.1.weight"])
                hs.append(rms(xk + ad, top["norm_f.weight"]))
                ts.append(tk)
                ws.append(group_weights(tk, groups, scale=cfg.mtp_weight / cfg.mtp_heads))
                zs.append(jnp.zeros(tk.shape, F32))
        # ONE head pass for main + MTP tokens: the head is gathered and its gradient reduced once per micro-batch
        cat = lambda a: jnp.concatenate(a, axis=1)  # noqa: E731
        h_all = jax.lax.with_sharding_constraint(cat(hs), row3)
        loss, cet, zt = head_ce(h_all, top["head.weight"], cat(ts), cat(ws), cat(zs))
        cet, zt = jax.lax.stop_gradient(cet), jax.lax.stop_gradient(zt)
        parts = {"ce": cet[:, :t].sum()}
        if cfg.z_loss > 0:
            parts["z"] = zt[:, :t].sum() / cfg.z_loss
        if len(hs) > 1:
            parts["mtp"] = cet[:, t:].sum() / cfg.mtp_weight        # = mean over heads of each head's CE
        return loss, parts

    return loss_fn


# ---------------------------------------------------------------- evaluation (forward only)
def make_eval(cfg: Cfg, mesh: Mesh, opts: Opts, t: int, chunk: int = 256):
    """eval_fn(params, idx, tgt, docs) -> per-token nats (B, T) of the main head (0 where tgt == -100):
    model.forward's logits + cross_entropy(reduction='none'), without the logits in memory."""
    cos_np, sin_np = rope_tables(cfg.head_dim, t, cfg.rope_theta)
    embed = make_embed(mesh, opts.emb_cols)
    row3 = NamedSharding(mesh, P(AXIS, None, None))
    flags = np.array([cfg.is_global(i) for i in range(cfg.n_layers)])
    uniform = bool(flags.all() or not flags.any() or cfg.window >= t)
    if opts.attn == "splash":
        score = make_splash_core(cfg, t, mesh, opts.splash_block, opts.splash_fused_bwd, opts.interpret)
        core = lambda q, k, v, mask, seg: score(q, k, v, seg)  # noqa: E731
    else:
        core = lambda q, k, v, mask, seg: attn_xla(q, k, v, mask)  # noqa: E731

    def nats_local(h, W, tgt):
        wfull = jax.lax.all_gather(W, AXIS, axis=0, tiled=True)
        b, tt, d = h.shape
        n = -(-tt // chunk)
        pad = n * chunk - tt
        hp = jnp.pad(h, ((0, 0), (0, pad), (0, 0))) if pad else h
        tp = jnp.pad(tgt, ((0, 0), (0, pad))) if pad else tgt
        c = COMPUTE["dtype"]
        wb = wfull.astype(c)
        hs = jnp.swapaxes(hp.astype(c).reshape(b, n, chunk, d), 0, 1)
        ts = jnp.swapaxes(tp.reshape(b, n, chunk), 0, 1)

        def one(_, xs):
            hc, tc = xs
            logits = jnp.einsum("bcd,vd->bcv", hc, wb).astype(F32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            picked = jnp.take_along_axis(logits, jnp.maximum(tc, 0)[..., None], axis=-1)[..., 0]
            return None, jnp.where(tc == -100, 0.0, lse - picked)

        _, out = jax.lax.scan(one, None, (hs, ts))
        return jnp.swapaxes(out, 0, 1).reshape(b, n * chunk)[:, :tt]

    nats = shard_map(nats_local, mesh, in_specs=(P(AXIS), P(AXIS, None), P(AXIS)), out_specs=P(AXIS))

    def eval_fn(params, idx, tgt, docs):
        top, blk = params["top"], params["blocks"]
        cos, sin = jnp.asarray(cos_np), jnp.asarray(sin_np)
        x = jax.lax.with_sharding_constraint(embed(top["tok_emb.weight"], idx), row3)
        seg = (docs - docs[:, :1]).astype(jnp.int32)
        loc, glob = (None, None) if opts.attn == "splash" else masks(t, cfg.window, docs)

        def body(x, xs):
            p, is_g = xs
            m = glob if (uniform or opts.attn == "splash") else jnp.where(is_g, glob, loc)
            return block(p, jax.lax.with_sharding_constraint(x, row3), cos, sin, m, seg, cfg, core), None

        x, _ = jax.lax.scan(body, x, (blk, jnp.asarray(flags)))
        return nats(rms(x, top["norm_f.weight"]), top["head.weight"], tgt)

    return eval_fn


# ---------------------------------------------------------------- optimizer step (torch ShardedAdamW)
def global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(F32))) for x in jax.tree_util.tree_leaves(tree)))


def adamw(params, grads, m, v, t, lr, decay, b1=0.9, b2=0.95, eps=1e-8, wd=0.1, max_norm=1.0):
    """ShardedAdamW.step: clip by global norm (coef = min(1, max_norm / (norm + 1e-6))), then decoupled AdamW.
    t = the step count AFTER this step (torch: self.t += 1 first)."""
    gnorm = global_norm(grads)
    coef = jnp.minimum(max_norm / (gnorm + 1e-6), 1.0)
    tf = t.astype(F32)
    bc1, bc2 = 1.0 - b1 ** tf, 1.0 - b2 ** tf

    def one(p, g, m_, v_, dec):
        g = g * coef
        m_ = m_ * b1 + g * (1 - b1)
        v_ = v_ * b2 + g * g * (1 - b2)
        if dec:
            p = p * (1 - lr * wd)
        denom = jnp.sqrt(v_ / bc2) + eps
        p = p - (lr / bc1) * (m_ / denom)
        return p, m_, v_

    out = jax.tree_util.tree_map(one, params, grads, m, v, decay)
    is3 = lambda x: isinstance(x, tuple) and len(x) == 3  # noqa: E731
    newp = jax.tree_util.tree_map(lambda x: x[0], out, is_leaf=is3)
    newm = jax.tree_util.tree_map(lambda x: x[1], out, is_leaf=is3)
    newv = jax.tree_util.tree_map(lambda x: x[2], out, is_leaf=is3)
    return newp, newm, newv, gnorm


def make_train_step(cfg: Cfg, mesh: Mesh, opts: Opts, t: int, micro: int, n_micro: int, draw: int, decay: dict,
                    specs: dict):
    """step(params, m, v, count, batch, lr, key) -> (params, m, v, count, gnorm, loss, parts, grad_sq).
    batch = (idx, tgt, docs) each (n_micro, micro, T); micro-batches loop on the device (lax.scan), so one call
    = one optimizer step and the host never traces per micro-batch. groups = micro // draw sampler draws per
    micro-batch; the gradient is the mean over micro-batches (torch: (loss / grad_accum).backward())."""
    loss_fn = make_loss(cfg, mesh, opts, t)
    groups = micro // draw
    if micro % draw:
        raise ValueError(f"micro-batch {micro} is not a whole number of draws of {draw}")
    psh = jax.tree_util.tree_map(lambda s: NamedSharding(mesh, s), specs)

    def step(params, m, v, count, batch, lr, key):
        idx, tgt, docs = batch
        keys = jax.random.split(key, n_micro)
        grad_fn = jax.value_and_grad(lambda p, i, y, d_, k: loss_fn(p, i, y, d_, groups, k), has_aux=True)

        def micro_step(acc, xs):
            i, y, d_, k = xs
            (loss, parts), g = grad_fn(params, i, y, d_, k)
            g = jax.tree_util.tree_map(jax.lax.with_sharding_constraint, g, psh)
            acc = jax.tree_util.tree_map(lambda a, b: a + b, acc, g)
            return acc, (loss, parts)

        if n_micro == 1:
            (loss, parts), g = grad_fn(params, idx[0], tgt[0], docs[0], keys[0])
            losses, parts = loss[None], jax.tree_util.tree_map(lambda a: a[None], parts)
        else:
            zero = jax.tree_util.tree_map(lambda a, sh: jax.lax.with_sharding_constraint(jnp.zeros_like(a), sh),
                                          params, psh)
            g, (losses, parts) = jax.lax.scan(micro_step, zero, (idx, tgt, docs, keys))
        g = jax.tree_util.tree_map(lambda a: a / n_micro, g)
        gsq = {"top": {k: jnp.sum(jnp.square(x)) for k, x in g["top"].items()},          # (gate dump: step-1
               "blocks": {k: jnp.sum(jnp.square(x), axis=tuple(range(1, x.ndim))) for k, x in g["blocks"].items()}}
        count = count + 1                                                                 # per-tensor sizes)
        params, m, v, gnorm = adamw(params, g, m, v, count, lr, decay)
        parts = jax.tree_util.tree_map(lambda a: a.mean(), parts)       # torch: parts / grad_accum, summed
        return params, m, v, count, gnorm, losses.mean(), parts, gsq

    return step, psh


def make_mesh(devices=None) -> Mesh:
    devs = np.array(devices if devices is not None else jax.devices())
    return Mesh(devs, (AXIS,))


def with_opts(o: Opts, **kw) -> Opts:
    return replace(o, **kw)
