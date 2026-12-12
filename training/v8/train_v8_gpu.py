"""
ZYRNEXA V8 trainer - FAST GPU edition (Kaggle 2x T4). Replaces train_v8.py for GPU sessions.

Same model, same loss (CE + z-loss + MTP), same AdamW maths, same batch (65,536 tokens/step) and same checkpoint
format as train_v8_tpu.py, so a run moves GPU <-> TPU with its optimizer moments intact (no reset, no re-warmup).

Why it is faster than train_v8.py (~850 tok/s, one GPU always idle):
  * 1F1B pipeline over the two T4s: both GPUs work at the same time (stage 0 = blocks[:split] on cuda:0,
    stage 1 = embedding + blocks[split:] + head + MTP on cuda:1), boundary tensors are detached so the order of the
    forward/backward work per GPU is chosen by us, not by autograd
  * balanced split: the 128k-vocab head runs 3x per token (main + 2 MTP) = about as much work as 14 blocks, so
    cuda:1 gets few blocks (default split 19 = 19 blocks on cuda:0, 5 + head on cuda:1)
  * fused head loss: logits are made 1024 rows at a time and turned into gradients at once; the [tokens x 128k]
    logits are never kept, which frees the memory for micro-batch 4 (bigger, faster matmuls)
  * no host sync per micro-batch (the old trainer called float() three times per micro-batch)
  * own dynamic loss scaling (fp16; T4 has no bf16 compute) folded into the clip + AdamW pass

Memory per T4 (15 GB): fp32 weights + fp32 grads + bf16 Adam moments (stochastic rounding, unbiased) =
12 bytes/param -> cuda:0 ~9.6 GB, cuda:1 ~8.9 GB, the rest for activations (remat on every block).

Exit codes (the runner acts on them): 0 ok, 2 non-finite loss / loss scale collapsed, 3 CUDA out of memory,
4 stall watchdog, 5 no/one GPU, 1 anything else.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v8 import Sampler, load_parts, val_batches  # noqa: E402  (also puts model/v8 + tokenizer/v8 on sys.path)
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: E402

OPT_NAME = "zx_adamw_spmd"           # = train_v8_tpu.OPT_NAME: same AdamW maths + checkpoint layout
OLD_GPU_TOKENS_PER_STEP = 1024 * 32  # train_v8.py sessions (for tokens_seen of old checkpoints)


# ---------------------------------------------------------------- fused head loss
class HeadLoss(torch.autograd.Function):
    """loss = coef_ce * sum(CE) + coef_z * sum(logsumexp^2) over valid rows, for h @ W^T logits.

    The gradients are made in the forward pass, chunk by chunk (no logits are kept):
      * dW goes straight into `wgrad` (= head.weight.grad, fp32), already multiplied by `gscale`
      * dh is saved and returned in backward, times grad_out / gscale
    The caller must backprop `sum(loss outputs) * gscale` (grad_out == gscale), which the trainer always does.
    """

    @staticmethod
    def forward(ctx, h, targets, w, wgrad, coef_ce: float, coef_z: float, gscale: float, chunk: int):
        n, d = h.shape
        dt = w.dtype
        dh = torch.empty(n, d, dtype=torch.float32, device=h.device)
        st = torch.zeros(2, dtype=torch.float32, device=h.device)   # sum CE, sum lse^2 (valid rows)
        with torch.autocast(device_type=h.device.type, enabled=False):
            hc = h.detach().to(dt)
            for s in range(0, n, chunk):
                hs, ts = hc[s:s + chunk], targets[s:s + chunk]
                logits = (hs @ w.t()).float()
                lse = torch.logsumexp(logits, -1)
                valid = (ts != -100).float()
                tcl = ts.clamp(min=0).unsqueeze(1)
                tgt = logits.gather(1, tcl).squeeze(1)
                st[0] += ((lse - tgt) * valid).sum()
                st[1] += (lse.pow(2) * valid).sum()
                # dloss/dlogits = valid * (p * (coef_ce + 2 coef_z lse) - coef_ce * onehot), times gscale
                logits.sub_(lse.unsqueeze(1)).exp_()
                logits.mul_(((coef_ce + 2.0 * coef_z * lse) * valid * gscale).unsqueeze(1))
                logits.scatter_add_(1, tcl, (-coef_ce * gscale * valid).unsqueeze(1))
                g = logits.to(dt)
                del logits
                dh[s:s + chunk] = (g @ w).float()
                if wgrad is not None:
                    wgrad.add_(g.t() @ hs)
                del g
        ctx.save_for_backward(dh)
        ctx.gscale, ctx.hdtype = gscale, h.dtype
        loss = coef_ce * st[0] + coef_z * st[1]
        ctx.mark_non_differentiable(st)
        return loss, st

    @staticmethod
    def backward(ctx, grad_loss, _grad_st):
        (dh,) = ctx.saved_tensors
        return (dh * (grad_loss / ctx.gscale)).to(ctx.hdtype), None, None, None, None, None, None, None


@torch.no_grad()
def head_nll_sum(h, targets, w, chunk):
    """Sum of CE over valid rows (eval)."""
    tot = torch.zeros((), dtype=torch.float32, device=h.device)
    with torch.autocast(device_type=h.device.type, enabled=False):
        hc = h.to(w.dtype)
        for s in range(0, h.size(0), chunk):
            logits = (hc[s:s + chunk] @ w.t()).float()
            ts = targets[s:s + chunk]
            tot += F.cross_entropy(logits, ts, ignore_index=-100, reduction="sum")
    return tot


# ---------------------------------------------------------------- two-stage pipeline
class Micro:
    """One micro-batch on its way through the pipeline."""
    __slots__ = ("idx", "y", "doc", "counts", "e0", "out0", "xb", "loss", "stats", "gx")

    def __init__(self, idx, y, doc, counts):
        self.idx, self.y, self.doc, self.counts = idx, y, doc, counts
        self.e0 = self.out0 = self.xb = self.loss = self.stats = self.gx = None


class Pipe:
    def __init__(self, model: ZyrnexaModelV8, d0, d1, split: int, remat: bool, head_mode: str, chunk: int, amp: bool):
        cfg = model.config
        if not 1 <= split < cfg.n_layers:
            raise SystemExit(f"--split must be in 1..{cfg.n_layers - 1}")
        self.m, self.d0, self.d1, self.split, self.remat = model, d0, d1, split, remat
        self.head_mode, self.chunk, self.amp = head_mode, chunk, amp
        self.cdtype = torch.float16 if amp else torch.float32
        for i, b in enumerate(model.blocks):
            b.to(d0 if i < split else d1)
        for mod in (model.tok_emb, model.norm_f, model.head, model.mtp):
            mod.to(d1)
        self.rope = {d: (model.rope_cos.to(d), model.rope_sin.to(d)) for d in {d0, d1}}
        self._w16 = None

    # head weight in compute dtype, made once per optimizer step
    def w16(self):
        if self._w16 is None:
            w = self.m.head.weight.detach()
            self._w16 = w.to(self.cdtype) if w.dtype != self.cdtype else w
        return self._w16

    def weights_changed(self):
        self._w16 = None

    def _ac(self, dev):
        return torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=self.amp and dev.type == "cuda")

    def _blocks(self, x, lo, hi, dev, doc):
        m = self.m
        t = x.size(1)
        local, glob = m.masks(t, dev, doc.to(dev, non_blocking=True) if doc is not None else None)
        cos, sin = self.rope[dev][0][:t], self.rope[dev][1][:t]
        for i in range(lo, hi):
            block = m.blocks[i]
            mask = glob if block.is_global else local
            if self.remat and m.training:
                x = torch.utils.checkpoint.checkpoint(block, x, mask, cos, sin, use_reentrant=False)
            else:
                x = block(x, mask, cos, sin)
        return x

    def stage0_fwd(self, mb: Micro):
        e = F.embedding(mb.idx, self.m.tok_emb.weight.detach())              # on d1, fp32, no autograd
        mb.e0 = e.to(self.d0, non_blocking=True).requires_grad_(self.m.training)
        with self._ac(self.d0):
            mb.out0 = self._blocks(mb.e0, 0, self.split, self.d0, mb.doc)

    def stage1_fwd(self, mb: Micro, gscale: float):
        xb = mb.out0.detach().to(self.d1, non_blocking=True)
        mb.xb = xb.requires_grad_(self.m.training)
        if not self.m.training:
            mb.out0 = None
        with self._ac(self.d1):
            x = self._blocks(mb.xb, self.split, len(self.m.blocks), self.d1, mb.doc)
            mb.loss, mb.stats = self.heads(x, mb.y, mb.counts, gscale)

    def heads(self, x, y, counts, gscale):
        m, cfg = self.m, self.m.config
        d = x.size(-1)
        wgrad = None
        if self.head_mode == "fused" and m.training:
            if m.head.weight.grad is None:
                m.head.weight.grad = torch.zeros_like(m.head.weight)
            wgrad = m.head.weight.grad
        n0 = max(counts[0], 1)
        cz = cfg.z_loss / n0 if cfg.z_loss > 0 else 0.0
        loss, st = self.head_loss(m.norm_f(x).reshape(-1, d), y.reshape(-1), wgrad, 1.0 / n0, cz, gscale)
        stats = {"ce": st[0] / n0}
        if cfg.z_loss > 0:
            stats["z"] = st[1] / n0
        if len(m.mtp) and cfg.mtp_weight > 0:
            mtp = 0.0
            for k, adapter in enumerate(m.mtp, start=1):
                nk = max(counts[k], 1)
                hk = m.norm_f(x[:, :-k] + adapter(x[:, :-k])).reshape(-1, d)
                lk, sk = self.head_loss(hk, y[:, k:].reshape(-1), wgrad, cfg.mtp_weight / len(m.mtp) / nk, 0.0, gscale)
                loss = loss + lk
                mtp = mtp + sk[0] / nk
            stats["mtp"] = mtp / len(m.mtp)
        return loss, stats

    def head_loss(self, h, t, wgrad, coef_ce, coef_z, gscale):
        if self.head_mode == "fused" and self.m.training:
            return HeadLoss.apply(h, t, self.w16(), wgrad, coef_ce, coef_z, gscale, self.chunk)
        # plain: autograd through F.linear, each chunk recomputed in backward (keeps memory low)
        w = self.m.head.weight
        loss, st = 0.0, torch.zeros(2, device=h.device)

        def part(hs, ts):
            logits = F.linear(hs, w).float()
            lse = torch.logsumexp(logits, -1)
            valid = (ts != -100).float()
            tgt = logits.gather(1, ts.clamp(min=0).unsqueeze(1)).squeeze(1)
            ce, zz = ((lse - tgt) * valid).sum(), (lse.pow(2) * valid).sum()
            return coef_ce * ce + coef_z * zz, torch.stack([ce, zz]).detach()

        for s in range(0, h.size(0), self.chunk):
            if self.m.training:
                l_, s_ = torch.utils.checkpoint.checkpoint(part, h[s:s + self.chunk], t[s:s + self.chunk], use_reentrant=False)
            else:
                l_, s_ = part(h[s:s + self.chunk], t[s:s + self.chunk])
            loss, st = loss + l_, st + s_
        return loss, st

    def stage1_bwd(self, mb: Micro, gscale: float):
        (mb.loss * gscale).backward()
        mb.gx, mb.loss, mb.xb = mb.xb.grad, None, None

    def stage0_bwd(self, mb: Micro):
        mb.out0.backward(mb.gx.to(self.d0, non_blocking=True))
        ge = mb.e0.grad.to(self.d1, non_blocking=True)
        w = self.m.tok_emb.weight
        if w.grad is None:
            w.grad = torch.zeros_like(w)
        w.grad.index_add_(0, mb.idx.reshape(-1), ge.reshape(-1, ge.size(-1)))
        mb.out0 = mb.e0 = mb.gx = None

    @torch.no_grad()
    def eval_nll(self, idx, y, doc):
        """Sum of main-head CE over valid targets of one batch (eval; no MTP)."""
        e = F.embedding(idx, self.m.tok_emb.weight).to(self.d0)
        with self._ac(self.d0):
            x = self._blocks(e, 0, self.split, self.d0, doc)
        x = x.to(self.d1)
        with self._ac(self.d1):
            x = self._blocks(x, self.split, len(self.m.blocks), self.d1, doc)
            h = self.m.norm_f(x).reshape(-1, x.size(-1))
        return head_nll_sum(h, y.reshape(-1), self.w16(), self.chunk)


def run_step(pipe: Pipe, micros: list[Micro], gscale: float, schedule: str):
    """Forward + backward of all micro-batches. 1f1b order per GPU:
         cuda:0  F0 F1 B0 F2 B1 F3 B2 ...      cuda:1  F0 B0 F1 B1 F2 B2 ...
    The host only enqueues work (no sync), so both GPUs run at once."""
    n = len(micros)
    if schedule == "seq":
        for mb in micros:
            pipe.stage0_fwd(mb)
            pipe.stage1_fwd(mb, gscale)
            pipe.stage1_bwd(mb, gscale)
            pipe.stage0_bwd(mb)
        return
    pipe.stage0_fwd(micros[0])
    pipe.stage1_fwd(micros[0], gscale)
    for i in range(n):
        if i + 1 < n:
            pipe.stage0_fwd(micros[i + 1])
        pipe.stage1_bwd(micros[i], gscale)
        pipe.stage0_bwd(micros[i])
        if i + 1 < n:
            pipe.stage1_fwd(micros[i + 1], gscale)


# ---------------------------------------------------------------- optimizer (= train_v8_tpu.ShardedAdamW maths)
def sr_bf16(x: torch.Tensor, gen=None) -> torch.Tensor:
    """fp32 -> bf16 with stochastic rounding (unbiased: small updates to bf16 moments are not lost)."""
    xi = x.contiguous().view(torch.int32)
    r = torch.randint(0, 1 << 16, xi.shape, dtype=torch.int32, device=x.device, generator=gen)
    return ((xi + r) & -65536).view(torch.float32).to(torch.bfloat16)


class AdamW:
    """Decoupled AdamW with bf16 moments (stochastic rounding), clip folded in, chunked to bound temp memory."""
    CH = 1 << 24

    def __init__(self, model, lr, betas=(0.9, 0.95), eps=1e-8, wd=0.1):
        self.b1, self.b2, self.eps, self.wd, self.lr = betas[0], betas[1], eps, wd, lr
        self.params = [(n, p, p.dim() >= 2 and not n.startswith("tok_emb")) for n, p in model.named_parameters()]
        self.m = {n: torch.zeros_like(p, dtype=torch.bfloat16) for n, p, _ in self.params}
        self.v = {n: torch.zeros_like(p, dtype=torch.bfloat16) for n, p, _ in self.params}
        self.t = 0

    def grad_norm(self) -> torch.Tensor:
        per_dev: dict = {}
        for _, p, _ in self.params:
            if p.grad is not None:
                per_dev.setdefault(p.grad.device, []).append(p.grad)
        sq = [torch.stack(torch._foreach_norm(gs)).float().pow(2).sum().to("cpu") for gs in per_dev.values()]
        return torch.stack(sq).sum().sqrt()

    @torch.no_grad()
    def step(self, lr: float, gscale_inv: float, coef: float):
        """grads hold scale * true grad; coef = clip factor. g_true_clipped = grad * gscale_inv * coef."""
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        mult = gscale_inv * coef
        for n, p, decay in self.params:
            if p.grad is None:
                continue
            pf, gf, mf, vf = p.view(-1), p.grad.view(-1), self.m[n].view(-1), self.v[n].view(-1)
            for s in range(0, pf.numel(), self.CH):
                e = min(s + self.CH, pf.numel())
                g = gf[s:e] * mult
                mc = mf[s:e].float().mul_(self.b1).add_(g, alpha=1 - self.b1)
                vc = vf[s:e].float().mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                del g
                if decay:
                    pf[s:e].mul_(1 - lr * self.wd)
                denom = (vc / bc2).sqrt_().add_(self.eps)
                pf[s:e].addcdiv_(mc, denom, value=-lr / bc1)
                del denom
                mf[s:e].copy_(sr_bf16(mc))
                vf[s:e].copy_(sr_bf16(vc))

    def zero_grad(self):
        for _, p, _ in self.params:
            p.grad = None


# ---------------------------------------------------------------- checkpoints
def peek_step(path: str) -> int:
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return int(ck.get("step", -1))
    except Exception as e:  # noqa: BLE001
        print(f"cannot read {path}: {e}", flush=True)
        return -1


def pick_resume(paths: list[str]) -> str:
    best, best_step = "", -1
    for p in paths:
        if p and os.path.exists(p):
            s = peek_step(p)
            print(f"  candidate {p}: step {s}", flush=True)
            if s > best_step:
                best, best_step = p, s
    return best


def phase(name, t):
    now = time.time()
    print(f"[startup] {name}: {now - t:.0f}s", flush=True)
    return now


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-roots", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="checkpoints/v8")
    ap.add_argument("--resume", default="", help="comma list of latest.pt files; the one with the highest step wins")
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--split", type=int, default=19, help="blocks on cuda:0 (the rest + embedding + head on cuda:1)")
    ap.add_argument("--schedule", choices=["1f1b", "seq"], default="1f1b")
    ap.add_argument("--head", choices=["fused", "plain"], default="fused")
    ap.add_argument("--head-chunk", type=int, default=1024)
    ap.add_argument("--no-remat", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=150, help="steps of (re-)warmup after a FRESH optimizer")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-per-source", type=int, default=2)
    ap.add_argument("--save-every-min", type=float, default=45)
    ap.add_argument("--save-reserve-min", type=float, default=30, help="stop this long before the budget to save")
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--time-budget-h", type=float, default=11.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tmp-dir", default="")
    ap.add_argument("--selfcheck-step", type=int, default=3, help="save + reload check after this many session steps (0=off)")
    ap.add_argument("--watchdog-min", type=float, default=30)
    ap.add_argument("--init-scale", type=float, default=2.0 ** 15)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--allow-cpu", action="store_true", help="tests: run on CPU (both stages on one device)")
    a = ap.parse_args()

    t0 = tp = time.time()
    faulthandler.enable()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    log_lock = threading.Lock()

    def log(rec):
        line = json.dumps(rec)
        with log_lock:
            print(line, flush=True)
            with log_path.open("a") as f:
                f.write(line + "\n")

    # ---- watchdog: a hung GPU / dead pipeline must not burn the session
    progress = {"t": time.time(), "what": "startup"}

    def mark(what):
        progress["t"], progress["what"] = time.time(), what

    def watchdog():
        while True:
            time.sleep(30)
            idle = time.time() - progress["t"]
            if idle > a.watchdog_min * 60:
                log({"event": "stall", "idle_min": round(idle / 60, 1), "last": progress["what"]})
                faulthandler.dump_traceback(all_threads=True)
                os._exit(4)

    threading.Thread(target=watchdog, daemon=True).start()

    cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if cuda else 0
    if n_gpu >= 2:
        dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    elif a.allow_cpu or n_gpu == 1:
        dev0 = dev1 = torch.device("cuda:0") if n_gpu == 1 else torch.device("cpu")
        if n_gpu == 1 and not a.allow_cpu:
            log({"event": "device_error", "msg": "only one GPU: the 1.6B model does not fit"})
            return 5
    else:
        log({"event": "device_error", "msg": "no GPU"})
        return 5
    amp = cuda and dev0.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        for i in range(n_gpu):
            print(f"gpu {i}: {torch.cuda.get_device_name(i)} {torch.cuda.get_device_properties(i).total_memory/1e9:.1f} GB", flush=True)

    tok = ZyrnexaTokenizerV8.load(Path(a.tokenizer))
    cfg: ZyrnexaConfigV8 = PRESETS[a.preset]
    if a.preset == "tiny":
        cfg = ZyrnexaConfigV8(**{**cfg.to_dict(), "vocab_size": tok.vocab_size, "context_length": max(cfg.context_length, a.ctx)})
    if cfg.vocab_size != tok.vocab_size:
        raise SystemExit(f"model vocab {cfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
    byte_len = torch.tensor([len(tok.id_to_bytes.get(i, b"")) for i in range(cfg.vocab_size)], dtype=torch.float64)
    roots = [Path(p) for p in a.data_roots.split(",") if p]
    train_src, weights = load_parts(roots, "train")
    val_src, _ = load_parts(roots, "validation")
    print(f"sources: {len(train_src)} train | tokens {sum(len(s) for s in train_src.values())/1e9:.2f}B | gpus {n_gpu}", flush=True)
    tp = phase("tokenizer + data index", tp)

    torch.manual_seed(a.seed)
    model = ZyrnexaModelV8(cfg)
    model.train()
    print(f"model {a.preset}: {model.num_parameters()/1e9:.3f}B params", flush=True)
    tp = phase("model build (CPU init)", tp)

    step, best2, best16, opt_start, tokens_seen, opt_t = 0, float("inf"), float("inf"), 0, 0, 0
    moments, loss_scale = None, a.init_scale
    resume_path = pick_resume([p for p in a.resume.split(",") if p])
    if resume_path:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=False)  # one sequential read (Kaggle input disk is slow at mmap page faults)
        if ck.get("config", cfg.to_dict()) != cfg.to_dict():
            raise SystemExit(f"checkpoint config differs from preset {a.preset}: {ck.get('config')}")
        res = model.load_state_dict(ck["model"], strict=True)
        print(f"loaded weights: missing {res.missing_keys} unexpected {res.unexpected_keys}", flush=True)
        step = int(ck["step"])
        best2 = float(ck.get("best", best2))
        best16 = float(ck.get("best16", best16))
        tokens_seen = int(ck.get("tokens_seen", step * OLD_GPU_TOKENS_PER_STEP))
        loss_scale = float(ck.get("loss_scale", loss_scale))
        if ck.get("optimizer_name") == OPT_NAME:
            moments, opt_t, opt_start = ck["moments"], int(ck["opt_t"]), int(ck.get("opt_start", 0))
            print(f"resumed {ck.get('trainer', '?')} run from {resume_path} at step {step} (optimizer step {opt_t}, moments kept)", flush=True)
        else:
            opt_start = step
            print(f"resumed weights from {resume_path} ({ck.get('optimizer_name')}) at step {step}; optimizer starts fresh, "
                  f"re-warmup {a.warmup} steps", flush=True)
        tp = phase(f"checkpoint read ({os.path.getsize(resume_path)/1e9:.1f} GB)", tp)

    pipe = Pipe(model, dev0, dev1, a.split, not a.no_remat, a.head, a.head_chunk, amp)
    tp = phase("weights -> GPUs", tp)
    opt = AdamW(model, a.lr, wd=a.weight_decay)
    if moments is not None:
        for n, p, _ in opt.params:
            opt.m[n].copy_(moments["m"][n].to(torch.bfloat16))
            opt.v[n].copy_(moments["v"][n].to(torch.bfloat16))
        opt.t = opt_t
    moments = ck = None  # noqa: F841
    tp = phase("optimizer moments -> GPUs", tp)
    if cuda:
        print("mem after load (GB):", [round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(n_gpu)], flush=True)

    sampler = Sampler(train_src, weights, a.ctx, a.micro_batch, a.seed + step, a.fim_rate)
    vb = val_batches(val_src, a.ctx, a.val_per_source)
    tokens_per_step = a.ctx * a.micro_batch * a.grad_accum
    mtp_n = cfg.mtp_heads if cfg.mtp_weight > 0 else 0
    log({"event": "start", "step": step, "tokens_seen": tokens_seen, "opt_start": opt_start, "optimizer": OPT_NAME,
         "tokens_per_step": tokens_per_step, "micro_batch": a.micro_batch, "grad_accum": a.grad_accum, "split": a.split,
         "schedule": a.schedule, "head": a.head, "remat": not a.no_remat, "ctx": a.ctx, "params": model.num_parameters(),
         "resume": resume_path, "lr": a.lr, "loss_scale": loss_scale, "trainer": "train_v8_gpu"})

    def lr_at(s):
        return a.lr * min(1.0, (s - opt_start + 1) / max(1, a.warmup))

    def make_micro():
        x, y, d = sampler.next()
        valid = y != -100
        counts = [int(valid.sum())] + [int(valid[:, k:].sum()) for k in range(1, mtp_n + 1)]
        pin = (lambda t: t.pin_memory()) if cuda else (lambda t: t)
        return Micro(pin(x).to(dev1, non_blocking=True), pin(y).to(dev1, non_blocking=True),
                     pin(d) if d is not None else None, counts)

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for name, bs in vb.items():
            nats, nbytes, ntok = [], 0.0, 0
            for x, y, d in bs:
                nats.append(pipe.eval_nll(x.to(dev1), y.to(dev1), d))
                mask = y != -100
                nbytes += float((byte_len[y.clamp(min=0)] * mask).sum())
                ntok += int(mask.sum())
            tot = float(torch.stack(nats).sum())
            res[name] = {"loss": tot / max(ntok, 1), "bpb": tot / math.log(2) / max(nbytes, 1)}
            mark(f"eval {name}")
        model.train()
        return res

    # ---- saving: copy to host RAM (blocking, consistent), write in a background thread
    writer = {"thread": None}

    def ckpt_state():
        if cuda:
            torch.cuda.synchronize()
        sd = {n: p.detach().to("cpu", copy=True) for n, p, _ in opt.params}
        mom = {"m": {n: t.to("cpu", copy=True) for n, t in opt.m.items()},
               "v": {n: t.to("cpu", copy=True) for n, t in opt.v.items()}}
        if set(sd) != set(model.state_dict()):
            raise RuntimeError("state_dict keys differ from parameters")
        return {"model": sd, "moments": mom, "optimizer_name": OPT_NAME, "opt_t": opt.t, "opt_start": opt_start,
                "step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16, "config": cfg.to_dict(),
                "tokenizer_vocab": tok.vocab_size, "loss_scale": loss_scale, "trainer": "train_v8_gpu"}

    def _write(state, size, step_, ts, gather_s):
        try:
            final = out / "latest.pt"
            tmp_dir = Path(a.tmp_dir) if a.tmp_dir else out
            use_tmp = tmp_dir.resolve() != out.resolve() and tmp_dir.exists() and shutil.disk_usage(tmp_dir).free > size * 1.15
            t1 = time.time()
            if use_tmp:
                tmp = tmp_dir / "latest.pt.tmp"
                torch.save(state, tmp)
                t2 = time.time()
                if final.exists():
                    final.unlink()
                shutil.move(str(tmp), str(final))
            else:   # never two ~12 GB copies in /kaggle/working (20 GB limit)
                if final.exists():
                    final.unlink()
                torch.save(state, out / "latest.pt.part")
                t2 = time.time()
                os.replace(out / "latest.pt.part", final)
            t3 = time.time()
            log({"event": "saved", "step": step_, "gb": round(size / 1e9, 2), "sec": round(t3 - ts, 1), "gather_s": round(gather_s, 1),
                 "write_s": round(t2 - t1, 1), "move_s": round(t3 - t2, 1), "path": str(final)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            log({"event": "save_failed", "step": step_, "msg": str(e)[:500]})

    def wait_writer(why):
        th = writer["thread"]
        if th is not None and th.is_alive():
            tw = time.time()
            print(f"waiting for the background save ({why})", flush=True)
            while th.is_alive():
                th.join(timeout=30)
                mark(f"waiting for background save ({why})")
            print(f"background save finished after {time.time() - tw:.0f}s wait", flush=True)
        writer["thread"] = None

    def save(block=False):
        th = writer["thread"]
        if th is not None and th.is_alive():
            if not block:
                log({"event": "save_skipped", "step": step, "msg": "previous save still writing"})
                return
            wait_writer("new save")
        ts = time.time()
        state = ckpt_state()
        size = sum(t.numel() * t.element_size() for t in state["model"].values()) + \
            sum(t.numel() * t.element_size() for d in state["moments"].values() for t in d.values())
        th = threading.Thread(target=_write, args=(state, size, step, ts, time.time() - ts), daemon=True)
        writer["thread"] = th
        th.start()
        mark("save started")
        if block:
            wait_writer("blocking save")

    def selfcheck():
        save(block=True)
        ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
        for n_ in ("tok_emb.weight", "blocks.0.attn.kvp.weight", "head.weight"):
            if not torch.equal(dict(model.named_parameters())[n_].detach().cpu(), ck["model"][n_]):
                raise SystemExit(f"SELFCHECK FAILED: {n_} differs after save/load")
        if not torch.equal(opt.m["head.weight"].cpu(), ck["moments"]["m"]["head.weight"]) or int(ck["step"]) != step:
            raise SystemExit("SELFCHECK FAILED: moments/step differ after save/load")
        if set(ck["model"]) != set(model.state_dict()) or ck["optimizer_name"] != OPT_NAME:
            raise SystemExit("SELFCHECK FAILED: keys")
        log({"event": "selfcheck_ok", "step": step})

    budget_s = a.time_budget_h * 3600
    reserve_s = a.save_reserve_min * 60
    last_save = time.time()
    session_steps, skips_in_row, good_since_grow = 0, 0, 0
    acc: dict[str, torch.Tensor] = {}
    acc_n, steps_since, t_last = 0, 0, time.time()
    mark("training")
    try:
        while step < a.max_steps:
            lr = lr_at(step)
            gscale = loss_scale / a.grad_accum
            micros = [make_micro() for _ in range(a.grad_accum)]
            if session_steps == 0 and os.environ.get("ZX_TEST_OOM_MB") == str(a.micro_batch):
                raise torch.cuda.OutOfMemoryError("test: simulated CUDA out of memory")
            opt.zero_grad()
            run_step(pipe, micros, gscale, a.schedule)
            stats = {k: sum(mb.stats[k] for mb in micros) / len(micros) for k in micros[0].stats}
            del micros
            gn_scaled = float(opt.grad_norm())          # the one host sync per step
            gnorm = gn_scaled / loss_scale
            if not math.isfinite(gn_scaled):
                skips_in_row += 1
                good_since_grow = 0
                loss_scale /= 2
                log({"event": "overflow_skip", "step": step, "new_scale": loss_scale, "in_row": skips_in_row})
                mark("overflow skip")
                if skips_in_row >= 25 or loss_scale < 1:
                    log({"event": "nan", "step": step, "msg": "loss scale collapsed: gradients stay non-finite"})
                    wait_writer("nan exit")
                    return 2
                continue
            skips_in_row = 0
            coef = min(1.0, 1.0 / (gnorm + 1e-6))
            opt.step(lr, 1.0 / loss_scale, coef)
            pipe.weights_changed()
            good_since_grow += 1
            if good_since_grow >= 1000 and loss_scale < 2.0 ** 20:
                loss_scale *= 2
                good_since_grow = 0
            step += 1
            session_steps += 1
            steps_since += 1
            tokens_seen += tokens_per_step
            for k, v in stats.items():
                acc[k] = acc.get(k, 0.0) + v
            acc_n += 1
            mark(f"step {step}")

            if step % a.log_every == 0 or session_steps <= 3:
                vals = {k: float(v) / acc_n for k, v in acc.items()}
                dt = time.time() - t_last
                rec = {"step": step, "tokens_b": round(tokens_seen / 1e9, 4), "lr": lr, "gnorm": round(gnorm, 3),
                       **{k: round(v, 4) for k, v in vals.items()}, "tok_s": round(tokens_per_step * steps_since / max(dt, 1e-6)),
                       "scale": loss_scale}
                if cuda:
                    rec["mem_gb"] = [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(n_gpu)]
                log(rec)
                if not all(math.isfinite(v) for v in vals.values()):
                    log({"event": "nan", "step": step})
                    wait_writer("nan exit")
                    return 2
                acc, acc_n, steps_since, t_last = {}, 0, 0, time.time()
            if a.selfcheck_step and session_steps == a.selfcheck_step:
                selfcheck()
                last_save, t_last, steps_since, acc, acc_n = time.time(), time.time(), 0, {}, 0
            if step % a.eval_every == 0:
                te = time.time()
                ev = evaluate()
                ml = float(np.mean([v["loss"] for v in ev.values()]))
                best2 = min(best2, ml)
                log({"event": "eval", "step": step, "mean_loss_gpu2": round(ml, 4), "best_gpu2": round(best2, 4),
                     "sec": round(time.time() - te, 1), "bpb": {k: round(v["bpb"], 3) for k, v in ev.items()}})
                t_last, steps_since, acc, acc_n = time.time(), 0, {}, 0
            elapsed = time.time() - t0
            if elapsed > budget_s - reserve_s:
                log({"event": "time_budget", "step": step})
                break
            if time.time() - last_save > a.save_every_min * 60:
                save()
                last_save = time.time()
    except torch.cuda.OutOfMemoryError as e:
        log({"event": "oom", "step": step, "session_steps": session_steps, "msg": str(e)[:300]})
        if session_steps > a.selfcheck_step:
            wait_writer("oom")
            try:
                opt.zero_grad()
                torch.cuda.empty_cache()
                save(block=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        return 3
    wait_writer("end of session")
    save(block=True)
    log({"event": "done", "step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16,
         "hours": round((time.time() - t0) / 3600, 2)})
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        rc = 3
    sys.stdout.flush()
    os._exit(rc)
