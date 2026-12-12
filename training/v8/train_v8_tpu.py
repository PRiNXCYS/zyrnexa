"""
ZYRNEXA V8 trainer - TPU edition (Kaggle TPU v5e-8): ONE process, SPMD (FSDP-style sharding over all cores).

Why this design (lessons from V7 on TPU):
  * single process + SPMD: no torch_xla.launch workers, so a crash can never hide behind 7 cores waiting in an
    all-reduce (the V7 "silent hang"); every error is an ordinary Python traceback in the log
  * every weight matrix, its gradient and both Adam moments are sharded over the 8 cores on dim 0
    (1.6B params: weights+grads+moments = ~3.2 GB per core instead of ~26 GB), activations are sharded on batch
  * static shapes only: every batch carries doc ids (one graph, no masked/causal pair), eval uses fixed windows
  * our own AdamW: moments created already sharded (torch.optim would create them unsharded = OOM risk)
  * checkpoint = fp32 weights + bf16 moments (~13 GB, fits Kaggle's 20 GB output with no second copy)
  * fails fast: HBM out-of-memory -> exit 3 (runner retries with a smaller micro-batch), save/load self-check
    right after the first steps, watchdog kills a stalled run instead of burning the session
  * resumes from the GPU sessions' latest.pt (weights only; optimizer restarts with a short re-warmup) or from
    a TPU latest.pt (weights + moments + step); picks the attached checkpoint with the highest step

Usage (Kaggle runner sets PJRT_DEVICE=TPU; local test: PJRT_DEVICE=CPU CPU_NUM_DEVICES=8):
  python training/v8/train_v8_tpu.py --data-roots /kaggle/input --tokenizer tok.json --out checkpoints/v8 \
      --resume a/latest.pt,b/latest.pt --batch 16 --grad-accum 4 --time-budget-h 8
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_v8 import FIM_IDS, TokenSource, load_parts  # noqa: E402,F401  (also puts model/v8 + tokenizer/v8 on sys.path)
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: E402

OOM_EXIT, STALL_EXIT, NAN_EXIT, DEVICE_EXIT = 3, 4, 2, 5
GPU_TOKENS_PER_STEP = 1024 * 1 * 32   # GPU sessions: ctx 1024 x micro 1 x accum 32
OPT_NAME = "zx_adamw_spmd"


def is_oom(e: BaseException) -> bool:
    s = str(e)
    return any(k in s for k in ("RESOURCE_EXHAUSTED", "Resource exhausted", "Out of memory", "out of memory",
                                "exceeds the available", "HBM", "Ran out of memory"))


# ---------------------------------------------------------------- data (static shapes)
class StaticSampler:
    """Same sampling as train_v8.Sampler, but always returns doc ids (one compiled graph)."""

    def __init__(self, sources, weights, ctx, batch, seed, fim_rate):
        self.sources, self.ctx, self.batch, self.fim_rate = sources, ctx, batch, fim_rate
        self.names = [n for n in sources if len(sources[n]) > ctx + 2]
        w = np.array([len(sources[n]) * weights[n] for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def next(self):
        xs, ys, ds = [], [], []
        for p in self.rng.choice(len(self.names), size=self.batch, p=self.probs):
            src = self.sources[self.names[p]]
            start = int(self.rng.integers(0, len(src) - self.ctx - 1))
            use_fim = src.is_code and self.fim_rate > 0 and self.rng.random() < self.fim_rate
            x, y, d = src.window_fim(start, self.ctx, self.rng) if use_fim else src.window(start, self.ctx)
            xs.append(x), ys.append(y), ds.append(d)
        return torch.stack(xs), torch.stack(ys), torch.stack(ds)


def val_sets(sources, ctx, windows):
    """Per source: `windows` evenly spaced windows (first and last = the GPU trainer's 2 windows)."""
    out = {}
    for name, src in sources.items():
        if len(src) <= ctx + 2:
            continue
        starts = np.linspace(0, len(src) - ctx - 2, windows).astype(np.int64)
        xs, ys, ds = zip(*[src.window(int(s), ctx) for s in starts])
        out[name] = (torch.stack(xs), torch.stack(ys), torch.stack(ds))
    return out


# ---------------------------------------------------------------- sharded model maths
class Sharded:
    def __init__(self, model: ZyrnexaModelV8, mesh, xs, n_dev: int, remat: bool):
        self.m, self.mesh, self.xs, self.n, self.remat = model, mesh, xs, n_dev, remat
        from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint  # noqa: PLC0415
        self.ckpt = xla_checkpoint

    def spec(self, t: torch.Tensor):
        if t.dim() >= 2 and t.shape[0] % self.n == 0:
            return ("fsdp",) + (None,) * (t.dim() - 1)
        return None

    def shard(self, t: torch.Tensor, spec=None):
        spec = spec if spec is not None else self.spec(t)
        if spec is not None:
            self.xs.mark_sharding(t, self.mesh, spec)
        return t

    def batch_spec(self, t: torch.Tensor):
        return self.shard(t, ("fsdp",) + (None,) * (t.dim() - 1))

    def forward(self, idx, targets=None, doc_ids=None, want_logits=False):
        """Same maths as ZyrnexaModelV8.forward (tested equal), plus sharding hints + XLA rematerialisation."""
        m, cfg = self.m, self.m.config
        t = idx.size(1)
        x = self.batch_spec(m.tok_emb(idx))
        cos, sin = m.rope_cos[:t], m.rope_sin[:t]
        local, glob = m.masks(t, idx.device, doc_ids)
        local, glob = self.batch_spec(local), self.batch_spec(glob)
        for block in m.blocks:
            mask = glob if block.is_global else local
            if self.remat and m.training:
                x = self.ckpt(block, x, mask, cos, sin)
            else:
                x = block(x, mask, cos, sin)
            x = self.batch_spec(x)
        logits = self.batch_spec(m.head(m.norm_f(x)))
        if targets is None:
            return logits, None, {}
        v = logits.size(-1)
        ce = F.cross_entropy(logits.float().view(-1, v), targets.view(-1), ignore_index=-100)
        loss, parts = ce, {"ce": ce.detach()}
        if cfg.z_loss > 0:
            valid = (targets.view(-1) != -100).float()
            z = (torch.logsumexp(logits.float().view(-1, v), dim=-1).pow(2) * valid).sum() / valid.sum().clamp(min=1)
            loss = loss + cfg.z_loss * z
            parts["z"] = z.detach()
        if len(m.mtp) and cfg.mtp_weight > 0:
            total = 0.0
            for k, adapter in enumerate(m.mtp, start=1):
                hk = m.norm_f(x[:, :-k] + adapter(x[:, :-k]))
                lk = self.batch_spec(m.head(hk))
                total = total + F.cross_entropy(lk.float().reshape(-1, v), targets[:, k:].reshape(-1), ignore_index=-100)
            mtp = total / len(m.mtp)
            loss = loss + cfg.mtp_weight * mtp
            parts["mtp"] = mtp.detach()
        return (logits if want_logits else None), loss, parts


def move_sharded(model, dev, sh: Sharded) -> None:
    """Move every parameter to the XLA device one at a time and shard it at once (never the whole model
    replicated on every core). p.data = ... does not work across CPU -> XLA, so the Parameter is replaced."""
    for mod in model.modules():
        for name, p in list(mod._parameters.items()):
            if p is None:
                continue
            q = torch.nn.Parameter(p.detach().to(dev), requires_grad=p.requires_grad)
            sh.shard(q)
            mod._parameters[name] = q
    model.rope_cos = model.rope_cos.to(dev)
    model.rope_sin = model.rope_sin.to(dev)


class ShardedAdamW:
    """Decoupled AdamW (same maths as torch.optim.AdamW, foreach=False) with moments created pre-sharded.
    Gradient clipping is folded in: grads are scaled by min(1, max_norm / total_norm) on the device."""

    def __init__(self, model, sh: Sharded, lr, betas=(0.9, 0.95), eps=1e-8, wd=0.1):
        self.b1, self.b2, self.eps, self.wd, self.lr = betas[0], betas[1], eps, wd, lr
        self.params = [(n, p, p.dim() >= 2 and not n.startswith("tok_emb")) for n, p in model.named_parameters()]
        self.m, self.v, self.t = {}, {}, 0
        for n, p, _ in self.params:
            self.m[n] = sh.shard(torch.zeros(p.shape, dtype=torch.float32, device=p.device), sh.spec(p))
            self.v[n] = sh.shard(torch.zeros(p.shape, dtype=torch.float32, device=p.device), sh.spec(p))

    def grad_norm(self):
        return torch.sqrt(sum(p.grad.float().pow(2).sum() for _, p, _ in self.params))

    @torch.no_grad()
    def step(self, lr: float, max_norm: float = 1.0):
        gnorm = self.grad_norm()
        coef = torch.clamp(max_norm / (gnorm + 1e-6), max=1.0)
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for n, p, decay in self.params:
            g = p.grad * coef
            m, v = self.m[n], self.v[n]
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            if decay:
                p.mul_(1 - lr * self.wd)
            denom = (v / bc2).sqrt().add_(self.eps)
            p.addcdiv_(m, denom, value=-lr / bc1)
        return gnorm

    def zero_grad(self):
        for _, p, _ in self.params:
            p.grad = None


# ---------------------------------------------------------------- checkpoint helpers
GATHER = {"mode": "shards"}   # switched to "cpu" if the shard read ever disagrees with t.cpu()


def _gather_one(t: torch.Tensor, n_dev: int) -> torch.Tensor:
    import torch_xla  # noqa: PLC0415
    spec = torch_xla._XLAC._get_xla_sharding_spec(t)
    if GATHER["mode"] == "cpu" or not spec.startswith("{devices="):
        return t.cpu()   # replicated / unannotated: a plain copy, no compile (measured)
    if not spec.startswith(f"{{devices=[{n_dev},1"):
        raise RuntimeError(f"unexpected sharding {spec} for shape {tuple(t.shape)}")
    shards = torch_xla._XLAC._get_local_shards([t])[0]
    parts = sorted(shards, key=lambda sd: int(str(sd[1]).rsplit(":", 1)[-1]))
    full = torch.cat([sd[0] for sd in parts], 0)
    if full.shape != t.shape:
        raise RuntimeError(f"gathered shape {tuple(full.shape)} != {tuple(t.shape)}")
    return full


def gather_cpu(tensors: list[torch.Tensor], n_dev: int, dtype=None) -> list[torch.Tensor]:
    """Full CPU copies of XLA tensors, one tensor at a time (host RAM peak = result + one tensor). Dim-0 sharded
    tensors are read from the per-core shards: t.cpu() on them compiles a fresh gather graph EVERY time (measured,
    never cached: ~90 compiles per save). Caller must xm.wait_device_ops() first."""
    out = []
    for t in tensors:
        try:
            full = _gather_one(t, n_dev)
        except Exception as e:  # noqa: BLE001
            print(f"shard read failed for {tuple(t.shape)} ({str(e)[:200]}); t.cpu() for this tensor", flush=True)
            full = t.cpu()
        out.append(full.to(dtype) if dtype is not None else full)
    return out


def verify_gather(tensors: list[torch.Tensor], n_dev: int) -> str:
    """Compare the shard read with t.cpu() (a few compiles, once). On mismatch use t.cpu() from then on."""
    for t in tensors:
        a = gather_cpu([t], n_dev)[0]
        if not torch.equal(a, t.cpu()):
            GATHER["mode"] = "cpu"
            return "MISMATCH -> using t.cpu() (slower saves, still correct)"
    return "ok"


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-roots", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="checkpoints/v8")
    ap.add_argument("--resume", default="", help="comma list of latest.pt files; the one with the highest step wins")
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16, help="GLOBAL micro-batch (sequences), multiple of the core count")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=150, help="steps of (re-)warmup after a FRESH optimizer")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-windows", type=int, default=16, help="windows per val source (multiple of the core count)")
    ap.add_argument("--save-every-min", type=float, default=45)
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--time-budget-h", type=float, default=8.0)
    ap.add_argument("--save-reserve-min", type=float, default=12, help="stop this long before the budget to save")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tmp-dir", default="/tmp")
    ap.add_argument("--no-remat", action="store_true")
    ap.add_argument("--selfcheck-step", type=int, default=3, help="save + reload check after this many session steps (0=off)")
    ap.add_argument("--watchdog-min", type=float, default=50, help="exit if no step finishes for this long")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--expect-devices", type=int, default=0, help="exit 5 if the core count differs (0 = any)")
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"

    log_lock = threading.Lock()   # the background checkpoint writer logs too

    def log(rec):
        with log_lock:
            print(json.dumps(rec), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def phase(name, since):
        """Startup timing (s1 spent 31 min before the first step with no breakdown)."""
        print(f"[startup] {name}: {time.time() - since:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
        return time.time()

    # ---- watchdog: a stalled run exits instead of eating the whole TPU session
    progress = {"t": time.time(), "what": "startup"}

    def watchdog():
        while True:
            time.sleep(30)
            idle = time.time() - progress["t"]
            if idle > a.watchdog_min * 60:
                print(f"WATCHDOG: no progress for {idle/60:.0f} min (last: {progress['what']}); stacks:", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                sys.stdout.flush()
                os._exit(STALL_EXIT)

    threading.Thread(target=watchdog, daemon=True).start()

    def mark(what):
        progress["t"], progress["what"] = time.time(), what

    import torch_xla  # noqa: PLC0415
    import torch_xla.core.xla_model as xm  # noqa: PLC0415
    import torch_xla.debug.metrics as met  # noqa: PLC0415
    import torch_xla.distributed.spmd as xs  # noqa: PLC0415
    import torch_xla.runtime as xr  # noqa: PLC0415

    try:
        xr.use_spmd()
        n_dev = xr.global_runtime_device_count()
        mesh = xs.Mesh(np.arange(n_dev), (n_dev, 1), ("fsdp", "model"))
        xs.set_global_mesh(mesh)
        dev = torch_xla.device()
        torch.zeros(n_dev, device=dev).sum().item()   # touch the device once
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("DEVICE INIT FAILED", flush=True)
        return DEVICE_EXIT
    if a.expect_devices and n_dev != a.expect_devices:
        print(f"DEVICE COUNT {n_dev} != expected {a.expect_devices}", flush=True)
        return DEVICE_EXIT
    print(f"torch {torch.__version__} | torch_xla {torch_xla.__version__} | {os.environ.get('PJRT_DEVICE')} x{n_dev} (SPMD)",
          flush=True)
    if a.batch % n_dev or a.val_windows % a.batch:
        raise SystemExit(f"--batch {a.batch} and --val-windows {a.val_windows} must be: batch a multiple of {n_dev} cores, val windows a multiple of batch")

    def compiles():
        d = met.metric_data("CompileTime")
        return int(d[0]) if d else 0

    tok = ZyrnexaTokenizerV8.load(Path(a.tokenizer))
    cfg: ZyrnexaConfigV8 = PRESETS[a.preset]
    if a.preset == "tiny":
        cfg = ZyrnexaConfigV8(**{**cfg.to_dict(), "vocab_size": tok.vocab_size, "context_length": max(cfg.context_length, a.ctx)})
    if cfg.vocab_size != tok.vocab_size:
        raise SystemExit(f"model vocab {cfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
    byte_len = torch.tensor([len(tok.id_to_bytes.get(i, b"")) for i in range(cfg.vocab_size)], dtype=torch.float32)

    roots = [Path(p) for p in a.data_roots.split(",") if p]
    train_src, weights = load_parts(roots, "train")
    val_src, _ = load_parts(roots, "validation")
    print(f"sources: {len(train_src)} train | {sum(len(s) for s in train_src.values())/1e9:.2f}B tokens | "
          f"{len(val_src)} val", flush=True)

    # ---- model (CPU) + resume
    tp = phase("device init + tokenizer + data index", t0)
    torch.manual_seed(a.seed)
    model = ZyrnexaModelV8(cfg)
    model.train()
    print(f"model {a.preset}: {model.num_parameters()/1e9:.3f}B params", flush=True)
    tp = phase("model build (CPU init)", tp)
    step, best2, best16, opt_start, tokens_seen = 0, float("inf"), float("inf"), 0, 0
    moments, opt_t = None, 0
    resume_path = pick_resume([p for p in a.resume.split(",") if p])
    if resume_path:
        # one sequential read into RAM (377 GB host) instead of mmap: mmap page-faults the 12 GB file in
        # small random pieces from Kaggle's input disk, which is slow
        ck = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=False)
        tp = phase(f"checkpoint read ({os.path.getsize(resume_path)/1e9:.1f} GB)", tp)
        if ck.get("config", cfg.to_dict()) != cfg.to_dict():
            raise SystemExit(f"checkpoint config differs from preset {a.preset}: {ck.get('config')}")
        res = model.load_state_dict(ck["model"], strict=True)
        print(f"loaded weights: missing {res.missing_keys} unexpected {res.unexpected_keys}", flush=True)
        step = int(ck["step"])
        best2 = float(ck.get("best", best2))
        best16 = float(ck.get("best16", best16))
        tokens_seen = int(ck.get("tokens_seen", step * GPU_TOKENS_PER_STEP))
        if ck.get("optimizer_name") == OPT_NAME:
            moments, opt_t, opt_start = ck["moments"], int(ck["opt_t"]), int(ck.get("opt_start", 0))
            print(f"resumed TPU run from {resume_path} at step {step} (optimizer step {opt_t})", flush=True)
        else:
            opt_start = step
            print(f"resumed weights from {resume_path} ({ck.get('optimizer_name')}) at step {step}; "
                  f"optimizer starts fresh, re-warmup {a.warmup} steps", flush=True)
        del ck
        tp = phase("load_state_dict", tp)

    # ---- move to TPU, one tensor at a time, sharded right away
    sh = Sharded(model, mesh, xs, n_dev, remat=not a.no_remat)
    move_sharded(model, dev, sh)
    xm.wait_device_ops()
    tp = phase("weights -> TPU", tp)
    opt = ShardedAdamW(model, sh, a.lr, wd=a.weight_decay)
    if moments is not None:
        for n, _, _ in opt.params:
            opt.m[n] = sh.shard(moments["m"][n].float().to(dev), sh.spec(opt.m[n]))
            opt.v[n] = sh.shard(moments["v"][n].float().to(dev), sh.spec(opt.v[n]))
        opt.t = opt_t
        del moments
    xm.mark_step()
    xm.wait_device_ops()
    tp = phase("optimizer moments -> TPU", tp)
    pd = dict(model.named_parameters())
    gv = verify_gather([pd["tok_emb.weight"], pd["blocks.0.attn.kvp.weight"], pd["norm_f.weight"], opt.m["head.weight"]], n_dev)
    print(f"checkpoint shard-read check: {gv}", flush=True)
    tp = phase("shard-read check", tp)
    if GATHER["mode"] != "shards":
        log_note = "saves use t.cpu(): ~1 compile per tensor per save (slower, still correct)"
        print(log_note, flush=True)
    mark("model on device")
    print(f"on device, sharded {sum(1 for _, p in model.named_parameters() if sh.spec(p))}/"
          f"{sum(1 for _ in model.named_parameters())} tensors | {time.time()-t0:.0f}s", flush=True)

    sampler = StaticSampler(train_src, weights, a.ctx, a.batch, a.seed + step, a.fim_rate)
    vsets = val_sets(val_src, a.ctx, a.val_windows)
    tokens_per_step = a.ctx * a.batch * a.grad_accum
    byte_len_d = byte_len.to(dev)
    log({"event": "start", "step": step, "tokens_seen": tokens_seen, "opt_start": opt_start, "optimizer": OPT_NAME, "tokens_per_step": tokens_per_step,
         "batch": a.batch, "grad_accum": a.grad_accum, "remat": not a.no_remat, "cores": n_dev, "ctx": a.ctx,
         "params": model.num_parameters(), "resume": resume_path, "lr": a.lr, "warmup": a.warmup})

    def hbm_info():
        """HBM use. xm.get_memory_info(dev) raises RuntimeError under SPMD (dev is the virtual SPMD device),
        so ask the real cores; on failure log the error text so the next session can be fixed."""
        errs = []
        try:
            return {k: v for k, v in xm.get_memory_info(dev).items()}
        except Exception as e:  # noqa: BLE001
            errs.append(f"dev: {str(e)[:150]}")
        for name in ("TPU:0", "xla:0"):
            try:
                info = torch_xla._XLAC._xla_memory_info(name)
                return {"core": name, **{k: v for k, v in dict(info).items()}}
            except Exception as e:  # noqa: BLE001
                errs.append(f"{name}: {str(e)[:150]}")
        return "n/a | " + " | ".join(errs)

    def lr_at(s):
        return a.lr * min(1.0, (s - opt_start + 1) / max(1, a.warmup))

    def to_dev(*ts):
        return [sh.batch_spec(t.to(dev)) for t in ts]

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for name, (x_all, y_all, d_all) in vsets.items():
            rows = []
            for c0 in range(0, x_all.size(0), a.batch):   # same micro-batch as training: an OOM retry shrinks eval too
                x, y, d = to_dev(x_all[c0:c0 + a.batch], y_all[c0:c0 + a.batch], d_all[c0:c0 + a.batch])
                logits, _, _ = sh.forward(x, doc_ids=d, want_logits=True)
                nats = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100,
                                       reduction="none").view(y.shape)
                mask = (y != -100).float()
                row = torch.stack([(nats * mask).sum(1), (byte_len_d[y.clamp(min=0)] * mask).sum(1), mask.sum(1)])
                xs.mark_sharding(row, mesh, (None, None))   # replicated: read without a gather compile
                xm.mark_step()                               # same graph for every chunk/source -> compiled once
                rows.append(row)
            res[name] = rows
            mark(f"eval {name}")
        xm.wait_device_ops()
        res = {k: torch.cat(gather_cpu(v, n_dev), 1).double().numpy() for k, v in res.items()}
        model.train()
        out_ = {}
        for name, r in res.items():
            def agg(cols):
                n_, b_, k_ = r[0, cols].sum(), r[1, cols].sum(), r[2, cols].sum()
                return n_ / max(k_, 1), n_ / math.log(2) / max(b_, 1)
            l16, bpb16 = agg(slice(None))
            l2, _ = agg([0, r.shape[1] - 1])
            out_[name] = (l16, bpb16, l2)
        return out_

    def ckpt_state():
        xm.mark_step()
        xm.wait_device_ops()
        msd = model.state_dict()
        names = [n for n, _, _ in opt.params]
        if set(msd) != set(names):
            raise RuntimeError(f"state_dict keys differ from parameters: {set(msd) ^ set(names)}")
        sd = dict(zip(names, gather_cpu([msd[n] for n in names], n_dev)))
        mom = {"m": dict(zip(names, gather_cpu([opt.m[n] for n in names], n_dev, torch.bfloat16))),
               "v": dict(zip(names, gather_cpu([opt.v[n] for n in names], n_dev, torch.bfloat16)))}
        return {"model": sd, "moments": mom, "optimizer_name": OPT_NAME, "opt_t": opt.t, "opt_start": opt_start,
                "step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16, "config": cfg.to_dict(),
                "tokenizer_vocab": tok.vocab_size,
                "trainer": "train_v8_tpu"}

    writer = {"thread": None}

    def _write(state, size, tag, step_, ts, gather_s):
        """Runs in a background thread: serialise + move into the output dir while training continues.
        s1: 3 of 9 saves took 22-31 min (disk), all of it blocking training."""
        try:
            final = out / f"{tag}.pt"
            tmp_dir = Path(a.tmp_dir) if a.tmp_dir else out
            use_tmp = tmp_dir.resolve() != out.resolve() and tmp_dir.exists() and shutil.disk_usage(tmp_dir).free > size * 1.15
            t1 = time.time()
            if use_tmp:
                tmp = tmp_dir / f"{tag}.pt.tmp"
                torch.save(state, tmp)
                t2 = time.time()
                if final.exists():
                    final.unlink()
                shutil.move(str(tmp), str(final))
            else:   # never hold two ~13 GB copies in /kaggle/working (20 GB limit): replace in place
                print(f"save: tmp dir unusable ({tmp_dir}), writing in place", flush=True)
                if final.exists():
                    final.unlink()
                torch.save(state, out / f"{tag}.pt.part")
                t2 = time.time()
                os.replace(out / f"{tag}.pt.part", final)
            t3 = time.time()
            log({"event": "saved", "step": step_, "gb": round(size / 1e9, 2), "sec": round(t3 - ts, 1),
                 "gather_s": round(gather_s, 1), "write_s": round(t2 - t1, 1), "move_s": round(t3 - t2, 1),
                 "path": str(final)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            log({"event": "save_failed", "step": step_, "msg": str(e)[:500]})

    def writer_busy():
        th = writer["thread"]
        return th is not None and th.is_alive()

    def wait_writer(why: str):
        th = writer["thread"]
        if th is not None and th.is_alive():
            tw = time.time()
            print(f"waiting for the background save ({why})", flush=True)
            while th.is_alive():
                th.join(timeout=30)
                mark(f"waiting for background save ({why})")   # a slow disk is not a stall
            print(f"background save finished after {time.time() - tw:.0f}s wait", flush=True)
        writer["thread"] = None

    def save(tag="latest", block=False):
        """Gather the state to host RAM (blocking, consistent), then write it in a background thread.
        block=True waits for the write (self-check, end of session, error exits)."""
        if writer_busy() and not block:
            log({"event": "save_skipped", "step": step, "msg": "previous save still writing"})
            return None
        wait_writer("before a new save")
        ts = time.time()
        mark("saving")
        state = ckpt_state()
        gather_s = time.time() - ts
        size = sum(t.numel() * t.element_size() for t in state["model"].values()) +             sum(t.numel() * t.element_size() for d in state["moments"].values() for t in d.values())
        th = threading.Thread(target=_write, args=(state, size, tag, step, ts, gather_s), daemon=False)
        del state
        th.start()
        writer["thread"] = th
        mark("saved (writing in background)")
        if block:
            wait_writer("blocking save")
        return out / f"{tag}.pt"

    def selfcheck(path: Path):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        names = ["tok_emb.weight", "blocks.0.attn.q.weight", "head.weight", "norm_f.weight"]
        for n_ in names:
            live = dict(model.named_parameters())[n_].detach().cpu()
            if not torch.equal(live, ck["model"][n_]):
                raise SystemExit(f"SELFCHECK FAILED: {n_} differs after save/load")
        live_m = opt.m["head.weight"].detach().cpu().to(torch.bfloat16)
        if not torch.equal(live_m, ck["moments"]["m"]["head.weight"]) or int(ck["step"]) != step:
            raise SystemExit("SELFCHECK FAILED: moments/step differ after save/load")
        if set(ck["model"]) != set(model.state_dict()):
            raise SystemExit("SELFCHECK FAILED: key sets differ")
        log({"event": "selfcheck_ok", "step": step, "msg": "checkpoint save + reload verified"})

    budget_s = a.time_budget_h * 3600 - a.save_reserve_min * 60
    t_last, t_save = time.time(), time.time()
    session_steps = 0
    acc, acc_n, steps_since = None, 0, 0
    gnorm = None
    try:
        while step < a.max_steps:
            lr = lr_at(step)
            opt.zero_grad()
            for i in range(a.grad_accum):
                if os.environ.get("ZX_TEST_OOM_BATCH") == str(a.batch) and session_steps == 0:
                    raise RuntimeError("RESOURCE_EXHAUSTED: test hook (ZX_TEST_OOM_BATCH)")
                x, y, d = to_dev(*sampler.next())
                with torch.autocast("xla", dtype=torch.bfloat16):
                    _, loss, parts = sh.forward(x, y, d)
                (loss / a.grad_accum).backward()
                for _, p, _ in opt.params:
                    sh.shard(p.grad, sh.spec(p))
                parts = {k: v / a.grad_accum for k, v in parts.items()}
                acc = parts if acc is None else {k: acc[k] + parts[k] for k in acc}
                xm.mark_step()
                if session_steps == 0:
                    mark(f"first step micro {i} queued")
            gnorm = opt.step(lr)
            xm.mark_step()
            step += 1
            tokens_seen += tokens_per_step
            session_steps += 1
            acc_n += 1
            steps_since += 1
            mark(f"step {step}")

            if session_steps <= 3 or session_steps in (5, 10, 20, 50, 100, 200):
                xm.wait_device_ops()
                rec = {"event": "early", "step": step, "session_step": session_steps, "compiles": compiles(),
                       "elapsed_s": round(time.time() - t0)}
                rec["mem"] = hbm_info()
                log(rec)
            if step % a.log_every == 0 or session_steps == 1:
                vals = {k: float(v) / acc_n for k, v in acc.items()}   # host sync
                if os.environ.get("ZX_TEST_NAN_LR") == f"{a.lr:g}":
                    vals["ce"] = float("nan")
                dt = time.time() - t_last
                log({"step": step, "tokens_b": round(tokens_seen / 1e9, 4), "lr": lr, "gnorm": round(float(gnorm), 3), **{k: round(v, 4) for k, v in vals.items()},
                     "tok_s": round(tokens_per_step * steps_since / max(dt, 1e-6)), "compiles": compiles()})
                t_last, acc, acc_n, steps_since = time.time(), None, 0, 0
                if not all(math.isfinite(v) for v in vals.values()):
                    log({"event": "nan", "step": step, "msg": "non-finite loss: stopping WITHOUT saving (last good checkpoint kept)"})
                    wait_writer("nan exit")
                    return NAN_EXIT
            if a.selfcheck_step and session_steps == a.selfcheck_step:
                selfcheck(save(block=True))
                t_save = t_last = time.time()
                steps_since = 0
            if step % a.eval_every == 0:
                ev = evaluate()
                m16 = float(np.mean([v[0] for v in ev.values()]))
                m2 = float(np.mean([v[2] for v in ev.values()]))
                best16, best2 = min(best16, m16), min(best2, m2)
                log({"event": "eval", "step": step, "mean_loss": round(m16, 4), "best": round(best16, 4),
                     "mean_loss_gpu2": round(m2, 4), "best_gpu2": round(best2, 4),
                     "bpb": {k: round(v[1], 3) for k, v in ev.items()}})
                t_last, steps_since = time.time(), 0
            if time.time() - t_save > a.save_every_min * 60 and budget_s - (time.time() - t0) > a.save_reserve_min * 60:
                if save() is not None:
                    t_save = t_last = time.time()
                    steps_since = 0
            if time.time() - t0 > budget_s:
                log({"event": "time_budget", "step": step})
                break
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if is_oom(e):
            log({"event": "oom", "step": step, "session_steps": session_steps, "batch": a.batch,
                 "msg": str(e)[:2000]})
            if session_steps > a.selfcheck_step:
                try:
                    save(block=True)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            wait_writer("exit")
            return OOM_EXIT
        if session_steps > a.selfcheck_step:
            try:
                save(block=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        wait_writer("exit")
        return 1
    save(block=True)
    log({"event": "done", "step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16, "hours": round((time.time() - t0) / 3600, 2)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
