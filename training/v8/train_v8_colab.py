"""
ZYRNEXA V8 trainer - Colab edition: ONE TPU chip (free Colab v5e-1, 16 GB HBM) + host-RAM optimizer.

Why: V8 (1.54B) needs ~25 GB for fp32 weights + grads + Adam moments, a v5e-1 chip has 16 GB. So
  * the TPU holds only bf16 weights + bf16 gradients (~6 GB) and the activations (rematerialised per block)
  * the host (Colab: 50 GB RAM, 24 CPUs) holds the fp32 master weights and both Adam moments and runs AdamW
    (same maths as train_v8_tpu.ShardedAdamW: decoupled wd, betas 0.9/0.95, clip 1.0) in cache-sized chunks
    on a thread pool
  * --overlap (default): the host AdamW of step k runs while the TPU computes step k+1 (one-step delayed
    update, as in ZeRO-Offload's DPU). Throughput ~ max(TPU, host) instead of their sum.
  * checkpoint = EXACTLY train_v8_tpu's format (fp32 weights + bf16 moments, optimizer_name zx_adamw_spmd,
    opt_t, step, tokens_seen, best, best16) so Kaggle TPU sessions and Colab sessions can take turns.
Measured on free Colab v5e-1 (2026-12-16 probe): fwd+bwd 7.5k tok/s at micro 8 (peak 12.9 GB HBM).

Local CPU smoke test (no torch_xla): --device cpu --preset tiny.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_v8_tpu import (GPU_TOKENS_PER_STEP, NAN_EXIT, OOM_EXIT, OPT_NAME, StaticSampler,  # noqa: E402
                          is_oom, pick_resume, val_sets)
from train_v8 import load_parts  # noqa: E402
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: E402


# ---------------------------------------------------------------- host optimizer
class HostAdamW:
    """fp32 master weights + fp32 moments in host RAM. step() takes bf16 CPU grads, returns bf16 CPU weights.
    Same update as train_v8_tpu.ShardedAdamW: g *= clip; m,v EMA; w *= 1 - lr*wd (2-D, not tok_emb);
    w -= lr/bc1 * m / (sqrt(v)/sqrt(bc2) + eps)."""

    def __init__(self, named: list[tuple[str, torch.Tensor, bool]], b1=0.9, b2=0.95, eps=1e-8, wd=0.1,
                 chunk=1 << 21, threads=None):
        self.b1, self.b2, self.eps, self.wd, self.chunk = b1, b2, eps, wd, chunk
        self.names = [n for n, _, _ in named]
        self.decay = {n: d for n, _, d in named}
        # no clone: the model's fp32 CPU params become the master weights (the model is moved to bf16 on the
        # device right after), so host RAM holds ONE fp32 copy (a clone kept a stray 6 GB copy alive)
        self.w = {n: p.detach().float().contiguous() for n, p, _ in named}
        self.m = {n: torch.zeros_like(self.w[n]) for n in self.names}
        self.v = {n: torch.zeros_like(self.w[n]) for n in self.names}
        self.out = {n: torch.empty(self.w[n].shape, dtype=torch.bfloat16) for n in self.names}
        self.t = 0
        self.pool = ThreadPoolExecutor(max_workers=threads or max(1, (os.cpu_count() or 2) - 2))

    def load_moments(self, mom: dict, t: int):
        for n in self.names:
            self.m[n].copy_(mom["m"][n].float())
            self.v[n].copy_(mom["v"][n].float())
        self.t = t

    def _jobs(self):
        for n in self.names:
            numel = self.w[n].numel()
            for s in range(0, numel, self.chunk):
                yield n, s, min(numel, s + self.chunk)

    def step(self, grads: dict[str, torch.Tensor], lr: float, coef: float) -> dict[str, torch.Tensor]:
        self.t += 1
        bc1, bc2s = 1 - self.b1 ** self.t, math.sqrt(1 - self.b2 ** self.t)
        b1, b2, eps, wd = self.b1, self.b2, self.eps, self.wd

        def work(job):
            n, s, e = job
            w, m, v = self.w[n].view(-1)[s:e], self.m[n].view(-1)[s:e], self.v[n].view(-1)[s:e]
            g = grads[n].reshape(-1)[s:e].float()
            if coef != 1.0:
                g.mul_(coef)
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            if self.decay[n]:
                w.mul_(1 - lr * wd)
            torch.sqrt(v, out=g)
            g.div_(bc2s).add_(eps)
            w.addcdiv_(m, g, value=-lr / bc1)
            self.out[n].view(-1)[s:e].copy_(w)

        list(self.pool.map(work, self._jobs()))
        return self.out


# ---------------------------------------------------------------- device helpers
class Dev:
    def __init__(self, kind: str):
        self.kind = kind
        if kind == "xla":
            import torch_xla  # noqa: PLC0415
            import torch_xla.core.xla_model as xm  # noqa: PLC0415
            import torch_xla.debug.metrics as met  # noqa: PLC0415
            from torch_xla.utils.checkpoint import checkpoint as ck  # noqa: PLC0415
            self.torch_xla, self.xm, self.met, self.ck = torch_xla, xm, met, ck
            self.dev = torch_xla.device()
        else:
            from torch.utils.checkpoint import checkpoint  # noqa: PLC0415
            self.ck = lambda f, *a: checkpoint(f, *a, use_reentrant=False)
            self.dev = torch.device("cpu")

    def step(self):
        if self.kind == "xla":
            self.xm.mark_step()

    def wait(self):
        if self.kind == "xla":
            self.xm.wait_device_ops()

    def to_cpu(self, ts: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.kind != "xla":
            return [t.detach().clone() for t in ts]
        try:
            return list(self.torch_xla._XLAC._xla_get_cpu_tensors(ts))   # one batched transfer
        except Exception:  # noqa: BLE001
            return [t.cpu() for t in ts]

    @staticmethod
    def rss_gb():
        try:
            for line in open("/proc/self/status"):
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1e6, 1)
        except OSError:
            pass
        return None

    def compiles(self):
        if self.kind != "xla":
            return 0
        d = self.met.metric_data("CompileTime")
        return int(d[0]) if d else 0

    def mem(self):
        if self.kind != "xla":
            return None
        try:
            return {k: (round(v / 1e9, 2) if isinstance(v, (int, float)) and v > 1e6 else v)
                    for k, v in self.xm.get_memory_info(self.dev).items()}
        except Exception as e:  # noqa: BLE001
            return f"n/a {str(e)[:80]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-roots", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="checkpoints/v8")
    ap.add_argument("--resume", default="")
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--device", default="xla", choices=["xla", "cpu"])
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8, help="micro-batch (sequences) on the one chip")
    ap.add_argument("--grad-accum", type=int, default=8, help="8 x 8 x 1024 = 65,536 tokens/step = Kaggle's step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-windows", type=int, default=16)
    ap.add_argument("--save-every-min", type=float, default=120)
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--time-budget-h", type=float, default=11.0)
    ap.add_argument("--save-reserve-min", type=float, default=25, help="stop this long before the budget (save + upload)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-overlap", action="store_true", help="apply each AdamW step before the next forward")
    ap.add_argument("--selfcheck-step", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--opt-threads", type=int, default=0)
    ap.add_argument("--on-save", default="", help="shell command run in the background after each save ({path}, {step})")
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    lock = threading.Lock()

    def log(rec):
        with lock:
            print(json.dumps(rec), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    D = Dev(a.device)
    dev = D.dev
    print(f"torch {torch.__version__} | device {a.device} {dev}", flush=True)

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
    print(f"sources: {len(train_src)} train | {sum(len(s) for s in train_src.values())/1e9:.2f}B tokens | {len(val_src)} val", flush=True)

    torch.manual_seed(a.seed)
    model = ZyrnexaModelV8(cfg)
    model.train()
    named = [(n, p, p.dim() >= 2 and not n.startswith("tok_emb")) for n, p in model.named_parameters()]
    step, best2, best16, opt_start, tokens_seen, moments, opt_t = 0, float("inf"), float("inf"), 0, 0, None, 0
    resume_path = pick_resume([p for p in a.resume.split(",") if p])
    if resume_path:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
        if ck.get("config", cfg.to_dict()) != cfg.to_dict():
            raise SystemExit(f"checkpoint config differs from preset {a.preset}: {ck.get('config')}")
        model.load_state_dict(ck["model"], strict=True)
        step = int(ck["step"])
        best2, best16 = float(ck.get("best", best2)), float(ck.get("best16", best16))
        tokens_seen = int(ck.get("tokens_seen", step * GPU_TOKENS_PER_STEP))
        if ck.get("optimizer_name") == OPT_NAME:
            moments, opt_t, opt_start = ck["moments"], int(ck["opt_t"]), int(ck.get("opt_start", 0))
            print(f"resumed {resume_path} at step {step} (optimizer step {opt_t})", flush=True)
        else:
            opt_start = step
            print(f"resumed weights only from {resume_path} at step {step}; fresh optimizer", flush=True)
    t_opt = time.time()
    opt = HostAdamW(named, wd=a.weight_decay, threads=a.opt_threads or None)
    if moments is not None:
        opt.load_moments(moments, opt_t)
    moments = ck = named = None
    torch.set_num_threads(1)   # the optimizer pool owns the CPUs; per-chunk ops stay single-threaded
    print(f"host optimizer ready ({time.time() - t_opt:.0f}s), threads {opt.pool._max_workers}", flush=True)

    # device copy: bf16 weights; rope tables stay fp32
    params = dict(model.named_parameters())
    with torch.no_grad():
        for mod in model.modules():
            for name, p in list(mod._parameters.items()):
                if p is not None:
                    mod._parameters[name] = torch.nn.Parameter(p.detach().to(torch.bfloat16).to(dev))
    model.rope_cos, model.rope_sin = model.rope_cos.to(dev), model.rope_sin.to(dev)
    params = dict(model.named_parameters())
    plist = [params[n] for n in opt.names]
    D.step()
    D.wait()
    print(f"weights on device | mem {D.mem()} | host rss {D.rss_gb()} GB | {time.time()-t0:.0f}s", flush=True)

    def forward(idx, tgt=None, doc=None, want_logits=False):
        m = model
        t = idx.size(1)
        x = m.tok_emb(idx)
        cos, sin = m.rope_cos[:t], m.rope_sin[:t]
        local, glob = m.masks(t, idx.device, doc)
        for blk in m.blocks:
            mask = glob if blk.is_global else local
            x = D.ck(blk, x, mask, cos, sin) if m.training else blk(x, mask, cos, sin)
        logits = m.head(m.norm_f(x))
        if tgt is None:
            return logits, None, {}
        v = logits.size(-1)
        ce = F.cross_entropy(logits.float().view(-1, v), tgt.view(-1), ignore_index=-100)
        loss, parts = ce, {"ce": ce.detach()}
        if cfg.z_loss > 0:
            valid = (tgt.view(-1) != -100).float()
            z = (torch.logsumexp(logits.float().view(-1, v), dim=-1).pow(2) * valid).sum() / valid.sum().clamp(min=1)
            loss = loss + cfg.z_loss * z
            parts["z"] = z.detach()
        if len(m.mtp) and cfg.mtp_weight > 0:
            total = 0.0
            for k, adapter in enumerate(m.mtp, start=1):
                hk = m.norm_f(x[:, :-k] + adapter(x[:, :-k]))
                total = total + F.cross_entropy(m.head(hk).float().reshape(-1, v), tgt[:, k:].reshape(-1), ignore_index=-100)
            mtp = total / len(m.mtp)
            loss = loss + cfg.mtp_weight * mtp
            parts["mtp"] = mtp.detach()
        return (logits if want_logits else None), loss, parts

    sampler = StaticSampler(train_src, weights, a.ctx, a.batch, a.seed + step, a.fim_rate)
    vsets = val_sets(val_src, a.ctx, a.val_windows)
    tokens_per_step = a.ctx * a.batch * a.grad_accum
    byte_len_d = byte_len.to(dev)
    log({"event": "start", "trainer": "train_v8_colab", "step": step, "tokens_seen": tokens_seen, "opt_start": opt_start,
         "tokens_per_step": tokens_per_step, "batch": a.batch, "grad_accum": a.grad_accum, "overlap": not a.no_overlap,
         "params": model.num_parameters(), "resume": resume_path, "lr": a.lr, "device": a.device})

    def lr_at(s):
        return a.lr * min(1.0, (s - opt_start + 1) / max(1, a.warmup))

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for name, (x_all, y_all, d_all) in vsets.items():
            rows = []
            for c0 in range(0, x_all.size(0), a.batch):
                x, y, d = (t[c0:c0 + a.batch].to(dev) for t in (x_all, y_all, d_all))
                logits, _, _ = forward(x, doc=d, want_logits=True)
                nats = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100,
                                       reduction="none").view(y.shape)
                mask = (y != -100).float()
                rows.append(torch.stack([(nats * mask).sum(1), (byte_len_d[y.clamp(min=0)] * mask).sum(1), mask.sum(1)]))
                D.step()
            res[name] = rows
        D.wait()
        res = {k: torch.cat(D.to_cpu(v), 1).double().numpy() for k, v in res.items()}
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

    pending = {"fut": None}
    upload = {"proc": None}

    def apply_pending():
        """Wait for the host AdamW still running and copy its weights onto the device."""
        fut = pending["fut"]
        if fut is None:
            return
        new_w = fut.result()
        pending["fut"] = None
        with torch.no_grad():
            for n, p in zip(opt.names, plist):
                p.copy_(new_w[n].to(dev))
        D.step()

    def save(block_upload=False):
        apply_pending()
        if upload["proc"] is not None and upload["proc"].poll() is None:
            if not block_upload:
                log({"event": "save_skipped", "step": step, "msg": "previous upload still running"})
                return None
            upload["proc"].wait()
        ts = time.time()
        state = {"model": opt.w, "moments": {"m": {n: opt.m[n].to(torch.bfloat16) for n in opt.names},
                                             "v": {n: opt.v[n].to(torch.bfloat16) for n in opt.names}},
                 "optimizer_name": OPT_NAME, "opt_t": opt.t, "opt_start": opt_start, "step": step,
                 "tokens_seen": tokens_seen, "best": best2, "best16": best16, "config": cfg.to_dict(),
                 "tokenizer_vocab": tok.vocab_size, "trainer": "train_v8_colab"}
        final = out / "latest.pt"
        torch.save(state, out / "latest.pt.part")
        os.replace(out / "latest.pt.part", final)
        (out / "step.json").write_text(json.dumps({"step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16}))
        del state
        log({"event": "saved", "step": step, "sec": round(time.time() - ts, 1), "gb": round(final.stat().st_size / 1e9, 2), "path": str(final)})
        if a.on_save:
            import subprocess  # noqa: PLC0415
            upload["proc"] = subprocess.Popen(a.on_save.format(path=final, step=step), shell=True)
            if block_upload:
                rc = upload["proc"].wait()
                log({"event": "upload_done", "step": step, "rc": rc})
        return final

    def selfcheck(path):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        for n_ in ("tok_emb.weight", "blocks.0.attn.q.weight", "head.weight", "norm_f.weight"):
            if not torch.equal(opt.w[n_], ck["model"][n_]):
                raise SystemExit(f"SELFCHECK FAILED: {n_}")
            if not torch.equal(params[n_].detach().cpu(), opt.w[n_].to(torch.bfloat16)):
                raise SystemExit(f"SELFCHECK FAILED: device copy of {n_} differs from the master weights")
        if set(ck["model"]) != set(model.state_dict()) or int(ck["step"]) != step or ck["optimizer_name"] != OPT_NAME:
            raise SystemExit("SELFCHECK FAILED: keys/step/optimizer")
        log({"event": "selfcheck_ok", "step": step})

    budget_s = a.time_budget_h * 3600 - a.save_reserve_min * 60
    t_last, t_save, session_steps, acc, acc_n, steps_since = time.time(), time.time(), 0, None, 0, 0
    timing = {"fwd_bwd": 0.0, "d2h": 0.0, "wait_opt": 0.0}
    try:
        while step < a.max_steps:
            lr = lr_at(step)
            tf = time.time()
            for p in plist:
                p.grad = None
            for _ in range(a.grad_accum):
                x, y, d = (t.to(dev) for t in sampler.next())
                _, loss, parts = forward(x, y, d)
                (loss / a.grad_accum).backward()
                parts = {k: v / a.grad_accum for k, v in parts.items()}
                acc = parts if acc is None else {k: acc[k] + parts[k] for k in acc}
                D.step()
            gsq = sum(p.grad.float().pow(2).sum() for p in plist)
            D.step()
            D.wait()
            td = time.time()
            timing["fwd_bwd"] += td - tf
            host = D.to_cpu([gsq] + [p.grad for p in plist])
            gnorm = float(host[0].sqrt())
            grads = dict(zip(opt.names, host[1:]))
            for p in plist:
                p.grad = None
            tw = time.time()
            timing["d2h"] += tw - td
            apply_pending()   # previous step's weights (one-step delayed update when overlapping)
            timing["wait_opt"] += time.time() - tw
            coef = min(1.0, 1.0 / (gnorm + 1e-6))
            if a.no_overlap:
                opt.step(grads, lr, coef)
                pending["fut"] = _Done(opt.out)
                apply_pending()
            else:
                pending["fut"] = _Background(lambda g=grads, l=lr, c=coef: opt.step(g, l, c))
            step += 1
            tokens_seen += tokens_per_step
            session_steps += 1
            acc_n += 1
            steps_since += 1
            if session_steps <= 3 or session_steps in (5, 10, 20, 50):
                log({"event": "early", "step": step, "session_step": session_steps, "compiles": D.compiles(),
                     "mem": D.mem(), "rss_gb": D.rss_gb(), "elapsed_s": round(time.time() - t0), **{k: round(v, 1) for k, v in timing.items()}})
            if step % a.log_every == 0 or session_steps == 1:
                vals = {k: float(v) / acc_n for k, v in acc.items()}
                dt = time.time() - t_last
                log({"step": step, "tokens_b": round(tokens_seen / 1e9, 4), "lr": lr, "gnorm": round(gnorm, 3),
                     **{k: round(v, 4) for k, v in vals.items()}, "tok_s": round(tokens_per_step * steps_since / max(dt, 1e-6)),
                     "compiles": D.compiles(), **{k: round(v / steps_since, 2) for k, v in timing.items()}})
                t_last, acc, acc_n, steps_since = time.time(), None, 0, 0
                timing = {k: 0.0 for k in timing}
                if not all(math.isfinite(v) for v in vals.values()):
                    log({"event": "nan", "step": step, "msg": "non-finite loss: stopping WITHOUT saving"})
                    return NAN_EXIT
            if a.selfcheck_step and session_steps == a.selfcheck_step:
                selfcheck(save())
                t_save = t_last = time.time()
                steps_since = 0
            if step % a.eval_every == 0:
                apply_pending()
                ev = evaluate()
                m16 = float(np.mean([v[0] for v in ev.values()]))
                m2 = float(np.mean([v[2] for v in ev.values()]))
                best16, best2 = min(best16, m16), min(best2, m2)
                log({"event": "eval", "step": step, "mean_loss": round(m16, 4), "best": round(best16, 4),
                     "mean_loss_gpu2": round(m2, 4), "best_gpu2": round(best2, 4), "bpb": {k: round(v[1], 3) for k, v in ev.items()}})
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
        if session_steps > a.selfcheck_step:
            try:
                save(block_upload=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        if is_oom(e):
            log({"event": "oom", "step": step, "batch": a.batch, "msg": str(e)[:1500]})
            return OOM_EXIT
        return 1
    save(block_upload=True)
    log({"event": "done", "step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16, "hours": round((time.time() - t0) / 3600, 2)})
    return 0


class _Done:
    def __init__(self, v):
        self.v = v

    def result(self):
        return self.v


class _Background:
    """One host AdamW step on its own thread (the step itself fans out over the optimizer pool)."""

    def __init__(self, fn):
        self.box = {}
        self.th = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self.th.start()

    def _run(self, fn):
        try:
            self.box["v"] = fn()
        except BaseException as e:  # noqa: BLE001
            self.box["e"] = e

    def result(self):
        self.th.join()
        if "e" in self.box:
            raise self.box["e"]
        return self.box["v"]


if __name__ == "__main__":
    sys.exit(main())
