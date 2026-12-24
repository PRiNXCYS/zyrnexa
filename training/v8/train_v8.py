"""
ZYRNEXA V8 trainer - GPU edition (Kaggle 2x T4), memory-minimised.

Fits the 1.6B V8 model (128k vocab) on two 16 GB T4s:
  * pipeline-free model split: tok_emb + blocks[:split] on cuda:0, blocks[split:] + norm_f + head + MTP on cuda:1
    (one process, no torch.distributed; GPUs take turns, so it is slow but simple and robust)
  * fp16 autocast with fp32 master weights + GradScaler (T4 has no bf16)
  * 8-bit AdamW (bitsandbytes) when available, else torch AdamW
  * activation checkpointing on every block, micro-batch 1, gradient accumulation
  * reads every V8 prep part (data/v8/<part>/manifest_v8_<part>.json, uint32 tokens)
  * stops before the session limit and leaves latest.pt (weights + optimizer + step) to resume;
    the same weights continue later on TPU (optimizer state restarts there)

Usage:
  python training/v8/train_v8.py --data-roots <dir,dir,...> --tokenizer <tokenizer_v8_128k_g3.json> \
      --out checkpoints/v8 [--preset 1B] [--ctx 1024] [--grad-accum 32] [--lr 2e-4] [--time-budget-h 11.2]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "model" / "v8"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v8"))
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
from tokenizer_v8 import EOS_ID, FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, ZyrnexaTokenizerV8  # noqa: E402

FIM_IDS = (FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX)


# ---------------------------------------------------------------- data
# (user_id, assistant_id) when --mask-prompt is on: no loss on <|user|>...<|assistant|> (the prompt),
# only on what follows (the answer). Off by default, so V8 pretraining is unchanged.
MASK_PROMPT: tuple[int, int] | None = None


def prompt_mask(tokens: np.ndarray, user_id: int, asst_id: int) -> np.ndarray:
    """True where a token is part of a prompt: from <|user|> through <|assistant|> (both included).
    A window that starts inside a prompt (an <|assistant|> before any <|user|>) is prompt up to it."""
    n = tokens.size
    idx = np.arange(n)
    last_user = np.maximum.accumulate(np.where(tokens == user_id, idx, -1))
    last_asst = np.maximum.accumulate(np.where(tokens == asst_id, idx, -1))
    before = np.concatenate([[-1], last_asst[:-1]])     # last <|assistant|> strictly before each position
    mask = last_user > before
    users, assts = np.flatnonzero(tokens == user_id), np.flatnonzero(tokens == asst_id)
    if assts.size and (not users.size or assts[0] < users[0]):
        mask[: assts[0] + 1] = True
    return mask


class TokenSource:
    """One source of one part: uint32 token stream + document offsets."""

    def __init__(self, split_dir: Path, name: str, is_code: bool) -> None:
        self.name, self.is_code = name, is_code
        self.tokens = np.memmap(split_dir / f"{name}.bin", dtype=np.uint32, mode="r")
        self.offsets = np.load(split_dir / f"{name}.idx.npy")

    def __len__(self) -> int:
        return int(self.tokens.size)

    def window(self, start: int, ctx: int):
        chunk = torch.from_numpy(self.tokens[start:start + ctx + 1].astype(np.int64))
        docs = torch.from_numpy((np.searchsorted(self.offsets, np.arange(start, start + ctx + 1), side="right") - 1).astype(np.int64))
        x, y = chunk[:-1], chunk[1:].clone()
        y[docs[1:] != docs[:-1]] = -100
        if MASK_PROMPT is not None:
            y[torch.from_numpy(prompt_mask(chunk.numpy(), *MASK_PROMPT)[1:])] = -100
        return x, y, docs[:-1]

    def window_fim(self, start: int, ctx: int, rng):
        n = ctx - 2
        docs = np.searchsorted(self.offsets, [start, start + n - 1], side="right") - 1
        if docs[0] != docs[1]:
            return self.window(start, ctx)
        t = self.tokens[start:start + n].astype(np.int64)
        i, j = sorted(int(v) for v in rng.integers(0, n + 1, size=2))
        p, m, s = FIM_IDS
        chunk = torch.from_numpy(np.concatenate([[p], t[:i], [s], t[j:], [m], t[i:j]]))
        x, y = chunk[:-1], chunk[1:].clone()
        return x, y, torch.full((ctx,), int(docs[0]), dtype=torch.int64)


def load_parts(roots: list[Path], split: str) -> tuple[dict[str, TokenSource], dict[str, float]]:
    sources, weights = {}, {}
    manifests = sorted(p for r in roots for p in r.rglob("manifest_v8_*.json"))
    if not manifests:
        raise SystemExit(f"no manifest_v8_*.json under {roots}")
    for mf in manifests:
        m = json.loads(mf.read_text())
        if m.get("dtype") != "uint32":
            raise SystemExit(f"{mf}: expected uint32 tokens")
        for name, e in m["sources"].items():
            if name in sources:
                raise SystemExit(f"source {name} appears twice")
            if e[split]["tokens"] <= 0:
                continue
            sources[name] = TokenSource(mf.parent / split, name, e.get("source", "").startswith("code_"))
            weights[name] = float(e.get("weight", 1.0))
    return sources, weights


def make_batch(windows):
    xs, ys, ds = zip(*windows)
    d = torch.stack(ds)
    return torch.stack(xs), torch.stack(ys), (None if bool(torch.all(d == d[:, :1])) else d)


class Sampler:
    def __init__(self, sources, weights, ctx, batch, seed, fim_rate):
        self.sources, self.ctx, self.batch, self.fim_rate = sources, ctx, batch, fim_rate
        self.names = [n for n in sources if len(sources[n]) > ctx + 2]
        w = np.array([len(sources[n]) * weights[n] for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def next(self):
        wins = []
        for p in self.rng.choice(len(self.names), size=self.batch, p=self.probs):
            src = self.sources[self.names[p]]
            start = int(self.rng.integers(0, len(src) - self.ctx - 1))
            use_fim = src.is_code and self.fim_rate > 0 and self.rng.random() < self.fim_rate
            wins.append(src.window_fim(start, self.ctx, self.rng) if use_fim else src.window(start, self.ctx))
        return make_batch(wins)


def val_batches(sources, ctx, per_source):
    out = {}
    for name, src in sources.items():
        if len(src) <= ctx + 2:
            continue
        starts = np.linspace(0, len(src) - ctx - 2, per_source).astype(np.int64)
        out[name] = [make_batch([src.window(int(s), ctx)]) for s in starts]
    return out


# ---------------------------------------------------------------- model split over devices
class SplitModel:
    """Runs ZyrnexaModelV8 with its layers spread over two devices (same maths as model.forward)."""

    def __init__(self, model: ZyrnexaModelV8, dev0: torch.device, dev1: torch.device, split: int) -> None:
        self.m, self.d0, self.d1, self.split = model, dev0, dev1, split
        model.tok_emb.to(dev0)
        for i, b in enumerate(model.blocks):
            b.to(dev0 if i < split else dev1)
        for mod in (model.norm_f, model.head, model.mtp):
            mod.to(dev1)
        self.rope = {d: (model.rope_cos.to(d), model.rope_sin.to(d)) for d in {dev0, dev1}}

    def __call__(self, idx, targets=None, doc_ids=None):
        m, cfg = self.m, self.m.config
        t = idx.size(1)
        x = m.tok_emb(idx.to(self.d0))
        masks = {}
        for d in {self.d0, self.d1}:
            masks[d] = m.masks(t, d, doc_ids.to(d) if doc_ids is not None else None)
        for i, block in enumerate(m.blocks):
            d = self.d0 if i < self.split else self.d1
            if x.device != d:
                x = x.to(d)
            local, glob = masks[d]
            cos, sin = self.rope[d][0][:t], self.rope[d][1][:t]
            mask = glob if block.is_global else local
            if m.training:
                x = torch.utils.checkpoint.checkpoint(block, x, mask, cos, sin, use_reentrant=False)
            else:
                x = block(x, mask, cos, sin)
        x = x.to(self.d1)
        logits = m.head(m.norm_f(x))
        if targets is None:
            return logits, None, {}
        targets = targets.to(self.d1)
        v = logits.size(-1)
        ce = F.cross_entropy(logits.float().view(-1, v), targets.view(-1), ignore_index=-100)
        loss, parts = ce, {"ce": float(ce.detach())}
        if cfg.z_loss > 0:
            valid = (targets.view(-1) != -100).float()
            z = (torch.logsumexp(logits.float().view(-1, v), dim=-1).pow(2) * valid).sum() / valid.sum().clamp(min=1)
            loss = loss + cfg.z_loss * z
            parts["z"] = float(z.detach())
        if len(m.mtp) and cfg.mtp_weight > 0:
            total = 0.0
            for k, adapter in enumerate(m.mtp, start=1):
                hk = m.norm_f(x[:, :-k] + adapter(x[:, :-k]))
                total = total + F.cross_entropy(m.head(hk).float().reshape(-1, v), targets[:, k:].reshape(-1), ignore_index=-100)
            mtp = total / len(m.mtp)
            loss = loss + cfg.mtp_weight * mtp
            parts["mtp"] = float(mtp.detach())
        return logits, loss, parts


@torch.no_grad()
def evaluate(run: SplitModel, batches, byte_len: torch.Tensor, amp: bool) -> dict:
    run.m.eval()
    out = {}
    for name, bs in batches.items():
        nats = nbytes = ntok = 0.0
        for x, y, d in bs:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits, _, _ = run(x, doc_ids=d)
            y = y.to(logits.device)
            mask = y != -100
            nats += float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum"))
            nbytes += float((byte_len.to(y.device)[y.clamp(min=0)] * mask).sum())
            ntok += float(mask.sum())
        out[name] = {"loss": nats / max(ntok, 1), "bpb": nats / math.log(2) / max(nbytes, 1)}
    out["mean_loss"] = float(np.mean([v["loss"] for v in out.values()]))
    run.m.train()
    return out


# ---------------------------------------------------------------- optimizer
def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and not n.startswith("tok_emb") else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    try:
        import bitsandbytes as bnb  # noqa: PLC0415
        return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8), "AdamW8bit"
    except Exception as e:  # noqa: BLE001
        print(f"bitsandbytes unavailable ({e}); falling back to torch AdamW (more memory)", flush=True)
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, foreach=False), "AdamW"


def lr_at(step, peak, warmup):
    """Warmup then constant (WSD): the decay happens in a later anneal session."""
    return peak * min(1.0, (step + 1) / warmup)


def rewarm_from(step: int, resumed: bool, opt_loaded: bool) -> int:
    """Resuming trained weights with a FRESH optimizer (state missing or from another optimizer, e.g. bitsandbytes
    not installed this time): warm up again from the resume step. Adam's first steps move every weight by about lr,
    which at full lr shakes a trained model. 0 = the normal schedule."""
    return step if resumed and not opt_loaded else 0


def anneal_factor(elapsed_s: float, budget_s: float, frac: float, floor: float) -> float:
    """--anneal-frac: over the last `frac` of the time budget the LR falls linearly to `floor` x peak."""
    if frac <= 0:
        return 1.0
    start = budget_s * (1 - frac)
    if elapsed_s <= start:
        return 1.0
    return max(floor, 1 - (1 - floor) * (elapsed_s - start) / max(budget_s * frac, 1e-9))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-roots", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="checkpoints/v8")
    ap.add_argument("--resume", default="", help="latest.pt to continue from")
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-per-source", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--time-budget-h", type=float, default=11.2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--mask-prompt", action="store_true", help="loss only after <|assistant|> in chat docs")
    ap.add_argument("--anneal-frac", type=float, default=0.0, help="decay the LR over this last part of the time budget")
    ap.add_argument("--anneal-min", type=float, default=0.1, help="LR floor at the end of the anneal (x peak)")
    ap.add_argument("--tmp-dir", default="", help="write checkpoints here first (Kaggle: /tmp, so the ~20 GB output never holds two)")
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"

    def log(rec):
        print(json.dumps(rec), flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if cuda else 0
    dev0 = torch.device("cuda:0") if cuda else torch.device("cpu")
    dev1 = torch.device("cuda:1") if n_gpu >= 2 else dev0
    amp = cuda

    tok = ZyrnexaTokenizerV8.load(Path(a.tokenizer))
    global MASK_PROMPT
    if a.mask_prompt:
        from tokenizer_v8 import SPECIAL_TOKENS  # noqa: PLC0415
        MASK_PROMPT = (SPECIAL_TOKENS["<|user|>"], SPECIAL_TOKENS["<|assistant|>"])
    cfg: ZyrnexaConfigV8 = PRESETS[a.preset]
    if a.preset == "tiny":  # local smoke test on real data: real vocab, tiny body
        cfg = ZyrnexaConfigV8(**{**cfg.to_dict(), "vocab_size": tok.vocab_size, "context_length": max(cfg.context_length, a.ctx)})
    if cfg.vocab_size != tok.vocab_size:
        raise SystemExit(f"model vocab {cfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
    byte_len = torch.tensor([len(tok.id_to_bytes.get(i, b"")) for i in range(cfg.vocab_size)], dtype=torch.float32)

    roots = [Path(p) for p in a.data_roots.split(",") if p]
    train_src, weights = load_parts(roots, "train")
    val_src, _ = load_parts(roots, "validation")
    print(f"sources: {len(train_src)} train | tokens {sum(len(s) for s in train_src.values())/1e9:.2f}B | "
          f"gpus {n_gpu} | dev0 {dev0} dev1 {dev1}", flush=True)

    torch.manual_seed(a.seed)
    model = ZyrnexaModelV8(cfg)
    model.train()
    print(f"model {a.preset}: {model.num_parameters()/1e9:.3f}B params", flush=True)

    step, best = 0, float("inf")
    resume = torch.load(a.resume, map_location="cpu", weights_only=True) if a.resume else None
    if resume:
        model.load_state_dict(resume["model"])
        step, best = int(resume["step"]), float(resume.get("best", best))
        print(f"resumed from {a.resume} at step {step}", flush=True)
    run = SplitModel(model, dev0, dev1, split=cfg.n_layers // 2)
    opt, opt_name = make_optimizer(model, a.lr, a.weight_decay)
    opt_loaded = False
    if resume and resume.get("optimizer_name") == opt_name and "optimizer" in resume:
        try:
            opt.load_state_dict(resume["optimizer"])
            opt_loaded = True
        except Exception as e:  # noqa: BLE001
            print(f"optimizer state not loaded ({e}); starting it fresh", flush=True)
    warm_from = rewarm_from(step, resume is not None, opt_loaded)
    if warm_from:
        print(f"fresh optimizer on resumed weights: LR warms up again over {a.warmup} steps from step {step}", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if resume and amp and "scaler" in resume:
        scaler.load_state_dict(resume["scaler"])
    del resume

    sampler = Sampler(train_src, weights, a.ctx, a.micro_batch, a.seed + step, a.fim_rate)
    vb = val_batches(val_src, a.ctx, a.val_per_source)
    tokens_per_step = a.ctx * a.micro_batch * a.grad_accum
    log({"event": "start", "step": step, "optimizer": opt_name, "tokens_per_step": tokens_per_step,
         "params": model.num_parameters(), "preset": a.preset, "ctx": a.ctx,
         "mask_prompt": MASK_PROMPT is not None, "anneal_frac": a.anneal_frac, "rewarm_from": warm_from})

    def save(tag="latest"):
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "optimizer_name": opt_name,
                 "scaler": scaler.state_dict(), "step": step, "best": best, "config": cfg.to_dict(),
                 "tokenizer_sha_vocab": tok.vocab_size}
        tmp = Path(a.tmp_dir or out) / f"{tag}.pt.tmp"
        torch.save(state, tmp)
        final = out / f"{tag}.pt"
        if tmp.parent != out and final.exists():
            final.unlink()          # other disk: free the output space before moving the new one in
        shutil.move(str(tmp), str(final))

    budget_s = a.time_budget_h * 3600
    t_last = time.time()
    while step < a.max_steps:
        lr = lr_at(step - warm_from, a.lr, a.warmup) * anneal_factor(time.time() - t0, budget_s, a.anneal_frac,
                                                                     a.anneal_min)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        parts_sum: dict[str, float] = {}
        for _ in range(a.grad_accum):
            x, y, d = sampler.next()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                _, loss, parts = run(x, y, d)
            scaler.scale(loss / a.grad_accum).backward()
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v / a.grad_accum
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % 10 == 0 or step == 1:
            dt = time.time() - t_last
            t_last = time.time()
            log({"step": step, "lr": lr, "gnorm": round(gnorm, 3), **{k: round(v, 4) for k, v in parts_sum.items()},
                 "tok_s": round(tokens_per_step * (10 if step > 1 else 1) / max(dt, 1e-6)),
                 "mem_gb": [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(n_gpu)] if cuda else []})
        if not all(math.isfinite(v) for v in parts_sum.values()):
            log({"event": "nan", "step": step})
            return 2
        if step % a.eval_every == 0:
            ev = evaluate(run, vb, byte_len, amp)
            best = min(best, ev["mean_loss"])
            log({"event": "eval", "step": step, "mean_loss": round(ev["mean_loss"], 4), "best": round(best, 4),
                 "bpb": {k: round(v["bpb"], 3) for k, v in ev.items() if k != "mean_loss"}})
        if step % a.save_every == 0:
            save()
        if time.time() - t0 > budget_s:
            log({"event": "time_budget", "step": step})
            break
    save()
    log({"event": "done", "step": step, "best": best, "hours": round((time.time() - t0) / 3600, 2)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
