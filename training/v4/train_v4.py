"""
ZYRNEXA V4 - training script (CPU, resumable, overnight-friendly).

What it does:
  * Samples training windows from data/v4/train/<source>.bin with per-source
    weights ("epochs"): Wikipedia x1, technical sources x4 by default, so the
    small technical corpus is not drowned out.
  * Document-aware: attention never crosses a document boundary, and the
    impossible "predict the next document's first token" targets are ignored.
  * AdamW + linear warmup + cosine decay, gradient clipping.
  * Every --eval-every steps: validation loss and bits-per-byte (bpb) per
    source on a FIXED set of validation windows, plus two short text samples.
    bpb does not depend on the tokenizer, so it can be compared with V3.
  * Saves checkpoints/v4/latest.pt every --save-every steps (atomic write) and
    best.pt when mean validation loss improves. Ctrl+C saves and exits.
  * Re-running the same command resumes automatically from latest.pt.

Usage (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe training\\v4\\train_v4.py
    .venv\\Scripts\\python.exe training\\v4\\train_v4.py --out checkpoints\\v4\\smoke --max-tokens 200000 --eval-every 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "model" / "v4"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))
from model_v4 import PRESETS, ZyrnexaConfigV4, ZyrnexaModelV4  # noqa: E402
from tokenizer_v4 import TOKENIZER_PATH, ZyrnexaTokenizerV4, file_sha256  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "v4"
DEFAULT_EPOCHS = {"simplewiki": 1.0}  # every other source: --tech-epochs
SAMPLE_PROMPTS = ["The internet is", "def read_file(path):\n"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class TokenSource:
    def __init__(self, split: str, name: str) -> None:
        self.name = name
        self.tokens = np.memmap(DATA_DIR / split / f"{name}.bin", dtype=np.uint16, mode="r")
        self.offsets = np.load(DATA_DIR / split / f"{name}.idx.npy")

    def __len__(self) -> int:
        return int(self.tokens.size)

    def window(self, start: int, ctx: int):
        """x, y, doc_ids for tokens[start : start+ctx+1]."""
        chunk = torch.from_numpy(self.tokens[start:start + ctx + 1].astype(np.int64))
        docs = np.searchsorted(self.offsets, np.arange(start, start + ctx + 1), side="right") - 1
        docs = torch.from_numpy(docs.astype(np.int64))
        x, y = chunk[:-1], chunk[1:].clone()
        y[docs[1:] != docs[:-1]] = -100  # target belongs to another document
        return x, y, docs[:-1]


def make_batch(windows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ds = zip(*windows)
    return torch.stack(xs), torch.stack(ys), torch.stack(ds)


class Sampler:
    def __init__(self, sources: dict[str, TokenSource], epochs: dict[str, float],
                 ctx: int, batch: int, seed: int) -> None:
        self.sources, self.ctx, self.batch = sources, ctx, batch
        self.names = list(sources)
        w = np.array([len(sources[n]) * epochs[n] for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def next(self):
        picks = self.rng.choice(len(self.names), size=self.batch, p=self.probs)
        windows = []
        for p in picks:
            src = self.sources[self.names[p]]
            start = int(self.rng.integers(0, len(src) - self.ctx - 1))
            windows.append(src.window(start, self.ctx))
        return make_batch(windows)


def fixed_val_batches(sources: dict[str, TokenSource], ctx: int, batch: int, n_batches: int):
    """Deterministic, evenly spaced validation windows per source."""
    out = {}
    for name, src in sources.items():
        n_windows = min(batch * n_batches, (len(src) - 1) // ctx)
        starts = np.linspace(0, len(src) - ctx - 1, n_windows).astype(np.int64)
        wins = [src.window(int(s), ctx) for s in starts]
        out[name] = [make_batch(wins[i:i + batch]) for i in range(0, len(wins), batch)]
    return out


# --------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------

def lr_at(step: int, max_steps: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model, val_batches, byte_len: torch.Tensor, device, use_amp: bool) -> dict:
    model.eval()
    result = {}
    for name, batches in val_batches.items():
        nats = tokens = nbytes = 0.0
        for x, y, d in batches:
            x, y, d = x.to(device), y.to(device), d.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, _ = model(x, doc_ids=d)
            logits = logits.float()
            mask = y != -100
            loss = torch.nn.functional.cross_entropy(
                logits[mask], y[mask], reduction="sum")
            nats += loss.item()
            tokens += mask.sum().item()
            nbytes += byte_len[y[mask]].sum().item()
        result[name] = {"loss": nats / tokens, "bpb": nats / math.log(2) / max(nbytes, 1)}
    result["mean_loss"] = float(np.mean([v["loss"] for k, v in result.items() if k != "mean_loss"]))
    model.train()
    return result


def sample_text(model, tok, prompt: str, n: int = 40) -> str:
    ids = torch.tensor([[2] + tok.encode(prompt)], device=next(model.parameters()).device)
    out = model.generate(ids, max_new_tokens=n, temperature=0.8, top_k=40)
    return tok.decode(out[0].tolist())


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def log(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Train ZYRNEXA V4")
    ap.add_argument("--preset", default="M", choices=list(PRESETS))
    ap.add_argument("--out", default="checkpoints/v4")
    ap.add_argument("--max-tokens", type=float, default=123e6, help="total training tokens")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--tech-epochs", type=float, default=4.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=4, help="val batches per source")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--ctx", type=int, default=0, help="context length override (0 = preset)")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision on GPU")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out = (PROJECT_ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    latest, best, log_path = out / "latest.pt", out / "best.pt", out / "train_log.jsonl"

    manifest = json.loads((DATA_DIR / "manifest_v4.json").read_text(encoding="utf-8"))
    tok_sha = file_sha256(TOKENIZER_PATH)
    if manifest["tokenizer_sha256"] != tok_sha:
        raise RuntimeError("dataset was built with a different tokenizer; rerun prepare_dataset_v4.py")
    tok = ZyrnexaTokenizerV4.load()
    byte_len = torch.tensor([len(tok.id_to_bytes.get(i, b"")) for i in range(tok.vocab_size)],
                            dtype=torch.float64)

    names = list(manifest["sources"])
    train_src = {n: TokenSource("train", n) for n in names}
    val_src = {n: TokenSource("validation", n) for n in names}
    epochs = {n: DEFAULT_EPOCHS.get(n, args.tech_epochs) for n in names}

    cfg: ZyrnexaConfigV4 = PRESETS[args.preset]
    if args.ctx:
        cfg = replace(cfg, context_length=args.ctx)
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = use_cuda and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    byte_len = byte_len.to(device)
    print(f"Device: {torch.cuda.get_device_name(0) if use_cuda else 'CPU'} | fp16 AMP: {use_amp}")
    torch.manual_seed(args.seed)
    model = ZyrnexaModelV4(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    sampler = Sampler(train_src, epochs, cfg.context_length, args.batch, args.seed)
    tokens_per_step = args.batch * cfg.context_length
    max_steps = math.ceil(args.max_tokens / tokens_per_step)
    step, best_val = 0, float("inf")

    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        if ck["tokenizer_sha256"] != tok_sha or ck["config"] != cfg.to_dict():
            raise RuntimeError(f"{latest} does not match current tokenizer/config; use another --out")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, best_val = ck["step"], ck["best_val"]
        sampler.rng.bit_generator.state = ck["sampler_rng"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"Resumed from {latest} at step {step}")

    val_batches = fixed_val_batches(val_src, cfg.context_length, args.batch, args.eval_batches)
    print(f"ZYRNEXA V4 {args.preset}: {model.num_parameters():,} params | {max_steps:,} steps x "
          f"{tokens_per_step} tok | sampling " +
          ", ".join(f"{n} {p:.1%}" for n, p in zip(sampler.names, sampler.probs)), flush=True)

    def save_latest() -> None:
        atomic_save({"version": "ZYRNEXA_V4", "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "step": step, "best_val": best_val, "config": cfg.to_dict(), "args": vars(args),
                     "tokenizer_sha256": tok_sha, "sampler_rng": sampler.rng.bit_generator.state,
                     "torch_rng": torch.get_rng_state()}, latest)

    model.train()
    t_last, loss_acc, n_acc = time.perf_counter(), 0.0, 0
    try:
        while step < max_steps:
            lr = lr_at(step, max_steps, args.lr, args.warmup, args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y, d = (t.to(device, non_blocking=True) for t in sampler.next())
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y, doc_ids=d)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            scaler.step(opt)
            scaler.update()
            step += 1
            loss_acc += loss.item()
            n_acc += 1

            if step % 50 == 0 or step == max_steps:
                dt = time.perf_counter() - t_last
                tps = n_acc * tokens_per_step / dt
                eta_h = (max_steps - step) * tokens_per_step / tps / 3600
                rec = {"step": step, "train_loss": loss_acc / n_acc, "lr": lr, "grad_norm": gnorm,
                       "tok_per_s": round(tps), "eta_h": round(eta_h, 2)}
                log(log_path, rec)
                print(f"step {step:>6}/{max_steps} | loss {rec['train_loss']:.4f} | lr {lr:.2e} | "
                      f"gnorm {gnorm:.2f} | {tps:,.0f} tok/s | ETA {eta_h:.1f} h", flush=True)
                t_last, loss_acc, n_acc = time.perf_counter(), 0.0, 0

            if step % args.eval_every == 0 or step == max_steps:
                ev = evaluate(model, val_batches, byte_len, device, use_amp)
                improved = ev["mean_loss"] < best_val
                if improved:
                    best_val = ev["mean_loss"]
                    atomic_save({"version": "ZYRNEXA_V4", "model": model.state_dict(), "step": step,
                                 "val": ev, "config": cfg.to_dict(), "tokenizer_sha256": tok_sha}, best)
                samples = {p: sample_text(model, tok, p) for p in SAMPLE_PROMPTS}
                log(log_path, {"step": step, "eval": ev, "samples": samples, "best": improved})
                print(f"  EVAL step {step}: mean val loss {ev['mean_loss']:.4f}{' (best)' if improved else ''} | "
                      + " ".join(f"{n} {v['bpb']:.3f}bpb" for n, v in ev.items() if n != "mean_loss"))
                for p, s in samples.items():
                    print(f"  SAMPLE {s[:160]!r}")
                t_last = time.perf_counter()  # exclude eval time from tok/s

            if step % args.save_every == 0 or step == max_steps:
                save_latest()
                t_last += 0  # save is fast; keep timing simple
    except KeyboardInterrupt:
        print("\nInterrupted - saving latest checkpoint...")
        save_latest()
        print(f"Saved {latest} at step {step}. Re-run the same command to resume.")
        return 130
    print(f"Training complete: {step} steps, best mean val loss {best_val:.4f}. Checkpoints in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
