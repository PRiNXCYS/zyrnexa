"""
ZYRNEXA V4 - instruction fine-tuning (SFT).

Starts from a pretrained base checkpoint and teaches the "User: ... /
Assistant: ..." format using data/v4/sft/*.jsonl. Loss is computed ONLY on the
assistant replies (and their <EOS>), so the model learns to answer, not to
imitate questions.

Usage (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe training\\v4\\finetune_sft_v4.py --base checkpoints\\v4\\best.pt
    options: --epochs 3 --lr 1e-4 --batch 16 --out checkpoints\\v4_sft --max-steps N (smoke tests)
Output: <out>/best.pt (lowest validation loss), <out>/sft_log.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "model" / "v4"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_format import IGNORE, PAD_ID, build_example  # noqa: E402
from model_v4 import ZyrnexaConfigV4, ZyrnexaModelV4  # noqa: E402
from tokenizer_v4 import TOKENIZER_PATH, ZyrnexaTokenizerV4, file_sha256  # noqa: E402

SFT_DIR = PROJECT_ROOT / "data" / "v4" / "sft"
TEST_QUESTIONS = ["What is a Python function?", "What does SQL stand for?",
                  "Give me three tips to keep a password safe."]


def load_examples(split: str, tok, max_len: int):
    examples, dropped = [], 0
    with (SFT_DIR / f"{split}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            ex = build_example(tok, json.loads(line)["messages"], max_len)
            if ex is None:
                dropped += 1
            else:
                examples.append(ex)
    return examples, dropped


def batches(examples, batch_size: int, shuffle: bool, rng: random.Random):
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [examples[j] for j in order[i:i + batch_size]]
        width = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), width), PAD_ID, dtype=torch.long)
        y = torch.full((len(chunk), width), IGNORE, dtype=torch.long)
        for r, (ids, labels) in enumerate(chunk):
            x[r, :len(ids)] = torch.tensor(ids)
            y[r, :len(ids) - 1] = torch.tensor(labels[1:])  # next-token targets
        yield x, y


def main() -> int:
    ap = argparse.ArgumentParser(description="ZYRNEXA V4 instruction fine-tuning")
    ap.add_argument("--base", default="checkpoints/v4/best.pt")
    ap.add_argument("--out", default="checkpoints/v4_sft")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = use_cuda
    tok = ZyrnexaTokenizerV4.load()
    tok_sha = file_sha256(TOKENIZER_PATH)

    base_path = (PROJECT_ROOT / args.base).resolve()
    ck = torch.load(base_path, map_location="cpu", weights_only=True)
    if ck.get("tokenizer_sha256") != tok_sha:
        raise RuntimeError("base checkpoint was trained with a different tokenizer")
    cfg = ZyrnexaConfigV4(**ck["config"])
    model = ZyrnexaModelV4(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).train()

    rng = random.Random(args.seed)
    train, dropped_t = load_examples("train", tok, cfg.context_length)
    val, dropped_v = load_examples("validation", tok, cfg.context_length)
    trained_tokens = sum(sum(1 for l in lab if l != IGNORE) for _, lab in train)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    print(f"Base {base_path.name} step {ck.get('step')} | ctx {cfg.context_length} | device {device} | "
          f"train {len(train):,} convs ({dropped_t} too long) | val {len(val):,} ({dropped_v}) | "
          f"{trained_tokens/1e6:.2f}M answer tokens | {total:,} steps", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out = (PROJECT_ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "sft_log.jsonl"

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        nats = n = 0.0
        for x, y in batches(val, args.batch, False, rng):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits, _ = model(x)
            nats += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                    ignore_index=IGNORE, reduction="sum").item()
            n += (y != IGNORE).sum().item()
        model.train()
        return nats / n

    def answer(q: str) -> str:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from chat_format import build_prompt
        ids = torch.tensor([build_prompt(tok, [], q, cfg.context_length - 80)], device=device)
        outp = model.generate(ids, max_new_tokens=80, temperature=0.7, top_k=40)
        return tok.decode(outp[0, ids.shape[1]:].tolist()).strip()

    best = evaluate()
    print(f"step 0 | val loss {best:.4f} (base model, before fine-tuning)", flush=True)
    step, t0 = 0, time.perf_counter()
    while step < total:
        for x, y in batches(train, args.batch, True, rng):
            if step >= total:
                break
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * \
                0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total))))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits, _ = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                   ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 50 == 0:
                print(f"step {step:>5}/{total} | loss {loss.item():.4f} | lr {lr:.2e} | "
                      f"{time.perf_counter()-t0:.0f}s", flush=True)
            if step % args.eval_every == 0 or step == total:
                v = evaluate()
                improved = v < best
                if improved:
                    best = v
                    torch.save({"version": "ZYRNEXA_V4_SFT", "model": model.state_dict(), "step": step,
                                "base_step": ck.get("step"), "val": {"mean_loss": v},
                                "config": cfg.to_dict(), "tokenizer_sha256": tok_sha}, out / "best.pt")
                samples = {q: answer(q) for q in TEST_QUESTIONS}
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "val_loss": v, "best": improved,
                                        "samples": samples}) + "\n")
                print(f"  EVAL step {step}: val loss {v:.4f}{' (best, saved)' if improved else ''}")
                for q, a in samples.items():
                    print(f"  Q: {q}\n  A: {a[:200]!r}", flush=True)
    print(f"SFT done: {step} steps, best val loss {best:.4f}, checkpoint {out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
