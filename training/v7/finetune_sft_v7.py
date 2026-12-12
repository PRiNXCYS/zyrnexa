"""
ZYRNEXA V7 - chat fine-tuning (SFT) on HUMAN-WRITTEN conversations only.

Starts from the finished V7 base checkpoint and teaches the <|system|>/<|user|>/<|assistant|>/<|end|>
layout (chat_format_v7.py). Loss is ONLY on the assistant answers (and their <|end|>), so the model
learns to answer and to stop, not to imitate questions.

Data: one or more SFT folders, each with train.jsonl / validation.jsonl, one conversation per line:
    {"source": "...", "messages": [{"role": "user", ...}, {"role": "assistant", ...}, ...]}
(data/v7/sft = Dolly + OpenAssistant, data/v7/sft_se = Stack Exchange, data/v7/sft_identity = Prince's own.)

Batches are packed by length (similar lengths together) up to --batch-tokens, so little compute is
spent on padding. Half of the conversations get the default system line, so it works with and without.

Usage (from the repo root):
    python training/v7/finetune_sft_v7.py --base checkpoints/v7_200m/latest.pt \
        --sft-dirs data/v7/sft,data/v7/sft_se,data/v7/sft_identity --out checkpoints/v7_chat
Output: <out>/best.pt (lowest validation answer loss, model weights only), <out>/sft_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "v5"))
sys.path.insert(0, str(ROOT / "tokenizer" / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_format_v7 import DEFAULT_SYSTEM, END_ID, IGNORE, PAD_ID, build_example, build_prompt  # noqa: E402
from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5  # noqa: E402
from tokenizer_v6 import TOKENIZER_PATH, ZyrnexaTokenizerV6, file_sha256  # noqa: E402

TEST_QUESTIONS = [
    "Who are you?",
    "What is SQL injection and how do I prevent it?",
    "Write a Python function that checks if a number is prime.",
    "What does the chmod 755 command do?",
    "Give me three tips to keep a password safe.",
]


def load_split(dirs: list[Path], split: str, tok, max_len: int, rng: random.Random, system_rate: float,
               caps: dict[str, int]):
    rows = []
    for d in dirs:
        p = d / f"{split}.jsonl"
        if not p.exists():
            print(f"  (no {p}, skipped)", flush=True)
            continue
        with p.open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    rng.shuffle(rows)
    examples, kept, dropped = [], Counter(), Counter()
    for r in rows:
        src = r.get("source", "?")
        if split == "train" and src in caps and kept[src] >= caps[src]:
            continue
        system = DEFAULT_SYSTEM if rng.random() < system_rate else None
        ex = build_example(tok, r["messages"], max_len, system=system)
        if ex is None:
            dropped[src] += 1
            continue
        examples.append(ex)
        kept[src] += 1
    return examples, kept, dropped


def make_batches(examples, batch_tokens: int, rng: random.Random | None):
    """Groups examples of similar length so a batch (rows x longest) stays under batch_tokens."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    batches, cur, longest = [], [], 0
    for i in order:
        n = len(examples[i][0])
        if cur and max(longest, n) * (len(cur) + 1) > batch_tokens:
            batches.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def collate(examples, idx: list[int]):
    chunk = [examples[i] for i in idx]
    width = max(len(ids) for ids, _ in chunk)
    x = torch.full((len(chunk), width), PAD_ID, dtype=torch.long)
    y = torch.full((len(chunk), width), IGNORE, dtype=torch.long)
    for r, (ids, labels) in enumerate(chunk):
        x[r, :len(ids)] = torch.tensor(ids)
        y[r, :len(ids) - 1] = torch.tensor(labels[1:])  # next-token targets
    return x, y


def main() -> int:
    ap = argparse.ArgumentParser(description="ZYRNEXA V7 chat fine-tuning (human-written data only)")
    ap.add_argument("--base", required=True, help="V7 base checkpoint (latest.pt or best.pt)")
    ap.add_argument("--sft-dirs", default="data/v7/sft,data/v7/sft_se,data/v7/sft_identity")
    ap.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    ap.add_argument("--out", default="checkpoints/v7_chat")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch-tokens", type=int, default=16384, help="tokens per micro-batch (rows x longest)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--system-rate", type=float, default=0.5, help="share of conversations with the system line")
    ap.add_argument("--cap", default="", help="max train conversations per source, e.g. stackexchange=15000")
    ap.add_argument("--identity-repeat", type=int, default=3, help="identity set is small: repeat it")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--stop-after-seconds", type=float, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # a sample answer with odd characters must never crash training
        stream.reconfigure(errors="replace")

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = (torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16) if use_cuda else None
    tok_path = Path(args.tokenizer)
    tok = ZyrnexaTokenizerV6.load(tok_path)
    tok_sha = file_sha256(tok_path)

    ck = torch.load(Path(args.base), map_location="cpu", weights_only=True)
    if ck.get("tokenizer_sha256") not in (None, tok_sha):
        raise SystemExit("base checkpoint was trained with a different tokenizer")
    cfg = ZyrnexaConfigV5(**ck["config"])
    if tok.vocab_size > cfg.vocab_size:
        raise SystemExit(f"tokenizer has {tok.vocab_size} tokens but the model only {cfg.vocab_size}: wrong tokenizer")
    sd = ck["model"]
    # TPU-trained V7 checkpoints are UNTIED (model.to(xla) splits tok_emb/head): loading them into a tied
    # model lets head.weight silently overwrite the input embeddings, so build the model untied then.
    if "head.weight" in sd and not torch.equal(sd["tok_emb.weight"], sd["head.weight"]):
        cfg.tie_embeddings = False
    model = ZyrnexaModelV5(cfg)
    model.load_state_dict(sd)
    model.to(device).train()
    ck.pop("optimizer", None)  # not needed: SFT starts a fresh optimizer

    caps = {k: int(v) for k, v in (kv.split("=") for kv in args.cap.split(",") if kv)}
    dirs = [ROOT / d if not Path(d).is_absolute() else Path(d) for d in args.sft_dirs.split(",") if d]
    rng = random.Random(args.seed)
    train, kept, dropped = load_split(dirs, "train", tok, cfg.context_length, rng, args.system_rate, caps)
    # The identity set is tiny next to 40k+ others: repeat it so the model reliably knows its name.
    id_rows = []
    for d in dirs:
        p = d / "train.jsonl"
        if p.exists() and "identity" in d.name:
            id_rows += [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
    for _ in range(max(0, args.identity_repeat - 1)):
        for r in id_rows:
            ex = build_example(tok, r["messages"], cfg.context_length,
                               system=DEFAULT_SYSTEM if rng.random() < args.system_rate else None)
            if ex:
                train.append(ex)
    val, vkept, vdropped = load_split(dirs, "validation", tok, cfg.context_length, rng, args.system_rate, {})
    answer_tokens = sum(sum(1 for l in lab if l != IGNORE) for _, lab in train)
    steps_per_epoch = math.ceil(len(make_batches(train, args.batch_tokens, None)) / args.grad_accum)
    total = max(1, int(steps_per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    print(f"Base {Path(args.base).name} | {sum(p.numel() for p in model.parameters())/1e6:.1f}M params | "
          f"ctx {cfg.context_length} | device {device} {amp_dtype}", flush=True)
    print(f"Train {len(train):,} convs {dict(kept)} (+identity x{args.identity_repeat}) | too long {dict(dropped)} | "
          f"val {len(val):,} {dict(vkept)} | {answer_tokens/1e6:.2f}M answer tokens | {total:,} steps", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "sft_log.jsonl"
    val_batches = make_batches(val, args.batch_tokens, None)

    def forward_loss(x, y, reduction="mean"):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(x)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                               ignore_index=IGNORE, reduction=reduction)

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        nats = n = 0.0
        for b in val_batches:
            x, y = collate(val, b)
            x, y = x.to(device), y.to(device)
            nats += forward_loss(x, y, "sum").item()
            n += (y != IGNORE).sum().item()
        model.train()
        return nats / max(n, 1)

    def answer(q: str) -> str:
        ids = torch.tensor([build_prompt(tok, [], q, cfg.context_length - 160)], device=device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outp = model.generate(ids, max_new_tokens=150, temperature=0.7, top_k=40, eos_id=END_ID)
        return tok.decode(outp[0, ids.shape[1]:].tolist()).strip()

    def save(v: float, step: int):
        tmp = out / "best.pt.tmp"
        torch.save({"version": "ZYRNEXA_V7_CHAT", "model": model.state_dict(), "step": step,
                    "val": {"answer_loss": v}, "config": cfg.to_dict(), "tokenizer_sha256": tok_sha,
                    "chat_format": "v7", "default_system": DEFAULT_SYSTEM, "args": vars(args)}, tmp)
        os.replace(tmp, out / "best.pt")

    t0 = time.perf_counter()
    best = evaluate()
    print(f"step 0 | val answer loss {best:.4f} (base model, before fine-tuning)", flush=True)
    step, micro, done = 0, 0, False
    opt.zero_grad(set_to_none=True)
    while not done:
        for b in make_batches(train, args.batch_tokens, rng):
            x, y = collate(train, b)
            x, y = x.to(device), y.to(device)
            loss = forward_loss(x, y) / args.grad_accum
            scaler.scale(loss).backward()
            micro += 1
            if micro % args.grad_accum:
                continue
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            out_of_time = args.stop_after_seconds and time.perf_counter() - t0 > args.stop_after_seconds
            if step % 25 == 0:
                print(f"step {step:>5}/{total} | loss {loss.item() * args.grad_accum:.4f} | lr {lr:.2e} | "
                      f"gnorm {float(gnorm):.2f} | {time.perf_counter() - t0:.0f}s", flush=True)
            if step % args.eval_every == 0 or step >= total or out_of_time:
                v = evaluate()
                improved = v < best
                if improved:
                    best = v
                    save(v, step)
                samples = {q: answer(q) for q in TEST_QUESTIONS}
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "val_answer_loss": v, "best": improved, "samples": samples},
                                       ensure_ascii=False) + "\n")
                print(f"  EVAL step {step}: val answer loss {v:.4f}{' (best, saved)' if improved else ''}", flush=True)
                for q, a in samples.items():
                    print(f"  Q: {q}\n  A: {a[:300]!r}", flush=True)
            if step >= total or out_of_time:
                done = True
                break
    if not (out / "best.pt").exists():  # never improved on the base: still keep the result
        save(best, step)
    print(f"SFT done: {step} steps, best val answer loss {best:.4f}, checkpoint {out / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
