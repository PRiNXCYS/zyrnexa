"""
ZYRNEXA V4 - CPU training throughput benchmark.

Purpose:
    Measure how many training tokens per second this laptop can process for
    several candidate V4 model sizes. The numbers decide how large V4 can be
    and how much data we can realistically train on.

What it does:
    For each candidate config it builds a randomly initialised decoder-only
    transformer (the planned V4 design: pre-norm, fused attention, tied
    embeddings), runs a few warm-up training steps, then times real training
    steps (forward + backward + AdamW update) on random token batches.

It touches no V1/V2/V3 files and saves nothing except an optional JSON report.

Usage (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe training\\v4\\benchmark_v4.py
    .venv\\Scripts\\python.exe training\\v4\\benchmark_v4.py --seconds 20 --batch 8
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Candidate model
# --------------------------------------------------------------------------

@dataclass
class BenchConfig:
    name: str
    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int
    ff_mult: int = 4


class Block(nn.Module):
    """One pre-norm transformer block: LayerNorm -> attention -> LayerNorm -> MLP."""

    def __init__(self, cfg: BenchConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ff_mult * cfg.d_model, bias=False),
            nn.GELU(),
            nn.Linear(cfg.ff_mult * cfg.d_model, cfg.d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(c, dim=2)
        q = q.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2)
        k = k.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2)
        v = v.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2)
        # Fused causal attention: no mask buffer stored, faster than manual softmax.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, c))
        return x + self.ff(self.ln2(x))


class BenchModel(nn.Module):
    def __init__(self, cfg: BenchConfig) -> None:
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.context_length, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying: saves vocab*d params
        # PyTorch's default Embedding init (std 1.0) + tied head gives huge
        # initial logits (loss ~85+ instead of ln(vocab) ~8). Use small init.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


CANDIDATES = [
    BenchConfig("S  (V3-size)", 4000, 256, 128, 4, 4),
    BenchConfig("M", 8000, 256, 256, 6, 8),
    BenchConfig("L", 8000, 256, 384, 6, 6),
    BenchConfig("XL", 8000, 256, 512, 8, 8),
]


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------

def count_params(model: nn.Module) -> int:
    # parameters() de-duplicates the tied embedding/head weight.
    return sum(p.numel() for p in model.parameters())


def bench_one(cfg: BenchConfig, batch: int, seconds: float, warmup: int) -> dict:
    torch.manual_seed(0)
    model = BenchModel(cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    params = count_params(model)
    tokens_per_step = batch * cfg.context_length

    def step() -> float:
        idx = torch.randint(0, cfg.vocab_size, (batch, cfg.context_length))
        tgt = torch.randint(0, cfg.vocab_size, (batch, cfg.context_length))
        loss = model(idx, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(loss.item())

    for _ in range(warmup):
        first_loss = step()

    steps = 0
    start = time.perf_counter()
    while True:
        last_loss = step()
        steps += 1
        elapsed = time.perf_counter() - start
        if steps >= 3 and elapsed >= seconds:
            break

    if not (math.isfinite(first_loss) and math.isfinite(last_loss)):
        raise RuntimeError(f"{cfg.name}: non-finite loss during benchmark")

    tok_per_s = steps * tokens_per_step / elapsed
    # Rule of thumb: ~20 training tokens per parameter for a well-trained model.
    target_tokens = 20 * params
    return {
        "config": asdict(cfg),
        "params": params,
        "batch": batch,
        "steps_timed": steps,
        "seconds_per_step": elapsed / steps,
        "tokens_per_second": tok_per_s,
        "tokens_per_hour": tok_per_s * 3600,
        "target_tokens_20x": target_tokens,
        "hours_for_20x_tokens": target_tokens / tok_per_s / 3600,
        "initial_loss": first_loss,
        "expected_initial_loss": math.log(cfg.vocab_size),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ZYRNEXA V4 CPU throughput benchmark")
    parser.add_argument("--seconds", type=float, default=30.0, help="timed seconds per config")
    parser.add_argument("--batch", type=int, default=16, help="sequences per step")
    parser.add_argument("--warmup", type=int, default=2, help="untimed warm-up steps")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (4 = physical cores)")
    parser.add_argument("--only", default="", help="comma list of config names to run, e.g. S,M")
    parser.add_argument("--report", default="evaluation/v4/benchmark_cpu.json",
                        help="where to save JSON results ('' to skip)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()} | "
          f"{platform.processor() or platform.machine()}")
    print(f"batch {args.batch} | {args.seconds:.0f}s timed per config\n")

    wanted = {n.strip().upper() for n in args.only.split(",") if n.strip()}
    configs = [c for c in CANDIDATES if not wanted or c.name.split()[0].upper() in wanted]

    results = []
    for cfg in configs:
        print(f"-> {cfg.name}: d={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads} "
              f"vocab={cfg.vocab_size} ctx={cfg.context_length}", flush=True)
        try:
            r = bench_one(cfg, args.batch, args.seconds, args.warmup)
        except (RuntimeError, MemoryError) as exc:
            print(f"   FAILED: {exc}\n")
            continue
        results.append(r)
        print(f"   params {r['params']/1e6:.2f}M | {r['seconds_per_step']:.2f}s/step | "
              f"{r['tokens_per_second']:,.0f} tok/s | {r['tokens_per_hour']/1e6:.1f}M tok/h")
        print(f"   20x-token target {r['target_tokens_20x']/1e6:.0f}M tokens -> "
              f"{r['hours_for_20x_tokens']:.1f} h | first loss {r['initial_loss']:.2f} "
              f"(expect ~{r['expected_initial_loss']:.2f})\n", flush=True)

    if not results:
        print("No configs completed.")
        return 1

    print(f"{'config':<14}{'params':>9}{'tok/s':>10}{'M tok/h':>9}{'h @20x':>9}")
    for r in results:
        print(f"{r['config']['name']:<14}{r['params']/1e6:>8.2f}M{r['tokens_per_second']:>10,.0f}"
              f"{r['tokens_per_hour']/1e6:>9.1f}{r['hours_for_20x_tokens']:>9.1f}")

    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "torch": torch.__version__,
            "threads": args.threads,
            "python": sys.version.split()[0],
            "results": results,
        }, indent=2), encoding="utf-8")
        print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
