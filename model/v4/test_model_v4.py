"""
Tests for the ZYRNEXA V4 model.
Run: .venv\\Scripts\\python.exe model\\v4\\test_model_v4.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_v4 import PRESETS, ZyrnexaModelV4  # noqa: E402

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    failures += 0 if ok else 1


torch.manual_seed(0)
cfg = PRESETS["M"]
model = ZyrnexaModelV4(cfg)
n = model.num_parameters()
check("param count M", 6_000_000 < n < 8_000_000, f"({n:,})")
check("weights tied", model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr())

x = torch.randint(0, cfg.vocab_size, (2, 64))
logits, loss = model(x, torch.randint(0, cfg.vocab_size, (2, 64)))  # independent targets
check("output shape", tuple(logits.shape) == (2, 64, cfg.vocab_size))
check("initial loss ~ ln(vocab)", abs(loss.item() - math.log(cfg.vocab_size)) < 0.5,
      f"({loss.item():.3f} vs {math.log(cfg.vocab_size):.3f})")
loss.backward()
check("finite gradients", all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
model.zero_grad()

# Document mask: with a single document it must equal plain causal attention.
model.eval()
one_doc = torch.zeros(2, 64, dtype=torch.long)
a, _ = model(x)
b, _ = model(x, doc_ids=one_doc)
check("doc mask == causal for one doc", torch.allclose(a, b, atol=1e-5))

# Changing document 1 must not change outputs for document 2.
doc_ids = torch.cat([torch.zeros(1, 32, dtype=torch.long), torch.ones(1, 32, dtype=torch.long)], 1)
x1 = torch.randint(0, cfg.vocab_size, (1, 64))
x2 = x1.clone()
x2[0, :32] = torch.randint(0, cfg.vocab_size, (32,))
o1, _ = model(x1, doc_ids=doc_ids)
o2, _ = model(x2, doc_ids=doc_ids)
check("no attention across documents", torch.allclose(o1[0, 32:], o2[0, 32:], atol=1e-5))
check("first doc does change", not torch.allclose(o1[0, :32], o2[0, :32]))

# Causality: future tokens must not change past outputs.
x3 = x1.clone()
x3[0, 40:] = torch.randint(0, cfg.vocab_size, (24,))
o3, _ = model(x3)
o1c, _ = model(x1)
check("causal (no peeking at future)", torch.allclose(o1c[0, :40], o3[0, :40], atol=1e-5))

out = model.generate(torch.tensor([[2, 100, 200]]), max_new_tokens=20, eos_id=None)
check("generate length", out.shape == (1, 23))
out = model.generate(torch.tensor([[2, 100]]), max_new_tokens=5, temperature=0, eos_id=None)
check("greedy generate", out.shape == (1, 7))

print(f"\n{'ALL TESTS PASSED' if failures == 0 else f'{failures} FAILURE(S)'}")
sys.exit(1 if failures else 0)
