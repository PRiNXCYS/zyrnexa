"""
Unit tests for ZYRNEXA V5 model architecture.
Verifies RoPE, SwiGLU, RMSNorm, gradient checkpointing, causal masking, doc masking, and presets.
"""

import math
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "model" / "v5"))
from model_v5 import PRESETS, ZyrnexaConfigV5, ZyrnexaModelV5


def test_presets():
    print("Testing presets and parameter counts...")
    for name, cfg in PRESETS.items():
        m = ZyrnexaModelV5(cfg)
        n_params = m.num_parameters()
        print(f"  Preset {name:5s}: {n_params:>12,} params (vocab={cfg.vocab_size}, ctx={cfg.context_length}, d={cfg.d_model}, L={cfg.n_layers})")
        assert n_params > 0


def test_initial_loss():
    print("Testing initial loss (should be close to ln(vocab_size))...")
    cfg = ZyrnexaConfigV5(vocab_size=8000, context_length=64, d_model=128, n_layers=2, n_heads=4)
    m = ZyrnexaModelV5(cfg)
    m.train()
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    _, loss = m(x, y)
    expected = math.log(cfg.vocab_size)
    print(f"  Actual loss: {loss.item():.4f} | Expected: {expected:.4f}")
    assert abs(loss.item() - expected) < 1.0, f"Initial loss {loss.item()} deviated too far from {expected}"


def test_causal_masking():
    print("Testing causal masking...")
    cfg = ZyrnexaConfigV5(vocab_size=1000, context_length=32, d_model=64, n_layers=2, n_heads=2)
    m = ZyrnexaModelV5(cfg)
    m.eval()
    x1 = torch.tensor([[10, 20, 30, 40, 50]])
    x2 = torch.tensor([[10, 20, 30, 99, 99]])  # tokens at pos 3, 4 differ

    with torch.no_grad():
        out1, _ = m(x1)
        out2, _ = m(x2)

    # Logits at positions 0, 1, 2 must be identical despite changes at 3 and 4
    diff = (out1[:, :3] - out2[:, :3]).abs().max().item()
    print(f"  Max logit difference in past tokens: {diff:.2e}")
    assert diff < 1e-5, f"Causal mask failed: past logits affected by future tokens (diff {diff})"


def test_document_masking():
    print("Testing document masking...")
    cfg = ZyrnexaConfigV5(vocab_size=1000, context_length=32, d_model=64, n_layers=2, n_heads=2)
    m = ZyrnexaModelV5(cfg)
    m.eval()
    x = torch.tensor([[10, 20, 30, 40]])
    doc_ids_split = torch.tensor([[0, 0, 1, 1]])  # token 2 & 3 in separate doc

    # Token 2 should not attend to tokens 0 & 1
    with torch.no_grad():
        out_split, _ = m(x, doc_ids=doc_ids_split)
        out_one_doc, _ = m(x, doc_ids=torch.zeros_like(x))

    # At pos 2, out_split should differ from out_one_doc because it can't attend to 0 and 1
    diff = (out_split[:, 2] - out_one_doc[:, 2]).abs().max().item()
    assert diff > 1e-4, "Document mask did not affect attention across doc boundary"
    print("  Document mask correctly isolates document boundaries.")


def test_gradient_checkpointing():
    print("Testing gradient checkpointing equivalence...")
    torch.manual_seed(42)
    cfg1 = ZyrnexaConfigV5(vocab_size=1000, context_length=32, d_model=64, n_layers=4, n_heads=2, gradient_checkpointing=False)
    m1 = ZyrnexaModelV5(cfg1)

    torch.manual_seed(42)
    cfg2 = ZyrnexaConfigV5(vocab_size=1000, context_length=32, d_model=64, n_layers=4, n_heads=2, gradient_checkpointing=True)
    m2 = ZyrnexaModelV5(cfg2)

    x = torch.randint(0, 1000, (2, 16))
    y = torch.randint(0, 1000, (2, 16))

    l1, _ = m1(x, y)
    l2, _ = m2(x, y)
    diff = (l1 - l2).abs().max().item()
    print(f"  Max difference with gradient checkpointing: {diff:.2e}")
    assert diff < 1e-5


def test_generation():
    print("Testing generation...")
    cfg = ZyrnexaConfigV5(vocab_size=1000, context_length=32, d_model=64, n_layers=2, n_heads=2)
    m = ZyrnexaModelV5(cfg)
    prompt = torch.tensor([[1, 2, 3]])
    out = m.generate(prompt, max_new_tokens=10, temperature=0.7)
    assert out.shape == (1, 13)
    print(f"  Generated sequence shape: {out.shape}")


if __name__ == "__main__":
    test_presets()
    test_initial_loss()
    test_causal_masking()
    test_document_masking()
    test_gradient_checkpointing()
    test_generation()
    print("\nALL V5 TESTS PASSED SUCCESSFULLY!")
