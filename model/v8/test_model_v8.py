"""Tests for model_v8 (CPU). Run: .venv/Scripts/python -m pytest -q model/v8/test_model_v8.py"""
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402

torch.manual_seed(0)
TINY = PRESETS["tiny"]


def _batch(cfg, b=2, t=None):
    t = t or cfg.context_length
    x = torch.randint(0, cfg.vocab_size, (b, t))
    return x, torch.roll(x, -1, 1)


def test_forward_backward_and_loss_parts():
    m = ZyrnexaModelV8(TINY)
    x, y = _batch(TINY)
    logits, loss = m(x, y)
    assert logits.shape == (2, TINY.context_length, TINY.vocab_size)
    assert torch.isfinite(loss) and set(m.last_losses) == {"ce", "z", "mtp"}
    loss.backward()
    assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad), "every weight gets a gradient"


def test_layer_pattern_and_masks():
    m = ZyrnexaModelV8(TINY)
    assert [b.is_global for b in m.blocks] == [False, True, False, True]   # global_every=2
    local, glob = m.masks(8, "cpu", None)
    assert glob[0, 0].tolist() == torch.ones(8, 8, dtype=torch.bool).tril().tolist()
    cfg = replace(TINY, window=3)
    loc3, _ = ZyrnexaModelV8(cfg).masks(8, "cpu", None)
    assert loc3[0, 0, 7].tolist() == [False] * 5 + [True] * 3            # sees only the last 3 tokens
    doc = torch.tensor([[0, 0, 1, 1]])
    _, g = m.masks(4, "cpu", doc)
    assert not g[0, 0, 2, 1] and g[0, 0, 3, 2]                             # no attention across documents


def test_window_limits_information_flow():
    """A local-only model must not see beyond its window: changing token 0 cannot change logits at t >= window."""
    cfg = replace(TINY, window=4, global_every=10**6, n_layers=1, mtp_heads=0)
    m = ZyrnexaModelV8(cfg).eval()
    x, _ = _batch(cfg, b=1, t=16)
    x2 = x.clone()
    x2[0, 0] = (x2[0, 0] + 1) % cfg.vocab_size
    a, _ = m(x)
    b, _ = m(x2)
    assert torch.allclose(a[0, 4:], b[0, 4:]) and not torch.allclose(a[0, 0], b[0, 0])


def test_gqa_kv_heads_and_parameter_count():
    m = ZyrnexaModelV8(TINY)
    assert m.blocks[0].attn.kvp.out_features == 2 * TINY.n_kv_heads * (TINY.d_model // TINY.n_heads)
    big = ZyrnexaConfigV8()
    per_layer = (big.d_model * big.d_model * 2 + big.d_model * 2 * big.n_kv_heads * (big.d_model // big.n_heads)
                 + 3 * big.d_model * big.ff_hidden + 2 * big.d_model + 2 * (big.d_model // big.n_heads))
    total = (per_layer * big.n_layers + 2 * big.vocab_size * big.d_model + big.d_model
             + big.mtp_heads * (big.d_model * big.d_model + big.d_model))
    # 128k vocab (2026-11-30): untied embeddings alone are ~524M, so ~1.6B in total with the MTP heads.
    assert 1.5e9 < total < 1.7e9, total


def test_bf16_mimic_dtypes_match():
    """V7 lesson: fp32 weights + bf16 activations must not hand SDPA mixed q/k/v dtypes."""
    m = ZyrnexaModelV8(TINY)
    x, y = _batch(TINY)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, loss = m(x, y)
    assert torch.isfinite(loss)


def test_mtp_zero_init_means_no_effect_on_main_logits():
    m = ZyrnexaModelV8(TINY)
    m0 = ZyrnexaModelV8(replace(TINY, mtp_heads=0))
    m0.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("mtp.")})
    x, _ = _batch(TINY)
    assert torch.allclose(m(x)[0], m0(x)[0])


def test_generate_runs():
    m = ZyrnexaModelV8(TINY)
    out = m.generate(torch.zeros(1, 3, dtype=torch.long), max_new_tokens=5, eos_id=None)
    assert out.shape == (1, 8)
