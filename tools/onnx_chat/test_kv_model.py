"""Run: .venv/Scripts/python -m pytest -q tools/onnx_chat/test_kv_model.py"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "v5"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5  # noqa: E402
from kv_model import KVModel, empty_past, kv_generate  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = ZyrnexaConfigV5(vocab_size=300, context_length=64, d_model=64, n_layers=2, n_heads=4)
    return ZyrnexaModelV5(cfg).eval()


def test_prefill_matches_full_forward():
    m = tiny()
    kv = KVModel(m)
    ids = torch.randint(0, 300, (1, 10))
    logits, _ = kv(ids, torch.tensor(0), empty_past(m))
    assert torch.allclose(logits, m(ids)[0][:, -1], atol=1e-5)


def test_kv_generate_equals_recompute():
    m = tiny()
    prompt = [5, 17, 42, 99, 3, 250]
    seq = list(prompt)
    with torch.no_grad():
        for _ in range(20):
            seq.append(int(m(torch.tensor([seq]))[0][0, -1].argmax()))
    assert kv_generate(KVModel(m), prompt, 20) == seq[len(prompt):]


def test_present_shape():
    m = tiny()
    kv = KVModel(m)
    _, p1 = kv(torch.tensor([[1, 2, 3]]), torch.tensor(0), empty_past(m))
    _, p2 = kv(torch.tensor([[4, 5]]), torch.tensor(3), p1)
    assert tuple(p2.shape) == (2, 2, 1, 4, 5, 16)
