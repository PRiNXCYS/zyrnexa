"""Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python -m pytest -q tools/onnx_chat/test_export_onnx.py"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "v5"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5  # noqa: E402
import export_onnx as ex  # noqa: E402
from kv_model import KVModel, kv_generate, load_v5  # noqa: E402

PROMPTS = [[2, 8, 50, 60, 10, 9], [2, 100, 101, 102], [7, 7, 7]]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    d = tmp_path_factory.mktemp("zx")
    torch.manual_seed(0)
    cfg = ZyrnexaConfigV5(vocab_size=300, context_length=64, d_model=64, n_layers=2, n_heads=4)
    m = ZyrnexaModelV5(cfg).eval()
    ck = d / "tiny.pt"
    torch.save({"model": m.state_dict(), "config": cfg.__dict__}, ck)
    man = ex.export(str(ck), "tiny", d / "out", "Tiny", False, PROMPTS, n_gen=20, chunk_bytes=50_000, fp16=True)
    return d, ck, man


def _session(d, man, variant):
    v = man["variants"][variant]
    vdir = d / "out" / "tiny"
    data = b"".join((vdir / c["file"]).read_bytes() for c in v["chunks"])
    return ex.make_session((vdir / v["graph"]).read_bytes(), v["external_name"], data)


def test_export_runs_and_onnx_matches_torch(exported):
    d, ck, man = exported
    kv = KVModel(load_v5(str(ck)))
    s = _session(d, man, "fp32")
    for p in PROMPTS:
        assert ex.ort_generate(s, man, p, 20, np.float32) == kv_generate(kv, p, 20)
    assert man["gate"]["fp32_onnx_identical"] and man["gate"]["max_logit_diff"] <= 1e-3


def test_chunks_and_manifest(exported):
    d, _, man = exported
    vdir = d / "out" / "tiny"
    assert json.loads((vdir / "manifest.json").read_text()) == man
    for v in man["variants"].values():
        assert v["total_bytes"] == sum(c["bytes"] for c in v["chunks"])
        for c in v["chunks"]:
            b = (vdir / c["file"]).read_bytes()
            assert len(b) == c["bytes"] <= 50_000 and hashlib.sha256(b).hexdigest() == c["sha256"]
    if "fp16" in man["variants"]:
        ratio = man["variants"]["fp16"]["total_bytes"] / man["variants"]["fp32"]["total_bytes"]
        assert 0.49 < ratio < 0.51
    assert [g["ids"] for g in man["gate"]["prompts"]] == PROMPTS and all(len(g["expect"]) == 20 for g in man["gate"]["prompts"])


def test_gate_refuses_mismatch(tmp_path, monkeypatch):
    torch.manual_seed(1)
    cfg = ZyrnexaConfigV5(vocab_size=300, context_length=64, d_model=64, n_layers=2, n_heads=4)
    ck = tmp_path / "t.pt"
    torch.save({"model": ZyrnexaModelV5(cfg).state_dict(), "config": cfg.__dict__}, ck)
    real = ex.ort_generate
    monkeypatch.setattr(ex, "ort_generate", lambda *a, **k: [(x + 1) % 300 for x in real(*a, **k)])
    with pytest.raises(ex.GateError):
        ex.export(str(ck), "bad", tmp_path / "out", "Bad", False, PROMPTS, n_gen=20, chunk_bytes=50_000)
    assert not (tmp_path / "out" / "bad" / "manifest.json").exists()
