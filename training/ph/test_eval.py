"""Tests for PH translator evaluation. Run: .venv/Scripts/python -m pytest -q training/ph"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ph  # noqa: E402
import make_tokenizer_ph  # noqa: E402
import train_ph  # noqa: E402

for sub in ("model/v8",):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / sub))
from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402


def test_chrf_identical_and_disjoint():
    assert eval_ph.chrf(["the cat sat"], ["the cat sat"]) == 100.0
    assert eval_ph.chrf(["xyz qqq"], ["the cat sat"]) < 5.0


def test_chrf_partial_between():
    s = eval_ph.chrf(["the cat sat down"], ["the cat sat"])
    assert 40.0 < s < 100.0


def test_prompt_format_matches_training():
    assert eval_ph.prompt("ceb", "eng", "Kay") == "<|user|>[ceb->eng]\nKay<|assistant|>"


def test_translate_stops_and_restores_code():
    tok = make_tokenizer_ph.train(["Ang Sugbo usa ka lalawigan. Manila is a city. " * 30], vocab_size=360)
    torch.manual_seed(0)
    m = ZyrnexaModelV8(ZyrnexaConfigV8(vocab_size=tok.vocab_size, context_length=128, d_model=32, n_layers=2,
                                       n_heads=4, n_kv_heads=2, ff_hidden=64, window=0, mtp_heads=0))
    out = eval_ph.translate(m, tok, "ceb", "eng", "i-run ang `ls -la`", max_new=8, device="cpu")
    assert isinstance(out, str) and "`ls -la`" in out  # random model: code still guaranteed back
