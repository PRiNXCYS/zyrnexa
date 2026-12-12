"""Run: .venv/Scripts/python.exe -m pytest -q cli/tests"""
import torch
import pytest
from cli.engine import Engine, MODELS, Sampling, Stats


@pytest.fixture(scope="module")
def eng():
    return Engine(MODELS["v6"])


def test_kv_cache_matches_full_forward(eng):
    """Greedy tokens from the cached path equal greedy tokens from recomputing the whole sequence."""
    ids = eng.tok.encode("def read_file(path):\n")
    full = list(ids)
    with torch.no_grad():
        for _ in range(12):
            logits, _ = eng.model(torch.tensor([full]))
            full.append(int(logits[0, -1].argmax()))
    s = Sampling(temperature=0, repetition_penalty=1.0, max_new_tokens=12)
    cached = eng.tok.encode("".join(eng.complete("def read_file(path):\n", s)))
    assert cached[:8] == full[len(ids):len(ids) + 8]


def test_stream_stats_and_fill(eng):
    st = Stats()
    out = "".join(eng.fill("def add(a, b):\n", "\n\nprint(add(1, 2))\n",
                           Sampling(temperature=0, max_new_tokens=40), stats=st))
    assert st.new_tokens > 0 and st.prompt_tokens > 0
    assert "print(add(1, 2))" not in out  # stops before repeating the suffix


def test_utf8_streaming(eng):
    s = Sampling(temperature=0, max_new_tokens=20)
    pieces = list(eng.complete("Presyo: ₱", s))
    assert all("\ufffd" not in p for p in pieces)


def test_fill_stops_at_end_of_block(eng):
    out = "".join(eng.fill("import os\n\n\ndef file_size(path):\n", "\n\nprint(file_size('a'))\n",
                           Sampling(temperature=0, max_new_tokens=80)))
    body = [ln for ln in out.split("\n") if ln.strip()]
    assert body and all(ln.startswith((" ", "\t")) for ln in body), out
