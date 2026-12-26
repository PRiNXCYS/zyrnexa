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


def test_function_stops_when_finished(eng):
    s = Sampling(temperature=0, max_new_tokens=60)
    st = Stats()
    out = "".join(eng.complete("def is_even(n):\n", s, stats=st, one_block=True))
    assert st.stop == "stop" and out.strip()
    assert all(ln.startswith(" ") for ln in out.split("\n") if ln.strip()), out


def test_steps_line_up_with_the_text(eng):
    st = Stats()
    text = "".join(eng.complete("def is_even(n):\n", Sampling(temperature=0, repetition_penalty=1.0, max_new_tokens=12), stats=st))
    assert len(st.steps) == st.new_tokens and st.steps[-1].end == len(text)
    assert all(0 <= s.prob <= 1 and len(s.top) == 5 for s in st.steps)
    assert all(s.word == s.top[0][0] for s in st.steps)  # greedy uses its favourite


def test_going_on_equals_one_long_answer(eng):
    def write(n, written=""):
        return "".join(eng.fill("def total(items):\n", "\n\nprint(total([1]))\n",
                                Sampling(temperature=0, repetition_penalty=1.0, max_new_tokens=n), written=written))
    whole = write(24)
    first = write(4)  # stops in the middle of the first line
    assert whole.startswith(first)
    assert (first + write(20, first)) == whole


@pytest.mark.parametrize("prompt", ["class Stack:\n    def __init__(self):\n", "The history of the Philippines"])
def test_guessing_ahead_gives_the_same_answer(eng, prompt):
    """At temperature 0 checking guessed tokens in one pass must not change a single token."""
    s = Sampling(temperature=0, max_new_tokens=120)
    ids = eng.tok.encode(prompt)
    try:
        eng.DRAFT = 0
        plain = "".join(eng.stream(ids, s))
        eng.DRAFT = 6
        st = Stats()
        fast = "".join(eng.stream(ids, s, stats=st))
    finally:
        eng.DRAFT = Engine.DRAFT
    assert fast == plain
    assert st.passes <= st.new_tokens + 1 and st.accepted <= st.guessed


def test_a_guess_keeps_the_odds():
    """Sampling with a guess picks each token as often as sampling without one."""
    logits = torch.tensor([2.0, 1.5, 1.0, 0.2, -1.0])
    s = Sampling(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0)
    want = torch.softmax(logits, -1)
    torch.manual_seed(0)
    n = 20000
    for guess in (0, 3):
        counts = torch.zeros(5)
        for _ in range(n):
            counts[Engine._pick(logits, [], s, guess)] += 1
        assert torch.allclose(counts / n, want, atol=0.015), (guess, counts / n)


def test_lookup_copies_what_followed():
    seq = [5, 6, 7, 8, 9, 1, 2, 5, 6, 7]
    assert Engine._lookup(seq, 3) == [8, 9, 1]
    assert Engine._lookup(seq, 0) == []
    assert Engine._lookup([1, 2, 3], 4) == []
