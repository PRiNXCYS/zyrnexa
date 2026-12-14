"""Tests for PH translator corpus building + code-span guard. Run: .venv/Scripts/python -m pytest -q training/ph"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codespan  # noqa: E402
import corpus  # noqa: E402


def test_stub_filter_drops_short_and_templated():
    f = corpus.StubFilter(max_per_shape=2)
    stub = "Ang {n} ay usa ka bukid sa Pilipinas. Nahimutang ni sa lalawigan sa {p}, sa amihanang bahin sa nasod."
    kept = [f.keep(stub.format(n=n, p=p) * 5) for n, p in [("Alpha", "Cebu"), ("Beta", "Leyte"), ("Gamma", "Samar")]]
    assert kept == [True, True, False]
    assert not f.keep("too short")


def test_stub_filter_keeps_real_prose():
    f = corpus.StubFilter(max_per_shape=2)
    a = "Ang Sugbo usa ka lalawigan nga adunay taas nga kasaysayan. " * 12
    b = "Si Jose Rizal nagsulat og duha ka nobela nga nakapukaw sa nasod. " * 12
    assert f.keep(a) and f.keep(b)


def test_format_pair_both_directions():
    assert corpus.format_pair("ceb", "Kay", "For", to_english=True) == "<|user|>[ceb->eng]\nKay<|assistant|>For<|end|>"
    assert corpus.format_pair("ceb", "Kay", "For", to_english=False) == "<|user|>[eng->ceb]\nFor<|assistant|>Kay<|end|>"


def test_format_lid():
    assert corpus.format_lid("hil", "Sang ginsuguran") == "<|user|>[lang?]\nSang ginsuguran<|assistant|>hil<|end|>"


def test_group_verses_holds_out_test_books_and_keeps_order():
    recs = [{"ref": f"{b} 1:{v}", "src": f"s{b}{v}", "en": f"e{b}{v}"} for b in ("GEN", "RUT") for v in range(1, 9)]
    groups = list(corpus.group_verses(recs, random.Random(0), held_out=False))
    test = list(corpus.group_verses(recs, random.Random(0), held_out=True))
    assert all(g["ref"].startswith("GEN") for g in groups) and all(g["ref"].startswith("RUT") for g in test)
    assert " ".join(g["src"] for g in groups) == " ".join(f"sGEN{v}" for v in range(1, 9))
    assert all(1 <= g["n"] <= 3 for g in groups)


def test_group_verses_never_joins_across_gaps():
    recs = [{"ref": "GEN 1:1", "src": "a", "en": "A"}, {"ref": "GEN 1:3", "src": "c", "en": "C"}]
    for seed in range(10):
        assert all(g["n"] == 1 for g in corpus.group_verses(recs, random.Random(seed), held_out=False))


def test_codespan_roundtrip_keeps_code_exact():
    text = "Ayaw usba ang `npm run build`, i-fix ang C:/app/src/main.py ug CVE-2024-3094 sa https://x.io/a?b=1"
    masked, spans = codespan.protect(text)
    assert "`npm run build`" not in masked and "CVE-2024-3094" not in masked and "https://x.io" not in masked
    assert codespan.restore(masked, spans) == text


def test_codespan_fenced_block_and_identifiers():
    text = "Unsa ang sayop?\n```py\nprint(x)\n```\nsa get_user_id ug fetchData()"
    masked, spans = codespan.protect(text)
    assert "print(x)" not in masked and "get_user_id" not in masked and "fetchData()" not in masked
    assert codespan.restore(masked, spans) == text


def test_codespan_restore_appends_dropped_spans():
    masked, spans = codespan.protect("i-run ang `ls -la` karon")
    assert "ls -la" in codespan.restore("run it now", spans)


def test_add_placeholders_same_on_both_sides():
    s, e = corpus.add_placeholders("Kay", "For", random.Random(1), k=2)
    assert s.count("\u27e6") == e.count("\u27e6") == 2
    assert sorted(codespan.PLACEHOLDER.findall(s)) == sorted(codespan.PLACEHOLDER.findall(e))


def test_bot_markers_drop_lsjbot_articles():
    f = corpus.StubFilter(bot_markers=corpus.BOT_MARKERS)
    bot = "Kondado ang Dukes County sa Tinipong Bansa. Nahimutang ni sa estado sa Massachusetts. " * 10
    human = "Si Jose Rizal nagsulat og duha ka nobela nga nakapukaw sa nasod. " * 12
    assert not f.keep(bot) and f.keep(human)
