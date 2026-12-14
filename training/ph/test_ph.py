"""Tests for the PH translator data tools. Run: .venv/Scripts/python -m pytest -q training/ph"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest  # noqa: E402

import languages  # noqa: E402
import licences  # noqa: E402
import probe_ebible  # noqa: E402
import probe_wikipedia  # noqa: E402
import inventory  # noqa: E402
import fetch_ebible  # noqa: E402
from languages import Language  # noqa: E402
from probe_ebible import EbibleEntry  # noqa: E402

import json  # noqa: E402

FIX_SM = Path(__file__).resolve().parent / "fixtures" / "sitematrix_sample.json"
FIX = Path(__file__).resolve().parent / "fixtures" / "translations_sample.csv"


def test_language_list_covers_country():
    langs = languages.load_languages()
    codes = [l.iso3 for l in langs]
    assert len(langs) >= 130 and len(set(codes)) == len(codes)
    assert set(languages.MAJOR) <= set(codes)
    assert sum(l.major for l in langs) == 11


def test_canonical_aliases():
    assert languages.canonical("fil") == "tgl" and languages.canonical("tl") == "tgl"
    assert languages.canonical("bik") == "bcl" and languages.canonical("ceb") == "ceb"


@pytest.mark.parametrize("text,want", [
    ("Public Domain", "ok"), ("CC0 1.0", "ok"), ("Creative Commons Attribution 4.0", "ok"),
    ("CC BY-SA 4.0", "ok"), ("Attribution-ShareAlike 4.0 International", "ok"),
    ("Attribution-NonCommercial-NoDerivatives 4.0", "nd"), ("CC BY-NC-ND 4.0", "nd"),
    ("cc by-nd", "nd"), ("CC BY-NC-SA 4.0", "nc"), ("Attribution-NonCommercial 4.0", "nc"),
    ("\u00a9 2019 Some Society. All rights reserved.", "unknown"), ("", "unknown"),
])
def test_classify_licence(text, want):
    assert licences.classify_licence(text) == want


def test_parse_ebible_fixture():
    es = {e.translation_id: e for e in probe_ebible.parse_translations_csv(FIX.read_text("utf-8"))}
    assert es["hil"].iso3 == "hil" and es["hil"].licence_class == "ok"
    assert es["yka"].licence_class == "nd"
    assert es["eng-web"].licence_class == "ok" and es["eng-web"].nt_books == 27
    assert es["abp"].licence_class == "unknown"  # "WBT Verbatim" = copy-only, excluded


def test_sitematrix_and_codes():
    codes = probe_wikipedia.parse_sitematrix(json.loads(FIX_SM.read_text("utf-8")))
    assert "tl" in codes and "ceb" in codes and "closedwiki" not in codes
    assert probe_wikipedia.wiki_iso3("tl") == "tgl" and probe_wikipedia.wiki_iso3("cbk-zam") == "cbk"


def test_assign_tier():
    nt = EbibleEntry("x", "xxx", "t", "CC BY 4.0", "ok", 27, 0)
    assert inventory.assign_tier(True, 0, []) == "major"
    assert inventory.assign_tier(False, 0, [nt]) == "mid"
    assert inventory.assign_tier(False, 6000, []) == "mid"
    assert inventory.assign_tier(False, 100, []) == "long_tail"


def test_inventory_keeps_every_language_and_splits_licences():
    langs = [Language("hil", "Hiligaynon", True), Language("yka", "Yakan", False), Language("zzz", "None", False)]
    bib = probe_ebible.parse_translations_csv(FIX.read_text("utf-8"))
    rows = {r.iso3: r for r in inventory.build_inventory(langs, {"hil": 0}, bib)}
    assert set(rows) == {"hil", "yka", "zzz"} and rows["zzz"].tier == "long_tail"
    assert "hil" in rows["hil"].bibles_ok and "yka" in rows["yka"].bibles_excluded


def test_parse_vpl_skips_ranges_and_empty():
    v = fetch_ebible.parse_vpl("GEN 1:1 Sa sinugdan\nGEN 1:2-3 merged\nGEN 1:4 \nJHN 3:16 Kay\n")
    assert v == {("GEN", 1, 1): "Sa sinugdan", ("JHN", 3, 16): "Kay"}


def test_parse_vpl_fixture_file():
    v = fetch_ebible.parse_vpl((Path(__file__).resolve().parent / "fixtures" / "vpl_sample.txt").read_text("utf-8"))
    assert set(v) == {("GEN", 1, 1), ("JHN", 3, 16)}


def test_align_only_shared_refs():
    src = {("GEN", 1, 1): "a", ("GEN", 1, 2): "b"}
    eng = {("GEN", 1, 1): "In the beginning"}
    assert fetch_ebible.align(src, eng) == [{"ref": "GEN 1:1", "src": "a", "en": "In the beginning"}]


def test_fetch_returns_none_on_network_error(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(fetch_ebible.urllib.request, "urlopen", boom)
    assert fetch_ebible.fetch("hil", tmp_path) is None


@pytest.mark.parametrize("text", [
    "Creative Commons Attribution Non-Commercial Share Alike",
    "Creative Commons Attribution-Non-Commercial-ShareAlike",
    "Creative Commons Attribution Non-Commercial No-Derivatives",
    "Attribution-No-Derivatives 4.0",
    "Public Domain (but not for commercial use)",
])
def test_hyphenated_restrictions_never_ok(text):
    assert licences.classify_licence(text) != "ok"


def test_align_drops_merged_verse():
    # real eBible form: merged verse sits on the first ref, the next ref is missing
    src = {("GEN", 1, 17): "17 and 18 together", ("GEN", 1, 19): "c"}
    eng = {("GEN", 1, 17): "a", ("GEN", 1, 18): "b", ("GEN", 1, 19): "c"}
    assert [p["ref"] for p in fetch_ebible.align(src, eng)] == ["GEN 1:19"]


def test_fetch_skips_incomplete_read(tmp_path, monkeypatch):
    import http.client

    def cut(*a, **k):
        raise http.client.IncompleteRead(b"partial")
    monkeypatch.setattr(fetch_ebible.urllib.request, "urlopen", cut)
    assert fetch_ebible.fetch("hil", tmp_path) is None


def test_write_pairs_is_atomic(tmp_path, monkeypatch):
    out = tmp_path / "x.jsonl.gz"

    def boom(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(fetch_ebible.json, "dumps", boom)
    with pytest.raises(KeyboardInterrupt):
        fetch_ebible.write_pairs(out, "ceb", "t", [{"ref": "GEN 1:1", "src": "a", "en": "b"}])
    assert not out.exists()


def test_language_list_has_known_gaps_filled():
    codes = {l.iso3 for l in languages.load_languages()}
    assert {"cps", "bnc"} <= codes
