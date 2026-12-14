"""Tests for the PH translator data tools. Run: .venv/Scripts/python -m pytest -q training/ph"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest  # noqa: E402

import languages  # noqa: E402
import licences  # noqa: E402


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
