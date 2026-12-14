"""Tests for the PH translator data tools. Run: .venv/Scripts/python -m pytest -q training/ph"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import languages  # noqa: E402


def test_language_list_covers_country():
    langs = languages.load_languages()
    codes = [l.iso3 for l in langs]
    assert len(langs) >= 130 and len(set(codes)) == len(codes)
    assert set(languages.MAJOR) <= set(codes)
    assert sum(l.major for l in langs) == 11


def test_canonical_aliases():
    assert languages.canonical("fil") == "tgl" and languages.canonical("tl") == "tgl"
    assert languages.canonical("bik") == "bcl" and languages.canonical("ceb") == "ceb"
