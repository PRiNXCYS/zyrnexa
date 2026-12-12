"""Tests for the V8 fetch additions. Run: .venv/Scripts/python -m pytest -q training/v8/tests_v8.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_corpus_v8 as v8  # noqa: E402


def test_commit_to_text_makes_message_and_diff():
    rec = {"old_contents": "def f():\n    return 1\n", "new_contents": "def f():\n    return 2\n",
           "old_file": "a.py", "new_file": "a.py", "message": "Fix return value\n"}
    t = v8.commit_to_text(rec)
    assert t.startswith("Commit message:\nFix return value\n\nDiff:\n--- a/a.py\n+++ b/a.py\n")
    assert "-    return 1\n" in t and "+    return 2\n" in t


def test_commit_to_text_rejects_unusable():
    same = {"old_contents": "x\n", "new_contents": "x\n", "message": "noop"}
    binary = {"old_contents": "a\x00", "new_contents": "b\x00", "message": "bin"}
    huge = {"old_contents": "", "new_contents": "line\n" * 5000, "message": "big"}
    no_msg = {"old_contents": "a\n", "new_contents": "b\n", "message": ""}
    for r in (same, binary, huge, no_msg):
        assert v8.commit_to_text(r) is None


def test_osv_to_text():
    adv = {"id": "GHSA-xxxx", "aliases": ["CVE-2024-1"], "summary": "SQL injection in foo",
           "details": "Long details.", "database_specific": {"severity": "HIGH", "cwe_ids": ["CWE-89"]},
           "affected": [{"package": {"ecosystem": "PyPI", "name": "foo"},
                         "ranges": [{"events": [{"introduced": "0"}, {"fixed": "1.2.3"}]}]}]}
    t = v8.osv_to_text(adv)
    for s in ("Security advisory GHSA-xxxx", "CVE-2024-1", "SQL injection in foo", "HIGH", "CWE-89",
              "PyPI package foo (introduced 0, fixed in 1.2.3)", "Long details."):
        assert s in t
    assert v8.osv_to_text({"id": "x"}) is None


def test_cnxml_to_text():
    xml = ('<document><title>Newton&amp;s Laws</title><metadata><md:x>junk</md:x></metadata>'
           '<content><para>Force equals <m:math><m:mi>m</m:mi></m:math> times a.</para>'
           '<para>Second para.</para></content></document>')
    title, text = v8.cnxml_to_text(xml)
    assert title == "Newton&s Laws"
    assert "junk" not in text and "[math]" in text and "Second para." in text and "<" not in text


def test_registry_installs():
    v8.install()
    base = v8.base
    for name in ("fineweb_edu_0", "fineweb_edu_3", "openwebmath", "pes2o", "jupyter", "openstax", "ghsa", "cisa_kev",
                 "commits_python", "commits_cpp", "commits_csharp", "se_math", "docs_mdn"):
        assert name in base.ALL, name
    assert "code_java" in base.CODE_SOURCES and "code_go" not in base.CODE_SOURCES
    assert base.STACK_LANGS["java"][0] == 1.2e9
    for name, entry in base.SOURCES.items():
        assert len(entry) == 7 and callable(entry[0]), name


def test_clean_commit_message_strips_trailers():
    msg = ("Fix parser\n\nHandle empty input.\nSigned-off-by: A <a@x.com>\n"
           "--HG--\nextra : convert_revision : someone%40gmail.com-2011")
    assert v8.clean_commit_message(msg) == "Fix parser\n\nHandle empty input."
