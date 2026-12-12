"""
Tests for the ZYRNEXA V4 tokenizer.

Run (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe tokenizer\\v4\\test_tokenizer_v4.py

Checks: exact round-trip on hand-written edge cases and on real corpus
documents, special tokens, save/load equality, id range, and that common
technical words became single tokens (a sign the merges are sensible).
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer_v4 import RAW_DIR, ZyrnexaTokenizerV4  # noqa: E402

CASES = {
    "empty": "",
    "plain": "The quick brown fox jumps over the lazy dog.",
    "python": "def calculate_total(price, tax):\n    return price * (1 + tax)\n",
    "indent": "class A:\n\tdef f(self):\n\t\tpass\n        x = 1\n",
    "sql": "SELECT id, name FROM users WHERE created_at >= '2024-01-01' ORDER BY id;",
    "http": "GET /index.html HTTP/1.1\r\nHost: example.com\r\n\r\n",
    "security": "Use parameterized queries to prevent SQL injection; never trust input.",
    "unicode": "Café naïve façade — “quotes” Ελληνικά Кириллица 中文 日本語 한국어",
    "emoji": "deploy 🚀 done ✅ family 👨‍👩‍👧 flag 🇵🇭",
    "whitespace": "   \n\n\t  \r\n  trailing   ",
    "numbers": "3.14159 1000000 0xFF 192.168.0.1:8080",
    "controls": "a\x00b\x07c\x7f",
}


def main() -> int:
    tok = ZyrnexaTokenizerV4.load()
    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
        failures += 0 if ok else 1

    check("vocab size", tok.vocab_size == 8000, f"({tok.vocab_size})")

    for name, text in CASES.items():
        ids = tok.encode(text)
        check(f"roundtrip {name}", tok.decode(ids) == text, f"({len(text)} chars -> {len(ids)} tokens)")
        check(f"id range {name}", all(4 <= i < tok.vocab_size for i in ids))

    ids = tok.encode("hello", add_bos=True, add_eos=True)
    check("special tokens", ids[0] == 2 and ids[-1] == 3 and tok.decode(ids) == "hello")
    check("decode keeps specials when asked",
          tok.decode(ids, skip_special=False) == "<BOS>hello<EOS>")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.json"
        tok.save(p)
        tok2 = ZyrnexaTokenizerV4.load(p)
        sample = CASES["python"] + CASES["unicode"]
        check("save/load identical", tok2.merges == tok.merges and tok2.encode(sample) == tok.encode(sample))

    for word in [" return", " SELECT", " the", " function", " import", " network", " password"]:
        n = len(tok.encode(word))
        check(f"single-ish token {word!r}", n <= 2, f"({n} tokens)")

    rng = random.Random(0)
    for src in ["simplewiki", "python_docs", "cpython_lib", "postgres", "rfc", "owasp", "v3_corpus"]:
        with (RAW_DIR / f"{src}.jsonl").open(encoding="utf-8") as f:
            lines = f.readlines() if src != "simplewiki" else [next(f) for _ in range(5000)]
        docs = [json.loads(l)["text"] for l in rng.sample(lines, min(50, len(lines)))]
        bad = sum(tok.decode(tok.encode(t)) != t for t in docs)
        check(f"corpus roundtrip {src}", bad == 0, f"({len(docs)} docs, {bad} mismatches)")

    print(f"\n{'ALL TESTS PASSED' if failures == 0 else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
