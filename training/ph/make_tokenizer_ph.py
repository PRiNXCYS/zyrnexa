"""Train the PH translator tokenizer: V8's byte-level BPE code, fresh merges on PH + English text.
Run: .venv/Scripts/python training/ph/make_tokenizer_ph.py [--vocab-size 32000] [--sample-chars 3e8]"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tokenizer" / "v8"))
from tokenizer_v8 import SPECIAL_TOKENS, ZyrnexaTokenizerV8  # noqa: E402

OUT = ROOT / "tokenizer" / "ph" / "tokenizer_ph_32k.json"
_SPECIAL = re.compile("|".join(re.escape(s) for s in SPECIAL_TOKENS))


def sample(raw: Path, total_chars: float):
    """Equal char budget per source (so no single wiki dominates), chat tags removed."""
    sources = sorted(d for d in raw.iterdir() if (d / "_done.json").exists())
    per = total_chars / max(len(sources), 1)
    for d in sources:
        have = json.loads((d / "_done.json").read_text())["characters"]
        stride = max(1, int(have // max(per, 1)))
        took = 0
        for part in sorted(d.glob("part-*.jsonl.gz")):
            with gzip.open(part, "rt", encoding="utf-8") as f:
                for k, line in enumerate(f):
                    if k % stride:
                        continue
                    text = _SPECIAL.sub(" ", json.loads(line)["text"])
                    yield text
                    took += len(text)
                    if took >= per:
                        break
            if took >= per:
                break


def train(texts, vocab_size: int) -> ZyrnexaTokenizerV8:
    tok = ZyrnexaTokenizerV8()
    counts: Counter = Counter()
    for t in texts:
        counts.update(tok._regex.findall(t))
    tok.train_from_counts(counts, vocab_size, min_frequency=2, verbose=False)
    return tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "ph" / "raw"))
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--sample-chars", type=float, default=3e8)
    a = ap.parse_args()
    t0 = time.time()
    tok = train(sample(Path(a.raw), a.sample_chars), a.vocab_size)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    digest = tok.save(OUT)
    print(f"-> {OUT} vocab {tok.vocab_size} sha256 {digest} in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
