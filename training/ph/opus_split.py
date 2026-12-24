"""Split data/ph/raw/opus_pairs into opus_clean (human-made: wikimedia, WikiMatrix, translatewiki, Tatoeba, TICO-19,
GNOME, ELRC) and opus_nllb (web-mined, noisier, weighted lower in prepare_ph.py). Also drops pairs whose numbers
disagree between the two sides (a cheap misalignment check). Run after opus_clean.py."""
from __future__ import annotations

import collections
import gzip
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import RAW, RawWriter  # noqa: E402

_NUM = re.compile(r"\d+")


def sides(text: str) -> tuple[str, str]:
    user, ans = text.split("<|assistant|>", 1)
    return user.split("\n", 1)[1], ans.replace("<|end|>", "")


def numbers_agree(a: str, b: str) -> bool:
    na, nb = collections.Counter(_NUM.findall(a)), collections.Counter(_NUM.findall(b))
    return na == nb


def main() -> None:
    src = RAW / "opus_pairs" / "part-00000.jsonl.gz"
    clean, nllb = RawWriter("opus_clean"), RawWriter("opus_nllb")
    stats = collections.Counter()
    for line in gzip.open(src, "rt", encoding="utf-8"):
        r = json.loads(line)
        a, b = sides(r["text"])
        if not numbers_agree(a, b):
            stats["num_mismatch"] += 1
            continue
        w = nllb if r["corpus"] == "NLLB" else clean
        w.add(r["text"], lang=r["lang"], corpus=r["corpus"])
        stats[("nllb:" if w is nllb else "clean:") + r["lang"]] += 1
    clean.close()
    nllb.close()
    print(json.dumps(stats, indent=1))
    shutil.rmtree(RAW / "opus_pairs")


if __name__ == "__main__":
    main()
