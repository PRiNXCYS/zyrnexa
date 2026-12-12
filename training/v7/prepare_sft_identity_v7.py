"""
Turns data/v7/sft_identity/identity_answers.txt (written by Prince, by hand) into
data/v7/sft_identity/train.jsonl. Empty answers are skipped. finetune_sft_v7.py repeats this small set
(--identity-repeat) so the model reliably knows who it is.

Usage: python training/v7/prepare_sft_identity_v7.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parents[2] / "data" / "v7" / "sft_identity"


def main() -> int:
    text = (DIR / "identity_answers.txt").read_text(encoding="utf-8")
    pairs = re.findall(r"^Q:[ \t]*(.+?)\s*\nA:[ \t]*(.*?)(?=\n\s*\nQ:|\n\s*\n\(|\Z)", text, flags=re.M | re.S)
    rows = [{"source": "identity", "category": "identity",
             "messages": [{"role": "user", "content": q.strip()}, {"role": "assistant", "content": a.strip()}]}
            for q, a in pairs if q.strip() and a.strip()]
    with (DIR / "train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} identity pairs written ({len(pairs) - len(rows)} left empty) -> {DIR / 'train.jsonl'}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
