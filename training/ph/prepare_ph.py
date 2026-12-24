"""Prepare the PH translator dataset with V8's prep (dedup, split, uint32 bins, manifest_v8_<part>.json),
but tokenizing with encode_with_special so chat tags (<|user|>, <|assistant|>, <|end|>) become their ids.
Run: .venv/Scripts/python training/ph/prepare_ph.py --part ph1 --raw-dirs data/ph/raw --tokenizer tokenizer/ph/tokenizer_ph_32k.json
Env ZX_DATA_DIR = output dir."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "v8"))
import prepare_dataset_v8 as P  # noqa: E402


def work_special(item):
    texts, want_sig = item
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        near = hashlib.sha256(P._WS.sub(" ", t.lower()).strip().encode("utf-8")).digest()[:16]
        sig = P._lsh.signature(t) if want_sig else None
        out.append((h, near, sig, np.asarray(P._tok.encode_with_special(t) + [P.EOS_ID], dtype=np.uint32)))
    return out


WEIGHTS = {"bible_pairs": 1.5, "bible_lid": 2.0, "wiki_lid": 2.0, "enwiki": 0.5, "opus_clean": 2.0, "opus_nllb": 0.7,  # ph2: Bible down from 3.0 (s1-s3 learned Bible style)
           "bt_en2ph": 1.3, "bt_ph2en": 1.3}  # ph3 back-translation: ~22% of what s6 samples (bt_dataset.py prints the exact weight)


def weight(src: str) -> float:
    return WEIGHTS.get(src, 1.0)


P._work = work_special
P.weight = weight

if __name__ == "__main__":
    sys.exit(P.main())
