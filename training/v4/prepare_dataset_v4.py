"""
ZYRNEXA V4 - dataset preparation.

Reads data/v4/raw/<source>.jsonl (one document per line) and produces
tokenized binary files ready for training.

Steps:
  1. Deduplicate: exact duplicates (SHA-256 of text) and trivial near-duplicates
     (SHA-256 of lowercased, whitespace-collapsed text), across ALL sources.
  2. Split train/validation per document, deterministically from the content
     hash, so a document can never appear in both splits (no leakage).
     Wikipedia: 1% validation. Technical sources: 5% (they are small).
  3. Tokenize with the V4 tokenizer; append EOS after every document.
  4. Write uint16 token streams + document start offsets:
       data/v4/train/<source>.bin, <source>.idx.npy
       data/v4/validation/<source>.bin, <source>.idx.npy
     The offsets let training keep attention inside one document.
  5. Write data/v4/manifest_v4.json (counts, hashes, settings) for
     reproducibility. Re-running gives byte-identical output.

Usage (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe training\\v4\\prepare_dataset_v4.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))
from tokenizer_v4 import TOKENIZER_PATH, ZyrnexaTokenizerV4, file_sha256  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "v4" / "raw"
OUT_DIRS = {"train": PROJECT_ROOT / "data" / "v4" / "train",
            "validation": PROJECT_ROOT / "data" / "v4" / "validation"}
MANIFEST_PATH = PROJECT_ROOT / "data" / "v4" / "manifest_v4.json"

# Order matters for dedup: earlier sources win when a duplicate is found.
SOURCES = ["v3_corpus", "owasp", "rfc", "python_docs", "cpython_lib", "postgres", "simplewiki"]
VALIDATION_PER_MILLE = {"simplewiki": 10}  # 1%
DEFAULT_VALIDATION_PER_MILLE = 50  # 5%
EOS_ID = 3
_WS = re.compile(r"\s+")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_stream(path: Path, docs: list[list[int]]) -> dict:
    """Write concatenated tokens (uint16) and document start offsets (int64)."""
    lengths = np.fromiter((len(d) for d in docs), dtype=np.int64, count=len(docs))
    offsets = np.zeros(len(docs), dtype=np.int64)
    if len(docs) > 1:
        offsets[1:] = np.cumsum(lengths)[:-1]
    tokens = np.fromiter((t for d in docs for t in d), dtype=np.uint16, count=int(lengths.sum()))
    tokens.tofile(path.with_suffix(".bin"))
    np.save(path.with_suffix(".idx.npy"), offsets)
    return {"documents": len(docs), "tokens": int(tokens.size),
            "bin_sha256": file_sha256(path.with_suffix(".bin"))}


def main() -> int:
    t_start = time.perf_counter()
    tok = ZyrnexaTokenizerV4.load()
    if tok.vocab_size > 65535:
        raise ValueError("uint16 storage needs vocab <= 65535")
    for d in OUT_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)

    seen_exact: set[str] = set()
    seen_near: set[str] = set()
    manifest = {
        "version": "ZYRNEXA_V4_DATASET",
        "tokenizer_sha256": file_sha256(TOKENIZER_PATH),
        "raw_manifest_sha256": file_sha256(RAW_DIR / "manifest_raw.json"),
        "dtype": "uint16", "eos_id": EOS_ID,
        "split_rule": "int(sha256(text)[:8],16) % 1000 < per_mille -> validation",
        "validation_per_mille": {s: VALIDATION_PER_MILLE.get(s, DEFAULT_VALIDATION_PER_MILLE)
                                 for s in SOURCES},
        "sources": {},
    }

    for src in SOURCES:
        t0 = time.perf_counter()
        per_mille = VALIDATION_PER_MILLE.get(src, DEFAULT_VALIDATION_PER_MILLE)
        splits: dict[str, list[list[int]]] = {"train": [], "validation": []}
        dup_exact = dup_near = bad = 0
        with (RAW_DIR / f"{src}.jsonl").open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError) as exc:
                    bad += 1
                    print(f"   skip malformed line {line_no} in {src}: {exc}")
                    continue
                if not text.strip():
                    bad += 1
                    continue
                h = sha256_text(text)
                if h in seen_exact:
                    dup_exact += 1
                    continue
                near = sha256_text(_WS.sub(" ", text.lower()).strip())
                if near in seen_near:
                    dup_near += 1
                    continue
                seen_exact.add(h)
                seen_near.add(near)
                split = "validation" if int(h[:8], 16) % 1000 < per_mille else "train"
                splits[split].append(tok.encode(text) + [EOS_ID])

        entry = {"duplicates_exact": dup_exact, "duplicates_near": dup_near, "malformed_or_empty": bad}
        for split, docs in splits.items():
            if not docs:
                raise RuntimeError(f"{src}: no documents in {split} split")
            entry[split] = write_stream(OUT_DIRS[split] / src, docs)
        manifest["sources"][src] = entry
        print(f"-> {src:<12} train {entry['train']['documents']:>7,} docs {entry['train']['tokens']/1e6:7.2f}M tok | "
              f"val {entry['validation']['documents']:>5,} docs {entry['validation']['tokens']/1e6:5.2f}M tok | "
              f"dups {dup_exact}+{dup_near} | {time.perf_counter()-t0:.0f}s", flush=True)

    tot_train = sum(e["train"]["tokens"] for e in manifest["sources"].values())
    tot_val = sum(e["validation"]["tokens"] for e in manifest["sources"].values())
    manifest["total_train_tokens"] = tot_train
    manifest["total_validation_tokens"] = tot_val
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nTOTAL train {tot_train/1e6:.2f}M tokens | validation {tot_val/1e6:.2f}M tokens | "
          f"{time.perf_counter()-t_start:.0f}s\nManifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
