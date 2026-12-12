"""
ZYRNEXA V5 - dataset preparation.

Reads data/v5/raw/<source>.jsonl (one document per line) and produces
tokenized binary files ready for training.

Steps:
  1. Deduplicate: exact duplicates (SHA-256 of text) and trivial near-duplicates
     (SHA-256 of lowercased, whitespace-collapsed text), across ALL sources.
  2. Split train/validation per document, deterministically from the content
     hash, so a document can never appear in both splits (no leakage).
     Wikipedia (simple + en): 0.5% validation (large corpus).
     Other sources: 5% validation (they are small).
  3. Tokenize with the V5 tokenizer; append EOS after every document.
  4. Write uint16 token streams + document start offsets:
       data/v5/train/<source>.bin, <source>.idx.npy
       data/v5/validation/<source>.bin, <source>.idx.npy
     The offsets let training keep attention inside one document.
     uint16 supports vocab sizes up to 65535 (fine for 16K–32K vocab).
  5. Write data/v5/manifest_v5.json (counts, hashes, settings) for
     reproducibility. Re-running gives byte-identical output.

Usage (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe training\\v5\\prepare_dataset_v5.py
    .venv\\Scripts\\python.exe training\\v5\\prepare_dataset_v5.py --tokenizer-version v4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Default to V5 tokenizer; fall back to V4 if V5 is not yet available
DEFAULT_TOKENIZER_VERSION = "v5"

RAW_DIR = PROJECT_ROOT / "data" / "v5" / "raw"
OUT_DIRS = {"train": PROJECT_ROOT / "data" / "v5" / "train",
            "validation": PROJECT_ROOT / "data" / "v5" / "validation"}
MANIFEST_PATH = PROJECT_ROOT / "data" / "v5" / "manifest_v5.json"

# Processing order: earlier sources win when a duplicate is found.
# V4 sources first, then V5 additions (enwiki last because it is huge and
# more likely to contain duplicates of content already in specialized sources).
SOURCES = [
    "v3_corpus", "owasp", "mitre_cwe", "rfc", "python_docs", "cpython_lib",
    "stack_python", "nodejs_docs", "postgres", "simplewiki", "enwiki",
]

# Validation split ratios (per mille = parts per thousand).
# Large sources get a smaller validation fraction (they are already well-sampled).
VALIDATION_PER_MILLE = {
    "simplewiki": 10,   # 1%
    "enwiki": 5,        # 0.5% — enwiki is very large; 0.5% is ~34K articles
    "stack_python": 10, # 1%
}
DEFAULT_VALIDATION_PER_MILLE = 50  # 5% for small/technical sources

EOS_ID = 3
_WS = re.compile(r"\s+")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def load_tokenizer(version: str):
    """Load the tokenizer for the specified version.

    Tries the requested version first, falls back to V4 if the requested
    version is not available yet.
    """
    tok_dir = PROJECT_ROOT / "tokenizer" / version
    sys.path.insert(0, str(tok_dir))
    try:
        if version == "v5":
            from tokenizer_v5 import TOKENIZER_PATH, ZyrnexaTokenizerV5 as Tokenizer
            tok = Tokenizer.load()
        else:
            from tokenizer_v4 import TOKENIZER_PATH, ZyrnexaTokenizerV4 as Tokenizer
            tok = Tokenizer.load()
        return tok, TOKENIZER_PATH
    except (ImportError, FileNotFoundError):
        if version == "v5":
            print("   V5 tokenizer not found, falling back to V4 tokenizer.", flush=True)
            return load_tokenizer("v4")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare ZYRNEXA V5 dataset")
    parser.add_argument("--tokenizer-version", default=DEFAULT_TOKENIZER_VERSION,
                        choices=["v4", "v5"], help="tokenizer version to use (default: v5)")
    args = parser.parse_args()

    t_start = time.perf_counter()
    tok, tokenizer_path = load_tokenizer(args.tokenizer_version)

    if tok.vocab_size > 65535:
        raise ValueError("uint16 storage needs vocab <= 65535; got %d" % tok.vocab_size)
    print(f"Tokenizer: {tokenizer_path} (vocab_size={tok.vocab_size})", flush=True)

    for d in OUT_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)

    # Discover which sources actually have JSONL files
    available_sources = []
    for src in SOURCES:
        jsonl = RAW_DIR / f"{src}.jsonl"
        if jsonl.exists():
            available_sources.append(src)
        else:
            print(f"   WARNING: {jsonl.name} not found, skipping source '{src}'", flush=True)

    if not available_sources:
        print("ERROR: no JSONL source files found in", RAW_DIR)
        return 1

    seen_exact: set[str] = set()
    seen_near: set[str] = set()
    manifest = {
        "version": "ZYRNEXA_V5_DATASET",
        "tokenizer_version": args.tokenizer_version,
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "raw_manifest_sha256": file_sha256(RAW_DIR / "manifest_raw.json")
                               if (RAW_DIR / "manifest_raw.json").exists() else "N/A",
        "dtype": "uint16", "eos_id": EOS_ID,
        "split_rule": "int(sha256(text)[:8],16) % 1000 < per_mille -> validation",
        "validation_per_mille": {s: VALIDATION_PER_MILLE.get(s, DEFAULT_VALIDATION_PER_MILLE)
                                 for s in available_sources},
        "sources": {},
    }

    for src in available_sources:
        t0 = time.perf_counter()
        per_mille = VALIDATION_PER_MILLE.get(src, DEFAULT_VALIDATION_PER_MILLE)
        splits: dict[str, list[list[int]]] = {"train": [], "validation": []}
        dup_exact = dup_near = bad = 0
        line_count = 0

        with (RAW_DIR / f"{src}.jsonl").open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError) as exc:
                    bad += 1
                    if bad <= 10:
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
                line_count += 1
                if line_count % 200_000 == 0:
                    print(f"   {src}: processed {line_count:,} docs ...", flush=True)

        entry = {"duplicates_exact": dup_exact, "duplicates_near": dup_near, "malformed_or_empty": bad}
        for split, docs in splits.items():
            if not docs:
                # For large corpora this is unexpected; for tiny corpora it can happen
                print(f"   WARNING: {src} has no documents in {split} split, writing empty")
                entry[split] = {"documents": 0, "tokens": 0, "bin_sha256": "empty"}
                continue
            entry[split] = write_stream(OUT_DIRS[split] / src, docs)
        manifest["sources"][src] = entry
        train_info = entry.get("train", {})
        val_info = entry.get("validation", {})
        print(f"-> {src:<18} train {train_info.get('documents',0):>9,} docs "
              f"{train_info.get('tokens',0)/1e6:8.2f}M tok | "
              f"val {val_info.get('documents',0):>7,} docs "
              f"{val_info.get('tokens',0)/1e6:6.2f}M tok | "
              f"dups {dup_exact}+{dup_near} | {time.perf_counter()-t0:.0f}s", flush=True)

    tot_train = sum(e["train"]["tokens"] for e in manifest["sources"].values()
                    if isinstance(e.get("train"), dict) and "tokens" in e["train"])
    tot_val = sum(e["validation"]["tokens"] for e in manifest["sources"].values()
                  if isinstance(e.get("validation"), dict) and "tokens" in e["validation"])
    manifest["total_train_tokens"] = tot_train
    manifest["total_validation_tokens"] = tot_val
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nTOTAL train {tot_train/1e6:.2f}M tokens | validation {tot_val/1e6:.2f}M tokens | "
          f"{time.perf_counter()-t_start:.0f}s\nManifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
