"""
ZYRNEXA V8 - dataset preparation for ONE part (streaming, multi-process).

V8 re-tokenizes every corpus (V6, V7, V7b, V8 fetches, ~74G chars) with the V8 tokenizer
(128k vocab, up-to-3-digit number chunks). 128k ids need uint32 (4 bytes per token, ~78 GB
in total), and a Kaggle notebook keeps at most ~20 GB of output, so the corpus is prepared
in parts (tools/build_kaggle_data_runner.py --v8-prep <part>), each its own notebook:

  data/v8/<part>/train/<part>__<source>.bin + .idx.npy      uint32 token stream + doc offsets
  data/v8/<part>/validation/<part>__<source>.bin + .idx.npy
  data/v8/<part>/manifest_v8_<part>.json

Sources are prefixed with the part name because different fetches reuse names
(e.g. V6, V7 and V8 each have a different "code_python"). Same rules as V6 per document:
exact dedup, normalised-text dedup, MinHash near-dedup (not for the huge web/paper/enwiki
sources, which are deduplicated upstream), deterministic validation split, EOS after every
document. Dedup is within a part; parts never share a source.

Usage (from C:\\AI\\ZYRNEXA):
  python training/v8/prepare_dataset_v8.py --part v6 --raw-dirs data/v6/raw --tokenizer tokenizer/v8/tokenizer_v8_128k_g3.json
  [--sources a,b] [--workers 4]      Env ZX_DATA_DIR = output dir for this part.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "training" / "v6"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v8"))
from filters_v6 import MinHashLSH  # noqa: E402
from tokenizer_v8 import EOS_ID, ZyrnexaTokenizerV8, file_sha256  # noqa: E402

# Huge, already deduplicated upstream: exact + normalised dedup only (MinHash would not fit in RAM).
NO_MINHASH_PREFIX = ("enwiki", "simplewiki", "fineweb_edu", "pes2o", "openwebmath", "finemath", "fwedu4", "cosmo2")
# Curated security/docs sources get a bigger validation share and 2 passes (same as V6).
CURATED = {"mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma", "rfc_all",
           "python_docs", "nodejs_docs", "postgres", "cisa_kev", "ghsa", "nuclei", "codeql",
           "docs_rust_book", "docs_react", "docs_kotlin", "docs_go", "docs_mdn", "docs_supabase"}
_WS = re.compile(r"\s+")

_tok: ZyrnexaTokenizerV8 | None = None
_lsh: MinHashLSH | None = None


def val_per_mille(src: str) -> int:
    if src == "enwiki":
        return 5
    if src.startswith(("fineweb_edu", "finemath", "fwedu4", "cosmo2")):
        return 3
    if src in CURATED:
        return 50
    return 10


def weight(src: str) -> float:
    return 2.0 if src in CURATED else 1.0


def _init(tok_path: str) -> None:
    global _tok, _lsh
    _tok = ZyrnexaTokenizerV8.load(Path(tok_path))
    _lsh = MinHashLSH()


def _work(item: tuple[list[str], bool]):
    texts, want_sig = item
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        near = hashlib.sha256(_WS.sub(" ", t.lower()).strip().encode("utf-8")).digest()[:16]
        sig = _lsh.signature(t) if want_sig else None
        ids = np.asarray(_tok.encode(t) + [EOS_ID], dtype=np.uint32)
        out.append((h, near, sig, ids))
    return out


def iter_chunks(source_dir: Path, size: int = 64):
    buf: list[str] = []
    for part in sorted(source_dir.rglob("part-*.jsonl.gz")):
        with gzip.open(part, "rt", encoding="utf-8") as f:
            for line in f:
                buf.append(json.loads(line)["text"])
                if len(buf) >= size:
                    yield buf
                    buf = []
    if buf:
        yield buf


class Stream:
    """Append-only uint32 token file + document offsets."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.f = path.with_suffix(".bin").open("wb")
        self.offsets: list[int] = []
        self.n = 0

    def add(self, ids: np.ndarray) -> None:
        self.offsets.append(self.n)
        ids.tofile(self.f)
        self.n += int(ids.size)

    def close(self) -> dict:
        self.f.close()
        np.save(self.path.with_suffix(".idx.npy"), np.asarray(self.offsets, dtype=np.int64))
        return {"documents": len(self.offsets), "tokens": self.n,
                "bin_sha256": file_sha256(self.path.with_suffix(".bin"))}


def find_sources(raw_dirs: list[Path], wanted: list[str] | None) -> list[tuple[str, Path]]:
    """(source, dir) for every finished source in the raw dirs, curated first, then by size."""
    found: dict[str, Path] = {}
    for raw in raw_dirs:
        for d in sorted(p for p in raw.iterdir() if p.is_dir() and (p / "_done.json").exists()):
            if wanted is not None and d.name not in wanted:
                continue
            if d.name in found:
                raise SystemExit(f"source {d.name} is in two raw dirs of this part ({found[d.name]} and {d}); split the part")
            found[d.name] = d
    if wanted is not None:
        missing = [s for s in wanted if s not in found]
        if missing:
            print(f"WARNING: no finished raw data for {missing}", flush=True)

    def size(d: Path) -> int:
        return sum(p.stat().st_size for p in d.rglob("part-*.jsonl.gz"))

    # Earlier wins duplicates: small curated sources first, huge ones last.
    return sorted(found.items(), key=lambda kv: (kv[0] not in CURATED, size(kv[1]), kv[0]))


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare one part of the ZYRNEXA V8 dataset")
    ap.add_argument("--part", required=True, help="part name, prefixed to every source (e.g. v6, v8web-a)")
    ap.add_argument("--raw-dirs", required=True, help="comma list of raw dirs (each holds <source>/_done.json)")
    ap.add_argument("--sources", default="", help="comma list; default every finished source in the raw dirs")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    a = ap.parse_args()

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", a.part):
        raise SystemExit("--part must be lowercase letters, digits and dashes")
    out_root = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v8" / a.part))
    out = {"train": out_root / "train", "validation": out_root / "validation"}
    manifest_path = out_root / f"manifest_v8_{a.part}.json"

    tok = ZyrnexaTokenizerV8.load(Path(a.tokenizer))
    raw_dirs = [Path(p) for p in a.raw_dirs.split(",") if p]
    sources = find_sources(raw_dirs, a.sources.split(",") if a.sources else None)
    if not sources:
        raise SystemExit("no finished sources found")
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    print(f"part {a.part} | tokenizer {a.tokenizer} vocab {tok.vocab_size} | workers {a.workers} | "
          f"sources {[s for s, _ in sources]}", flush=True)

    seen_exact: set[bytes] = set()
    seen_near: set[bytes] = set()
    lsh = MinHashLSH()
    manifest = {"version": "ZYRNEXA_V8_DATASET", "part": a.part, "tokenizer_sha256": file_sha256(Path(a.tokenizer)),
                "tokenizer_pattern": tok.pattern, "dtype": "uint32", "eos_id": EOS_ID, "vocab_size": tok.vocab_size,
                "split_rule": "int(sha256(text)[:8],16) % 1000 < per_mille -> validation",
                "near_dedup": f"MinHash LSH 14x9, 5-gram words, Jaccard>=0.8 (not {', '.join(NO_MINHASH_PREFIX)})",
                "sources": {}}
    t_all = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
        for src, src_dir in sources:
            t0 = time.time()
            name = f"{a.part}__{src}"
            per_mille = val_per_mille(src)
            streams = {k: Stream(out[k] / name) for k in out}
            dup = {"exact": 0, "near_text": 0, "minhash": 0}
            want_sig = not src.startswith(NO_MINHASH_PREFIX)
            jobs = ((c, want_sig) for c in iter_chunks(src_dir))
            for results in pool.imap(_work, jobs, chunksize=4):
                for h, near, sig, ids in results:
                    if h in seen_exact:
                        dup["exact"] += 1
                        continue
                    if near in seen_near:
                        dup["near_text"] += 1
                        continue
                    if want_sig and lsh.is_duplicate_or_add(sig):
                        dup["minhash"] += 1
                        continue
                    seen_exact.add(h)
                    seen_near.add(near)
                    split = "validation" if int.from_bytes(h[:4], "big") % 1000 < per_mille else "train"
                    streams[split].add(ids)
            entry = {k: v.close() for k, v in streams.items()}
            entry.update({"source": src, "duplicates": dup, "validation_per_mille": per_mille, "weight": weight(src)})
            manifest["sources"][name] = entry
            manifest_path.write_text(json.dumps(manifest, indent=1))
            print(f"-> {name:<34} train {entry['train']['tokens']/1e6:9.2f}M tok {entry['train']['documents']:>9,} docs"
                  f" | val {entry['validation']['tokens']/1e6:7.2f}M | dups {dup} | {time.time()-t0:.0f}s", flush=True)
    for name in list(manifest["sources"]):
        e = manifest["sources"][name]
        if e["train"]["tokens"] == 0 or e["validation"]["tokens"] == 0:
            print(f"WARNING: {name} has an empty split, excluded from manifest", flush=True)
            del manifest["sources"][name]
    manifest["total_train_tokens"] = sum(e["train"]["tokens"] for e in manifest["sources"].values())
    manifest["total_validation_tokens"] = sum(e["validation"]["tokens"] for e in manifest["sources"].values())
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"\nTOTAL {a.part}: train {manifest['total_train_tokens']/1e6:,.1f}M tokens | val "
          f"{manifest['total_validation_tokens']/1e6:,.1f}M | {time.time()-t_all:.0f}s -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
