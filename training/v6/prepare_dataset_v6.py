"""
ZYRNEXA V6 - dataset preparation (streaming, multi-process).

Reads data/v6/raw/<source>/**/part-*.jsonl.gz and writes
  data/v6/train/<source>.bin + .idx.npy
  data/v6/validation/<source>.bin + .idx.npy
  data/v6/manifest_v6.json   (tokens, docs, dedup counts, sha256, sampling weight per source)

Per document, in fixed source order (earlier sources win duplicates):
  1. exact dedup        sha256(text) and sha256(lowercased, whitespace-collapsed text), all sources
  2. near dedup         MinHash LSH, 5-gram word shingles, Jaccard >= 0.8, across all sources
                        (enwiki is exact-dedup only: it is huge and already unique per article)
  3. split              int(sha256(text)[:8],16) % 1000 < per_mille -> validation (deterministic)
  4. tokenize           tokenizer v6, EOS after every document, uint16 stream + doc offsets

Workers compute signatures + tokens in parallel; the parent does the dedup
decisions in order, so the output is identical for any --workers value.

Usage (from C:\\AI\\ZYRNEXA):
  python training/v6/prepare_dataset_v6.py [--workers 4] [--only a,b]
Env ZX_DATA_DIR overrides the data root.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v6"))
from filters_v6 import MinHashLSH  # noqa: E402
from tokenizer_v6 import EOS_ID, TOKENIZER_PATH, ZyrnexaTokenizerV6, file_sha256  # noqa: E402

DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v6"))
RAW_DIR = DATA_DIR / "raw"
OUT = {"train": DATA_DIR / "train", "validation": DATA_DIR / "validation"}
MANIFEST = DATA_DIR / "manifest_v6.json"

# Earlier wins on duplicates: curated / small first, huge last.
ORDER = ["mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma", "nvd_cve",
         "rfc_all", "python_docs", "nodejs_docs", "postgres", "cpython_lib",
         "se_security", "se_unix", "se_serverfault", "se_dba",
         # V7 part 2: Stack Exchange sites V6 never used (absent from V6 raw, so V6 is unaffected)
         "se_devops", "se_reverseengineering", "se_networkengineering", "se_crypto", "se_cs",
         "se_softwareengineering", "se_codereview", "se_askubuntu", "se_superuser",
         "code_python", "code_javascript", "code_typescript", "code_c", "code_go", "code_sql", "code_shell",
         # V7 part 3: new languages
         "code_java", "code_c-sharp", "code_php", "code_cpp", "code_rust", "code_powershell", "code_kotlin",
         "code_swift", "code_dart", "code_r", "code_html", "code_css",
         "simplewiki", "enwiki"]
NO_MINHASH = {"enwiki"}
VAL_PER_MILLE = {"enwiki": 5, "simplewiki": 10, **{s: 50 for s in ["mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma", "rfc_all", "python_docs", "nodejs_docs", "postgres"]}}
DEFAULT_VAL_PER_MILLE = 10
# sampling weight = planned passes over the source (PLAN_V6: at most 2 for anything)
WEIGHT = {s: 2.0 for s in ["mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma",
                           "rfc_all", "python_docs", "nodejs_docs", "postgres"]}
DEFAULT_WEIGHT = 1.0
_WS = re.compile(r"\s+")

_tok: ZyrnexaTokenizerV6 | None = None
_lsh: MinHashLSH | None = None


def _init(tok_path: str) -> None:
    global _tok, _lsh
    _tok = ZyrnexaTokenizerV6.load(Path(tok_path))
    _lsh = MinHashLSH()


def _work(item: tuple[list[str], bool]):
    texts, want_sig = item
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        near = hashlib.sha256(_WS.sub(" ", t.lower()).strip().encode("utf-8")).digest()[:16]
        sig = _lsh.signature(t) if want_sig else None
        ids = np.asarray(_tok.encode(t) + [EOS_ID], dtype=np.uint16)
        out.append((h, near, sig, ids))
    return out


def iter_chunks(source: str, size: int = 64):
    buf: list[str] = []
    for part in sorted((RAW_DIR / source).rglob("part-*.jsonl.gz")):
        with gzip.open(part, "rt", encoding="utf-8") as f:
            for line in f:
                buf.append(json.loads(line)["text"])
                if len(buf) >= size:
                    yield buf
                    buf = []
    if buf:
        yield buf


class Stream:
    """Append-only uint16 token file + document offsets."""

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


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare ZYRNEXA V6 dataset")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--only", default="", help="comma list (testing); default all available")
    ap.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    a = ap.parse_args()

    tok = ZyrnexaTokenizerV6.load(Path(a.tokenizer))
    if tok.vocab_size > 65535:
        raise SystemExit("uint16 storage needs vocab <= 65535")
    wanted = a.only.split(",") if a.only else ORDER
    sources = [s for s in ORDER if s in wanted and (RAW_DIR / s / "_done.json").exists()]
    missing = [s for s in wanted if s not in sources]
    if missing:
        print(f"WARNING: no finished raw data for {missing}", flush=True)
    for d in OUT.values():
        d.mkdir(parents=True, exist_ok=True)
    print(f"tokenizer {a.tokenizer} vocab {tok.vocab_size} | workers {a.workers} | sources {len(sources)}", flush=True)

    seen_exact: set[bytes] = set()
    seen_near: set[bytes] = set()
    lsh = MinHashLSH()
    manifest = {"version": "ZYRNEXA_V6_DATASET", "tokenizer_sha256": file_sha256(Path(a.tokenizer)),
                "raw_manifest_sha256": file_sha256(RAW_DIR / "manifest_raw.json")
                if (RAW_DIR / "manifest_raw.json").exists() else "N/A",
                "dtype": "uint16", "eos_id": EOS_ID, "vocab_size": tok.vocab_size,
                "split_rule": "int(sha256(text)[:8],16) % 1000 < per_mille -> validation",
                "near_dedup": "MinHash LSH 14x9, 5-gram words, Jaccard>=0.8 (not enwiki)", "sources": {}}
    t_all = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
        for src in sources:
            t0 = time.time()
            per_mille = VAL_PER_MILLE.get(src, DEFAULT_VAL_PER_MILLE)
            streams = {k: Stream(OUT[k] / src) for k in OUT}
            dup = {"exact": 0, "near_text": 0, "minhash": 0}
            want_sig = src not in NO_MINHASH
            jobs = ((c, want_sig) for c in iter_chunks(src))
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
            entry.update({"duplicates": dup, "validation_per_mille": per_mille,
                          "weight": WEIGHT.get(src, DEFAULT_WEIGHT)})
            manifest["sources"][src] = entry
            MANIFEST.write_text(json.dumps(manifest, indent=1))
            print(f"-> {src:<16} train {entry['train']['tokens']/1e6:9.2f}M tok {entry['train']['documents']:>9,} docs"
                  f" | val {entry['validation']['tokens']/1e6:7.2f}M | dups {dup} | {time.time()-t0:.0f}s", flush=True)
    # sources with an empty split would break training; drop them from the manifest with a warning
    for src in list(manifest["sources"]):
        e = manifest["sources"][src]
        if e["train"]["tokens"] == 0 or e["validation"]["tokens"] == 0:
            print(f"WARNING: {src} has an empty split, excluded from manifest", flush=True)
            del manifest["sources"][src]
    manifest["total_train_tokens"] = sum(e["train"]["tokens"] for e in manifest["sources"].values())
    manifest["total_validation_tokens"] = sum(e["validation"]["tokens"] for e in manifest["sources"].values())
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"\nTOTAL train {manifest['total_train_tokens']/1e6:,.1f}M tokens | val "
          f"{manifest['total_validation_tokens']/1e6:,.1f}M | {time.time()-t_all:.0f}s -> {MANIFEST}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
