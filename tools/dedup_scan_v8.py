"""
How much of V8's training data is repeated? Measures, per source and across sources:
  * exact duplicates: documents whose token sequence equals an earlier document's (all documents, hashed);
  * near duplicates: documents whose token 5-gram sets overlap >= --threshold (Jaccard, estimated with MinHash +
    LSH) with an earlier document. Uses each document's first --sig-tokens tokens, on up to --max-docs documents
    per source (a sample from across the source when it has more), so the near-dup share is an estimate.
Reads the prep parts (data/v8/<part>/train/<part>__<source>.bin + .idx.npy, uint32 tokens + document offsets).
Changes nothing: it only writes a report. Whether to clean the data is decided from the report.
--last P1,P2: sources whose name contains any Pi are scanned after all others (default: the high-quality parts), so a
copy between in-use data and new data is charged to the new data. Each source also gets "exact_dup_pairs": tokens of
its exact copies, by the source that had the document first. --dup-out DIR writes, for every --last source,
<source>.dupdocs.npy = indices (uint32, ascending) of its documents that are exact copies of an earlier document,
so a later prep or sampler can skip them. --exact-only skips the near-duplicate pass.

  python tools/dedup_scan_v8.py --roots <dir> [<dir> ...] --out dedup_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

M61 = np.uint64((1 << 61) - 1)


def sources_under(roots):
    out = []
    for r in roots:
        for mf in sorted(Path(r).rglob("manifest_v8_*.json")):
            m = json.loads(mf.read_text())
            for name, e in m["sources"].items():
                if e["train"]["tokens"] > 0:
                    out.append((name, mf.parent / "train"))
    return out


class MinHasher:
    def __init__(self, n_perm: int, seed: int = 1234):
        rng = np.random.default_rng(seed)
        self.a = (rng.integers(1, 1 << 61, n_perm, dtype=np.uint64) | np.uint64(1))
        self.b = rng.integers(0, 1 << 61, n_perm, dtype=np.uint64)

    def signature(self, toks: np.ndarray, k: int = 5) -> np.ndarray | None:
        if toks.size < k + 1:
            return None
        t = toks.astype(np.uint64)
        sh = t[:-k + 1 or None].copy()
        for i in range(1, k):                                   # 5-gram -> one 64-bit value
            sh = sh * np.uint64(0x9E3779B97F4A7C15) ^ t[i:t.size - k + 1 + i]
        sh = np.unique(sh)
        with np.errstate(over="ignore"):
            hv = (self.a[:, None] * sh[None, :] + self.b[:, None]) & M61
        return hv.min(axis=1).astype(np.uint32)                  # 32 bits per permutation is enough to compare


HQ_PREFIXES = "finemath4_,fwedu4_,cosmo2_"


def scan(roots, out, threshold=0.8, n_perm=64, bands=16, max_docs=200_000, sig_tokens=1024, seed=0,
         last=(), exact_only=False, dup_out=None):
    t0 = time.time()
    rows = n_perm // bands
    mh = MinHasher(n_perm)
    rng = np.random.default_rng(seed)
    exact_seen: dict[bytes, str] = {}
    lsh = [defaultdict(list) for _ in range(bands)]
    sigs: list[np.ndarray] = []
    owners: list[tuple[str, int]] = []
    report = {"threshold": threshold, "n_perm": n_perm, "bands": bands, "max_docs": max_docs, "sig_tokens": sig_tokens,
              "sources": {}}
    srcs = sources_under(roots)
    srcs = sorted(srcs, key=lambda x: any(p in x[0] for p in last))      # stable: in-use data first, --last after
    report["order"] = [n for n, _ in srcs]
    if dup_out:
        Path(dup_out).mkdir(parents=True, exist_ok=True)
    for name, d in srcs:
        is_last = any(p in name for p in last)
        pairs: dict[str, int] = defaultdict(int)
        dup_idx: list[int] = []
        toks = np.memmap(d / f"{name}.bin", dtype=np.uint32, mode="r")
        off = np.load(d / f"{name}.idx.npy")
        ends = np.append(off[1:], toks.size)
        n_docs = len(off)
        ex_docs = ex_tok = 0
        ex_cross = 0
        for i in range(n_docs):                                   # exact: every document
            h = hashlib.blake2b(toks[off[i]:ends[i]].tobytes(), digest_size=12).digest()
            prev = exact_seen.get(h)
            if prev is None:
                exact_seen[h] = name
            else:
                ex_docs += 1
                ex_tok += int(ends[i] - off[i])
                ex_cross += prev != name
                pairs[prev] += int(ends[i] - off[i])
                if is_last:
                    dup_idx.append(i)
        if dup_out and is_last:
            np.save(Path(dup_out) / f"{name}.dupdocs.npy", np.asarray(dup_idx, dtype=np.uint32))
        pick = np.arange(n_docs) if n_docs <= max_docs else np.sort(rng.choice(n_docs, max_docs, replace=False))
        if exact_only:
            pick = pick[:0]
        nd_docs = nd_tok = nd_cross = 0
        lens = (ends - off)[pick]
        for j, i in enumerate(pick):
            s = mh.signature(np.asarray(toks[off[i]:min(ends[i], off[i] + sig_tokens)]))
            if s is None:
                continue
            cands = set()
            keys = [s[b * rows:(b + 1) * rows].tobytes() for b in range(bands)]
            for b, key in enumerate(keys):
                cands.update(lsh[b].get(key, ()))
            dup_of = None
            for c in cands:
                if float((sigs[c] == s).mean()) >= threshold:
                    dup_of = c
                    break
            if dup_of is not None:
                nd_docs += 1
                nd_tok += int(lens[j])
                nd_cross += owners[dup_of][0] != name
                continue                                          # a duplicate is not stored: clusters stay small
            idx = len(sigs)
            sigs.append(s)
            owners.append((name, int(i)))
            for b, key in enumerate(keys):
                lsh[b][key].append(idx)
        frac = len(pick) / max(1, n_docs)
        rec = {"docs": int(n_docs), "tokens": int(toks.size),
               "exact_dup_docs": ex_docs, "exact_dup_tokens": ex_tok, "exact_dup_token_share": round(ex_tok / max(1, toks.size), 4),
               "exact_dup_from_other_sources": ex_cross,
               "near_scanned_docs": int(len(pick)), "near_dup_docs": nd_docs,
               "near_dup_token_share_est": round(nd_tok / max(1, int(lens.sum())), 4), "near_dup_from_other_sources": nd_cross,
               "sampled": frac < 1, "last": is_last,
               "exact_dup_pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1]))}
        report["sources"][name] = rec
        print(name, json.dumps(rec), f"{time.time() - t0:.0f}s", flush=True)
        Path(out).write_text(json.dumps(report, indent=1))
    tot = sum(r["tokens"] for r in report["sources"].values())
    report["total_tokens"] = tot
    report["exact_dup_token_share"] = round(sum(r["exact_dup_tokens"] for r in report["sources"].values()) / max(1, tot), 4)
    report["near_dup_token_share_est"] = round(sum(r["near_dup_token_share_est"] * r["tokens"] for r in report["sources"].values()) / max(1, tot), 4)
    report["minutes"] = round((time.time() - t0) / 60, 1)
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("total_tokens", "exact_dup_token_share", "near_dup_token_share_est", "minutes")}))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--max-docs", type=int, default=200_000)
    ap.add_argument("--sig-tokens", type=int, default=1024)
    ap.add_argument("--last", default=HQ_PREFIXES, help="comma list of name parts scanned last ('' = file order)")
    ap.add_argument("--exact-only", action="store_true")
    ap.add_argument("--dup-out", default="")
    a = ap.parse_args()
    scan(a.roots, a.out, a.threshold, max_docs=a.max_docs, sig_tokens=a.sig_tokens,
         last=tuple(x for x in a.last.split(",") if x), exact_only=a.exact_only, dup_out=a.dup_out or None)


if __name__ == "__main__":
    main()
