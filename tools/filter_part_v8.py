"""
Copy one V8 prep part without chosen training documents (the exact copies found by dedup_scan_v8.py --dup-out).

For every source of the part that has <dup-dir>/<source>.dupdocs.npy (ascending document indices into that source's
train .bin/.idx.npy), the train files are rewritten without those documents; every other file (validation, other
sources) is copied byte for byte. The manifest keeps the part name and source names, so a trainer reads the
filtered part exactly like the original; its train "documents", "tokens" and "bin_sha256" are updated and
"dedup_v2" records what was dropped. Validation never changes, so validation losses stay comparable.

  python tools/filter_part_v8.py --part-dir <dir with manifest_v8_<part>.json> --dup-dir <dupdocs dir> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK = 1 << 24      # tokens copied per write: bounded memory for multi-GB sources


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def filter_source(src_dir: Path, name: str, drop: np.ndarray, out_dir: Path) -> dict:
    toks = np.memmap(src_dir / f"{name}.bin", dtype=np.uint32, mode="r")
    off = np.load(src_dir / f"{name}.idx.npy").astype(np.int64)
    n = len(off)
    ends = np.append(off[1:], toks.size)
    drop = np.unique(drop.astype(np.int64))
    if drop.size and (drop[0] < 0 or drop[-1] >= n):
        raise ValueError(f"{name}: dup index out of range (docs {n}, max {int(drop[-1])})")
    keep = np.ones(n, dtype=bool)
    keep[drop] = False
    lens = ends - off
    new_off = np.concatenate([[0], np.cumsum(lens[keep])[:-1]]).astype(np.int64)
    with open(out_dir / f"{name}.bin", "wb") as f:
        # copy runs of kept documents: contiguous slices, at most CHUNK tokens per write
        i = 0
        while i < n:
            if not keep[i]:
                i += 1
                continue
            j = i
            while j < n and keep[j]:
                j += 1
            a, b = int(off[i]), int(ends[j - 1])
            for s in range(a, b, CHUNK):
                f.write(np.asarray(toks[s:min(b, s + CHUNK)]).tobytes())
            i = j
    np.save(out_dir / f"{name}.idx.npy", new_off.astype(np.load(src_dir / f"{name}.idx.npy", mmap_mode="r").dtype))
    kept_tok = int(lens[keep].sum())
    return {"documents": int(keep.sum()), "tokens": kept_tok, "dropped_documents": int(drop.size),
            "dropped_tokens": int(lens[~keep].sum())}


def filter_part(part_dir, dup_dir, out) -> dict:
    part_dir, dup_dir, out = Path(part_dir), Path(dup_dir), Path(out)
    mfs = sorted(part_dir.glob("manifest_v8_*.json"))
    if len(mfs) != 1:
        raise SystemExit(f"expected one manifest in {part_dir}, found {len(mfs)}")
    man = json.loads(mfs[0].read_text())
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "validation"):
        (out / sub).mkdir(exist_ok=True)
    for f in (part_dir / "validation").glob("*"):                      # validation: untouched
        shutil.copyfile(f, out / "validation" / f.name)
    summary = {}
    for name, e in man["sources"].items():
        dp = dup_dir / f"{name}.dupdocs.npy"
        tr = part_dir / "train"
        if dp.exists() and (tr / f"{name}.bin").exists():
            r = filter_source(tr, name, np.load(dp), out / "train")
            e["train"]["documents"], e["train"]["tokens"] = r["documents"], r["tokens"]
            e["train"]["bin_sha256"] = _sha(out / "train" / f"{name}.bin")
            e["dedup_v2"] = {"dropped_documents": r["dropped_documents"], "dropped_tokens": r["dropped_tokens"],
                             "rule": "exact copy of a document in data scanned earlier (dedup_scan_v8 --dup-out)"}
            summary[name] = e["dedup_v2"]
        else:
            for ext in (".bin", ".idx.npy"):
                if (tr / f"{name}{ext}").exists():
                    shutil.copyfile(tr / f"{name}{ext}", out / "train" / f"{name}{ext}")
    man["dedup_v2"] = {"sources_filtered": sorted(summary)}
    (out / mfs[0].name).write_text(json.dumps(man, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-dir", required=True)
    ap.add_argument("--dup-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    filter_part(a.part_dir, a.dup_dir, a.out)


if __name__ == "__main__":
    main()
