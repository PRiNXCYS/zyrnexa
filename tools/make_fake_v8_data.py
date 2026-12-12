"""Tiny V8-format dataset (same layout/manifest as prepare_dataset_v8.py) from local text, for trainer tests.
  python tools/make_fake_v8_data.py --out work/v8_fake --tokens 200000"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tokenizer" / "v8"))
from tokenizer_v8 import EOS_ID, ZyrnexaTokenizerV8

def docs(glob, limit_chars):
    n = 0
    for f in sorted(ROOT.glob(glob)):
        if ".venv" in f.parts or "work" in f.parts:
            continue
        t = f.read_text(encoding="utf-8", errors="ignore")
        if len(t) < 200:
            continue
        yield t[:20000]
        n += min(len(t), 20000)
        if n > limit_chars:
            return

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="work/v8_fake"); ap.add_argument("--tokens", type=int, default=200000)
a = ap.parse_args()
tok = ZyrnexaTokenizerV8.load(ROOT / "tokenizer/v8/tokenizer_v8_128k_g3.json")
plan = {"fakeA": [("prose", "docs/**/*.md", "md"), ("code_python", "training/**/*.py", "code_python")],
        "fakeB": [("tools", "tools/*.py", "code_python2"), ("notes", "**/*.txt", "txt")]}
for part, srcs in plan.items():
    root = Path(a.out) / part
    man = {"version": "ZYRNEXA_V8_DATASET", "part": part, "dtype": "uint32", "sources": {}}
    for name, glob, source in srcs:
        full = f"{part}__{name}"
        entry = {"source": source if source.startswith("code_") else source, "weight": 1.0}
        for i, d in enumerate(docs(glob, a.tokens * 4)):
            pass
        texts = list(docs(glob, a.tokens * 4))
        split = {"train": texts[2:], "validation": texts[:2]}
        for sp, ts in split.items():
            ids, offs = [], []
            for t in ts:
                offs.append(len(ids)); ids += tok.encode(t) + [EOS_ID]
            d = root / sp; d.mkdir(parents=True, exist_ok=True)
            np.asarray(ids, dtype=np.uint32).tofile(d / f"{full}.bin")
            np.save(d / f"{full}.idx.npy", np.asarray(offs, dtype=np.int64))
            entry[sp] = {"documents": len(offs), "tokens": len(ids)}
        man["sources"][full] = entry
        print(full, entry["train"], entry["validation"], flush=True)
    (root / f"manifest_v8_{part}.json").write_text(json.dumps(man, indent=1))
