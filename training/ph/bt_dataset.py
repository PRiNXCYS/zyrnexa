"""Back-translation, step 4 of 4: tokenize the filtered pairs into part ph3 and stage its Kaggle dataset.

  1. prepare_ph.py --part ph3 --raw-dirs <raw> --sources bt_en2ph,bt_ph2en   (ZX_DATA_DIR=<prep>; skipped with --no-prep)
  2. checks: the tokenizer file is byte-identical to the one part ph2 was made with (manifest tokenizer_sha256); both
     sources have train AND validation tokens; no source name is also in ph2; manifest weights = prepare_ph.WEIGHTS
     (--reweight rewrites them from prepare_ph.WEIGHTS without tokenizing again)
  3. prints every source's share of what training samples (train tokens x weight), ph2 + ph3 together
  4. stages <stage>: manifest_v8_ph3.json + train/ + validation/ + ATTRIBUTION.md + dataset-metadata.json (private),
     no tokenizer and no test set (those stay only in zyrnexa-ph-data-v2, so the notebook finds exactly one of each)
Run: .venv/Scripts/python training/ph/bt_dataset.py --ph2-manifest D:/zx_ph_dataset_v2/manifest_v8_ph2.json \
       --tokenizer D:/zx_ph_dataset_v2/tokenizer_ph_32k.json --prep D:/zx_ph_bt/prep_ph3 --stage D:/zx_ph_dataset_bt1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import prepare_ph  # noqa: E402

PART = "ph3"
SOURCES = ("bt_en2ph", "bt_ph2en")
ATTRIBUTION = """# Attribution: part ph3 of the PH translator data (tagged back-translation)

Real side of every pair: Wikipedia (CC BY-SA 4.0): English and the Philippine language editions listed in
data/ph/inventory.csv, sentence groups picked by training/ph/bt_pool.py.
Synthetic side: machine translations made by ZYRNEXA's own PH translator (session {session}), filtered by
training/ph/bt_filter.py. Shared under the same licence (CC BY-SA 4.0).
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shares(manifests: list[dict]) -> dict[str, float]:
    w = {n: e["train"]["tokens"] * float(e.get("weight", 1.0)) for m in manifests for n, e in m["sources"].items()
         if e["train"]["tokens"] > 0}
    tot = sum(w.values())
    return {n: round(100 * v / tot, 2) for n, v in sorted(w.items(), key=lambda x: -x[1])}


def suggest_weight(others: list[dict], ph3: dict, target: float) -> float | None:
    """The one BT weight that makes ph3 `target` of the sampled tokens (train tokens x weight)."""
    other = sum(e["train"]["tokens"] * float(e.get("weight", 1.0)) for m in others for e in m["sources"].values())
    bt = sum(ph3["sources"][f"{PART}__{s}"]["train"]["tokens"] for s in SOURCES if f"{PART}__{s}" in ph3["sources"])
    return round(target * other / ((1 - target) * bt), 2) if bt else None


def check(ph2: dict, ph3: dict, tok_sha: str) -> list[str]:
    errs = []
    if ph3.get("tokenizer_sha256") != ph2.get("tokenizer_sha256"):
        errs.append(f"tokenizer differs from ph2's: {ph3.get('tokenizer_sha256')} vs {ph2.get('tokenizer_sha256')}")
    if tok_sha != ph2.get("tokenizer_sha256"):
        errs.append("the --tokenizer file is not the one ph2 was made with")
    if ph3.get("dtype") != "uint32" or ph3.get("vocab_size") != ph2.get("vocab_size"):
        errs.append("dtype or vocab_size differs from ph2")
    for s in SOURCES:
        e = ph3["sources"].get(f"{PART}__{s}")
        if e is None:
            errs.append(f"missing source {s}")
            continue
        if e["train"]["tokens"] <= 0 or e["validation"]["tokens"] <= 0:
            errs.append(f"{s}: needs train and validation tokens, has {e['train']['tokens']}/{e['validation']['tokens']}")
        if float(e.get("weight", 1.0)) != prepare_ph.weight(s):
            errs.append(f"{s}: manifest weight {e.get('weight')} != prepare_ph.WEIGHTS {prepare_ph.weight(s)} (use --reweight)")
    both = set(ph2["sources"]) & set(ph3["sources"])
    if both:
        errs.append(f"source names in both parts: {sorted(both)}")
    return errs


def stage(prep: Path, out: Path, user: str, slug: str, session: int) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(prep / f"manifest_v8_{PART}.json", out)
    for split in ("train", "validation"):
        shutil.copytree(prep / split, out / split)
    (out / "ATTRIBUTION.md").write_text(ATTRIBUTION.format(session=session), encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": f"{user}/{slug}",
                                                           "licenses": [{"name": "CC-BY-SA-4.0"}]}), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ph2-manifest", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--raw", default=str(ROOT / "data" / "ph" / "raw"))
    ap.add_argument("--prep", required=True, help="ZX_DATA_DIR for part ph3")
    ap.add_argument("--stage", required=True, help="Kaggle dataset folder to (re)create")
    ap.add_argument("--user", default="princeajcuyos")
    ap.add_argument("--slug", default="zyrnexa-ph-data-bt1")
    ap.add_argument("--session", type=int, default=5, help="PH session whose checkpoint made the translations")
    ap.add_argument("--no-prep", action="store_true")
    ap.add_argument("--reweight", action="store_true", help="set ph3 manifest weights from prepare_ph.WEIGHTS")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--target-share", type=float, default=0.22, help="only for the printed suggested weight")
    a = ap.parse_args()
    prep = Path(a.prep)
    if not a.no_prep:
        env = dict(os.environ, ZX_DATA_DIR=str(prep), PYTHONIOENCODING="utf-8")
        cmd = [sys.executable, "-u", str(HERE / "prepare_ph.py"), "--part", PART, "--raw-dirs", a.raw,
               "--sources", ",".join(SOURCES), "--tokenizer", a.tokenizer, "--workers", str(a.workers)]
        print("RUN:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
    mpath = prep / f"manifest_v8_{PART}.json"
    ph3 = json.loads(mpath.read_text())
    if a.reweight:
        for s in SOURCES:
            ph3["sources"][f"{PART}__{s}"]["weight"] = prepare_ph.weight(s)
        mpath.write_text(json.dumps(ph3, indent=1))
    ph2 = json.loads(Path(a.ph2_manifest).read_text())
    errs = check(ph2, ph3, sha256(Path(a.tokenizer)))
    print(json.dumps({"ph3_train_tokens": ph3["total_train_tokens"], "ph3_val_tokens": ph3["total_validation_tokens"],
                      "share_percent": shares([ph2, ph3]),
                      "bt_weights_now": {s: prepare_ph.weight(s) for s in SOURCES},
                      f"bt_weight_for_{a.target_share:.0%}_share": suggest_weight([ph2], ph3, a.target_share)}, indent=1))
    if errs:
        print("CHECKS FAILED:\n  " + "\n  ".join(errs), flush=True)
        return 2
    stage(prep, Path(a.stage), a.user, a.slug, a.session)
    print(f"staged {a.stage} (all checks passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
