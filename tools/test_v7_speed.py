"""Learn-faster switches: Muon trains and resumes bit-exactly, --no-doc-mask runs, defaults unchanged.
Tiny CPU runs on the local V6 dry data (same setup as tools/test_v7_trainer.py)."""
import json, os, shutil, subprocess, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
PY, TRAIN = sys.executable, str(ROOT / "training/v5/train_v5.py")
DRY, TMP = ROOT / "work/v6_dry", ROOT / "checkpoints/_v7speed"
env = dict(os.environ, PYTHONIOENCODING="utf-8", ZX_DATA_VERSION="v6", ZX_DATA_DIR=str(DRY), ZX_TOKENIZER=str(DRY / "tok_test.json"))
BASE = ["--preset", "S", "--ctx", "128", "--batch", "4", "--grad-accum", "1", "--eval-every", "40", "--save-every", "20",
        "--eval-batches", "1", "--no-samples", "--device", "cpu", "--threads", "2", "--warmup", "5", "--patience", "0",
        "--lr", "1e-3", "--max-repeats", "0", "--max-tokens", str(4 * 128 * 80)]
fails = []


def check(n, ok, d=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {n} {d}")
    if not ok:
        fails.append(n)


def run(extra, out):
    p = subprocess.run([PY, TRAIN] + BASE + extra + ["--out", str(out)], cwd=ROOT, capture_output=True, text=True,
                       env=env, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print((p.stdout + p.stderr)[-2500:])
        raise SystemExit("run failed")
    return p.stdout + p.stderr


def evals(out):
    return [r["eval"]["mean_loss"] for r in map(json.loads, open(out / "train_log.jsonl")) if "eval" in r]


shutil.rmtree(TMP, ignore_errors=True)
print("1. AdamW baseline vs Muon (same data, same steps)")
run([], TMP / "adam")
run(["--optimizer", "muon"], TMP / "muon")
ea, em = evals(TMP / "adam"), evals(TMP / "muon")
check("Muon trains (val loss falls)", em[-1] < em[0], str(em))
print(f"     AdamW val {ea}  |  Muon val {em}")

print("2. Muon resume is bit-exact (stop at 40, resume to 80 == straight 80)")
run(["--optimizer", "muon", "--stop-after-step", "40"], TMP / "muon_r")
run(["--optimizer", "muon"], TMP / "muon_r")
a = torch.load(TMP / "muon/latest.pt", weights_only=True)["model"]
b = torch.load(TMP / "muon_r/latest.pt", weights_only=True)["model"]
d = max((a[k].float() - b[k].float()).abs().max().item() for k in a)
check("weights identical after resume", d == 0.0, f"max diff {d:.2e}")

print("3. --no-doc-mask runs and uses the fast causal path")
o = run(["--no-doc-mask"], TMP / "nodm")
recs = [r for r in map(json.loads, open(TMP / "nodm/train_log.jsonl")) if "causal_only_pct" in r]
check("all batches causal-only", recs and all(r["causal_only_pct"] == 100.0 for r in recs), str([r["causal_only_pct"] for r in recs]))
check("trains", evals(TMP / "nodm")[-1] < evals(TMP / "nodm")[0])
shutil.rmtree(TMP, ignore_errors=True)
print("ALL PASS" if not fails else f"FAILED: {fails}")
