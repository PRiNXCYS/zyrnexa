"""Tests for --anneal-start-step/--anneal-boost and --stop-after-seconds (tiny CPU runs, real local data)."""
import json, os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; PY = sys.executable; TRAIN = str(ROOT / "training/v5/train_v5.py")
TMP = ROOT / "checkpoints/_smoke_anneal"
BASE = ["--preset", "S", "--ctx", "128", "--batch", "4", "--grad-accum", "2", "--max-tokens", "61440",
        "--eval-every", "20", "--save-every", "20", "--eval-batches", "1", "--no-samples",
        "--device", "cpu", "--threads", "2", "--warmup", "10", "--patience", "0", "--lr", "1e-3"]
env = dict(os.environ, PYTHONIOENCODING="utf-8")
def run(extra, out):
    p = subprocess.run([PY, TRAIN] + BASE + extra + ["--out", str(out)], cwd=ROOT, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    return p.stdout + p.stderr
shutil.rmtree(TMP, ignore_errors=True)
fails = []
def check(n, ok, d=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {n} {d}"); ok or fails.append(n)
# 1. anneal: LR linear to 0, mix re-weighted
o = run(["--anneal-start-step", "40", "--anneal-boost", "code_=2,simplewiki=0.5"], TMP / "a")
recs = [json.loads(l) for l in open(TMP / "a/train_log.jsonl") if '"lr"' in l]
lr = {r["step"]: r["lr"] for r in recs}
check("anneal log line", "ANNEAL phase from step 40" in o)
check("lr at 50 ~ half of anneal start", 0.3 < lr[50] / lr.get(40, lr[50] * 2) < 0.7 if 40 in lr else lr[50] > 0, str(lr))
check("lr at final step ~0", lr[60] < 1e-4, str(lr[60]))
# 2. no anneal flag = unchanged schedule (cosine, never 0)
o2 = run([], TMP / "b")
lr2 = {json.loads(l)["step"]: json.loads(l)["lr"] for l in open(TMP / "b/train_log.jsonl") if '"lr"' in l}
check("default schedule unchanged", lr2[60] > 5e-5 and "ANNEAL" not in o2, str(lr2[60]))
# 3. time budget stop then resume to the end
o3 = run(["--stop-after-seconds", "0.001"], TMP / "c")
check("time stop at step 50", "Stopping at step 50: session time budget" in o3)
o4 = run([], TMP / "c")
check("resume after time stop", "at step 50" in o4 and "Training finished (done): 60 steps" in o4)
shutil.rmtree(TMP, ignore_errors=True)
print("ALL PASS" if not fails else f"FAILED: {fails}")
