"""V7 trainer features on tiny CPU runs with the local V6 dry-run data:
grow -> --init-from, --extra-data-dirs, --schedule wsd, --ctx-switch-step, anneal, and V6 defaults unchanged."""
import json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TRAIN = str(ROOT / "training/v5/train_v5.py")
DRY = ROOT / "work/v6_dry"
TMP = ROOT / "checkpoints/_v7test"
EXTRA = TMP / "v7x"
env = dict(os.environ, PYTHONIOENCODING="utf-8", ZX_DATA_VERSION="v6", ZX_DATA_DIR=str(DRY), ZX_TOKENIZER=str(DRY / "tok_test.json"))
BASE = ["--preset", "S", "--ctx", "128", "--batch", "4", "--grad-accum", "1", "--eval-every", "10", "--save-every", "10",
        "--eval-batches", "1", "--no-samples", "--device", "cpu", "--threads", "2", "--warmup", "4", "--patience", "0",
        "--lr", "1e-3", "--max-repeats", "0"]
fails = []


def check(n, ok, d=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {n} {d}")
    if not ok:
        fails.append(n)


def run(extra):
    p = subprocess.run([PY, TRAIN] + BASE + extra, cwd=ROOT, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print((p.stdout + p.stderr)[-2500:])
        raise SystemExit("run failed")
    return p.stdout + p.stderr


def lrs(out_dir):
    return {r["step"]: r["lr"] for r in map(json.loads, open(out_dir / "train_log.jsonl")) if "lr" in r}


shutil.rmtree(TMP, ignore_errors=True)
# an "extra" prepared dir: two sources copied from the dry run
for sp in ("train", "validation"):
    (EXTRA / sp).mkdir(parents=True)
    for n in ("capec", "code_sql"):
        for ext in (".bin", ".idx.npy"):
            shutil.copy2(DRY / sp / f"{n}{ext}", EXTRA / sp / f"{n}{ext}")
m = json.load(open(DRY / "manifest_v6.json"))
m["sources"] = {k: v for k, v in m["sources"].items() if k in ("capec", "code_sql")}
json.dump(m, open(EXTRA / "manifest_v6.json", "w"))

print("1. V6 defaults unchanged (cosine, 4 layers)")
o = run(["--max-tokens", str(4 * 128 * 20), "--out", str(TMP / "a")])
check("V6-style run finishes", "Training finished (done): 20 steps" in o)
check("cosine LR decays", lrs(TMP / "a")[20] < 1e-3 * 0.5, str(lrs(TMP / "a")))

print("2. grow 4 -> 8 layers, start a new run from it with V7 features")
subprocess.run([PY, "tools/grow_model.py", "--src", str(TMP / "a/best.pt"), "--out", str(TMP / "grown.pt")], cwd=ROOT, check=True, env=env)
o = run(["--n-layers", "8", "--init-from", str(TMP / "grown.pt"), "--extra-data-dirs", str(EXTRA), "--schedule", "wsd",
         "--ctx-switch-step", "50", "--ctx2", "256", "--anneal-start-step", "100", "--anneal-boost", "code_=1.5",
         "--max-tokens", str(4 * 128 * 120), "--out", str(TMP / "b")])
check("initialised from grown weights", "Initialised from" in o and "new run from step 0" in o)
check("extra data dir joined", "extra data dir" in o and "capec@v7x" in o)
check("context switch at step 50", "CONTEXT switch at step 50: windows of 256 tokens, micro-batch 2" in o)
check("anneal at step 100", "ANNEAL phase from step 100" in o)
L = lrs(TMP / "b")
check("WSD: constant LR in the stable phase", abs(L[50] - 1e-3) < 1e-9 and abs(L[100] - 1e-3) < 1e-9, str(L))
check("WSD: decays to ~0 at the end", L[120] < 1e-4, str(L[120]))
check("run finishes", "Training finished (done): 120 steps" in o)

print("3. init-from refuses a mismatched preset")
p = subprocess.run([PY, TRAIN] + BASE + ["--init-from", str(TMP / "grown.pt"), "--max-tokens", "5120", "--out", str(TMP / "c")],
                   cwd=ROOT, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
check("4-layer run rejects 8-layer weights", p.returncode != 0 and "model config differs" in (p.stdout + p.stderr))

print("4. resume of a V7-style run (latest.pt wins over --init-from)")
o = run(["--n-layers", "8", "--init-from", str(TMP / "grown.pt"), "--extra-data-dirs", str(EXTRA), "--schedule", "wsd",
         "--max-tokens", str(4 * 128 * 140), "--out", str(TMP / "b")])
check("resumed, not re-initialised", "Resumed from" in o and "Initialised from" not in o)
shutil.rmtree(TMP, ignore_errors=True)
print("ALL PASS" if not fails else f"FAILED: {fails}")
