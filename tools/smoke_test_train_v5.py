"""
Pre-flight smoke test for training/v5/train_v5.py. RUN BEFORE EVERY KAGGLE PUSH.

  .venv\\Scripts\\python.exe tools\\smoke_test_train_v5.py          # single-process tests
  .venv\\Scripts\\python.exe tools\\smoke_test_train_v5.py --ddp    # also 2-process DDP (gloo, CPU)

Checks (tiny S preset on CPU, real data/v4):
  1. resume is exact: 60 straight steps == 30 steps + stop + resume to 60 (bitwise weights)
  2. resume refuses a mismatched model config
  3. repeat guard refuses a token budget that would overfit (the V5 failure)
  4. early stopping triggers and leaves best.pt
  5. (--ddp) 2-process DDP trains, stops, resumes and keeps both ranks in sync
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TRAIN = str(ROOT / "training" / "v5" / "train_v5.py")
TMP = ROOT / "checkpoints" / "_smoke"
BASE = ["--preset", "S", "--ctx", "128", "--batch", "4", "--grad-accum", "2", "--max-tokens", "61440",
        "--eval-every", "20", "--save-every", "20", "--eval-batches", "1", "--no-samples",
        "--device", "cpu", "--threads", "2", "--warmup", "10", "--patience", "0", "--lr", "1e-3"]
FAILS: list[str] = []


def run(args: list[str], expect_ok: bool = True, ddp: bool = False) -> str:
    env = dict(os.environ, USE_LIBUV="0", PYTHONIOENCODING="utf-8")
    if not ddp:
        p = subprocess.run([PY, TRAIN] + args, cwd=ROOT, capture_output=True, text=True, env=env,
                           encoding="utf-8", errors="replace")
        outp, code = p.stdout + p.stderr, p.returncode
    else:
        # Launch 2 ranks by hand (Windows torchrun lacks libuv); same env:// contract as torchrun on Kaggle.
        procs = []
        for r in range(2):
            e = dict(env, RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
            procs.append(subprocess.Popen([PY, TRAIN] + args, cwd=ROOT, env=e, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"))
        outs = [p.communicate(timeout=900)[0] for p in procs]
        outp, code = outs[0] + outs[1], max(p.returncode for p in procs)
    class _P: pass
    p = _P(); p.returncode = code
    if (p.returncode == 0) != expect_ok:
        print(outp[-3000:])
        raise SystemExit(f"Unexpected exit code {p.returncode} for: {' '.join(args)}")
    return outp


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def weights(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def max_diff(a: dict, b: dict) -> float:
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddp", action="store_true")
    args = ap.parse_args()
    shutil.rmtree(TMP, ignore_errors=True)

    print("1. Exact resume")
    run(BASE + ["--out", "checkpoints/_smoke/a"])
    run(BASE + ["--out", "checkpoints/_smoke/b", "--stop-after-step", "30"])
    mid = torch.load(TMP / "b" / "latest.pt", map_location="cpu", weights_only=True)["step"]
    check("stopped at step 30", mid == 30, f"(got {mid})")
    log_b = run(BASE + ["--out", "checkpoints/_smoke/b"])
    check("resume message", "Resumed from" in log_b and "at step 30" in log_b)
    d = max_diff(weights(TMP / "a" / "latest.pt"), weights(TMP / "b" / "latest.pt"))
    check("weights identical after resume", d == 0.0, f"(max |diff| = {d:.3e})")
    import json
    evs = [json.loads(l)["eval"]["mean_loss"] for l in (TMP / "a" / "train_log.jsonl").read_text().splitlines()
           if '"eval"' in l]
    check("val loss falls while training", len(evs) == 3 and evs[-1] < evs[0], f"({evs[0]:.3f} -> {evs[-1]:.3f})")

    print("2. Config mismatch refused")
    bad = run(["--preset", "M"] + BASE[2:] + ["--out", "checkpoints/_smoke/b"], expect_ok=False)
    check("mismatched preset rejected", "Resume failed: model config differs" in bad)

    print("3. Repeat guard")
    g = run(BASE[:8] + ["--max-tokens", "1000e6"] + BASE[10:] + ["--out", "checkpoints/_smoke/g"], expect_ok=False)
    check("1B-token budget on V4 data refused", "Refusing to train" in g)

    print("4. Early stopping")
    # lr 0 => val never improves after the first eval => stops after `patience` more evals
    e = run([x if x != "1e-3" else "0" for x in BASE[:-4]] + ["--patience", "2", "--lr", "0", "--warmup", "10",
                                                              "--out", "checkpoints/_smoke/e"])
    check("early stop fired", "Early stop" in e)
    check("best.pt exists", (TMP / "e" / "best.pt").exists())
    st = torch.load(TMP / "e" / "latest.pt", map_location="cpu", weights_only=True)["step"]
    check("stopped at step 60 = 3 evals x 20", st == 60, f"(step {st})")

    if args.ddp:
        print("5. DDP (2 processes, gloo)")
        run(BASE + ["--out", "checkpoints/_smoke/d", "--stop-after-step", "20", "--batch", "2"], ddp=True)
        log_d = run(BASE + ["--out", "checkpoints/_smoke/d", "--batch", "2"], ddp=True)
        check("DDP resumed", "Resumed from" in log_d and "at step 20" in log_d)
        check("DDP finished", "Training finished" in log_d)
        ev = [l for l in log_d.splitlines() if "EVAL step 60" in l]
        check("DDP eval ran", bool(ev), ev[0][:90] if ev else "")

    shutil.rmtree(TMP, ignore_errors=True)
    print("\nALL SMOKE TESTS PASSED" if not FAILS else f"\nFAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
