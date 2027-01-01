"""
--avg-last on CPU XLA (8 virtual devices), tiny model: the averaged copy must leave training untouched.
  A: plain run from a checkpoint;  B: the same run + --avg-last 3.
Checks: both exit 0; B's logged losses equal A's exactly; both latest.pt hold identical weights; B wrote avg.pt from
3 saves and its arithmetic checks out (probe sums); B logged an avg_eval with finite losses; avg.pt loads.

  python training/v8/cputest_v8_avg.py --root <code root> --input <input tree with data parts + tokenizer> --work <dir>
Runs on a Kaggle CPU notebook via tools/build_kaggle_v8_cputest.py --test training/v8/cputest_v8_avg.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--skip-runner", action="store_true")       # accepted for the builder's common command line
    a = ap.parse_args()
    R, I, W = a.root, a.input, a.work
    TR = f"{R}/training/v8/train_v8_tpu.py"
    TOK = glob.glob(f"{I}/**/tokenizer_v8_128k_g3.json", recursive=True)[0]
    env = dict(os.environ, PJRT_DEVICE="CPU", CPU_NUM_DEVICES="8", PYTHONIOENCODING="utf-8")
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    summary: dict = {"checks": {}}

    def check(name, ok, detail=""):
        summary["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)

    def run(name, args):
        out = f"{W}/out_{name}"
        cmd = [sys.executable, "-W", "ignore", "-u", TR, "--data-roots", I, "--tokenizer", TOK, "--out", out,
               "--tmp-dir", f"{W}/tmp_{name}", "--preset", "tiny", "--ctx", "64", "--warmup", "5", "--val-windows", "8",
               "--seed", "7"] + args
        t = time.time()
        with open(f"{W}/{name}.log", "w") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        lp = f"{out}/train_log.jsonl"
        ev = [json.loads(line) for line in open(lp)] if os.path.exists(lp) else []
        print(f"=== {name}: exit {rc} in {time.time() - t:.0f}s", flush=True)
        if rc != 0:
            print(open(f"{W}/{name}.log", errors="replace").read()[-4000:], flush=True)
        return rc, ev, out

    rc, _, out = run("prep", ["--batch", "8", "--grad-accum", "2", "--max-steps", "30"])
    ck = f"{out}/latest.pt"
    check("prep checkpoint", rc == 0 and os.path.exists(ck))
    if not os.path.exists(ck):
        json.dump(summary, open(f"{W}/summary.json", "w"), indent=1)
        return 1
    common = ["--resume", ck, "--batch", "8", "--grad-accum", "2", "--max-steps", "70", "--eval-every", "10",
              "--log-every", "1", "--save-every-min", "0.05"]
    rca, eva, outa = run("plain", common)
    rcb, evb, outb = run("avg", common + ["--avg-last", "3"])
    check("both runs exit 0", rca == 0 and rcb == 0, f"{rca} {rcb}")
    la = [(e["step"], e.get("ce"), e.get("mtp"), e.get("gnorm")) for e in eva if "ce" in e and "event" not in e]
    lb = [(e["step"], e.get("ce"), e.get("mtp"), e.get("gnorm")) for e in evb if "ce" in e and "event" not in e]
    check("training logs identical", la == lb and len(la) >= 30, f"{len(la)} vs {len(lb)} logged steps")
    try:
        ma = torch.load(f"{outa}/latest.pt", map_location="cpu", weights_only=True)["model"]
        mb = torch.load(f"{outb}/latest.pt", map_location="cpu", weights_only=True)["model"]
        same = set(ma) == set(mb) and all(torch.equal(ma[k], mb[k]) for k in ma)
    except Exception as e:  # noqa: BLE001
        same = False
        print("latest.pt compare failed:", e, flush=True)
    check("latest.pt weights identical", same)
    sv = [e for e in evb if e.get("event") == "avg_saved"]
    if sv:
        s0 = sv[-1]
        mean = sum(s0["probe_sums"]) / len(s0["probe_sums"])
        err = abs(mean - s0["probe_avg_sum"]) / max(1e-9, abs(mean))
        check("avg.pt from 3 saves", len(s0["steps"]) == 3 and os.path.exists(f"{outb}/avg.pt"), f"steps {s0['steps']}")
        check("average arithmetic", err < 1e-5, f"rel err {err:.2e}")
        check("saves differ (a real average)", len(set(s0["probe_sums"])) == len(s0["probe_sums"]))
    else:
        check("avg.pt from 3 saves", False, "no avg_saved event")
    ae = [e for e in evb if e.get("event") == "avg_eval"]
    check("avg_eval logged, finite", bool(ae) and all(math.isfinite(v) for v in (ae[-1]["final_mean"], ae[-1]["avg_mean"])),
          json.dumps(ae[-1])[:300] if ae else "none")
    try:
        av = torch.load(f"{outb}/avg.pt", map_location="cpu", weights_only=True)
        check("avg.pt loads, same keys as latest.pt", set(av["model"]) == set(mb), f"{len(av['model'])} tensors")
    except Exception as e:  # noqa: BLE001
        check("avg.pt loads, same keys as latest.pt", False, str(e)[:200])
    check("plain run wrote no avg.pt", not os.path.exists(f"{outa}/avg.pt"))
    summary["ok"] = all(c["ok"] for c in summary["checks"].values())
    json.dump(summary, open(f"{W}/summary.json", "w"), indent=1)
    print("ALL PASSED" if summary["ok"] else "SOME FAILED", flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
