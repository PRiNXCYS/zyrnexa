"""CPU-XLA check of the trainer's --mix-json (the self-improvement data mix), 8 virtual devices, tiny model.

python cputest_v8_mix.py --root <code root> --input <fake data root> --work <dir>
Checks: an all-ones mix trains bit-identically to no mix; a real mix is applied, logged with the right topic shares
and changes the batches; training under a mix evaluates, saves and self-checks; a bad mix file is refused.
Writes <work>/summary.json; exit 0 = every check passed.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    R, I, W = a.root, a.input, a.work
    TR = f"{R}/training/v8/train_v8_tpu.py"
    TOK = glob.glob(f"{I}/**/tokenizer_v8_128k_g3.json", recursive=True)[0]
    env = dict(os.environ, PJRT_DEVICE="CPU", CPU_NUM_DEVICES="8", PYTHONIOENCODING="utf-8")
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    summary: dict = {"runs": {}, "checks": {}}

    def check(name, ok, detail=""):
        summary["checks"][name] = {"ok": bool(ok), "detail": str(detail)[:500]}
        print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {str(detail)[:300]}", flush=True)

    def run(name, args):
        out, tmp = f"{W}/out_{name}", f"{W}/tmp_{name}"
        cmd = [sys.executable, "-W", "ignore", "-u", TR, "--data-roots", I, "--tokenizer", TOK, "--out", out,
               "--tmp-dir", tmp, "--preset", "tiny", "--ctx", "64", "--warmup", "5", "--val-windows", "8",
               "--seed", "7"] + args
        t = time.time()
        with open(f"{W}/{name}.log", "w") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        lp = f"{out}/train_log.jsonl"
        ev = [json.loads(line) for line in open(lp)] if os.path.exists(lp) else []
        summary["runs"][name] = {"rc": rc, "sec": round(time.time() - t),
                                 "events": [e for e in ev if e.get("event") in ("saved", "selfcheck_ok", "done")]}
        print(f"=== {name}: exit {rc} in {time.time() - t:.0f}s  ({' '.join(args)})", flush=True)
        if rc not in (0, 2):
            print(open(f"{W}/{name}.log", errors="replace").read()[-3000:], flush=True)
        return rc, ev

    rc, _ = run("prep", ["--batch", "8", "--grad-accum", "2", "--max-steps", "30"])
    ck = f"{W}/out_prep/latest.pt"
    check("prep checkpoint", rc == 0 and os.path.exists(ck))
    if not os.path.exists(ck):
        json.dump(summary, open(f"{W}/summary.json", "w"), indent=1)
        return 1
    rows = {}
    for mf in glob.glob(f"{I}/**/manifest_v8_*.json", recursive=True):
        for name, e in json.load(open(mf))["sources"].items():
            if e["train"]["tokens"] > 0:
                rows[name] = (e.get("source", name), e["train"]["tokens"], float(e.get("weight", 1.0)))
    topics = sorted({t for t, _, _ in rows.values()})
    print("topics in the fake data:", topics, flush=True)

    def dump(name, extra):
        run(name, ["--resume", ck, "--bench-steps", "6", "--batch", "8", "--grad-accum", "2",
                   "--gate-dump", f"{W}/{name}.json"] + extra)
        p = f"{W}/{name}.json"
        return json.load(open(p)) if os.path.exists(p) else {}

    ones = f"{W}/mix_ones.json"
    json.dump({"session": 0, "multipliers": {t: 1.0 for t in topics}}, open(ones, "w"))
    g0, g1 = dump("g_nomix", []), dump("g_ones", ["--mix-json", ones])
    check("all-ones mix trains bit-identically to no mix", g0.get("steps") and g0.get("steps") == g1.get("steps")
          and g0.get("grad_sq") == g1.get("grad_sq"))

    mult = {topics[0]: 3.0} if len(topics) == 1 else {topics[0]: 3.0, topics[1]: 0.4}
    mixp = f"{W}/mix.json"
    json.dump({"session": 99, "multipliers": mult}, open(mixp, "w"))
    gm = dump("g_mix", ["--mix-json", mixp])
    check("a real mix changes the batches", gm.get("steps") and gm.get("steps") != g0.get("steps"))

    rc, ev = run("mix_train", ["--resume", ck, "--batch", "8", "--grad-accum", "2", "--max-steps", "42",
                               "--eval-every", "4", "--save-every-min", "0", "--selfcheck-step", "3", "--mix-json", mixp])
    start = [e for e in ev if e.get("event") == "start"]
    logged = start[0].get("mix", {}) if start else {}
    check("the mix is applied and logged", logged.get("multipliers") == mult and logged.get("session_mix") == 99, logged)
    mass = {}
    for t, n, w in rows.values():
        mass[t] = mass.get(t, 0.0) + n * w * mult.get(t, 1.0)
    want = {t: m / sum(mass.values()) for t, m in mass.items()}
    got = logged.get("share_after", {})
    check("logged topic shares match the manifests x multipliers",
          got and all(abs(got.get(t, -1) - want[t]) < 2e-3 for t in want), {"want": want, "got": got})
    evals = [e for e in ev if e.get("event") == "eval"]
    check("training under a mix evaluates, saves and self-checks",
          rc == 0 and len(evals) >= 2 and any(e.get("event") == "saved" for e in ev)
          and any(e.get("event") == "selfcheck_ok" for e in ev) and all(np.isfinite(e["mean_loss"]) for e in evals),
          f"rc {rc}, {len(evals)} evals")

    badp = f"{W}/mix_bad.json"
    json.dump({"multipliers": {topics[0]: 0.0}}, open(badp, "w"))
    rc, _ = run("bad_mix", ["--resume", ck, "--bench-steps", "2", "--batch", "8", "--grad-accum", "2", "--mix-json", badp])
    check("a bad mix file is refused", rc not in (0, 2), f"rc {rc}")
    for big in glob.glob(f"{W}/**/*.pt", recursive=True):
        os.remove(big)
    ok = all(c["ok"] for c in summary["checks"].values())
    summary["all_pass"] = ok
    json.dump(summary, open(f"{W}/summary.json", "w"), indent=1, default=str)
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
