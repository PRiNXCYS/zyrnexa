"""
V8 speed paths on CPU XLA (8 virtual devices), end to end:
  1. every fast setting vs the s1-s9 path from the same checkpoint (tools/v8_gate.py decides),
     plus two controls: the same setting twice must match exactly, and a run on DIFFERENT data must FAIL the gate;
  2. bench mode + the persistent compile cache;
  3. --save-local: selfcheck on the local file, final save to --out, resume picks the newest, NaN exit promotes;
  4. a full dry run of the speed-phase runner (tools/build_kaggle_v8_tpu_runner.py --speed), one rung forced to OOM;
  5. (2027-01-02) the runner with a JAX setting ranked first: embedding-gradient tests (torch + JAX), the gate with
     their evidence, then training with the JAX trainer to the end (jax 0.6.2 on 8 virtual CPU devices).

  python training/v8/cputest_v8_fast.py --root <code root> --input <input tree with data parts + tokenizer> --work <dir>

Runs on a Kaggle CPU notebook (no GPU/TPU quota) via tools/build_kaggle_v8_cputest.py, or locally in WSL.
Writes <work>/summary.json; exit 0 = every check passed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--skip-runner", action="store_true")
    ap.add_argument("--skip-jax-runner", action="store_true")
    a = ap.parse_args()
    R, I, W = a.root, a.input, a.work
    TR, GATE = f"{R}/training/v8/train_v8_tpu.py", f"{R}/tools/v8_gate.py"
    TOK = glob.glob(f"{I}/**/tokenizer_v8_128k_g3.json", recursive=True)[0]
    env = dict(os.environ, PJRT_DEVICE="CPU", CPU_NUM_DEVICES="8", PYTHONIOENCODING="utf-8")
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    summary: dict = {"runs": {}, "gates": {}, "checks": {}}
    t_all = time.time()

    def check(name, ok, detail=""):
        summary["checks"][name] = {"ok": bool(ok), "detail": detail}
        print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)

    def run(name, args, env_=None, out=None, tmp=None):
        out, tmp = out or f"{W}/out_{name}", tmp or f"{W}/tmp_{name}"
        cmd = [sys.executable, "-W", "ignore", "-u", TR, "--data-roots", I, "--tokenizer", TOK, "--out", out,
               "--tmp-dir", tmp, "--preset", "tiny", "--ctx", "64", "--warmup", "5", "--val-windows", "8",
               "--seed", "7"] + args
        t = time.time()
        with open(f"{W}/{name}.log", "w") as f:
            rc = subprocess.run(cmd, env=env_ or env, stdout=f, stderr=subprocess.STDOUT).returncode
        lp = f"{out}/train_log.jsonl"
        ev = [json.loads(line) for line in open(lp)] if os.path.exists(lp) else []
        keep = [e for e in ev if e.get("event") in ("bench", "saved", "selfcheck_ok", "promoted", "done", "nan", "oom",
                                                     "save_failed")]
        summary["runs"][name] = {"rc": rc, "sec": round(time.time() - t), "events": keep}
        print(f"=== {name}: exit {rc} in {time.time() - t:.0f}s  ({' '.join(args)})", flush=True)
        for e in keep:
            print("   ", json.dumps(e)[:300], flush=True)
        if rc not in (0, 2):
            print(open(f"{W}/{name}.log", errors="replace").read()[-4000:], flush=True)
        return rc, ev

    def gate(base, cand):
        rep = f"{W}/gate_{cand}.json"
        r = subprocess.run([sys.executable, GATE, f"{W}/g_{base}.json", f"{W}/g_{cand}.json", "--report", rep],
                           capture_output=True, text=True)
        print(f"gate {cand} vs {base}: {r.stdout.strip()}", flush=True)
        summary["gates"][cand] = json.load(open(rep)) if os.path.exists(rep) else {"pass": False, "fails": [r.stderr[-500:]]}
        return r.returncode

    # ---- 0. a real tiny checkpoint to start every comparison from (like the gate does on the TPU)
    rc, _ = run("prep", ["--batch", "8", "--grad-accum", "2", "--max-steps", "30"])
    ck = f"{W}/out_prep/latest.pt"
    check("prep checkpoint", rc == 0 and os.path.exists(ck))
    if not os.path.exists(ck):
        json.dump(summary, open(f"{W}/summary.json", "w"), indent=1)
        return 1

    # ---- 1. every fast setting vs the s1-s9 path, same checkpoint, same data. The gate runs start from a checkpoint
    # trained past the uniform guess (ce 11.3 at step 30 = ln 128k: every batch scores alike there, so the negative
    # control below would prove nothing); the other tests keep the step-30 checkpoint.
    rc, _ = run("prep_g", ["--batch", "8", "--grad-accum", "2", "--max-steps", "150", "--lr", "1.5e-3", "--resume", ck])
    ckg = f"{W}/out_prep_g/latest.pt"
    check("gate checkpoint trained past uniform", rc == 0 and os.path.exists(ckg))
    G = ["--resume", ckg if os.path.exists(ckg) else ck, "--bench-steps", "6"]
    cfgs = {
        "base": ["--batch", "8", "--grad-accum", "2"],
        "base2": ["--batch", "8", "--grad-accum", "2"],
        "host": ["--batch", "8", "--grad-accum", "2", "--prefetch", "4", "--fuse-opt"],
        "fused": ["--batch", "8", "--grad-accum", "2", "--loss", "fused", "--loss-chunk", "16"],
        "groups": ["--batch", "16", "--grad-accum", "1", "--draw", "8"],
        "remat1": ["--batch", "8", "--grad-accum", "2", "--remat-layers", "1"],
        "fast": ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--remat-layers", "1",
                 "--prefetch", "4", "--fuse-opt", "--xla-cache", f"{W}/cache_g"],
        "embcols": ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--emb-shard", "cols",
                    "--prefetch", "4", "--fuse-opt"],
        # scan over layers: tiny's window is 16, so only at ctx 16 is every block the same maths (scan refuses
        # otherwise); its own base at ctx 16, same checkpoint (the weights do not depend on ctx)
        "base16": ["--batch", "8", "--grad-accum", "2", "--ctx", "16"],
        "scan_mincut": ["--batch", "8", "--grad-accum", "2", "--ctx", "16", "--scan-layers", "mincut"],
        "scan_save": ["--batch", "8", "--grad-accum", "2", "--ctx", "16", "--scan-layers", "save"],
        "scan_fast": ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--loss-chunk", "16",
                      "--ctx", "16", "--scan-layers", "mincut", "--prefetch", "4", "--fuse-opt"],
        # (2027-01-02) the hand-laid embedding backward, in the whole trainer (b64ec_rep / b64ec_chunk in s13)
        "embrep": ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--emb-shard", "cols",
                   "--emb-bwd", "rep", "--prefetch", "4", "--fuse-opt"],
        "embchunk": ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--emb-shard", "cols",
                     "--emb-bwd", "chunk", "--emb-rows", "4", "--prefetch", "4", "--fuse-opt"],
        "otherdata": ["--batch", "16", "--grad-accum", "1", "--val-windows", "16"],   # NEGATIVE control: one draw of 16
                                                                  # = different batches (val windows: separate data)
    }
    for n, f in cfgs.items():
        run("g_" + n, f + G + ["--gate-dump", f"{W}/g_{n}.json"])
    for n in cfgs:
        if n not in ("base", "base16") and not n.startswith("scan_"):
            gate("base", n)
        elif n.startswith("scan_"):
            gate("base16", n)
    b, b2 = (json.load(open(f"{W}/g_{n}.json")) if os.path.exists(f"{W}/g_{n}.json") else {} for n in ("base", "base2"))
    check("same setting twice is bit-identical", b.get("steps") and b.get("steps") == b2.get("steps")
          and b.get("grad_sq") == b2.get("grad_sq"))
    for n in ("host", "fused", "groups", "remat1", "fast", "embcols", "embrep", "embchunk", "scan_mincut", "scan_save",
              "scan_fast"):
        g = summary["gates"].get(n, {})
        check(f"gate passes {n}", g.get("pass"), str({k: g.get(k) for k in ("step1_ce_rel", "step1_gnorm_rel",
                                                                             "tensor_worst_rel", "traj_max")}))
    od = summary["gates"].get("otherdata", {})
    od_ran = summary["runs"].get("g_otherdata", {}).get("rc") == 0 and "steps" in od    # the comparison really ran
    check("gate FAILS a run on different data", od_ran and od.get("pass") is False and bool(od.get("fails")),
          (str({k: od.get(k) for k in ("step1_ce_rel", "step1_gnorm_rel", "tensor_worst_rel", "traj_max", "traj_mean")})
           + " fails " + str(od.get("fails", [])[:3])) if od_ran else "control run did not run: the gate is untested")
    ce0 = [x.get("ce") for x in (b.get("steps") or [])[:3]]
    check("gate start is past uniform (ce < 10)", bool(ce0) and ce0[0] is not None and ce0[0] < 10, str(ce0))

    # ---- 2. bench mode + compile cache (second run must compile less)
    B = ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--prefetch", "4", "--fuse-opt",
         "--xla-cache", f"{W}/cache_b", "--bench-steps", "5"]
    for n in ("bench_a", "bench_b"):
        run(n, B + ["--bench-json", f"{W}/{n}.json"])
    ba, bb = (json.load(open(f"{W}/{n}.json")) if os.path.exists(f"{W}/{n}.json") else {} for n in ("bench_a", "bench_b"))
    check("bench result written", ba.get("ok") and bb.get("ok") and ba.get("tok_s", 0) > 0, f"{ba} | {bb}")
    check("no compiles inside the timed steps", ba.get("compiles_in_timed_steps") == 0, str(ba.get("compiles_in_timed_steps")))
    ca, cb = summary["runs"]["bench_a"]["sec"], summary["runs"]["bench_b"]["sec"]
    check("compile cache reused (2nd run faster)", cb < ca, f"{ca}s then {cb}s")

    # ---- 3. --save-local: periodic saves stay local, final save goes out, resume + NaN promote
    L = ["--batch", "16", "--grad-accum", "1", "--draw", "8", "--loss", "fused", "--prefetch", "4", "--fuse-opt"]
    rc, ev = run("local1", L + ["--max-steps", "38", "--eval-every", "4", "--save-local", "--save-every-min", "0",
                                "--out-every-min", "1000", "--selfcheck-step", "3", "--resume", ck])
    saves = [e for e in ev if e.get("event") == "saved"]
    check("local saves stay local", any(e.get("local") for e in saves) and all(
        e.get("local") for e in saves[:-1]), f"{len(saves)} saves")
    check("final save goes to --out", rc == 0 and saves and not saves[-1].get("local")
          and os.path.exists(f"{W}/out_local1/latest.pt"))
    check("selfcheck on the local file", any(e.get("event") == "selfcheck_ok" for e in ev))
    check("eval ran with --draw", any(e.get("event") == "eval" for e in ev))
    # the column-split embedding table must save, reload and self-check like the row-split one
    rc, ev = run("embcols_save", L + ["--emb-shard", "cols", "--max-steps", "38", "--save-every-min", "0",
                                      "--selfcheck-step", "3", "--resume", ck])
    check("emb-shard cols: saves and self-checks", rc == 0 and any(e.get("event") == "selfcheck_ok" for e in ev)
          and os.path.exists(f"{W}/out_embcols_save/latest.pt"), f"exit {rc}")
    rc, ev = run("embcols_resume", L + ["--emb-shard", "cols", "--max-steps", "40", "--resume",
                                        f"{W}/out_embcols_save/latest.pt"])
    st = next((e for e in ev if e.get("event") == "start"), {})
    check("emb-shard cols: resumes from its own save", rc == 0 and st.get("step") == 38, f"exit {rc}, step {st.get('step')}")
    # scan over layers trains, evaluates (eval uses the plain block loop), saves and self-checks
    rc, ev = run("scan_train", L + ["--ctx", "16", "--loss-chunk", "16", "--scan-layers", "mincut", "--max-steps", "38",
                                    "--eval-every", "4", "--save-every-min", "0", "--selfcheck-step", "3", "--resume", ck])
    check("scan-layers: trains, evals, saves and self-checks", rc == 0 and any(e.get("event") == "selfcheck_ok" for e in ev)
          and os.path.exists(f"{W}/out_scan_train/latest.pt"), f"exit {rc}")
    rc, ev = run("local2", L + ["--max-steps", "42", "--save-local", "--resume",
                                f"{W}/out_local1/latest.pt,{W}/tmp_local1/latest.pt"])
    st = next((e for e in ev if e.get("event") == "start"), {})
    check("resume picks the newest checkpoint", rc == 0 and st.get("step") == 38, f"resumed at {st.get('step')}")
    rc, ev = run("nan", L + ["--max-steps", "50", "--save-local", "--lr", "3e-4", "--resume",
                             f"{W}/out_local2/latest.pt"], env_=dict(env, ZX_TEST_NAN_LR="0.0003"),
                 tmp=f"{W}/tmp_local1", out=f"{W}/out_nan")
    pr = [e for e in ev if e.get("event") == "promoted"]
    check("NaN exit promotes the local checkpoint", rc == 2 and pr and os.path.exists(f"{W}/out_nan/latest.pt"), str(pr))

    # ---- 4. the speed-phase runner, end to end (b64 forced to OOM, flash left out: TPU only)
    if not a.skip_runner:
        prevdir = f"{I}/notebooks/x/zyrnexa-v8-train-tpu-s9/checkpoints/v8"
        os.makedirs(prevdir, exist_ok=True)
        shutil.copy(ck, f"{prevdir}/latest.pt")
        subprocess.run([sys.executable, f"{R}/tools/build_kaggle_v8_tpu_runner.py", "--session", "99", "--prev", "x/y",
                        "--speed", "--no-flash", "--save-local", "--bench-steps", "4", "--gate-steps", "5",
                        "--bench-min", "600", "--run-min", "120", "--total-h", "6", "--kernel-dir", f"{W}/runner",
                        "--extra", "--preset tiny --ctx 64 --eval-every 5 --val-windows 16 --save-every-min 0.5 "
                        "--warmup 5 --log-every 1 --max-steps 60"], check=True)
        renv = dict(env, ZX_INPUT=I, ZX_WORK=f"{W}/rw", ZX_TMP=f"{W}/rt", ZX_EXPECT_PARTS="2", ZX_TEST_OOM_BATCH="64")
        os.makedirs(f"{W}/rt", exist_ok=True)
        t = time.time()
        with open(f"{W}/runner.log", "w") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore", f"{W}/runner/run_v8_tpu.py"], env=renv, stdout=f,
                                stderr=subprocess.STDOUT, cwd=W).returncode
        log = open(f"{W}/runner.log", errors="replace").read()
        keys = [ln for ln in log.splitlines() if ln.startswith(("SPEED", "GATE", "TRAIN", "speed phase", "promoting",
                                                                 "trainer exit", "Training exit", "HBM", "the fast"))]
        print(f"=== runner: exit {rc} in {time.time() - t:.0f}s", *keys, sep="\n   ", flush=True)
        summary["runner"] = {"rc": rc, "lines": keys}
        bench = json.load(open(f"{W}/rw/speed/bench_all.json")) if os.path.exists(f"{W}/rw/speed/bench_all.json") else {}
        check("runner: forced-OOM rung recorded and skipped", bench.get("b64", {}).get("oom") is True,
              str({k: (v.get("ok"), v.get("tok_s")) for k, v in bench.items()}))
        check("runner: gate ran and a setting was chosen or the s1-s9 path kept",
              "GATE PASS" in log or "training on the s1-s9 path" in log or "GATE FAIL" in log)
        own = f"{W}/rw/checkpoints/v8/latest.pt"
        step = -1
        if os.path.exists(own):
            import torch  # noqa: PLC0415
            step = int(torch.load(own, map_location="cpu", weights_only=True, mmap=True).get("step", -1))
        check("runner: trained to the end and saved to the output", rc == 0 and step == 60, f"exit {rc}, step {step}")
        if rc != 0:
            print(log[-6000:], flush=True)

    # ---- 5. the runner with a JAX setting gated first (2027-01-02): what s13 does with the 80k setting
    if not a.skip_jax_runner:
        prevdir = f"{I}/notebooks/x/zyrnexa-v8-train-tpu-s9/checkpoints/v8"
        os.makedirs(prevdir, exist_ok=True)
        shutil.copy(ck, f"{prevdir}/latest.pt")
        rj = f"{W}/rungs_jax.json"
        json.dump([["base", {"flags": ["--batch", "16", "--grad-accum", "4"]}],
                   ["jax_t", {"flags": ["--jax", "--batch", "16", "--grad-accum", "4", "--draw", "16", "--attn", "xla",
                                        "--remat", "dots", "--loss-chunk", "16"], "family": "jax"}],
                   ["embrep", {"flags": ["--batch", "64", "--grad-accum", "1", "--draw", "16", "--loss", "fused",
                                         "--emb-shard", "cols", "--emb-bwd", "rep", "--fuse-opt"], "family": "embbwd_rep"}]],
                  open(rj, "w"))
        subprocess.run([sys.executable, f"{R}/tools/build_kaggle_v8_tpu_runner.py", "--session", "98", "--prev", "x/y",
                        "--speed", "--no-flash", "--save-local", "--bench-steps", "4", "--gate-steps", "5",
                        "--bench-min", "600", "--run-min", "120", "--total-h", "6", "--kernel-dir", f"{W}/runner_jax",
                        "--rungs-json", rj, "--gate-tries", "2", "--embgrad-min", "30",
                        "--extra", "--preset tiny --ctx 64 --eval-every 5 --val-windows 16 --save-every-min 0.5 "
                        "--warmup 5 --log-every 1 --max-steps 60"], check=True)
        renv = dict(env, ZX_INPUT=I, ZX_WORK=f"{W}/rwj", ZX_TMP=f"{W}/rtj", ZX_EXPECT_PARTS="2", ZX_TEST_JAX_CPU="1",
                    ZX_TEST_RANK_FIRST="jax_t,embrep", ZX_TEST_EMBGRAD_ARGS="--preset tiny --vocab 4096 --ctx 64 --skip 0")
        os.makedirs(f"{W}/rtj", exist_ok=True)
        t = time.time()
        with open(f"{W}/runner_jax.log", "w") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore", f"{W}/runner_jax/run_v8_tpu.py"], env=renv, stdout=f,
                                stderr=subprocess.STDOUT, cwd=W).returncode
        log = open(f"{W}/runner_jax.log", errors="replace").read()
        keys = [ln for ln in log.splitlines() if ln.startswith(("SPEED", "GATE", "TRAIN", "speed phase", "EMBGRAD", "JAX",
                                                                 "EXACT", "trainer exit", "Training exit", "  tok_emb"))]
        print(f"=== runner (JAX): exit {rc} in {time.time() - t:.0f}s", *keys, sep="\n   ", flush=True)
        summary["runner_jax"] = {"rc": rc, "lines": keys}
        sp = f"{W}/rwj/speed"
        eg = json.load(open(f"{sp}/embgrad.json")) if os.path.exists(f"{sp}/embgrad.json") else {}
        egj = json.load(open(f"{sp}/embgrad_jax.json")) if os.path.exists(f"{sp}/embgrad_jax.json") else {}
        ex, exj = eg.get("exact", {}), egj.get("exact", {})
        check("runner (JAX): torch embedding test ran, reference + fix exact",
              bool(ex) and all({"ref_rows_b16x4", "fixA_cols_b64_rep"} <= set(v) for v in ex.values()), str(ex))
        check("runner (JAX): JAX embedding test ran, its lookup exact",
              bool(exj) and all("jax_cols_m16" in v for v in exj.values()), str(exj))
        check("runner (JAX): the gate got both evidence files for the JAX setting",
              "GATE jax_t: embedding evidence jax_cols_m16 from 2 file(s)" in log)
        check("runner (JAX): the JAX setting passed the gate and was chosen", "GATE PASS -> training with 'jax_t'" in log)
        ch = json.load(open(f"{sp}/chosen.json")) if os.path.exists(f"{sp}/chosen.json") else {}
        check("runner (JAX): chosen.json names it", ch.get("name") == "jax_t", str(ch))
        own = f"{W}/rwj/checkpoints/v8/latest.pt"
        st = {}
        if os.path.exists(own):
            import torch  # noqa: PLC0415
            st = torch.load(own, map_location="cpu", weights_only=True, mmap=True)
        check("runner (JAX): trained to the end with the JAX trainer and saved",
              rc == 0 and st.get("step") == 60 and st.get("trainer") == "train_v8_jax",
              f"exit {rc}, step {st.get('step')}, trainer {st.get('trainer')}")
        if st:
            sys.path.insert(0, f"{R}/model/v8")
            from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: PLC0415
            m = ZyrnexaModelV8(ZyrnexaConfigV8(**st["config"]))
            r_ = m.load_state_dict(st["model"], strict=True)
            check("runner (JAX): its checkpoint loads into the torch model (strict)",
                  not r_.missing_keys and not r_.unexpected_keys)
        if rc != 0:
            print(log[-6000:], flush=True)

    ok = all(c["ok"] for c in summary["checks"].values())
    summary.update(all_ok=ok, minutes=round((time.time() - t_all) / 60, 1))
    json.dump(summary, open(f"{W}/summary.json", "w"), indent=1, default=str)
    print(f"ALL CHECKS {'PASSED' if ok else 'NOT PASSED'} in {summary['minutes']} min:",
          sum(c["ok"] for c in summary["checks"].values()), "/", len(summary["checks"]), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
