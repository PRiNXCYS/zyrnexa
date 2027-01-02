"""
Keep ZYRNEXA's Kaggle runs going without idle hours, and keep one status board.

  python tools/zx_chain.py            # check every lane; start the next V8 session if the last one finished well
  python tools/zx_chain.py --dry-run  # same checks, builds the next notebook, pushes nothing

V8 lane: the newest kaggle/v8_train_tpu_s<N> with a PUSHED marker is "the last session". When Kaggle reports it
COMPLETE, the script downloads only its small files (log, train_log.jsonl, speed/*.json), checks that it saved a
latest.pt and ended with exit code 0, then builds and pushes s<N+1> resuming from it. If s<N> found a faster setting
that passed the quality gate, s<N+1> reuses it (no hour of re-testing). A failed or cancelled session is never
followed automatically: the board says so and a person decides.

Watched lanes (status only) are listed in WATCH. The board is written to work/zx_status.md, the history to
work/chain/chain.log.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / ".venv" / "Scripts" / "kaggle.exe"
USER = "princeajcuyos"
CHAIN = ROOT / "work" / "chain"
BOARD = ROOT / "work" / "zx_status.md"
SMALL = r"(\.log$|train_log\.jsonl$|speed/.*\.json$)"
WATCH: list = []   # other lanes shown on the board (status only); private lanes add theirs
# old versions that must never run (2027-01-02: s12 v1 = a stuck queue entry built for 1.75 h, replaced by v2).
# If one starts anyway it only burns quota (the chain reads the newest version): the board flags it to stop.
STALE: list = []
# session -> the Kaggle VERSION that is the real run, when the newest version is not (2027-01-02: s12 v1 = the
# 1.75 h speed trial ran; v2, a full-budget re-push, was cancelled while queued). Status + logs come from it.
V8_VERSION: dict = {12: 1}
# sessions whose real version is PINNED as the notebook's default on Kaggle (Version History -> Pin as default
# version): notebook inputs then get that version (probe zyrnexa-probe-s12-input, 2027-01-02: s12 v1's latest.pt,
# 12.3 GB), while the CLI's unversioned output still reads the newest version, so the empty-input check is skipped
V8_PINNED: set = {12}


def v8_ref(n: int) -> str:
    """the status / output ref of V8 session n (with its real version when the newest one is not the run)"""
    return f"zyrnexa-v8-train-tpu-s{n}" + (f"/{V8_VERSION[n]}" if n in V8_VERSION else "")
V8_FLAGS = ["--save-local", "--extra", "--log-every 50"]   # 2026-12-29: 1 host sync per 50 steps, not 10 (~5% on the device-bound path)
# checkpoint averaging (2026-12-31, user: "everything on s14"): avg.pt = mean of the last AVG_LAST saves + its eval;
# CPU tests (torch: zyrnexa-v8-avg-cputest v2, JAX: tests_train_v8_jax 16/16) show training + latest.pt unchanged
AVG_FROM, AVG_LAST = 14, 4
# V8 preview: once, after this session, a short cool-down copy (lr to 0) of its checkpoint becomes "V8 preview".
# It is its own notebook with its own output, so the main line keeps training from the same checkpoint untouched.
PREVIEW_AFTER, PREVIEW_STEPS, PREVIEW_ID = 10, 1200, "zyrnexa-v8-preview-1"
QUIET = {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # no console windows popping up from the timer


def kaggle(*args: str, timeout: int = 180) -> str:
    r = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, timeout=timeout, cwd=ROOT, **QUIET)
    return "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "outdated" not in l).strip()


def status(kernel: str) -> str:
    out = kaggle("kernels", "status", f"{USER}/{kernel}", timeout=60)
    m = re.search(r'KernelWorkerStatus\.(\w+)', out)
    return m.group(1) if m else f"UNKNOWN ({out[:80]})"


def note(text: str) -> None:
    CHAIN.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M')}  {text}"
    print(line)
    with open(CHAIN / "chain.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def last_v8_session() -> int:
    done = [int(m.group(1)) for d in (ROOT / "kaggle").glob("v8_train_tpu_s*")
            if (m := re.fullmatch(r"v8_train_tpu_s(\d+)", d.name)) and (d / "PUSHED").exists()]
    return max(done)


def read_session(n: int) -> dict:
    """Small files of a finished session -> what the next one needs to know."""
    d = CHAIN / f"s{n}"
    d.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/{v8_ref(n)}", "-p", str(d), "--file-pattern", SMALL, "-o", "-q",
           timeout=600)
    info = {"saved": False, "exit0": False, "step": None, "best": None, "fast": None}
    logs = list(d.glob("*.log"))
    if logs:
        try:
            text = "".join(x.get("data", "") for x in json.loads(logs[0].read_text(encoding="utf-8")))
        except (ValueError, AttributeError):
            text = logs[0].read_text(encoding="utf-8", errors="replace")
        info["saved"] = bool(re.search(r"\s\d{9,}\s.*latest\.pt", text))  # the final ls shows a big latest.pt
        info["exit0"] = "Training exit code: 0" in text
        m = re.findall(r"GATE PASS -> training with '([^']+)' \((\d+) vs \d+ tok/s\): (\[.*?\])", text)
        if m:
            info["fast"] = [m[-1][0], json.loads(m[-1][2].replace("'", '"'))]
            info["fast_toks"] = int(m[-1][1])
        m = re.findall(r"SPEED: reusing '([^']+)' from an earlier gate pass: (\[.*?\])", text)
        if m and not info["fast"]:
            info["fast"] = [m[-1][0], json.loads(m[-1][1].replace("'", '"'))]
    chosen = d / "speed" / "chosen.json"
    if chosen.exists():
        c = json.loads(chosen.read_text())
        info["fast"] = [c["name"], c["flags"]]
        info["fast_toks"] = c.get("tok_s")
    # remember the last setting that passed the gate: a session that reports none (speed phase broke, gate run
    # crashed) must not drop every later session back to the slow s1-s9 path
    keep = ROOT / "kaggle" / "V8_FAST.json"
    if info["fast"]:
        keep.write_text(json.dumps({"fast": info["fast"], "tok_s": info.get("fast_toks"), "from": f"s{n}"}))
    elif keep.exists():
        k = json.loads(keep.read_text()); info["fast"] = k["fast"]; info["fast_toks"] = k.get("tok_s")
        note(f"s{n} reported no fast setting -> reusing '{k['fast'][0]}' that passed the gate in {k.get('from')}")
    tl = list(d.rglob("train_log.jsonl"))
    if tl:
        for line in tl[0].read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") in ("eval", "done"):
                info["step"] = e.get("step", info["step"])
                info["best"] = e.get("best", info["best"])
    return info


def tpu_left_h() -> float | None:
    """TPU hours left this week, from `kaggle quota` (None if it cannot be read)."""
    m = re.search(r"^TPU\s+[\d.]+h\s+([\d.]+)h", kaggle("quota"), re.M)
    return float(m.group(1)) if m else None


def session_budget(left: float | None) -> float | None:
    """--total-h for the next V8 session: a full 8.6 h, or what the weekly quota still allows minus 0.5 h of margin
    (running out of quota kills the session; with --save-local that can lose up to 150 min). None = wait for reset."""
    if left is None:
        return None
    if left >= 9.1:
        return 8.6
    return round(left - 0.5, 2) if left - 0.5 >= 1.5 else None


TRIAL_MIN_H = 1.5          # (2026-12-30) the trial runs in ANY session: a short end-of-week one is the best place,
                           # its quota expires at the reset anyway, and the next full session then trains at the
                           # winner from minute one with no speed phase


EMBCOLS_TEST = (f"{USER}/zyrnexa-v8-fastpath-cputest", 4)   # the CPU-XLA test version that checks --emb-shard cols


def check_embcols(dry: bool) -> None:
    """Turn on the b64ec trial rung (kaggle/EMBCOLS_CPU_OK) once the CPU test of --emb-shard cols has passed: its
    gate against the s1-s11 path AND its save + resume checks. Runs here, in the scheduled task, so it cannot be
    stopped half-way. A failed or other-version result is noted once and leaves the rung off."""
    ok, seen = ROOT / "kaggle" / "EMBCOLS_CPU_OK", ROOT / "kaggle" / "EMBCOLS_CPU_CHECKED"
    if ok.exists() or seen.exists():
        return
    st = kaggle("kernels", "status", EMBCOLS_TEST[0])
    if "COMPLETE" not in st.upper():
        return
    d = CHAIN / "embcols_test"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    kaggle("kernels", "output", EMBCOLS_TEST[0], "-p", str(d), timeout=600)
    found = sorted(d.rglob("summary.json"))
    if not found:
        note("emb-shard cols test: no summary.json in the output, rung stays off"); seen.write_text("no summary\n"); return
    sm = json.loads(found[0].read_text())
    checks = {k: v.get("ok") for k, v in sm.get("checks", {}).items() if "emb" in k}
    want = {"gate passes embcols", "emb-shard cols: saves and self-checks", "emb-shard cols: resumes from its own save"}
    if want <= set(checks) and all(checks[k] for k in want):
        if not dry:
            ok.write_text(time.strftime("%c") + f" cputest v{EMBCOLS_TEST[1]} passed\n")
        note(f"emb-shard cols test PASSED {checks}: b64ec joins the next trial")
    else:
        if not dry:
            seen.write_text(time.strftime("%c") + f" {checks}\n")
        note(f"emb-shard cols test NOT passed {checks}: b64ec stays off")


SCAN_TEST = (f"{USER}/zyrnexa-v8-fastpath-cputest", 6)    # the CPU-XLA test version that checks --scan-layers
TRIAL_MARK = ROOT / "kaggle" / "MTP_TRIAL_DONE"            # first trial (s12) done
SCAN_OK = ROOT / "kaggle" / "SCAN_CPU_OK"                  # first line: the scan modes whose gate passed on CPU
SCAN_TRIAL = ROOT / "kaggle" / "SCAN_TRIAL_DONE"           # scan trial done
SCAN_CHECKED = ROOT / "kaggle" / "SCAN_CPU_CHECKED"        # the CPU test ended without a pass (scan stays off)
# s12 (first trial) waits for the scan CPU test so a passing scan joins it; never past this time (quota resets Sat)
SCAN_WAIT_UNTIL = time.mktime((2026, 12, 31, 2, 0, 0, 0, 0, -1))
JAX_CPU_OK = ROOT / "kaggle" / "JAX_BENCH_CPU_OK"          # tests_jax_v8.py + bench_v8_jax.py passed on CPU
JAX_DONE = ROOT / "kaggle" / "JAX_BENCH_DONE"              # the JAX bench went into a pushed session
JAX_TRAIN_OK = ROOT / "kaggle" / "JAX_TRAIN_CPU_OK"         # tests_train_v8_jax.py passed: the JAX trainer trial may run
JAX_TRIAL = ROOT / "kaggle" / "JAX_TRIAL_DONE"             # the JAX trainer trial went into a pushed session
# (2027-01-02) --emb-bwd rep|chunk: hand-laid tok_emb scatter for the batch-64 path whose embedding gradient was 1.56-2.35x
# off on TPU (s10-s12). CPU_OK = unit test + CPU-XLA SPMD exactness (kernel zyrnexa-v8-embgrad-cpu, trainer code);
# the TPU test (training/v8/embgrad_test_v8.py) runs once at the start of the next speed trial, then the gate decides.
V8_HOLD_FILE = ROOT / "kaggle" / "V8_HOLD"   # a module constant so a dry build can look past it in-process
EMBBWD_OK = ROOT / "kaggle" / "EMBBWD_CPU_OK"
EMBGRAD_DONE = ROOT / "kaggle" / "EMBGRAD_TPU_DONE"
JAX_RUNGS = ROOT / "kaggle" / "JAX_RUNGS.json"             # optional: that trial's JAX rung list (else jax_trial_rungs')


def jax_trial_rungs() -> list:
    """The JAX trainer settings of its trial, bench order = priority (2026-12-30). train_v8_jax.py: one compiled
    program per optimizer step (no host tracing: s11 lost 0.74 s/step to it), splash attention, saved matmul outputs
    instead of full recompute. kaggle/JAX_RUNGS.json replaces the list (written after reading a session's JAX bench).
    Families: the same maths with other shapes or schedules share 'jax'; the sampled MTP loss is its own."""
    if JAX_RUNGS.exists():
        try:
            return json.loads(JAX_RUNGS.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001  - a broken override falls back to the default list
            pass

    def jx(b: int, acc: int, *more: str) -> list:
        return ["--jax", "--batch", str(b), "--grad-accum", str(acc), "--draw", "16", "--attn", "splash", *more]
    return [["jax_m32", {"flags": jx(32, 2, "--remat", "dots"), "family": "jax"}],
            ["jax_m32_mtp4", {"flags": jx(32, 2, "--remat", "dots", "--mtp-stride", "4"), "family": "jax_mtp4"}],
            ["jax_m32_xf", {"flags": jx(32, 2, "--remat", "dots", "--tpu-flags", "overlap"), "family": "jax"}],
            ["jax_m64", {"flags": jx(64, 1, "--remat", "dots"), "family": "jax"}],
            ["jax_m16", {"flags": jx(16, 4, "--remat", "dots"), "family": "jax"}],
            ["jax_m16_none", {"flags": jx(16, 4, "--remat", "none"), "family": "jax"}],
            ["jax_m32_full", {"flags": jx(32, 2, "--remat", "full"), "family": "jax"}]]


def embfix_rungs() -> list:
    """b64ec (41k tok/s fresh in s12, gate FAIL only on tok_emb) with the hand-laid embedding backward. Own families:
    each may be gated even if the other fails."""
    if not EMBBWD_OK.exists():
        return []
    b64ec = ["--batch", "64", "--grad-accum", "1", "--draw", "16", "--loss", "fused", "--prefetch", "8", "--fuse-opt",
             "--remat-layers", "22", "--emb-shard", "cols"]
    return [["b64ec_rep", {"flags": b64ec + ["--emb-bwd", "rep"], "family": "embbwd_rep"}],
            ["b64ec_chunk", {"flags": b64ec + ["--emb-bwd", "chunk", "--emb-rows", "16"], "family": "embbwd_chunk"}]]


def check_scan(dry: bool) -> None:
    """Turn on the scan-over-layers trial once CPU test v5 passed: scan's gate against the plain path (mincut
    required, save optional) and its train + eval + save + self-check run. Noted once; a failure leaves it off."""
    seen = SCAN_CHECKED
    if SCAN_OK.exists() or seen.exists():
        return
    st = kaggle("kernels", "status", SCAN_TEST[0]).upper()
    if "ERROR" in st or "CANCEL" in st:
        if not dry:
            seen.write_text(time.strftime("%c") + f" {st[-200:]}\n")
        note(f"scan-layers CPU test ended {st[-80:]}: scan stays off, check it by hand"); return
    if "COMPLETE" not in st:
        return
    d = CHAIN / "scan_test"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    kaggle("kernels", "output", SCAN_TEST[0], "-p", str(d), timeout=600)
    found = sorted(d.rglob("summary.json"))
    sm = json.loads(found[0].read_text()) if found else {}
    checks = {k: v.get("ok") for k, v in sm.get("checks", {}).items() if "scan" in k}
    modes = [m for m in ("mincut", "save") if checks.get(f"gate passes scan_{m}")]
    if "mincut" in modes and checks.get("scan-layers: trains, evals, saves and self-checks"):
        if not dry:
            SCAN_OK.write_text(" ".join(modes) + f"\n{time.strftime('%c')} cputest v{SCAN_TEST[1]} {checks}\n")
        note(f"scan-layers CPU test PASSED ({' '.join(modes)}): the scan trial joins the next full session")
    else:
        if not dry:
            seen.write_text(time.strftime("%c") + f" {checks or 'no scan checks in the summary'}\n")
        note(f"scan-layers CPU test NOT passed {checks or '(no scan checks)'}: scan stays off")


# ---- self-improvement exam lane (2026-12-30, selfimprove/): after every V8 session its checkpoint is scored on the
# frozen exam and gated against the session before; when steering is switched on (kaggle/exam/STEER_ON, written by
# hand), the next session's data mix comes from selfimprove/steer.py, and a failed gate puts the normal mix back.
EXAM = ROOT / "kaggle" / "exam"
EXAM_LIB = EXAM / "scores"                       # every scores_<label>.json so far (V8 sessions + references)
EXAM_LOCK = ROOT / "selfimprove" / "exam_v1.lock.json"
EXAM_DATA = EXAM / "data_summary.json"
LEDGER = EXAM / "mix_ledger.json"
STEER_ON = EXAM / "STEER_ON"
STEER_FOCUS = EXAM / "STEER_FOCUS"   # with STEER_ON: focus mode (raise lagging code/security only, never lower them)
EXAM_KERNEL = "zyrnexa-v8-exam-score"
EXAM_MIN_GPU_H = 0.62
EXAM_HOLD_MIN = 90                               # with steering on, a V8 push waits at most this long for its exam
D_COPY = Path("D:/zyrnexa_exam")                 # also copied to the USB stick when it is plugged in


def gpu_left_h() -> float | None:
    m = re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h", kaggle("quota"), re.M)
    return float(m.group(1)) if m else None


def _steer():
    p = str(ROOT / "selfimprove")
    if p not in sys.path:
        sys.path.insert(0, p)
    import steer  # noqa: E402
    return steer


def check_exam(dry: bool) -> None:
    """one exam kernel at a time: first collect the open one (its output is replaced by the next push), then push the
    exam of the newest finished session"""
    if not EXAM_LOCK.exists():
        return
    open_ = [p.parent for p in EXAM.glob("s*/PUSHED")
             if not (p.parent / "DONE").exists() and not (p.parent / "FAILED").exists()]
    if open_:
        d = max(open_, key=lambda x: int(x.name[1:]))
        k = int(d.name[1:])
        st = status(EXAM_KERNEL)
        if st in ("RUNNING", "QUEUED"):
            return
        if st != "COMPLETE":
            if not dry:
                (d / "FAILED").write_text(f"{time.strftime('%c')} exam kernel {st}\n")
            note(f"exam of s{k} ended {st}: no gate result for it (steering, if on, falls back to the normal mix)")
            return
        if dry:
            note(f"dry run: the exam of s{k} is COMPLETE; would download and gate it")
            return
        out = d / "out"
        kaggle("kernels", "output", f"{USER}/{EXAM_KERNEL}", "-p", str(out), "--file-pattern", r"\.(json|txt)$",
               "-o", "-q", timeout=900)
        got = list(out.rglob("scores_*.json"))
        if not got:
            (d / "FAILED").write_text(f"{time.strftime('%c')} no score files in the exam output\n")
            note(f"exam of s{k}: COMPLETE but no score files came back")
            return
        EXAM_LIB.mkdir(parents=True, exist_ok=True)
        for f in got:
            shutil.copy(f, EXAM_LIB / f.name)
        steer = _steer()
        import gate  # noqa: E402  (selfimprove/, on sys.path now)
        lib = steer.load_library(str(EXAM_LIB))
        me = lib.get(f"s{k}", {})
        msg = f"exam of s{k} done ({me.get('passages_scored')}/{me.get('passages_listed')} passages)"
        prev = max((int(x[1:]) for x in lib if x[:1] == "s" and x[1:].isdigit() and int(x[1:]) < k), default=None)
        if prev is not None and me:
            v = gate.judge(lib[f"s{prev}"], me)
            json.dump(v, open(d / f"gate_s{prev}_s{k}.json", "w"), indent=1)
            msg += (f": GATE {v['verdict']} s{prev} -> s{k}, average {v['overall_delta']:+.4f} bpb, better "
                    f"{v['topics_better']}, worse {v['topics_worse']} of {v['topics_total']} topics"
                    + (f" | {v['fails'][0]}" if v["fails"] else ""))
            steer.ledger_trained(str(LEDGER), k, lib[f"s{prev}"].get("tokens_seen") or 0, me.get("tokens_seen") or 0)
        (d / "DONE").write_text(time.strftime("%c") + "\n")
        if D_COPY.exists():
            shutil.copytree(d, D_COPY / "sessions" / f"s{k}", dirs_exist_ok=True)
            shutil.copytree(EXAM_LIB, D_COPY / "scores", dirs_exist_ok=True)
        note(msg)
        return
    n = last_v8_session()
    k = n if status(v8_ref(n)) == "COMPLETE" else n - 1
    d = EXAM / f"s{k}"
    if k < 1 or any((d / x).exists() for x in ("DONE", "FAILED", "PUSHED")):
        return
    if status(EXAM_KERNEL) in ("RUNNING", "QUEUED"):
        return
    left = gpu_left_h()
    if left is None or left < EXAM_MIN_GPU_H:
        if not (d / "WAIT_GPU").exists():
            if not dry:
                d.mkdir(parents=True, exist_ok=True)
                (d / "WAIT_GPU").write_text(time.strftime("%c") + "\n")
            note(f"exam of s{k} waits for GPU quota ({left} h left, needs {EXAM_MIN_GPU_H})")
        return
    have = {p.stem[7:] for p in EXAM_LIB.glob("scores_*.json")}
    ck = [str(k)] if f"s{k - 1}" in have else [str(k - 1), str(k)]
    sha = json.loads(EXAM_LOCK.read_text())["sha256"]
    kdir = ROOT / "kaggle" / "v8_exam_score"
    if dry:
        kdir = ROOT / "work" / "chain" / "dry_exam_score"
    r = subprocess.run([sys.executable, "selfimprove/build_kaggle.py", "score", "--ckpts", ",".join(ck),
                        "--minutes", "30" if len(ck) > 1 else "28", "--exam-sha", sha, "--kernel-dir", str(kdir)],
                       capture_output=True, text=True, cwd=ROOT, **QUIET)
    if r.returncode != 0:
        note(f"exam of s{k}: build FAILED {(r.stderr or r.stdout)[-200:]}")
        return
    if dry:
        note(f"dry run: built the exam of s{k} in {kdir.name} (checkpoints of {['s' + c for c in ck]}, "
             f"{left:.2f} GPU h left), not pushed")
        return
    out = kaggle("kernels", "push", "-p", str(kdir), timeout=600)
    if "successfully" not in out.lower():
        note(f"exam of s{k}: push FAILED {out[-200:]}")
        return
    d.mkdir(parents=True, exist_ok=True)
    (d / "PUSHED").write_text(time.strftime("%c") + "\n")
    note(f"PUSHED the exam of s{k} (checkpoints of {['s' + c for c in ck]}, {left:.2f} GPU h left)")


def next_mix(n: int, nxt: int):
    """(mix args for the runner, note, multipliers to record) or a hold message (str)"""
    if not STEER_ON.exists():
        return [], "", None
    d = EXAM / f"s{n}"
    if (d / "DONE").exists():
        try:
            steer = _steer()
            mx = steer.choose(nxt, steer.load_library(str(EXAM_LIB)), json.loads(EXAM_DATA.read_text()),
                              steer.load_ledger(str(LEDGER)), focus=STEER_FOCUS.exists())
        except Exception as e:  # noqa: BLE001
            mx = {"session": nxt, "decision": "normal", "multipliers": {}, "reasons": [f"steer failed: {e!r}"[:300]]}
        mp = ROOT / "kaggle" / f"v8_s{nxt}_mix.json"
        mp.write_text(json.dumps(mx, indent=1))
        if mx.get("alert") or mx["decision"] == "revert":
            note(f"s{nxt} mix {mx['decision'].upper()}: {' | '.join(mx['reasons'][:2])}")
        if mx["decision"] == "steer":
            return ["--mix-json", str(mp)], f"; data mix STEERED ({len(mx['multipliers'])} topics moved)", mx["multipliers"]
        return [], f"; data mix normal ({mx['decision']}: {mx['reasons'][0][:80]})", {}
    if (d / "PUSHED").exists() and not (d / "FAILED").exists() and \
            time.time() - (d / "PUSHED").stat().st_mtime < EXAM_HOLD_MIN * 60:
        return f"s{nxt} held for the exam of s{n} (steering is on; waits at most {EXAM_HOLD_MIN} min)"
    return [], "; data mix normal (no exam result in time)", {}


# High-quality data ramp (2026-12-31, docs/superpowers/specs/2026-12-31-v8-high-quality-data.md). Switched on by
# kaggle/HQ_ON (written by hand). From HQ_START on, a V8 session trains with the ready high-quality parts
# (kaggle/HQ_READY.json, written by the private data lane) at a share that only goes UP after the previous session
# passed its exam gate: 25% -> 50% -> 75%. A failed gate steps one level down (0 = the plain mix). No exam yet: the
# push waits up to EXAM_HOLD_MIN, then keeps the same share (never raises without a pass). Ledger: exam/hq_ledger.json.
HQ_ON = ROOT / "kaggle" / "HQ_ON"
HQ_READY = ROOT / "kaggle" / "HQ_READY.json"
HQ_LEDGER = EXAM / "hq_ledger.json"
HQ_START = 14
HQ_LEVELS = [0.0, 0.25, 0.5, 0.75]
HQ_MIN_PARTS = 2


def _gate_verdict(n: int):
    """PASS / FAIL of the exam gate s<n-1> -> s<n>, or None when there is no result yet"""
    g = EXAM / f"s{n}" / f"gate_s{n - 1}_s{n}.json"
    if not g.exists():
        return None
    try:
        return json.loads(g.read_text()).get("verdict")
    except Exception:  # noqa: BLE001
        return None


HQ_DD = ROOT / "kaggle" / "HQ_DD.json"            # part -> filtered copy without exact duplicates (2027-01-01)
HQ_DD_PARTS = ["v8hqw-a", "v8hqw-b", "v8hqc-b", "v8hqc-c", "v8hqc-d"]   # tools/build_kaggle_v8_filter.py kernels


def check_hq_dd(dry: bool) -> None:
    """When a filter kernel zyrnexa-v8-prep-<part>dd is COMPLETE and its log shows the filter summary (no
    traceback), map <part> -> <part>dd in kaggle/HQ_DD.json so next_hq trains on the filtered copy."""
    dd = json.loads(HQ_DD.read_text()) if HQ_DD.exists() else {}
    for part in HQ_DD_PARTS:
        if part in dd:
            continue
        slug = f"{USER}/zyrnexa-v8-prep-{part}dd"
        if "COMPLETE" not in kaggle("kernels", "status", slug).upper():
            continue
        d = CHAIN / "hq_dd" / part
        shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        kaggle("kernels", "output", slug, "-p", str(d), "--file-pattern", r".*\.log$", timeout=600)
        logs = sorted(d.rglob("*.log"))
        txt = logs[0].read_text(encoding="utf-8", errors="replace") if logs else ""
        if "dropped_documents" in txt and "Traceback" not in txt:
            dd[part] = part + "dd"
            note(f"HQ filtered copy ready: {part} -> {part}dd")
            if not dry:
                HQ_DD.write_text(json.dumps(dd, indent=1))
        else:
            note(f"HQ filter {part}dd finished without a clean summary; the original part stays in use")
            dd[part] = part                                  # noted once; keep the original
            if not dry:
                HQ_DD.write_text(json.dumps(dd, indent=1))


def next_hq(n: int, nxt: int):
    """(runner args, note, ledger entry) or a hold message (str)"""
    if nxt < HQ_START or not HQ_ON.exists():
        return [], "", None
    try:
        ready = sorted(json.loads(HQ_READY.read_text()).get("ready", []))
    except Exception:  # noqa: BLE001
        ready = []
    if len(ready) < HQ_MIN_PARTS:
        return [], f"; HQ data not ready ({len(ready)} parts)", None
    dd = json.loads(HQ_DD.read_text()) if HQ_DD.exists() else {}
    ready = [dd.get(p, p) for p in ready]              # filtered copies (no exact duplicates) where finished
    led = json.loads(HQ_LEDGER.read_text()) if HQ_LEDGER.exists() else []
    last = led[-1] if led else None
    if last is None or last["session"] != n:          # the session before trained without HQ: start (or restart) low
        level = 1
    else:
        v = _gate_verdict(n)
        cur = HQ_LEVELS.index(last["share"]) if last["share"] in HQ_LEVELS else 1
        if v is None:
            d = EXAM / f"s{n}"
            if (d / "PUSHED").exists() and not (d / "FAILED").exists() and \
                    time.time() - (d / "PUSHED").stat().st_mtime < EXAM_HOLD_MIN * 60:
                return f"s{nxt} held for the exam of s{n} (HQ ramp; waits at most {EXAM_HOLD_MIN} min)"
            level = cur
        else:
            level = min(cur + 1, len(HQ_LEVELS) - 1) if v == "PASS" else max(cur - 1, 0)
    share = HQ_LEVELS[level]
    entry = {"session": nxt, "share": share, "parts": ready, "after_gate": _gate_verdict(n), "when": time.strftime("%c")}
    if share == 0:
        return [], f"; HQ share 0 (gate {entry['after_gate']})", entry
    return (["--hq-parts", ",".join(ready), "--hq-share", str(share)],
            f"; HQ data {int(share * 100)}% ({len(ready)} parts, gate {entry['after_gate']})", entry)


def _drop(flags: list, opt: str) -> list:
    out, i = [], 0
    while i < len(flags):
        if flags[i] == opt:
            i += 2
            continue
        out.append(flags[i]); i += 1
    return out


def scan_trial_rungs(info: dict, modes: list) -> list:
    """the trial after the first one: the last winner vs the same setting with its blocks as one XLA loop.
    scan replaces --remat-layers for the blocks (mincut = keep matmul results, recompute cheap ops), and the host
    traces 1 block instead of 24, so batch 32 (2 micro-steps) is no longer host-bound either."""
    name, flags = info["fast"]
    win = {"flags": flags, "family": name, "gated": True}
    if info.get("fast_toks"):
        win["known"] = {"tok_s": info["fast_toks"]}
    rungs = [["base", {"flags": ["--batch", "16", "--grad-accum", "4"], "known": {"tok_s": 7719}}], [name, win]]
    sf = _drop(_drop(flags, "--remat-layers"), "--scan-layers")
    mtp = "--mtp-stride" not in flags
    rungs.append([name + "_scan", {"flags": sf + ["--scan-layers", "mincut"], "family": "scan"}])
    if mtp:
        rungs.append([name + "_scan_mtp4", {"flags": sf + ["--scan-layers", "mincut", "--mtp-stride", "4"],
                                            "family": "scan_mtp4"}])
    if "--batch" in sf and "--grad-accum" in sf:
        b, acc = int(sf[sf.index("--batch") + 1]), int(sf[sf.index("--grad-accum") + 1])
        draw = int(sf[sf.index("--draw") + 1]) if "--draw" in sf else 0
        if b != 32 and (b * acc) % 32 == 0 and (not draw or 32 % draw == 0):
            b32 = list(sf); b32[b32.index("--batch") + 1], b32[b32.index("--grad-accum") + 1] = "32", str(b * acc // 32)
            rungs.append(["b32_scan", {"flags": b32 + ["--scan-layers", "mincut"], "family": "scan_b32"}])
            if mtp:
                rungs.append(["b32_scan_mtp4", {"flags": b32 + ["--scan-layers", "mincut", "--mtp-stride", "4"],
                                                "family": "scan_b32_mtp4"}])
    if "save" in modes:
        rungs.append([name + "_scansave", {"flags": sf + ["--scan-layers", "save"], "family": "scan"}])
    return rungs


def push_next(n: int, info: dict, dry: bool) -> str:
    nxt = n + 1
    left = tpu_left_h()
    budget = session_budget(left)
    if budget is None:
        return (f"s{nxt} not pushed: TPU quota left {left}h is too little (or unreadable); waits for the Saturday reset"
                if left is not None else f"s{nxt} not pushed: could not read the TPU quota")
    if n in V8_VERSION and n not in V8_PINNED:   # the next session attaches s{n} WITHOUT a version: its current output must hold the run's logs
        chk = CHAIN / f"s{n}_current"
        chk.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{USER}/zyrnexa-v8-train-tpu-s{n}", "-p", str(chk), "--file-pattern", SMALL, "-o", "-q",
               timeout=600)
        if not list(chk.glob("*.log")):
            return (f"s{nxt} not pushed: s{n}'s current Kaggle output (what s{nxt} would get as input) is empty - its newest "
                    f"version is not the run (v{V8_VERSION[n]} is): fix the input by hand")
    hold = V8_HOLD_FILE   # manual hold: line 1 = local end time "YYYY-MM-DD HH:MM", then why
    if hold.exists():
        try:
            hl = hold.read_text(encoding="utf-8").splitlines()
            until = time.mktime(time.strptime(hl[0].strip(), "%Y-%m-%d %H:%M"))
        except Exception:  # noqa: BLE001  - an unreadable hold file holds nothing
            hl, until = ["?"], 0
        if time.time() < until:
            return f"s{nxt} held until {hl[0].strip()}: {' '.join(hl[1:])[:160]}"
    mixed = next_mix(n, nxt)
    if isinstance(mixed, str):
        return mixed
    mix_args, mix_note, mix_mult = mixed
    hq = next_hq(n, nxt)
    if isinstance(hq, str):
        return hq
    hq_args, hq_note, hq_entry = hq
    mix_args, mix_note = mix_args + hq_args, mix_note + hq_note
    flags = list(V8_FLAGS)
    if nxt >= AVG_FROM and (ROOT / "kaggle" / "AVG_CPU_OK").exists():   # output-only: training is untouched (tested)
        flags[flags.index("--extra") + 1] += f" --avg-last {AVG_LAST}"
    cmd = [sys.executable, "tools/build_kaggle_v8_tpu_runner.py", "--session", str(nxt),
           "--prev", f"{USER}/zyrnexa-v8-train-tpu-s{n}", *flags, "--total-h", str(budget)]
    trial, mark = TRIAL_MARK, None
    if info["fast"] and not trial.exists() and budget >= TRIAL_MIN_H:
        # (a short end-of-week session would spend most of itself benching: it trains with the winner instead,
        #  and the trial waits for the next full session)
        # one-time trial (2026-12-29): the last session's winner, with and without the sampled MTP loss
        # (--mtp-stride 4, ~20% less compute). The speed phase benches both; the gate (--mtp-sampled limits,
        # strict ce trajectory) decides. Later sessions reuse whatever won, via --fast as before.
        name, flags = info["fast"]
        scan_modes = SCAN_OK.read_text().splitlines()[0].split() if SCAN_OK.exists() else []
        if not scan_modes and not SCAN_CHECKED.exists() and time.time() < SCAN_WAIT_UNTIL:
            st = kaggle("kernels", "status", SCAN_TEST[0]).upper()
            if "RUNNING" in st or "QUEUED" in st:
                return (f"s{nxt} held for the scan-layers CPU test (still running): pushes with the scan rungs if it "
                        f"passes, without them if it fails, at the latest {time.strftime('%a %H:%M', time.localtime(SCAN_WAIT_UNTIL))}")
        win = {"flags": flags, "family": name, "gated": True}          # passed in s{n}: no new gate run
        if info.get("fast_toks"):
            win["known"] = {"tok_s": info["fast_toks"]}                # and no new bench run
        # s11 bench (host): host 1.94 s/step vs TPU 1.20 s/step -> the HOST is the bottleneck. A rematerialised
        # block is traced twice (forward, then again in backward), so fewer of them cuts host AND device work with
        # the same maths. Bench order = priority: the --bench-min cap drops the tail in a short session.
        rungs = [["base", {"flags": ["--batch", "16", "--grad-accum", "4"], "known": {"tok_s": 7719}}],
                 [name, win]]
        if (ROOT / "kaggle" / "EMBCOLS_CPU_OK").exists():
            # batch 64 at ~40k tok/s failed the gate only on the embedding gradient (s10 134%, s11 56%): the same
            # setting with the table split by columns, so its scatter-add backward stays on each core
            rungs.append(["b64ec", {"flags": ["--batch", "64", "--grad-accum", "1", "--draw", "16", "--loss", "fused",
                                              "--prefetch", "8", "--fuse-opt", "--remat-layers", "22", "--emb-shard", "cols"],
                                    "family": "embcols"}])
            # bigger loss chunks: 4-8 head+CE pieces per sequence instead of 16 = fewer ops to trace, bigger matmuls
            # (more temporary logits memory: an OOM is recorded and skipped)
            for c in ("256", "128"):
                rungs.append(["b64ec_c" + c, {"flags": rungs[-1 if c == "256" else -2][1]["flags"] + ["--loss-chunk", c],
                                              "family": "embcols"}])
        if "--batch" in flags and flags[flags.index("--batch") + 1] == "16" and "--grad-accum" in flags:
            # half the micro-steps = half the host tracing per step (s11: host 1.94 s vs TPU 1.20 s per step);
            # plain loss + full remat like host. If the embedding gradient differs like b64's, the gate rejects it.
            b32 = [f for f in flags]
            b32[b32.index("--batch") + 1], b32[b32.index("--grad-accum") + 1] = "32", "2"
            rungs += [["b32", {"flags": b32, "family": "b32"}],
                      ["b32_r16", {"flags": b32 + ["--remat-layers", "16"], "family": "b32"}],
                      ["b32_r16_mtp4", {"flags": b32 + ["--remat-layers", "16", "--mtp-stride", "4"],
                                        "family": "b32_mtp4"}]]
        if "--remat-layers" not in flags:
            # batch 16 = 2 sequences per core: activations of all 24 blocks may fit (an OOM is recorded and skipped)
            rungs += [[name + "_r0", {"flags": flags + ["--remat-layers", "0"], "family": "remat"}],
                      [name + "_r8", {"flags": flags + ["--remat-layers", "8"], "family": "remat"}],
                      [name + "_r8_mtp4", {"flags": flags + ["--remat-layers", "8", "--mtp-stride", "4"],
                                           "family": "remat_mtp4"}],
                      [name + "_r16", {"flags": flags + ["--remat-layers", "16"], "family": "remat"}]]
        # (no plain host_mtp4: host is CPU-bound, so less TPU work alone does not make its step faster)
        if scan_modes:
            # scan over layers passed on CPU: its rungs go right after b64ec (bench order = priority under the cap);
            # same families as the scan trial, which this session then also counts as done
            sc = [r for r in scan_trial_rungs(info, scan_modes)[2:] if not r[0].endswith("_scansave")]
            if (ROOT / "kaggle" / "EMBCOLS_CPU_OK").exists():
                b64s = _drop(rungs[2][1]["flags"], "--remat-layers") + ["--scan-layers", "mincut"]
                sc.append(["b64ec_scan", {"flags": b64s, "family": "scan_b64"}])
            at = 3 if (ROOT / "kaggle" / "EMBCOLS_CPU_OK").exists() else 2
            rungs[at:at] = sc
        rj = ROOT / "kaggle" / f"v8_s{nxt}_rungs.json"; rj.write_text(json.dumps(rungs, indent=1))
        # JAX speed bench (2026-12-30, CPU-tested: kaggle/JAX_BENCH_CPU_OK): the V8 step in JAX, timed first in the
        # speed phase. A short session pays for it with fewer torch rungs and gate tries, so it still trains.
        jb = JAX_CPU_OK.exists() and not JAX_DONE.exists()
        cmd += ["--speed", "--rungs-json", str(rj), "--gate-tries", "2" if jb else "3",
                "--bench-min", ("15" if jb else "50" if scan_modes else "40") if budget < 4 else "60"]   # a short
        if jb:                                                                           # session keeps most of
            cmd += ["--jax-bench", "10" if budget < 4 else "16"]                         # itself for training
        mark = [trial]
        if scan_modes:
            mark.append(SCAN_TRIAL)
        if jb:
            mark.append(JAX_DONE)
    elif info["fast"] and JAX_CPU_OK.exists() and JAX_TRAIN_OK.exists() and not JAX_TRIAL.exists() and budget >= TRIAL_MIN_H:
        # JAX trainer trial (2026-12-30): the last winner (gated, speed known) against the JAX settings. Same
        # checkpoint, same data, same gate (tools/v8_gate.py against the s1-s9 reference); a pass trains with it, and
        # if it stops mid-run the runner goes on with the earlier winner. The checkpoint format is shared, so either
        # trainer resumes the other's.
        name, flags = info["fast"]
        win = {"flags": flags, "family": name, "gated": True}
        if info.get("fast_toks"):
            win["known"] = {"tok_s": info["fast_toks"]}
        jr, ef = jax_trial_rungs(), embfix_rungs()
        # bench order = priority under the bench cap: the two main JAX settings, then the embedding fix, then the rest
        rungs = [["base", {"flags": ["--batch", "16", "--grad-accum", "4"], "known": {"tok_s": 7719}}], [name, win]] + \
            jr[:2] + ef + jr[2:]
        rj = ROOT / "kaggle" / f"v8_s{nxt}_rungs.json"; rj.write_text(json.dumps(rungs, indent=1))
        cmd += ["--speed", "--rungs-json", str(rj), "--gate-tries", "4" if ef else "3",
                "--bench-min", "40" if budget < 4 else ("70" if ef else "60")]
        mark = [JAX_TRIAL]
        if ef and not EMBGRAD_DONE.exists():
            cmd += ["--embgrad-min", "20"]
            mark.append(EMBGRAD_DONE)
    elif info["fast"] and SCAN_OK.exists() and not SCAN_TRIAL.exists() and budget >= TRIAL_MIN_H:
        rungs = scan_trial_rungs(info, SCAN_OK.read_text().splitlines()[0].split())
        rj = ROOT / "kaggle" / f"v8_s{nxt}_rungs.json"; rj.write_text(json.dumps(rungs, indent=1))
        cmd += ["--speed", "--rungs-json", str(rj), "--gate-tries", "3", "--bench-min", "40" if budget < 4 else "60"]
        mark = SCAN_TRIAL
    elif info["fast"]:
        cmd += ["--fast", json.dumps(info["fast"])]
    cmd += mix_args
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **QUIET)
    if r.returncode != 0:
        return f"build of s{nxt} FAILED: {(r.stderr or r.stdout)[-300:]}"
    if dry:
        return f"dry run: built s{nxt} ({'reusing ' + info['fast'][0] if info['fast'] else 's1-s9 path'}{mix_note}), not pushed"
    out = kaggle("kernels", "push", "-p", f"kaggle/v8_train_tpu_s{nxt}", timeout=600)
    if "successfully" not in out.lower():
        return f"push of s{nxt} FAILED: {out[-300:]}"
    (ROOT / "kaggle" / f"v8_train_tpu_s{nxt}" / "PUSHED").write_text(time.strftime("%c") + "\n")
    for mk in (mark if isinstance(mark, list) else [mark] if mark is not None else []):
        mk.write_text(time.strftime("%c") + f" s{nxt}\n")
    if mix_mult is not None:
        _steer().ledger_pushed(str(LEDGER), nxt, mix_mult)
    if hq_entry is not None:
        HQ_LEDGER.write_text(json.dumps((json.loads(HQ_LEDGER.read_text()) if HQ_LEDGER.exists() else []) + [hq_entry], indent=1))
    return (f"PUSHED s{nxt} (resumes s{n} at step {info['step']}; {'reusing ' + info['fast'][0] if info['fast'] else 's1-s9 path'}; "
            f"{budget} h of {left} h TPU left{mix_note})")


def push_preview(n: int, info: dict, dry: bool) -> str:
    d = ROOT / "kaggle" / "v8_preview_1"
    if n != PREVIEW_AFTER or (d / "PUSHED").exists():
        return ""
    cmd = [sys.executable, "tools/build_kaggle_v8_tpu_runner.py", "--session", str(n + 1), "--prev",
           f"{USER}/zyrnexa-v8-train-tpu-s{n}", "--kernel-id", f"{USER}/{PREVIEW_ID}", "--kernel-dir", str(d),
           "--total-h", "2.5", "--extra", f"--decay-steps {PREVIEW_STEPS}"
           + (f" --decay-start {info['step']}" if info["step"] else "")]
    if info["fast"]:
        cmd += ["--fast", json.dumps(info["fast"])]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **QUIET)
    if r.returncode != 0:
        return f"preview build FAILED: {(r.stderr or r.stdout)[-300:]}"
    if dry:
        return f"dry run: built the V8 preview from s{n} ({PREVIEW_STEPS} cool-down steps), not pushed"
    out = kaggle("kernels", "push", "-p", str(d), timeout=600)
    if "successfully" not in out.lower():
        return f"preview push FAILED: {out[-300:]}"
    (d / "PUSHED").write_text(time.strftime("%c") + "\n")
    return f"PUSHED the V8 preview (cool-down of s{n}, {PREVIEW_STEPS} steps)"


def load_lanes() -> dict:
    """Other Kaggle lanes kept out of the public repo (tools/zx_chain_lanes.py), run with this script's helpers."""
    f = ROOT / "tools" / "zx_chain_lanes.py"
    if not f.exists():
        return {}
    ns = dict(globals())
    exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), ns)  # noqa: S102 (a local file of this project)
    return ns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = []
    try:
        check_embcols(a.dry_run)
        try:
            check_hq_dd(a.dry_run)
        except Exception as e:  # noqa: BLE001
            note(f"HQ filter check error: {type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        note(f"emb-shard cols test check failed: {str(e)[:200]}")
    try:
        check_scan(a.dry_run)
    except Exception as e:  # noqa: BLE001
        note(f"scan-layers test check failed: {str(e)[:200]}")
    try:
        check_exam(a.dry_run)
    except Exception as e:  # noqa: BLE001
        note(f"exam lane check failed: {str(e)[:200]}")
    n = last_v8_session()
    st = status(v8_ref(n))
    action = "waiting"
    if st == "COMPLETE":
        info = read_session(n)
        if info["saved"] and info["exit0"]:
            pv = push_preview(n, info, a.dry_run)
            if pv:
                note(pv)
            action = push_next(n, info, a.dry_run)
            note(action)
            if action.startswith("PUSHED"):
                n, st = n + 1, "QUEUED (just pushed)"
        else:
            action = f"s{n} finished WITHOUT a clean save (saved={info['saved']}, exit0={info['exit0']}): check it by hand"
            note(action)
    elif st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
        action = f"s{n} ended {st}: not chained, check it by hand"
        note(action)
    rows.append(("V8 (TPU)", f"s{n}", st, action))
    for k in STALE:
        try:
            sst = status(k)
        except Exception as e:  # noqa: BLE001
            sst = f"UNKNOWN ({str(e)[:60]})"
        if sst in ("RUNNING",):
            note(f"STALE run {k} STARTED: stop it in Kaggle > View Active Events (it only burns TPU quota)")
        rows.append(("stale (must not run)", k, sst, "STOP IT in Active Events" if sst == "RUNNING" else ""))
    lanes = load_lanes()
    if lanes:
        rows += lanes["lane_rows"](a)
    if (ROOT / "kaggle" / "v8_preview_1" / "PUSHED").exists():
        rows.append(("V8 preview", PREVIEW_ID, status(PREVIEW_ID), ""))
    for k in WATCH + lanes.get("WATCH", []):
        rows.append(("watch", k, status(k), ""))
    lines = [f"# ZYRNEXA runs  ({time.strftime('%Y-%m-%d %H:%M')})", "", "| lane | run | status | note |", "|---|---|---|---|"]
    lines += [f"| {a_} | {b} | {c} | {d} |" for a_, b, c, d in rows]
    BOARD.parent.mkdir(parents=True, exist_ok=True)
    BOARD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
