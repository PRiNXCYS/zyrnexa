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
V8_FLAGS = ["--save-local", "--extra", "--log-every 50"]   # 2026-12-29: 1 host sync per 50 steps, not 10 (~5% on the device-bound path)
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
    kaggle("kernels", "output", f"{USER}/zyrnexa-v8-train-tpu-s{n}", "-p", str(d), "--file-pattern", SMALL, "-o", "-q",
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


def push_next(n: int, info: dict, dry: bool) -> str:
    nxt = n + 1
    left = tpu_left_h()
    budget = session_budget(left)
    if budget is None:
        return (f"s{nxt} not pushed: TPU quota left {left}h is too little (or unreadable); waits for the Saturday reset"
                if left is not None else f"s{nxt} not pushed: could not read the TPU quota")
    cmd = [sys.executable, "tools/build_kaggle_v8_tpu_runner.py", "--session", str(nxt),
           "--prev", f"{USER}/zyrnexa-v8-train-tpu-s{n}", *V8_FLAGS, "--total-h", str(budget)]
    trial = ROOT / "kaggle" / "MTP_TRIAL_DONE"
    if info["fast"] and not trial.exists() and budget >= TRIAL_MIN_H:
        # (a short end-of-week session would spend most of itself benching: it trains with the winner instead,
        #  and the trial waits for the next full session)
        # one-time trial (2026-12-29): the last session's winner, with and without the sampled MTP loss
        # (--mtp-stride 4, ~20% less compute). The speed phase benches both; the gate (--mtp-sampled limits,
        # strict ce trajectory) decides. Later sessions reuse whatever won, via --fast as before.
        name, flags = info["fast"]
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
        rj = ROOT / "kaggle" / f"v8_s{nxt}_rungs.json"; rj.write_text(json.dumps(rungs, indent=1))
        cmd += ["--speed", "--rungs-json", str(rj), "--gate-tries", "3",
                "--bench-min", "40" if budget < 4 else "60"]   # a short session keeps over half of itself for training
    elif info["fast"]:
        cmd += ["--fast", json.dumps(info["fast"])]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **QUIET)
    if r.returncode != 0:
        return f"build of s{nxt} FAILED: {(r.stderr or r.stdout)[-300:]}"
    if dry:
        return f"dry run: built s{nxt} ({'reusing ' + info['fast'][0] if info['fast'] else 's1-s9 path'}), not pushed"
    out = kaggle("kernels", "push", "-p", f"kaggle/v8_train_tpu_s{nxt}", timeout=600)
    if "successfully" not in out.lower():
        return f"push of s{nxt} FAILED: {out[-300:]}"
    (ROOT / "kaggle" / f"v8_train_tpu_s{nxt}" / "PUSHED").write_text(time.strftime("%c") + "\n")
    if "--speed" in cmd:
        trial.write_text(time.strftime("%c") + f" s{nxt}\n")
    return (f"PUSHED s{nxt} (resumes s{n} at step {info['step']}; {'reusing ' + info['fast'][0] if info['fast'] else 's1-s9 path'}; "
            f"{budget} h of {left} h TPU left)")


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
    except Exception as e:  # noqa: BLE001
        note(f"emb-shard cols test check failed: {str(e)[:200]}")
    n = last_v8_session()
    st = status(f"zyrnexa-v8-train-tpu-s{n}")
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
