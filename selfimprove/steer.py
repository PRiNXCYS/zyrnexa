"""ZYRNEXA self-improvement, part 4: choose the next V8 session's data mix from the frozen exam.

python selfimprove/steer.py --session 13 --scores kaggle/exam/scores --data kaggle/exam/data_summary.json
                            --ledger kaggle/exam/mix_ledger.json --out kaggle/v8_s13_mix.json

Decision, in order:
  1. no exam result for the session just before -> the normal mix (no fresh evidence, so no steering)
  2. the gate FAILED that session -> the normal mix ("revert" if that session was steered; if it was not
     steered the failure means a training problem, flagged as an alert)
  3. no outside reference on the exam yet -> the normal mix
  4. otherwise steer, starting from the multipliers the last session used:
     - only topics "behind, still improving" are raised, by exp(eta x behind), at most 25% per session
       ("behind, stalled" topics need NEW material, more of the same will not help: listed, not raised)
     - a topic is never raised past MAX_PASSES reads of its training text by the end of training
       (projected from what was already read under each session's mix; repeats past ~2-4 passes stop helping)
     - each multiplier stays within 0.5x-2x of the manifests' mix
     - the total sampling mass is kept, so raising some topics lowers the rest a little
The output JSON is what the trainer's --mix-json reads ({"multipliers": {topic: m}}); "normal" decisions write an
empty multiplier set and the chainer then passes no --mix-json at all.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gaps as gaps_mod  # noqa: E402
import gate as gate_mod  # noqa: E402
from exam_core import load_scores  # noqa: E402

STEP = 1.25          # most a multiplier moves in one session (x1.25 up, /1.25 down)
BOUNDS = (0.5, 2.0)  # multiplier range vs the manifests' mix
MAX_PASSES = 2.0     # reads of a topic's training text by the end of training
ETA = 3.0            # factor exp(ETA x behind[bpb]): 0.074 bpb behind -> the full 25%
TOTAL_TOKENS = 20e9  # V8 training target (PLAN_V8)
# focus mode (user 2026-12-30/31: the goal is coding + cybersecurity): only these topics are raised, judged against
# the average FOCUS topic, and a focus topic is never lowered; general text gives up the mass (still >= 0.5x)
FOCUS_PREFIXES = ("code_", "commits_", "docs_")
FOCUS_TOPICS = {"attack", "capec", "cisa_kev", "codeql", "cpython_lib", "ghsa", "jupyter", "mitre_cwe", "nodejs_docs",
                "nuclei", "nvd_cve", "owasp", "owasp_asvs", "owasp_wstg", "postgres", "python_docs", "rfc_all", "sigma",
                "se_askubuntu", "se_codereview", "se_crypto", "se_cs", "se_dba", "se_devops", "se_networkengineering",
                "se_reverseengineering", "se_security", "se_serverfault", "se_softwareengineering", "se_superuser",
                "se_unix"}


def is_focus(t: str) -> bool:
    return t in FOCUS_TOPICS or t.startswith(FOCUS_PREFIXES)


# ------------------------------------------------------------------ ledger: which mix each session trained with
def load_ledger(path: str) -> dict:
    return json.load(open(path, encoding="utf-8")) if path and os.path.exists(path) else {"sessions": {}}


def save_ledger(led: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(led, f, indent=1)
    os.replace(tmp, path)


def ledger_pushed(path: str, session: int, multipliers: dict) -> None:
    """the chainer pushed `session` with these multipliers ({} = the normal mix)"""
    led = load_ledger(path)
    led["sessions"].setdefault(str(session), {}).update({"multipliers": multipliers, "pushed": time.strftime("%c")})
    save_ledger(led, path)


def ledger_trained(path: str, session: int, tokens_start: int, tokens_end: int) -> None:
    led = load_ledger(path)
    led["sessions"].setdefault(str(session), {"multipliers": {}}).update(
        {"tokens_start": int(tokens_start), "tokens_end": int(tokens_end)})
    save_ledger(led, path)


# ------------------------------------------------------------------ data shares and passes
def topic_tables(data: dict) -> tuple[dict, dict]:
    """topic -> train tokens; topic -> [(tokens, manifest weight) per source]"""
    tok, rows = {}, {}
    for r in data["sources"].values():
        tok[r["topic"]] = tok.get(r["topic"], 0) + r["train_tokens"]
        rows.setdefault(r["topic"], []).append((r["train_tokens"], r["weight"]))
    return tok, rows


def shares(rows: dict, mult: dict) -> dict:
    mass = {t: sum(n * w for n, w in rs) * mult.get(t, 1.0) for t, rs in rows.items()}
    tot = sum(mass.values()) or 1.0
    return {t: m / tot for t, m in mass.items()}


def tokens_read(rows: dict, led: dict, tokens_now: float) -> dict:
    """tokens of each topic read so far: ledger sessions with token counts under their mix, the rest (sessions
    before the ledger) under the normal mix"""
    read = {t: 0.0 for t in rows}
    covered = 0.0
    for s in led["sessions"].values():
        if "tokens_end" in s and "tokens_start" in s:
            n = max(0.0, s["tokens_end"] - s["tokens_start"])
            covered += n
            for t, sh in shares(rows, s.get("multipliers") or {}).items():
                read[t] += n * sh
    rest = max(0.0, tokens_now - covered)
    for t, sh in shares(rows, {}).items():
        read[t] += rest * sh
    return read


# ------------------------------------------------------------------ the decision
def _balance(n: dict, mp: dict, target: dict, held: set, step: float, lo: float, hi: float):
    """raised topics move toward their target (a fraction lam of the way, in log space), held topics stay as they
    were, every other topic is scaled by one factor c (each within its own step and bounds), and the total sampling
    mass sum(n x m) stays what it was. lam < 1 only when the other topics cannot give up enough mass."""
    M = sum(n[t] * mp[t] for t in n)
    tol = 1e-9 * M
    rest = [t for t in n if t not in target and t not in held]
    floor = {t: max(lo, mp[t] / step) for t in rest}
    ceil = {t: min(hi, mp[t] * step) for t in rest}
    floor_mass = sum(n[t] * floor[t] for t in rest)

    def fixed(lam):
        m = {t: mp[t] * (target[t] / mp[t]) ** lam for t in target}
        return m, sum(n[t] * x for t, x in m.items()) + sum(n[t] * mp[t] for t in held)

    lam = 1.0
    if M - fixed(1.0)[1] < floor_mass - tol:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = (a + b) / 2
            a, b = (mid, b) if M - fixed(mid)[1] >= floor_mass - tol else (a, mid)
        lam = a
    m_fixed, fm = fixed(lam)
    need = M - fm

    def rest_m(c):
        return {t: min(ceil[t], max(floor[t], mp[t] * c)) for t in rest}

    a, b = 1.0 / step, 1.0
    for _ in range(60):
        mid = (a + b) / 2
        a, b = (mid, b) if sum(n[t] * x for t, x in rest_m(mid).items()) <= need else (a, mid)
    m = dict(mp)
    m.update(m_fixed)
    m.update(rest_m(a))
    return m, lam, a


def choose(session: int, scores: dict, data: dict, led: dict, total_tokens: float = TOTAL_TOKENS,
           step: float = STEP, bounds=BOUNDS, max_passes: float = MAX_PASSES, eta: float = ETA, focus: bool = False) -> dict:
    """scores: label -> score file (ZYRNEXA sessions labelled s<k>, outside references kind "reference").
    An outside reference trained on far more text is ahead on nearly every topic, so "weak" is relative: a topic
    is raised when it is further behind than the average topic AND still improving (DoReMi-style). Stalled topics
    keep their weight exactly; every other topic gives up a little, the same fraction for all."""
    out = {"session": session, "created": time.strftime("%Y-%m-%d %H:%M"), "multipliers": {}, "reasons": [],
           "mode": "focus" if focus else "relative"}
    prev_s, last_s = f"s{session - 2}", f"s{session - 1}"
    last_led = led["sessions"].get(str(session - 1), {})
    was_steered = bool(last_led.get("multipliers"))
    m_prev = dict(last_led.get("multipliers") or {})
    ours = {k: v for k, v in scores.items() if v.get("kind", "zyrnexa") == "zyrnexa"}
    refs = [v for v in scores.values() if v.get("kind") == "reference"]
    if last_s not in ours:
        out.update(decision="normal", reasons=[f"no exam result for {last_s}: no fresh evidence, so the normal mix"])
        return out
    earlier = sorted((k for k in ours if k != last_s and k[1:].isdigit() and int(k[1:]) < session - 1),
                     key=lambda k: int(k[1:]))
    if not earlier:
        out.update(decision="normal", reasons=[f"no earlier exam result to judge {last_s} against"])
        return out
    base_s = prev_s if prev_s in ours else earlier[-1]
    v = gate_mod.judge(ours[base_s], ours[last_s])
    out["gate"] = {"verdict": v["verdict"], "fails": v["fails"], "before": base_s, "after": last_s,
                   "overall_delta": v["overall_delta"], "topics_better": v["topics_better"],
                   "topics_worse": v["topics_worse"], "topics_total": v["topics_total"]}
    if v["verdict"] != "PASS":
        if was_steered:
            out.update(decision="revert", reasons=[f"gate FAILED {base_s} -> {last_s} after a steered session: "
                                                   "back to the normal mix"] + v["fails"])
        else:
            out.update(decision="normal", alert=True, reasons=[f"gate FAILED {base_s} -> {last_s} on the NORMAL mix: "
                                                               "a training problem, check the session"] + v["fails"])
        return out
    if not refs:
        out.update(decision="normal", reasons=["no outside reference scored on the exam yet: cannot tell how far behind"])
        return out
    g = gaps_mod.analyse([ours[base_s], ours[last_s]] + refs)
    gt = g["topics"]
    tok, rows = topic_tables(data)
    lo, hi = bounds
    n = {t: sum(k * w for k, w in rs) for t, rs in rows.items()}
    mp = {t: min(hi, max(lo, float(m_prev.get(t, 1.0)))) for t in rows}
    M = sum(n[t] * mp[t] for t in rows)
    tokens_now = float(ours[last_s].get("tokens_seen") or 0)
    read = tokens_read(rows, led, tokens_now)
    remaining = max(0.0, total_tokens - tokens_now)
    gaps_seen = [r["behind"] for t, r in gt.items() if r.get("behind") is not None and (not focus or is_focus(t))]
    avg = sum(gaps_seen) / len(gaps_seen) if gaps_seen else 0.0
    target, held, why = {}, set(), {}
    for t in rows:
        r = gt.get(t)
        if r is None:
            why[t] = "not in the exam"
            continue
        verdict = r.get("verdict", "")
        if focus and not is_focus(t):
            why[t] = "general topic (focus mode: never raised, gives up mass, bounds still apply)"
            continue
        if verdict.startswith("behind, still improving"):
            extra = r["behind"] - avg
            if extra <= 0:
                why[t] = f"behind {r['behind']:+.3f} bpb, less than the average topic ({avg:+.3f}): not raised"
                continue
            want = min(hi, mp[t] * min(step, math.exp(eta * extra)))
            cap = (max_passes * tok[t] - read[t]) * M / max(remaining * n[t], 1.0)  # multiplier at the passes limit
            why[t] = f"behind {r['behind']:+.3f} bpb ({extra:+.3f} past the average), still improving: raise"
            if want > cap:
                p = (read[t] + remaining * n[t] * want / M) / max(tok[t], 1)
                why[t] += f", but that would read its text {p:.2f}x by the end (limit {max_passes}x)"
                want = max(mp[t], min(want, cap))
                if want <= mp[t] * (1 + 1e-9):
                    held.add(t)
                    why[t] += ": kept as it was"
                    continue
                why[t] += ": raised only up to the limit"
            target[t] = want
        elif verdict.startswith("behind, stalled"):
            held.add(t)
            why[t] = (f"behind {r['behind']:+.3f} bpb but stalled: needs NEW material, more of the same will not "
                      "help; kept as it was")
        else:
            why[t] = verdict
    if focus:                                       # a focus topic that is not raised is held: never lowered
        for t in rows:
            if is_focus(t) and t not in target and t not in held:
                held.add(t)
                why[t] += " (focus topic: kept, never lowered)"
    m, lam, c = _balance(n, mp, target, held, step, lo, hi)
    if target and lam < 1 - 1e-6:
        for t in target:
            why[t] += f" (to {lam:.0%} of the step: the other topics could not give up more)"
    sh0, sh1 = shares(rows, {}), shares(rows, m)
    per = {}
    for t in rows:
        per[t] = {"multiplier": round(m[t], 4), "previous": round(mp[t], 4),
                  "share_normal": round(sh0[t], 6), "share_next": round(sh1[t], 6),
                  "read_so_far": round(read[t] / max(tok[t], 1), 3),
                  "passes_by_end": round((read[t] + remaining * sh1[t]) / max(tok[t], 1), 3), "why": why[t]}
        if t in gt:
            per[t].update({k: gt[t].get(k) for k in ("behind", "progress_per_btok", "verdict")})
    moved = {t: round(x, 4) for t, x in m.items() if abs(x - 1.0) > 1e-3}
    up = sum(1 for t in rows if m[t] > mp[t] * (1 + 1e-4))
    down = sum(1 for t in rows if m[t] < mp[t] * (1 - 1e-4))
    out.update(decision="steer" if moved else "normal", multipliers=moved, per_topic=per, average_behind=round(avg, 4),
               references=g["references"], exam_sha=g["exam_sha"],
               reasons=[f"gate PASSED {base_s} -> {last_s}; average gap to the best reference {avg:+.3f} bpb; {up} topics "
                        f"raised, {len(held)} kept as they were, {down} lowered (x{c:.3f}) to keep the total"] if moved
               else ["gate passed but no topic is both further behind than average and still improving: the normal mix"])
    return out


def load_library(d: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "**", "scores_*.json"), recursive=True)):
        s = load_scores(p)
        lab = s.get("label") or os.path.basename(p)[7:-5]
        if lab in out and out[lab]["exam_sha"] != s["exam_sha"]:
            raise ValueError(f"two score files for {lab} from different exams")
        out[lab] = s
    shas = {s["exam_sha"] for s in out.values()}
    if len(shas) > 1:
        raise ValueError(f"score library mixes exams: {shas}")
    return out


def show(mx: dict) -> str:
    rows = [f"MIX for s{mx['session']}: {mx['decision'].upper()}" + (" (ALERT)" if mx.get("alert") else "")]
    rows += [f"  {r}" for r in mx["reasons"]]
    if mx.get("per_topic"):
        top = sorted(mx["per_topic"].items(), key=lambda kv: -kv[1]["multiplier"])
        rows.append(f"  {'topic':28s} {'mult':>6s} {'prev':>6s} {'share':>7s} {'passes':>6s}  why")
        for t, r in (top if len(top) <= 16 else top[:12] + [("...", None)] + top[-4:]):
            if r is None:
                rows.append("  ...")
                continue
            rows.append(f"  {t:28s} {r['multiplier']:6.3f} {r['previous']:6.3f} {100 * r['share_next']:6.2f}% "
                        f"{r['passes_by_end']:6.2f}  {r['why']}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--scores", required=True, help="folder with scores_*.json (V8 sessions + references)")
    ap.add_argument("--data", required=True, help="data_summary.json from the zyrnexa-v8-data-summary kernel")
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-tokens", type=float, default=TOTAL_TOKENS)
    ap.add_argument("--focus", action="store_true", help="focus mode: raise only lagging code/security topics, never lower them")
    a = ap.parse_args()
    mx = choose(a.session, load_library(a.scores), json.load(open(a.data, encoding="utf-8")), load_ledger(a.ledger),
                a.total_tokens, focus=a.focus)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(mx, f, indent=1)
    print(show(mx))


if __name__ == "__main__":
    main()
