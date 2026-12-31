"""ZYRNEXA self-improvement, part 3: find the weak topics (the PROBE half only; the sealed half stays for the gate).

python selfimprove/gaps.py SCORES.json [MORE_SCORES.json ...] [--exam exam_v1.json] [--out gaps.json]

Takes any number of score files: ZYRNEXA checkpoints (kind "zyrnexa", ordered by tokens seen) and outside
measuring sticks scored on the same passages (kind "reference"; never trained on, never copied). Per topic:
  bpb       ZYRNEXA's latest bits per byte (lower = better)
  progress  bpb gained per billion training tokens since the previous checkpoint
  behind    ZYRNEXA's bpb minus the best reference's (how much is learnable at this size but not learned yet)
and a verdict:
  behind + still improving  -> more of the same data helps: keep going
  behind + stalled          -> the data it has is used up for this topic: needs new or better study material
  level                     -> not behind (or no reference yet)
With --exam, also a suggested data mix for the next session (DoReMi-style: topics further behind get more weight,
each weight kept within 0.5x-2x of today's). The suggestion is never applied by this script.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exam_core import load_scores, topic_bpb  # noqa: E402

STALL = 0.002      # bpb per billion tokens: slower than this counts as stalled
BEHIND = 0.02      # bpb: further behind the best reference than this counts as behind


def analyse(files: list[dict], exam: dict | None = None, eta: float = 3.0) -> dict:
    shas = {f["exam_sha"] for f in files}
    if len(shas) != 1:
        raise ValueError("score files from different exams")
    ours = sorted([f for f in files if f.get("kind", "zyrnexa") == "zyrnexa"], key=lambda f: f.get("tokens_seen") or 0)
    refs = [f for f in files if f.get("kind") == "reference"]
    if not ours:
        raise ValueError("no ZYRNEXA score file given")
    now = ours[-1]
    common = None
    for f in ours[-2:] + refs:          # compare on passages every file scored
        ids = {k for k, v in f["per_passage"].items() if v is not None and "/probe/" in k}
        common = ids if common is None else common & ids
    b_now = topic_bpb(now, "probe", common)
    b_prev = topic_bpb(ours[-2], "probe", common) if len(ours) > 1 else {}
    dtok = ((now.get("tokens_seen") or 0) - (ours[-2].get("tokens_seen") or 0)) / 1e9 if len(ours) > 1 else 0.0
    ref_b = {}
    for f in refs:
        for t, (b, _) in topic_bpb(f, "probe", common).items():
            if t not in ref_b or b < ref_b[t][0]:
                ref_b[t] = (b, f.get("label") or f.get("model"))
    rows = {}
    for t, (b, n) in b_now.items():
        r = {"bpb": round(b, 4), "n": n}
        if t in b_prev and dtok > 0:
            r["progress_per_btok"] = round((b_prev[t][0] - b) / dtok, 4)
        if t in ref_b:
            r["behind"] = round(b - ref_b[t][0], 4)
            r["best_ref"] = ref_b[t][1]
        prog, beh = r.get("progress_per_btok"), r.get("behind")
        if beh is not None and beh > BEHIND:
            r["verdict"] = ("behind, stalled: needs new study material" if prog is not None and prog < STALL
                            else "behind, still improving: keep going")
        elif beh is not None:
            r["verdict"] = "level with the best reference"
        elif prog is not None:
            r["verdict"] = "stalled (no reference yet)" if prog < STALL else "improving (no reference yet)"
        else:
            r["verdict"] = "one checkpoint, no reference: nothing to compare yet"
        rows[t] = r
    key = (lambda kv: -kv[1].get("behind", -9)) if ref_b else (lambda kv: kv[1].get("progress_per_btok", 9))
    ranked = dict(sorted(rows.items(), key=key))
    out = {"exam_sha": now["exam_sha"], "now": {k: now.get(k) for k in ("label", "step", "tokens_seen")},
           "prev": ({k: ours[-2].get(k) for k in ("label", "step", "tokens_seen")} if len(ours) > 1 else None),
           "references": [f.get("label") or f.get("model") for f in refs], "passages_compared": len(common or ()),
           "topics": ranked}
    if exam is not None and ref_b:
        w0 = {t: exam["meta"][t]["mix_weight"] for t in rows if t in exam.get("meta", {})}
        raw = {t: w0[t] * math.exp(eta * max(0.0, rows[t].get("behind", 0.0))) for t in w0}
        s0, s1 = sum(w0.values()), sum(raw.values())
        out["suggested_mix"] = {t: round(min(2 * w0[t], max(0.5 * w0[t], raw[t] * s0 / s1)), 4) for t in w0}
    return out


def show(g: dict) -> str:
    head = (f"WEAK TOPICS for {g['now'].get('label') or g['now'].get('step')} on {g['passages_compared']} probe passages"
            + (f" | vs {', '.join(map(str, g['references']))}" if g["references"] else " | no outside reference yet"))
    rows = [head, f"  {'topic':28s} {'bpb':>7s} {'behind':>7s} {'gain/Btok':>9s}  verdict"]
    for t, r in g["topics"].items():
        beh = f"{r['behind']:+7.3f}" if "behind" in r else "      -"
        pr = f"{r['progress_per_btok']:9.4f}" if "progress_per_btok" in r else "        -"
        rows.append(f"  {t:28s} {r['bpb']:7.4f} {beh} {pr}  {r['verdict']}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--exam", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    exam = json.load(open(a.exam, encoding="utf-8")) if a.exam else None
    g = analyse([load_scores(p) for p in a.scores], exam)
    print(show(g))
    if a.out:
        json.dump(g, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
