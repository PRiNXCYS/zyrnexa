"""ZYRNEXA self-improvement, part 2: the gate. Did a change make the model better without making it forget?

python selfimprove/gate.py BEFORE_scores.json AFTER_scores.json [--targets code_python,enwiki] [--out verdict.json]

Compares the two checkpoints on the SEALED half of the frozen exam, passage by passage (paired), per topic:
  delta = change in the topic's bits per byte (negative = better), with a bootstrap confidence interval.
Rules (all must hold for PASS):
  1. no forgetting: no topic is confidently worse (99% CI above 0) by more than --forget-tol bpb
  2. overall: the average change over topics (each topic counts the same) is not confidently worse than
     --overall-tol (95% CI)
  3. targets (only for study sessions aimed at topics): each target is confidently better (99% CI below 0) by at
     least --min-gain bpb
Score files taken on different exams (sha mismatch) are refused.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exam_core import load_scores  # noqa: E402

LN2 = math.log(2)


def paired(before: dict, after: dict, half: str = "exam") -> dict:
    """topic -> (nats_before, nats_after, bytes) arrays over passages scored in both files"""
    out: dict[str, list] = {}
    for pid, a in after["per_passage"].items():
        b = before["per_passage"].get(pid)
        t, h, _ = pid.rsplit("/", 2)
        if h != half or a is None or b is None:
            continue
        if a[1] != b[1]:
            raise ValueError(f"{pid}: byte counts differ ({b[1]} vs {a[1]}): not the same passage")
        out.setdefault(t, []).append((b[0], a[0], a[1]))
    return {t: np.array(v, dtype=np.float64) for t, v in out.items()}


def judge(before: dict, after: dict, targets: list[str] | None = None, forget_tol: float = 0.01,
          overall_tol: float = 0.002, min_gain: float = 0.0, n_boot: int = 4000, seed: int = 0) -> dict:
    if before["exam_sha"] != after["exam_sha"]:
        raise ValueError("the two score files were taken on different exams: refusing to compare")
    data = paired(before, after)
    if not data:
        raise ValueError("no passages scored in both files")
    rng = np.random.default_rng(seed)
    topics, boots = {}, []
    for t, arr in sorted(data.items()):
        nb, na, by = arr[:, 0], arr[:, 1], arr[:, 2]
        n = len(arr)
        bpb_b, bpb_a = nb.sum() / LN2 / by.sum(), na.sum() / LN2 / by.sum()
        idx = rng.integers(0, n, size=(n_boot, n))
        d_boot = ((na[idx].sum(1) - nb[idx].sum(1)) / LN2 / by[idx].sum(1))
        boots.append(d_boot)
        lo99, hi99 = np.percentile(d_boot, [0.5, 99.5])
        topics[t] = {"n": n, "bpb_before": round(bpb_b, 5), "bpb_after": round(bpb_a, 5),
                     "delta": round(bpb_a - bpb_b, 5), "ci99": [round(lo99, 5), round(hi99, 5)]}
    overall_boot = np.mean(np.stack(boots), axis=0)
    overall = float(np.mean([v["delta"] for v in topics.values()]))
    lo95, hi95 = np.percentile(overall_boot, [2.5, 97.5])
    fails, notes = [], []
    for t, v in topics.items():
        if v["ci99"][0] > 0 and v["delta"] > forget_tol:
            v["flag"] = "FORGOT"
            fails.append(f"forgot {t}: {v['bpb_before']:.4f} -> {v['bpb_after']:.4f} bpb (+{v['delta']:.4f})")
        elif v["ci99"][1] < 0:
            v["flag"] = "better"
        elif v["ci99"][0] > 0:
            v["flag"] = "worse (small)"
            notes.append(f"{t} slightly worse (+{v['delta']:.4f}, under the {forget_tol} limit)")
        else:
            v["flag"] = "same"
    if hi95 > overall_tol:
        fails.append(f"not better overall: average change {overall:+.4f} bpb (95% CI {lo95:+.4f} .. {hi95:+.4f})")
    for t in targets or []:
        v = topics.get(t)
        if v is None:
            fails.append(f"target {t} is not in the exam")
        elif not (v["ci99"][1] < 0 and -v["delta"] >= min_gain):
            fails.append(f"target {t} did not clearly improve ({v['delta']:+.4f} bpb, CI {v['ci99'][0]:+.4f} .. "
                         f"{v['ci99'][1]:+.4f})")
    n_better = sum(v["flag"] == "better" for v in topics.values())
    n_worse = sum(v["flag"] in ("FORGOT", "worse (small)") for v in topics.values())
    return {"verdict": "PASS" if not fails else "FAIL", "fails": fails, "notes": notes,
            "overall_delta": round(overall, 5), "overall_ci95": [round(float(lo95), 5), round(float(hi95), 5)],
            "topics_better": n_better, "topics_worse": n_worse, "topics_total": len(topics),
            "before": {k: before.get(k) for k in ("step", "tokens_seen", "label")},
            "after": {k: after.get(k) for k in ("step", "tokens_seen", "label")},
            "rules": {"forget_tol": forget_tol, "overall_tol": overall_tol, "min_gain": min_gain,
                      "targets": targets or []},
            "exam_sha": after["exam_sha"], "topics": topics}


def show(v: dict) -> str:
    rows = [f"GATE {v['verdict']}: {v['before'].get('label') or v['before'].get('step')} -> "
            f"{v['after'].get('label') or v['after'].get('step')} | average change {v['overall_delta']:+.4f} bpb "
            f"(95% CI {v['overall_ci95'][0]:+.4f} .. {v['overall_ci95'][1]:+.4f}) | better {v['topics_better']}, "
            f"worse {v['topics_worse']}, of {v['topics_total']} topics"]
    rows += [f"  FAIL: {f}" for f in v["fails"]] + [f"  note: {n}" for n in v["notes"]]
    rows.append(f"  {'topic':28s} {'before':>8s} {'after':>8s} {'change':>8s}  flag")
    for t, x in sorted(v["topics"].items(), key=lambda kv: kv[1]["delta"]):
        rows.append(f"  {t:28s} {x['bpb_before']:8.4f} {x['bpb_after']:8.4f} {x['delta']:+8.4f}  {x['flag']}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before"); ap.add_argument("after")
    ap.add_argument("--targets", default="")
    ap.add_argument("--forget-tol", type=float, default=0.01)
    ap.add_argument("--overall-tol", type=float, default=0.002)
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    v = judge(load_scores(a.before), load_scores(a.after), [t for t in a.targets.split(",") if t],
              a.forget_tol, a.overall_tol, a.min_gain)
    print(show(v))
    if a.out:
        json.dump(v, open(a.out, "w", encoding="utf-8"), indent=1)
    sys.exit(0 if v["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
