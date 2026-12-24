"""Compare two eval_full.json files (eval_fast.py --mode full) sentence by sentence.

Per language and direction: chrF of A and B, B - A, and a paired bootstrap 95% interval of B - A (resampling
sentences, 2000 rounds). "better"/"worse" only when the interval excludes 0; otherwise "same (noise)".
Bootstrap uses per-sentence n-gram counts, so every resample is exactly eval_ph.chrf of that resample.
Run: python training/ph/compare_eval.py eval_full_s5.json eval_full.json [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ph import _ngrams  # noqa: E402

N_MAX, BETA = 6, 2.0


def stats(h: str, r: str) -> list[tuple[int, int, int]]:
    out = []
    for n in range(1, N_MAX + 1):
        hn, rn = _ngrams(h, n), _ngrams(r, n)
        out.append((sum((hn & rn).values()), sum(hn.values()), sum(rn.values())))
    return out


def chrf_from(sums: list[list[int]]) -> float:
    """Same formula as eval_ph.chrf, from summed (match, hyp_total, ref_total) per n-gram order."""
    ps, rs = [], []
    for match, hyp_total, ref_total in sums:
        if ref_total == 0:
            continue
        ps.append(match / hyp_total if hyp_total else 0.0)
        rs.append(match / ref_total)
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    return round(100 * (1 + BETA ** 2) * p * r / (BETA ** 2 * p + r), 4)


def total(rows, idx) -> list[list[int]]:
    s = [[0, 0, 0] for _ in range(N_MAX)]
    for i in idx:
        for n, (m, h, r) in enumerate(rows[i]):
            s[n][0] += m
            s[n][1] += h
            s[n][2] += r
    return s


def paired(a_stats, b_stats, rounds: int = 2000, seed: int = 0):
    n = len(a_stats)
    full = range(n)
    a, b = chrf_from(total(a_stats, full)), chrf_from(total(b_stats, full))
    rng = random.Random(seed)
    diffs = []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(chrf_from(total(b_stats, idx)) - chrf_from(total(a_stats, idx)))
    diffs.sort()
    return a, b, diffs[int(0.025 * rounds)], diffs[int(0.975 * rounds) - 1]


def by_key(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = defaultdict(dict)
    for s in d["sentences"]:
        out[(s["lang"], s["dir"])][s["src"]] = (s["hyp"], s["ref"])
    return out


def compare(path_a: str, path_b: str, rounds: int = 2000) -> list[dict]:
    A, B = by_key(path_a), by_key(path_b)
    rows = []
    for key in sorted(set(A) & set(B)):
        common = sorted(set(A[key]) & set(B[key]))
        if not common:
            continue
        a_st = [stats(A[key][s][0], A[key][s][1]) for s in common]
        b_st = [stats(B[key][s][0], B[key][s][1]) for s in common]
        a, b, lo, hi = paired(a_st, b_st, rounds)
        verdict = "better" if lo > 0 else "worse" if hi < 0 else "same (noise)"
        rows.append({"lang": key[0], "dir": key[1], "n": len(common), "a": a, "b": b, "diff": round(b - a, 2),
                     "ci95": [round(lo, 2), round(hi, 2)], "verdict": verdict})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--json", default="")
    x = ap.parse_args()
    rows = compare(x.a, x.b, x.rounds)
    print(f"{'lang':5s} {'dir':9s} {'n':>4s} {'A':>6s} {'B':>6s} {'B-A':>6s}  95% interval   verdict")
    for r in rows:
        print(f"{r['lang']:5s} {r['dir']:9s} {r['n']:4d} {r['a']:6.1f} {r['b']:6.1f} {r['diff']:+6.2f}  "
              f"[{r['ci95'][0]:+5.2f}, {r['ci95'][1]:+5.2f}]  {r['verdict']}")
    if rows:
        print(f"mean of {len(rows)}: A {sum(r['a'] for r in rows)/len(rows):.2f}  B {sum(r['b'] for r in rows)/len(rows):.2f}")
    if x.json:
        Path(x.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
