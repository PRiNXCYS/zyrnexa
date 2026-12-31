"""Tests for steer.py (made-up exam scores where the right decision is known). python selfimprove/tests_steer.py"""
import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steer  # noqa: E402

SHA = "f" * 64
# The reference is ahead on most topics (as a model trained on far more text is), by different amounts; average gap
# over A-E = (0.15 + 0.10 - 0.005 + 0.15 + 0.03) / 5 = 0.085 bpb.
# A: further behind than average, still improving -> raised. B: behind but stalled -> kept exactly.
# C: level -> gives up a little. E: behind by less than average -> gives up a little.
# D: like A, but its small text is already read too often (weight 1.8) -> capped, kept exactly.
DATA = {"sources": {"pA__A": {"topic": "A", "weight": 1.0, "train_tokens": int(2e9)},
                    "pB__B": {"topic": "B", "weight": 1.0, "train_tokens": int(1e9)},
                    "pC__C": {"topic": "C", "weight": 1.0, "train_tokens": int(12e9)},
                    "pC__C2": {"topic": "C", "weight": 1.0, "train_tokens": int(1e9)},
                    "pD__D": {"topic": "D", "weight": 1.8, "train_tokens": int(5e7)},
                    "pE__E": {"topic": "E", "weight": 1.0, "train_tokens": int(1e9)}}}
TOPICS = ["A", "B", "C", "D", "E"]


def scores(bpb: dict, label: str, tokens, kind="zyrnexa", seed=0):
    rng = np.random.default_rng(seed)
    per = {}
    for t in TOPICS:
        for half, n in (("exam", 40), ("probe", 24)):
            for k in range(n):
                diff = 1.0 + 0.2 * math.sin(7 * k + len(t))          # passage difficulty, same in every file
                per[f"{t}/{half}/{k:03d}"] = [1000 * math.log(2) * bpb[t] * diff * (1 + 0.0005 * rng.standard_normal()),
                                              1000, 250]
    return {"exam_sha": SHA, "kind": kind, "label": label, "step": None, "tokens_seen": tokens, "per_passage": per}


S11 = scores({"A": 1.00, "B": 0.90, "C": 0.80, "D": 1.10, "E": 0.90}, "s11", 3e9)
S12 = scores({"A": 0.99, "B": 0.90, "C": 0.795, "D": 1.09, "E": 0.89}, "s12", 4e9, seed=1)
REF = scores({"A": 0.84, "B": 0.80, "C": 0.80, "D": 0.94, "E": 0.86}, "ref", None, kind="reference", seed=2)


def led(mult12=None):
    return {"sessions": {"12": {"multipliers": mult12 or {}, "tokens_start": int(3e9), "tokens_end": int(4e9)}}}


def mass(m):
    return sum(r["train_tokens"] * r["weight"] * m.get(r["topic"], 1.0) for r in DATA["sources"].values())


def test_steers_the_right_topics_within_the_limits():
    mx = steer.choose(13, {"s11": S11, "s12": S12, "ref": REF}, DATA, led())
    assert mx["decision"] == "steer" and mx["gate"]["verdict"] == "PASS", steer.show(mx)
    p = mx["per_topic"]
    assert p["A"]["multiplier"] > 1.15 and p["A"]["multiplier"] <= 1.25 + 1e-9, p["A"]          # raised, <= 25%
    assert p["B"]["multiplier"] == 1.0 and "stalled" in p["B"]["why"], p["B"]                   # stalled: kept exactly
    assert 1 / 1.25 <= p["C"]["multiplier"] < 1.0, p["C"]                                        # level: a bit less
    assert 1 / 1.25 <= p["E"]["multiplier"] < 1.0 and "less than the average" in p["E"]["why"], p["E"]
    assert p["D"]["multiplier"] == 1.0 and "limit" in p["D"]["why"] and "kept" in p["D"]["why"], p["D"]
    assert abs(mx["average_behind"] - 0.085) < 0.003, mx["average_behind"]
    allm = {t: p[t]["multiplier"] for t in TOPICS}
    assert abs(mass(allm) / mass({}) - 1.0) < 2e-3, mass(allm) / mass({})                       # same total
    assert all(r["passes_by_end"] <= steer.MAX_PASSES + 1e-6 or r["multiplier"] <= r["previous"] + 1e-9
               for r in p.values()), p


def test_steps_build_on_the_last_mix_and_stay_in_bounds():
    prev = {"A": 1.9, "C": 0.9}
    mx = steer.choose(13, {"s11": S11, "s12": S12, "ref": REF}, DATA, led(prev))
    p = mx["per_topic"]
    assert p["A"]["previous"] == 1.9 and p["A"]["multiplier"] <= 2.0 + 1e-9, p["A"]               # 2x bound
    for t in TOPICS:
        r = p[t]
        assert r["previous"] / 1.25 - 1e-9 <= r["multiplier"] <= r["previous"] * 1.25 + 1e-9, (t, r)


def test_normal_mix_without_fresh_evidence():
    assert steer.choose(13, {"s11": S11, "ref": REF}, DATA, led())["decision"] == "normal"          # no s12 exam
    assert steer.choose(13, {"s12": S12, "ref": REF}, DATA, led())["decision"] == "normal"          # nothing to compare
    mx = steer.choose(13, {"s11": S11, "s12": S12}, DATA, led())                                     # no reference
    assert mx["decision"] == "normal" and "reference" in mx["reasons"][0], mx["reasons"]


def test_failed_gate_reverts_a_steered_session_and_alerts_on_a_normal_one():
    bad = scores({"A": 0.99, "B": 0.96, "C": 0.795, "D": 1.09, "E": 0.89}, "s12", 4e9, seed=3)    # forgot B
    mx = steer.choose(13, {"s11": S11, "s12": bad, "ref": REF}, DATA, led({"A": 1.25}))
    assert mx["decision"] == "revert" and mx["multipliers"] == {} and mx["gate"]["verdict"] == "FAIL", steer.show(mx)
    mx = steer.choose(13, {"s11": S11, "s12": bad, "ref": REF}, DATA, led())
    assert mx["decision"] == "normal" and mx.get("alert") and mx["multipliers"] == {}, steer.show(mx)


def test_all_equally_behind_means_no_steering():
    flat = {t: 0.10 for t in TOPICS}
    s11 = scores({t: 1.00 for t in TOPICS}, "s11", 3e9)
    s12 = scores({t: 0.99 for t in TOPICS}, "s12", 4e9, seed=1)
    ref = scores({t: 0.99 - flat[t] for t in TOPICS}, "ref", None, kind="reference", seed=2)
    mx = steer.choose(13, {"s11": s11, "s12": s12, "ref": ref}, DATA, led())
    assert mx["decision"] == "normal" and mx["multipliers"] == {}, steer.show(mx)


def test_no_room_to_give_scales_the_raise_down():
    # every topic but A is stalled (kept exactly), so nothing can give up mass: A cannot rise either
    s11 = scores({"A": 1.00, "B": 0.90, "C": 0.80, "D": 1.10, "E": 0.90}, "s11", 3e9)
    s12 = scores({"A": 0.99, "B": 0.90, "C": 0.80, "D": 1.10, "E": 0.90}, "s12", 4e9, seed=1)
    ref = scores({"A": 0.80, "B": 0.80, "C": 0.70, "D": 1.00, "E": 0.80}, "ref", None, kind="reference", seed=2)
    mx = steer.choose(13, {"s11": s11, "s12": s12, "ref": ref}, DATA, led())
    assert mx["decision"] == "normal" and all(r["multiplier"] == 1.0 for r in mx["per_topic"].values()), steer.show(mx)


def test_ledger_and_reading_counts():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "ledger.json")
    steer.ledger_pushed(p, 13, {"A": 1.2})
    steer.ledger_trained(p, 13, 4e9, 5e9)
    steer.ledger_trained(p, 14, 5e9, 6e9)
    lg = steer.load_ledger(p)
    assert lg["sessions"]["13"]["multipliers"] == {"A": 1.2} and lg["sessions"]["14"]["multipliers"] == {}
    tok, rows = steer.topic_tables(DATA)
    read = steer.tokens_read(rows, lg, 6e9)
    sh_n, sh_13 = steer.shares(rows, {}), steer.shares(rows, {"A": 1.2})
    want_a = 4e9 * sh_n["A"] + 1e9 * sh_13["A"] + 1e9 * sh_n["A"]
    assert abs(read["A"] - want_a) < 1.0, (read["A"], want_a)
    assert abs(sum(read.values()) - 6e9) < 10.0


def test_focus_mode_raises_only_focus_topics_and_never_lowers_them():
    keep = steer.FOCUS_TOPICS, steer.FOCUS_PREFIXES
    steer.FOCUS_TOPICS, steer.FOCUS_PREFIXES = {"C", "E"}, ()
    try:
        mx = steer.choose(13, {"s11": S11, "s12": S12, "ref": REF}, DATA, led(), focus=True)
    finally:
        steer.FOCUS_TOPICS, steer.FOCUS_PREFIXES = keep
    p = mx["per_topic"]
    assert mx["mode"] == "focus" and mx["decision"] == "steer", steer.show(mx)
    # average over the focus topics only: (-0.005 + 0.03) / 2 = 0.0125 -> E (0.03 behind, improving) is raised
    assert abs(mx["average_behind"] - 0.0125) < 0.003, mx["average_behind"]
    assert p["E"]["multiplier"] > 1.0 and p["C"]["multiplier"] == 1.0, (p["E"], p["C"])        # C level: kept, not cut
    assert all(p[t]["multiplier"] <= 1.0 for t in ("A", "B", "D")), p                          # general: never raised
    assert all(p[t]["multiplier"] >= 1 / 1.25 - 1e-9 for t in TOPICS), p                       # step limit still holds
    allm = {t: p[t]["multiplier"] for t in TOPICS}
    assert abs(mass(allm) / mass({}) - 1.0) < 2e-3, mass(allm) / mass({})


def test_library_refuses_mixed_exams():
    d = tempfile.mkdtemp()
    json.dump(S11, open(os.path.join(d, "scores_s11.json"), "w"))
    json.dump(dict(S12, exam_sha="0" * 64), open(os.path.join(d, "scores_s12.json"), "w"))
    try:
        steer.load_library(d)
        raise AssertionError("mixed exams accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f()
        print("ok", f.__name__, flush=True)
    print(f"all {len(tests)} steer tests passed")
    print(steer.show(steer.choose(13, {"s11": S11, "s12": S12, "ref": REF}, DATA, led())))
