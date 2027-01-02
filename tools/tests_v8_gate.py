"""Tests of tools/v8_gate.py, above all the --embgrad rule (2027-01-02): tok_emb.weight may be judged against the
exact sum ONLY when the same-session TPU test shows the reference path off and the candidate's path exact, and the
gap the gate sees goes the way that test predicts. Nothing else may ever be let through.

  python tools/tests_v8_gate.py        (or: python -m pytest tools/tests_v8_gate.py)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v8_gate as G  # noqa: E402

NAMES = ["tok_emb.weight", "blocks.0.attn.q.weight", "blocks.0.norm1.weight", "head.weight"]


def dump(emb_scale=1.0, q_scale=1.0, ce_shift=0.0):
    steps = [{"step": 100 + i, "lr": 2e-4, "gnorm": 0.8, "ce": 2.2 + 0.01 * i + ce_shift, "z": 18.0, "mtp": 3.6}
             for i in range(5)]
    g = {"tok_emb.weight": 0.03, "blocks.0.attn.q.weight": 0.2, "blocks.0.norm1.weight": 0.01, "head.weight": 0.7}
    g["tok_emb.weight"] *= emb_scale
    g["blocks.0.attn.q.weight"] *= q_scale
    return {"config": {}, "steps": steps, "names": NAMES, "grad_sq": [g[n] ** 2 for n in NAMES]}


def evidence(ref_err=0.36, ref_ratio=0.64, cand="fixA_cols_b64_rep", cand_err=2e-7, cand_ratio=1.0, cand_dev=1.0, sets=("zipf", "real")):
    out = {"sets": {}}
    for s in sets:
        out["sets"][s] = {"variants": {
            "ref_rows_b16x4": {"rel_err": ref_err, "device_norm_ratio": ref_ratio, "device_vs_gathered": 1.0},
            cand: {"rel_err": cand_err, "device_norm_ratio": cand_ratio, "device_vs_gathered": cand_dev}}}
    return out


def run_gate(base, cand, ev=None, cand_name="fixA_cols_b64_rep"):
    with tempfile.TemporaryDirectory() as d:
        pb, pc, pe, pr = (Path(d) / n for n in ("b.json", "c.json", "e.json", "r.json"))
        pb.write_text(json.dumps(base)); pc.write_text(json.dumps(cand))
        args = [sys.executable, str(HERE / "v8_gate.py"), str(pb), str(pc), "--report", str(pr)]
        if ev is not None:
            pe.write_text(json.dumps(ev))
            args += ["--embgrad", str(pe), "--cand-emb", cand_name]
        r = subprocess.run(args, capture_output=True, text=True)
        return r.returncode, json.loads(pr.read_text()), r.stdout


def test_embedding_gap_fails_without_evidence():          # s12 b64ec: 1.57x on tok_emb only
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57))
    assert rc == 1 and rep["tensor_worst"] == "tok_emb.weight" and "emb_truth" not in rep


def test_judged_against_exact_sum_when_reference_is_off():
    rc, rep, out = run_gate(dump(), dump(emb_scale=1.57), evidence(ref_ratio=1 / 1.57))
    assert rc == 0, out
    assert rep["emb_truth"]["ok"] and rep["emb_truth"]["same_direction"]
    assert "tok_emb vs exact sum: USED" in out


def test_no_override_when_reference_is_exact():
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57), evidence(ref_err=3e-7, ref_ratio=1.0))
    assert rc == 1 and not rep["emb_truth"]["ok"]


def test_no_override_when_candidate_path_is_not_exact():
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57), evidence(cand_err=2e-3))
    assert rc == 1 and not rep["emb_truth"]["ok"]


def test_no_override_when_candidate_is_misread_on_device():
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57), evidence(cand_dev=1.2))
    assert rc == 1 and not rep["emb_truth"]["ok"]


def test_no_override_when_gap_goes_the_other_way():
    # the test says the reference UNDER-counts (candidate should look 1.57x bigger); the gate sees it 0.6x: not explained
    rc, rep, _ = run_gate(dump(), dump(emb_scale=0.6), evidence(ref_ratio=1 / 1.57))
    assert rc == 1 and rep["emb_truth"]["ok"] and not rep["emb_truth"]["same_direction"]


def test_no_override_when_candidate_path_missing_from_every_set():
    ev = evidence(ref_ratio=1 / 1.57)
    for s in ev["sets"].values():
        del s["variants"]["fixA_cols_b64_rep"]
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57), ev)
    assert rc == 1 and not rep["emb_truth"]["ok"]


def test_a_set_cut_short_by_the_time_cap_is_left_out():
    ev = evidence(ref_ratio=1 / 1.57)
    del ev["sets"]["zipf"]["variants"]["fixA_cols_b64_rep"]          # the cap hit during the second set
    e = G.emb_truth([_write(ev)], "fixA_cols_b64_rep")
    assert e["ok"] and e["sets"] == ["real"], e


def test_every_measured_set_must_agree():
    ev = evidence(ref_ratio=1 / 1.57)
    ev["sets"]["zipf"]["variants"]["fixA_cols_b64_rep"]["rel_err"] = 0.2   # exact on one set, off on the other
    assert not G.emb_truth([_write(ev)], "fixA_cols_b64_rep")["ok"]


_TMP = tempfile.mkdtemp(prefix="zxgate_")


def _write(obj) -> str:
    p = Path(_TMP) / f"ev_{len(list(Path(_TMP).iterdir()))}.json"
    p.write_text(json.dumps(obj))
    return str(p)


def test_no_override_for_a_different_path_name():
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57), evidence(ref_ratio=1 / 1.57), cand_name="jax_cols_m32")
    assert rc == 1 and not rep["emb_truth"]["ok"]


def test_override_never_hides_another_tensor():
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57, q_scale=1.10), evidence(ref_ratio=1 / 1.57))
    assert rc == 1 and rep["tensor_worst"] == "blocks.0.attn.q.weight"


def test_override_never_hides_a_loss_drift():
    rc, rep, _ = run_gate(dump(), dump(emb_scale=1.57, ce_shift=0.02), evidence(ref_ratio=1 / 1.57))
    assert rc == 1 and any("ce" in f for f in rep["fails"])


def test_missing_or_broken_evidence_is_no_evidence():
    assert not G.emb_truth(["/nonexistent.json"], "fixA_cols_b64_rep")["ok"]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bad.json"; p.write_text("{not json")
        assert not G.emb_truth([str(p)], "fixA_cols_b64_rep")["ok"]


def test_equal_dumps_pass_with_or_without_evidence():
    assert run_gate(dump(), dump())[0] == 0
    assert run_gate(dump(), dump(), evidence())[0] == 0


def test_jax_evidence_from_a_second_file():
    torch_ev = evidence(ref_ratio=1 / 1.57, cand="b64_cols", cand_err=0.36)      # torch file: ref off
    jax_ev = {"sets": {s: {"variants": {"jax_cols_m32": {"rel_err": 1.6e-7, "device_norm_ratio": 1.0,
                                                          "device_vs_gathered": 1.0}}} for s in ("zipf", "real")}}
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "t.json", Path(d) / "j.json"
        a.write_text(json.dumps(torch_ev)); b.write_text(json.dumps(jax_ev))
        e = G.emb_truth([str(a), str(b)], "jax_cols_m32")
        assert e["ok"] and abs(e["pred_ratio"] - 1.57) < 1e-6, e
        rep = G.compare(dump(), dump(emb_scale=1.57), emb=e)
        assert rep["pass"], rep["fails"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("FAIL", t.__name__, repr(e)[:300])
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
