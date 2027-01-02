"""
Quality gate for the V8 speed paths: a candidate setting may train only if its first steps match the s1-s9 path
from the SAME checkpoint on the SAME data.

  python tools/v8_gate.py base.json cand.json [--report gate.json]    exit 0 = pass, 1 = fail, 2 = unusable input

Both files come from: train_v8_tpu.py --resume <ckpt> --bench-steps N --gate-dump FILE
(one record per step: ce / z / mtp / gnorm / lr, plus the per-tensor gradient sizes of step 1).

What is compared, and why these limits:
  * step 1 (same weights, same batch):   ce/mtp relative diff <= 2e-3, z <= 1e-2, gnorm <= 1e-2.
      A wrong objective (mask leak, missing head, wrong token weights) moves these by percents; bf16 rounding of a
      correct path moves them by ~1e-4 (CPU check: loss 8e-8, whole-gradient cosine 0.999994).
  * step-1 gradient of every tensor:    sizes within 5% (tensors under 1e-3 of the largest are skipped);
      norm gains within 15%: their gradient is a sum over every position with heavy cancellation, so bf16
      re-ordering moves it more (s10 TPU: blocks.1.norm2.weight 5.01% while ce/traj matched 100x inside limits).
      Catches a correct loss with a wrong backward, e.g. one weight getting no gradient.
  * the whole trajectory (N steps):     |delta ce| max <= 0.01, mean <= 0.004, every value finite, same lr.
      Catches drift that builds up only after the optimizer has used the gradients.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

LIMITS = {"step1_rel": 2e-3, "step1_z_rel": 1e-2, "gnorm_rel": 1e-2, "tensor_rel": 5e-2, "tensor_rel_norm": 0.15, "tensor_floor": 1e-3,
          "traj_max": 1e-2, "traj_mean": 4e-3}


def is_norm(name: str) -> bool:
    """A norm gain (1-D scale), e.g. blocks.3.norm1.weight or norm_f.weight; never a matrix or the embedding."""
    last = name.split(".")[-2] if "." in name else name
    return "norm" in last and name.endswith(".weight")


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


# --mtp-sampled (candidate trains with --mtp-stride > 1): its MTP loss is an unbiased SAMPLE of the full one, so
# step-1 mtp, the total gradient norm and the shared-head / trunk gradient sizes move by the sampling noise of a
# 0.3-weight auxiliary loss. The main ce at step 1 and the whole ce trajectory stay at the strict limits: they
# are the training-quality check.
MTP_SAMPLED = {"step1_mtp_rel": 0.05, "gnorm_rel": 0.05, "tensor_rel": 0.10, "tensor_rel_norm": 0.20}

# --embgrad (2027-01-02): the embedding-gradient test (training/v8/embgrad_test_v8.py + embgrad_test_jax.py) run on
# the SAME TPU in the SAME session measures every lookup path against an exact CPU float64 sum. s10-s12: batch-64
# paths were 1.56-2.35x off the reference ONLY on tok_emb.weight, ONLY on TPU. If that test shows the REFERENCE path is
# the one that is off while the candidate's path is exact, matching the reference would mean matching an error: then
# tok_emb.weight alone is judged against the exact sum instead. Every other check keeps its limit.
EMB_TENSOR = "tok_emb.weight"
EMB_EXACT, EMB_OFF, EMB_MEASURE = 1e-5, 1e-3, 1e-3   # candidate exact / reference off / gate measurement right
EMB_REF = "ref_rows_b16x4"                           # the s1-s12 reference path in embgrad_test_v8.py


def emb_truth(files: list, cand_variant: str) -> dict:
    """the evidence for judging tok_emb against the exact sum: {"ok": bool, "why": str, ...} (never raises)"""
    sets: dict = {}
    for f in files:
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001  - a missing / broken file is no evidence
            continue
        for sname, r in (d.get("sets") or {}).items():
            sets.setdefault(sname, {}).update(r.get("variants") or {})
    if not sets:
        return {"ok": False, "why": "no embedding-gradient test results"}
    # a token set counts only where BOTH paths were measured (the test saves after every path: a time cap can cut a
    # set short); at least one set must hold both, and every set that does must agree
    both = {s: vs for s, vs in sets.items() if "rel_err" in (vs.get(EMB_REF) or {}) and "rel_err" in (vs.get(cand_variant) or {})}
    ev = {"sets": sorted(both), "sets_in_files": sorted(sets)}
    if not both:
        return {**ev, "ok": False, "why": f"no token set has both the reference and {cand_variant!r} measured"}
    ref_off, pred = False, None
    for sname, vs in both.items():
        ref, cand = vs[EMB_REF], vs[cand_variant]
        if cand["rel_err"] > EMB_EXACT:
            return {**ev, "ok": False, "why": f"candidate path not exact on {sname}: rel_err {cand['rel_err']:.2e}"}
        if abs(cand.get("device_vs_gathered", 0.0) - 1.0) > EMB_MEASURE:
            return {**ev, "ok": False, "why": f"candidate gradient size misread on device ({sname})"}
        off = ref["rel_err"] > EMB_OFF or abs(ref.get("device_vs_gathered", 1.0) - 1.0) > EMB_MEASURE
        ref_off = ref_off or off
        if off and ref.get("device_norm_ratio"):
            # what the gate should see: candidate size / reference size, both as read on the device
            p_ = cand.get("device_norm_ratio", 1.0) / ref["device_norm_ratio"]
            pred = p_ if pred is None or sname == "real" else pred
        ev[sname] = {"ref_rel_err": ref["rel_err"], "cand_rel_err": cand["rel_err"],
                     "ref_size_vs_exact": ref.get("device_norm_ratio"), "cand_size_vs_exact": cand.get("device_norm_ratio")}
    if not ref_off:
        return {**ev, "ok": False, "why": "the reference path is exact on this TPU: the gap is the candidate's"}
    return {**ev, "ok": True, "pred_ratio": pred, "why": "reference path off, candidate path exact (same TPU, same session)"}


def compare(base: dict, cand: dict, lim: dict | None = None, mtp_sampled: bool = False, emb: dict | None = None) -> dict:
    lim = {**LIMITS, **(MTP_SAMPLED if mtp_sampled else {}), **(lim or {})}
    fails: list[str] = []
    rep: dict = {"limits": lim, "base": base.get("config"), "cand": cand.get("config")}
    bs, cs = base.get("steps") or [], cand.get("steps") or []
    if not bs or [s["step"] for s in bs] != [s["step"] for s in cs]:
        return {**rep, "pass": False, "fails": [f"step lists differ: base {len(bs)}, cand {len(cs)} records"]}
    for b, c in zip(bs, cs):
        vals = [v for v in (*b.values(), *c.values()) if isinstance(v, float)]
        if not all(math.isfinite(v) for v in vals):
            fails.append(f"non-finite value at step {b['step']}")
        if rel(c["lr"], b["lr"]) > 1e-9:
            fails.append(f"lr differs at step {b['step']}: {c['lr']} vs {b['lr']}")
    b1, c1 = bs[0], cs[0]
    for k in ("ce", "mtp", "z"):
        if k in b1 or k in c1:
            if k not in b1 or k not in c1:
                fails.append(f"step 1: '{k}' only in one run")
                continue
            r = rel(c1[k], b1[k])
            rep[f"step1_{k}_rel"] = r
            if r > (lim["step1_z_rel"] if k == "z" else lim.get("step1_mtp_rel", lim["step1_rel"]) if k == "mtp" else lim["step1_rel"]):
                fails.append(f"step 1 {k}: {c1[k]:.6f} vs {b1[k]:.6f} (rel {r:.2e})")
    r = rel(c1["gnorm"], b1["gnorm"])
    rep["step1_gnorm_rel"] = r
    if r > lim["gnorm_rel"]:
        fails.append(f"step 1 gnorm: {c1['gnorm']:.5f} vs {b1['gnorm']:.5f} (rel {r:.2e})")
    bn = dict(zip(base.get("names", []), base.get("grad_sq", [])))
    cn = dict(zip(cand.get("names", []), cand.get("grad_sq", [])))
    if not bn or set(bn) != set(cn):
        fails.append("per-tensor gradients missing or named differently")
    else:
        top = max(math.sqrt(max(v, 0.0)) for v in bn.values())
        worst, worst_name, checked = 0.0, "", 0
        nworst, nworst_name = 0.0, ""
        for n, v in bn.items():
            gb, gc = math.sqrt(max(v, 0.0)), math.sqrt(max(cn[n], 0.0))
            if not math.isfinite(gc):
                fails.append(f"gradient of {n} is not finite")
                continue
            if gb < lim["tensor_floor"] * top or (mtp_sampled and n.startswith("mtp.")):
                continue
            checked += 1
            r = rel(gc, gb)
            if n == EMB_TENSOR and emb is not None and r > lim["tensor_rel"]:
                obs = gc / max(gb, 1e-30)
                pr = emb.get("pred_ratio")
                same_way = emb.get("ok") and pr is not None and (obs - 1.0) * (pr - 1.0) > 0
                rep["emb_truth"] = {**emb, "observed_ratio": obs, "same_direction": bool(same_way)}
                if same_way:
                    continue   # judged against the exact sum (emb_truth): the reference is what is off
            if is_norm(n):
                if r > nworst:
                    nworst, nworst_name = r, n
            elif r > worst:
                worst, worst_name = r, n
        rep.update(tensors_checked=checked, tensor_worst_rel=worst, tensor_worst=worst_name,
                   norm_worst_rel=nworst, norm_worst=nworst_name)
        if worst > lim["tensor_rel"]:
            fails.append(f"gradient size of {worst_name} differs by {worst:.2%}")
        if nworst > lim.get("tensor_rel_norm", lim["tensor_rel"]):
            fails.append(f"gradient size of norm {nworst_name} differs by {nworst:.2%}")
    d = [abs(c["ce"] - b["ce"]) for b, c in zip(bs, cs)]
    rep.update(steps=len(d), traj_max=max(d), traj_mean=sum(d) / len(d),
               ce_base=[round(b["ce"], 5) for b in bs], ce_cand=[round(c["ce"], 5) for c in cs])
    if max(d) > lim["traj_max"]:
        fails.append(f"ce drifts: max |delta| {max(d):.4f} over {len(d)} steps")
    if sum(d) / len(d) > lim["traj_mean"]:
        fails.append(f"ce drifts: mean |delta| {sum(d) / len(d):.4f}")
    return {**rep, "pass": not fails, "fails": fails}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--report", default="")
    ap.add_argument("--mtp-sampled", action="store_true", help="candidate uses --mtp-stride > 1 (see MTP_SAMPLED)")
    ap.add_argument("--embgrad", default="", help="comma list of embedding-gradient test results (see emb_truth)")
    ap.add_argument("--cand-emb", default="", help="the candidate's lookup path name in those results")
    a = ap.parse_args()
    try:
        base, cand = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.base, a.cand))
    except Exception as e:  # noqa: BLE001
        print(f"GATE: cannot read the dumps: {e}")
        return 2
    emb = emb_truth([f for f in a.embgrad.split(",") if f], a.cand_emb) if a.embgrad and a.cand_emb else None
    rep = compare(base, cand, mtp_sampled=a.mtp_sampled, emb=emb)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    keys = [k for k in rep if k.startswith(("step1_", "tensor_", "traj_"))]
    print("GATE", "PASS" if rep["pass"] else "FAIL", {k: (f"{rep[k]:.2e}" if isinstance(rep[k], float) else rep[k]) for k in keys})
    for f in rep["fails"]:
        print("  -", f)
    if "emb_truth" in rep:
        e = rep["emb_truth"]
        print(f"  tok_emb vs exact sum: {'USED' if e['same_direction'] else 'not used'} - {e['why']}; "
              f"gate ratio {e['observed_ratio']:.3f}, test predicts {e.get('pred_ratio')}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
