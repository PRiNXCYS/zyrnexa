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


def compare(base: dict, cand: dict, lim: dict | None = None, mtp_sampled: bool = False) -> dict:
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
    a = ap.parse_args()
    try:
        base, cand = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.base, a.cand))
    except Exception as e:  # noqa: BLE001
        print(f"GATE: cannot read the dumps: {e}")
        return 2
    rep = compare(base, cand, mtp_sampled=a.mtp_sampled)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    keys = [k for k in rep if k.startswith(("step1_", "tensor_", "traj_"))]
    print("GATE", "PASS" if rep["pass"] else "FAIL", {k: (f"{rep[k]:.2e}" if isinstance(rep[k], float) else rep[k]) for k in keys})
    for f in rep["fails"]:
        print("  -", f)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
