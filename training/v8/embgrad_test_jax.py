"""
JAX half of the embedding-gradient check (2027-01-02): the JAX trainer's own lookup (jax_v8.make_embed with
emb_cols=True, exactly as train_v8_jax.py builds it: table split by d_model columns, ids gathered to every core,
per-core take + all_to_all) on the TPU, against the same CPU float64 sum as embgrad_test_v8.py (same ids, same G).

The torch test (embgrad_test_v8.py) finds whether the s1-s12 reference path is exact on this TPU; this one whether the
JAX trainer's is. The runner's gate reads both files (tools/v8_gate.py --embgrad).

  python training/v8/embgrad_test_jax.py --out embgrad_jax.json          (in the runner's JAX env)
  XLA_FLAGS=--xla_force_host_platform_device_count=8 python ... --preset tiny --vocab 4096 --ctx 64 --skip 0   (CPU)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from embgrad_test_v8 import stats, token_sets  # noqa: E402  (also puts model/v8 on sys.path)
from model_v8 import PRESETS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--micros", default="16,32,64", help="JAX micro-batch sizes to test (m16 / m32 / m64 rungs)")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--skip", type=int, default=1_000_000)
    ap.add_argument("--out", default="embgrad_jax.json")
    a = ap.parse_args()

    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: PLC0415
    import jax_v8 as J  # noqa: PLC0415

    mesh = J.make_mesh()
    n = mesh.devices.size
    cfg = PRESETS[a.preset]
    V, D = a.vocab or cfg.vocab_size, cfg.d_model
    d0 = jax.devices()[0]
    print(f"JAX {jax.__version__}: {n} x {d0.platform} {d0.device_kind}", flush=True)
    embed = J.make_embed(mesh, True)                       # train_v8_jax.py: Opts(emb_cols=True)
    spec_t = J._spec2((V, D), n, cols=True)                # param_specs(..., emb_cols=True) for tok_emb.weight
    if spec_t != P(None, J.AXIS):
        raise SystemExit(f"d_model {D} does not split over {n} devices: the trainer's column split does not apply")
    tsh = NamedSharding(mesh, spec_t)
    ish = NamedSharding(mesh, P(J.AXIS, None))
    gsh = NamedSharding(mesh, P(J.AXIS, None, None))
    table = jax.device_put(jnp.zeros((V, D), jnp.float32), tsh)   # the gradient of a lookup does not depend on it

    def f(tab, idx, g):
        return jnp.sum(embed(tab, idx).astype(jnp.float32) * g)

    gfn = jax.jit(jax.grad(f), out_shardings=tsh)
    sq = jax.jit(lambda x: jnp.sum(jnp.square(x.astype(jnp.float32))))   # how the JAX trainer's gate dump sizes it

    report = {"config": {"preset": a.preset, "vocab": V, "d_model": D, "batch": a.batch, "ctx": a.ctx, "devices": n,
                         "hw": f"{d0.platform} {d0.device_kind}", "jax": jax.__version__}, "sets": {}}
    for sname, idx in sorted(token_sets(a, V).items(), key=lambda kv: kv[0] != "real"):   # real ids first, as torch
        G = torch.randn(idx.size(0), idx.size(1), D, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
        truth = torch.zeros(V, D, dtype=torch.float64).index_add_(0, idx.reshape(-1), G.reshape(-1, D).double())
        cnt = torch.bincount(idx.reshape(-1), minlength=V)
        tnorm = truth.norm().item()
        rep = {"tokens": idx.numel(), "truth_norm": tnorm, "variants": {}}
        for micro in [int(m) for m in a.micros.split(",") if m]:
            name = f"jax_cols_m{micro}"
            t0 = time.time()
            try:
                if a.batch % micro or micro % n:
                    raise ValueError(f"micro {micro} must divide the batch and split over {n} devices")
                acc = None
                for c0 in range(0, idx.size(0), micro):    # one grad per micro-batch, summed: the trainer's accumulation
                    gi = gfn(table, jax.device_put(idx[c0:c0 + micro].numpy().astype(np.int32), ish),
                             jax.device_put(G[c0:c0 + micro].numpy(), gsh))
                    acc = gi if acc is None else acc + gi
                dev_norm = math.sqrt(max(float(sq(acc)), 0.0))
                g = torch.from_numpy(np.asarray(jax.device_get(acc), dtype=np.float64))
            except Exception as e:  # noqa: BLE001
                rep["variants"][name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                print(f"[{sname}] {name}: ERROR {str(e)[:200]}", flush=True)
                continue
            st = stats(g, truth, cnt, None)
            st["device_norm_ratio"] = dev_norm / tnorm
            st["device_vs_gathered"] = dev_norm / max(g.norm().item(), 1e-300)
            st["sec"] = round(time.time() - t0, 1)
            rep["variants"][name] = st
            buck = " ".join(f"{k}:{v['scale_fit']:.3f}" for k, v in st.items() if k.startswith("c") and isinstance(v, dict))
            print(f"[{sname}] {name:16s} norm_ratio {st['norm_ratio']:.4f} rel_err {st['rel_err']:.2e} cos {st['cos']:.6f} "
                  f"dev_norm/true {st['device_norm_ratio']:.4f} | scale by count {buck} ({st['sec']} s)", flush=True)
            del g
        report["sets"][sname] = rep
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    report["exact"] = {s: [k for k, v in r["variants"].items() if "rel_err" in v and v["rel_err"] < 1e-5]
                       for s, r in report["sets"].items()}
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("EXACT (rel_err < 1e-5):", json.dumps(report["exact"]), flush=True)
    print("EMBGRAD JAX TEST DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
