"""
V8 embedding-gradient check on the real TPU (or CPU-XLA): which lookup path gives the EXACT tok_emb gradient?

Why: the quality gate (tools/v8_gate.py) compares a speed path with the s1-s9 path, both on TPU. s10-s12 showed every
batch-64 path off ONLY on tok_emb.weight, ONLY on TPU (CPU-XLA: equal to 2e-4):
    s10 b64 (one lookup)          x2.35     s11 b64e_r22 (16-row lookups)  x1.56     s12 b64ec (cols split)  x1.57
The gate cannot say which side is wrong. This test can: loss = sum(emb(idx) * G) has the exact gradient
    d loss / d table = index_add(idx, G)          (CPU, float64)
and the rest of the network only changes G, so no model is needed. Every variant runs the trainer's own code
(Sharded / move_sharded from train_v8_tpu.py) with the trainer's sharding, autocast and mark_step pattern.

  python training/v8/embgrad_test_v8.py --out /kaggle/working/embgrad.json            (TPU: PJRT_DEVICE=TPU)
  PJRT_DEVICE=CPU CPU_NUM_DEVICES=8 python training/v8/embgrad_test_v8.py --preset tiny --vocab 4096 --ctx 64 ...
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_v8_tpu import Sharded, move_sharded  # noqa: E402  (puts model/v8 on sys.path)
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402

BUCKETS = [(1, 1), (2, 9), (10, 99), (100, 999), (1000, 10 ** 12)]


def token_sets(a, vocab: int) -> dict:
    """token batches (B, T) int64: a Zipf-like draw (seeded) and, if found, the start of a real V8 token file"""
    n = a.batch * a.ctx
    g = torch.Generator().manual_seed(0)
    p = 1.0 / torch.arange(1, vocab + 1, dtype=torch.float64) ** 1.07
    ranks = torch.multinomial(p / p.sum(), n, replacement=True, generator=g)
    perm = torch.randperm(vocab, generator=g)
    sets = {"zipf": perm[ranks].view(a.batch, a.ctx)}
    files = sorted(glob.glob(os.path.join(a.data, "**", "train", "*.bin"), recursive=True))
    if files:
        big = [f for f in files if os.path.getsize(f) >= 4 * (n + a.skip)]
        if big:
            ids = np.fromfile(big[0], dtype=np.uint32, count=n, offset=4 * a.skip).astype(np.int64) % vocab
            sets["real"] = torch.from_numpy(ids).view(a.batch, a.ctx)
            print(f"real tokens: {big[0]} (+{a.skip})", flush=True)
    else:
        print(f"no real token file under {a.data}: Zipf only", flush=True)
    return sets


def stats(g: torch.Tensor, truth: torch.Tensor, cnt: torch.Tensor, base: torch.Tensor | None) -> dict:
    """how far a variant's gradient is from the exact one: overall, per token-count bucket, fitted scale"""
    e = g - truth
    tn = truth.norm().item()
    r = {"norm_ratio": g.norm().item() / tn, "rel_err": e.norm().item() / tn,
         "cos": (g * truth).sum().item() / max(g.norm().item() * tn, 1e-300),
         "scale_fit": (g * truth).sum().item() / max(tn * tn, 1e-300),
         "untouched_rows_max": g[cnt == 0].abs().max().item() if bool((cnt == 0).any()) else 0.0}
    if base is not None:   # what the gate sees: this variant's gradient size against the reference path's
        r["gate_rel_vs_base"] = abs(g.norm().item() - base.norm().item()) / max(base.norm().item(), 1e-300)
    for lo, hi in BUCKETS:
        rows = (cnt >= lo) & (cnt <= hi)
        if not bool(rows.any()):
            continue
        t, gg = truth[rows], g[rows]
        tb = t.norm().item()
        r[f"c{lo}-{hi}"] = {"rows": int(rows.sum()), "rel_err": (gg - t).norm().item() / max(tb, 1e-300),
                            "scale_fit": (gg * t).sum().item() / max(tb * tb, 1e-300)}
    top = torch.argsort(cnt, descending=True)[:5]
    r["top_tokens"] = [{"id": int(i), "count": int(cnt[i]),
                        "scale_fit": (g[i] * truth[i]).sum().item() / max(truth[i].norm().item() ** 2, 1e-300)} for i in top]
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--vocab", type=int, default=0, help="override the preset's vocab (0 = keep)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=16, help="the s1-s11 micro-batch (reference path)")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--skip", type=int, default=1_000_000, help="tokens to skip at the start of the real file")
    ap.add_argument("--out", default="embgrad.json")
    a = ap.parse_args()

    import torch_xla  # noqa: PLC0415
    import torch_xla.core.xla_model as xm  # noqa: PLC0415
    import torch_xla.distributed.spmd as xs  # noqa: PLC0415
    import torch_xla.runtime as xr  # noqa: PLC0415
    xr.use_spmd()
    n_dev = xr.global_runtime_device_count()
    mesh = xs.Mesh(np.arange(n_dev), (n_dev, 1), ("fsdp", "model"))
    xs.set_global_mesh(mesh)
    dev = torch_xla.device()
    print(f"devices {n_dev} ({xm.xla_device_hw(dev)}), torch {torch.__version__}, torch_xla {torch_xla.__version__}", flush=True)

    base_cfg = PRESETS[a.preset].to_dict()
    cfg = ZyrnexaConfigV8(**{**base_cfg, "n_layers": 1, "vocab_size": a.vocab or base_cfg["vocab_size"],
                             "context_length": max(base_cfg["context_length"], a.ctx)})
    V, D = cfg.vocab_size, cfg.d_model
    if a.batch % a.micro or a.micro % n_dev or V % n_dev or D % n_dev:
        raise SystemExit("batch/micro/vocab/d_model must split evenly over the devices")

    torch.manual_seed(0)
    models = {"rows": ZyrnexaModelV8(cfg), "cols": ZyrnexaModelV8(cfg)}
    shs = {
        # the s1-s11 reference path: plain forward, rows-sharded table, micro-batches of a.micro (one graph each)
        "rows": Sharded(models["rows"], mesh, xs, n_dev, remat=True),
        # s11 b64e: the same table, lookups in a.micro-row chunks inside one graph
        "rows16": Sharded(models["rows"], mesh, xs, n_dev, remat=True, emb_rows=a.micro),
        # s12 b64ec: table split by d_model columns
        "cols": Sharded(models["cols"], mesh, xs, n_dev, remat=True, emb_shard="cols"),
        # the fix candidates, as the trainer runs them (--emb-bwd, fast_v8.EmbLookup)
        "rows_rep": Sharded(models["rows"], mesh, xs, n_dev, remat=True, emb_bwd="rep"),
        "cols_rep": Sharded(models["cols"], mesh, xs, n_dev, remat=True, emb_shard="cols", emb_bwd="rep"),
        "rows_chunk": Sharded(models["rows"], mesh, xs, n_dev, remat=True, emb_bwd="chunk", emb_rows=a.micro),
        "cols_chunk": Sharded(models["cols"], mesh, xs, n_dev, remat=True, emb_shard="cols", emb_bwd="chunk",
                              emb_rows=a.micro),
    }
    move_sharded(models["rows"], dev, shs["rows"])
    move_sharded(models["cols"], dev, shs["cols"])
    for k, sh_ in shs.items():
        if sh_.m is models["cols"]:
            sh_.emb_param = shs["cols"].emb_param
        else:
            sh_.emb_param = shs["rows"].emb_param
    for m in models.values():
        m.train()

    def lookup(sh, i_d):
        """exactly the trainer's embedding step for this Sharded (forward() line 1 / forward_fast -> embed())"""
        return sh.embed(i_d) if sh.fast else sh.batch_spec(sh.m.tok_emb(i_d))

    variants = [   # (name, Sharded, micro-batch, lookup, fuse_opt) - most important first (results saved after each)
        ("ref_rows_b16x4", "rows", a.micro, lookup, False),           # the s1-s11 path (gate reference)
        ("fixA_cols_b64_rep", "cols_rep", a.batch, lookup, True),     # b64ec + --emb-bwd rep
        ("fixB_cols_b64_chunk", "cols_chunk", a.batch, lookup, True), # b64ec + --emb-bwd chunk
        ("b64_cols", "cols", a.batch, lookup, True),                  # s12 b64ec
        ("host_rows_b16x4_fuseopt", "rows", a.micro, lookup, True),   # 'host' (passed the gate)
        ("b64_rows_one", "rows", a.batch, lookup, True),              # s10 b64
        ("b64_rows16", "rows16", a.batch, lookup, True),              # s11 b64e
        ("fixA_rows_b64_rep", "rows_rep", a.batch, lookup, True),     # --emb-bwd rep
        ("fixB_rows_b64_chunk", "rows_chunk", a.batch, lookup, True), # --emb-bwd chunk --emb-rows 16
        ("cols_b16x4", "cols", a.micro, lookup, False),               # cols at the reference micro-batch
        ("b64_cols_nofuse", "cols", a.batch, lookup, False),
        ("fixA_rows_b16x4_rep", "rows_rep", a.micro, lookup, False),  # rep at the reference micro-batch
    ]

    moments = {}

    @torch.no_grad()
    def adamw_step(sh, w):
        """ShardedAdamW.step for this one tensor (same maths, same order): what --fuse-opt puts in the last graph"""
        spec = sh.spec(w)
        if id(w) not in moments:
            moments[id(w)] = [sh.shard(torch.zeros(w.shape, dtype=torch.float32, device=w.device), spec) for _ in range(2)]
        m, v = moments[id(w)]
        gnorm = torch.sqrt(w.grad.float().pow(2).sum())
        g = w.grad * torch.clamp(1.0 / (gnorm + 1e-6), max=1.0)
        m.mul_(0.9).add_(g, alpha=0.1)
        v.mul_(0.95).addcmul_(g, g, value=0.05)
        w.addcdiv_(m, (v / 0.05).sqrt().add_(1e-8), value=-2e-4 / 0.1)

    def grad_of(sh, idx, G, micro, look, fuse_opt):
        """returns (gathered gradient as float64, the gate's own on-device size of it)"""
        w = sh.m.tok_emb.weight
        w.grad = None
        starts = list(range(0, idx.size(0), micro))
        for c0 in starts:
            i_d = sh.batch_spec(idx[c0:c0 + micro].to(dev))
            g_d = sh.batch_spec(G[c0:c0 + micro].to(dev))
            with torch.autocast("xla", dtype=torch.bfloat16):
                x = look(sh, i_d)
                loss = (x.float() * g_d).sum()
            loss.backward()
            sh.shard(w.grad, sh.spec(w))
            if not (fuse_opt and c0 == starts[-1]):   # --fuse-opt: last micro-batch + optimizer = 1 graph
                xm.mark_step()
        if fuse_opt:
            adamw_step(sh, w)
        xm.mark_step()
        gsq = torch.stack([w.grad.float().pow(2).sum()])   # exactly how the trainer's --gate-dump measures it
        xs.mark_sharding(gsq, mesh, (None,))
        xm.mark_step()
        dev_norm = math.sqrt(max(gsq.cpu().tolist()[0], 0.0))
        xm.wait_device_ops()
        return w.grad.cpu().double(), dev_norm

    report = {"config": {"preset": a.preset, "vocab": V, "d_model": D, "batch": a.batch, "micro": a.micro, "ctx": a.ctx,
                         "devices": n_dev, "hw": str(xm.xla_device_hw(dev)), "torch_xla": torch_xla.__version__},
              "sets": {}}
    ts = token_sets(a, V)
    for sname, idx in sorted(ts.items(), key=lambda kv: kv[0] != "real"):   # real ids first
        G = torch.randn(idx.size(0), idx.size(1), D, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
        truth = torch.zeros(V, D, dtype=torch.float64).index_add_(0, idx.reshape(-1), G.reshape(-1, D).double())
        cnt = torch.bincount(idx.reshape(-1), minlength=V)
        rep = {"tokens": idx.numel(), "distinct": int((cnt > 0).sum()), "max_count": int(cnt.max()), "variants": {}}
        base = None
        tnorm = truth.norm().item()
        rep["truth_norm"] = tnorm
        for name, key, micro, look, fuse in variants:
            t0 = time.time()
            try:
                g, dev_norm = grad_of(shs[key], idx, G, micro, look, fuse)
            except Exception as e:  # noqa: BLE001  - one failing variant must not hide the others
                rep["variants"][name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                print(f"[{sname}] {name}: ERROR {str(e)[:200]}", flush=True)
                continue
            st = stats(g, truth, cnt, base)
            st["device_norm_ratio"] = dev_norm / tnorm         # the gate's measurement, against the exact size
            st["device_vs_gathered"] = dev_norm / max(g.norm().item(), 1e-300)   # != 1: the MEASUREMENT is off
            st["sec"] = round(time.time() - t0, 1)
            if name == "ref_rows_b16x4":
                base = g
            rep["variants"][name] = st
            report["sets"][sname] = rep
            Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")   # after every path: a cap loses nothing
            buck = " ".join(f"{k}:{v['scale_fit']:.3f}" for k, v in st.items() if k.startswith("c") and isinstance(v, dict))
            print(f"[{sname}] {name:24s} norm_ratio {st['norm_ratio']:.4f} rel_err {st['rel_err']:.2e} "
                  f"cos {st['cos']:.6f} gate_vs_ref {st.get('gate_rel_vs_base', 0):.2e} "
                  f"dev_norm/true {st['device_norm_ratio']:.4f} | scale by count {buck} ({st['sec']} s)", flush=True)
            del g
        report["sets"][sname] = rep
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    exact = {s: [n for n, v in r["variants"].items() if "rel_err" in v and v["rel_err"] < 1e-5] for s, r in report["sets"].items()}
    report["exact"] = exact
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("EXACT (rel_err < 1e-5):", json.dumps(exact), flush=True)
    print("EMBGRAD TEST DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
