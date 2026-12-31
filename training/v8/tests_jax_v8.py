"""
Equality tests: the JAX V8 (jax_v8.py) against the torch V8 (model/v8/model_v8.py + the trainer's AdamW).
Runs on CPU with 8 virtual devices (the same SPMD/shard_map code as the 8 TPU cores):

  set XLA_FLAGS=--xla_force_host_platform_device_count=8 & set PYTHONPATH=<dir with jax>
  python training/v8/tests_jax_v8.py

In float32 compute (jax_v8.COMPUTE = float32, torch without autocast) the loss and EVERY gradient must match
torch to ~1e-5; the speed options (remat policies, splash attention, embedding layout, head chunking,
micro-batching) must not change the maths.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "model" / "v8"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import NamedSharding  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")    # CPU fp32 dots exact enough for 1e-5 checks
import jax_v8 as J  # noqa: E402
from model_v8 import PRESETS as TP, ZyrnexaModelV8  # noqa: E402

RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def torch_model(preset="tiny", seed=0):
    torch.manual_seed(seed)
    m = ZyrnexaModelV8(TP[preset])
    with torch.no_grad():   # the MTP adapters start at 0: give them weights so their path is tested
        for a in m.mtp:
            a[1].weight.normal_(0, 0.02)
        for n, p in m.named_parameters():
            if p.dim() == 1:
                p.mul_(1 + 0.1 * torch.randn_like(p))       # norms != 1 so their gradients show up
    return m


def batch(cfg, b, seed=1, ignore=True):
    g = np.random.default_rng(seed)
    t = cfg.context_length
    idx = g.integers(0, cfg.vocab_size, (b, t), dtype=np.int64)
    tgt = g.integers(0, cfg.vocab_size, (b, t), dtype=np.int64)
    if ignore:
        tgt[g.random((b, t)) < 0.05] = -100
    docs = np.cumsum(g.random((b, t)) < 0.06, axis=1).astype(np.int64)   # several documents per row
    return idx, tgt, docs


def torch_loss_grads(m, idx, tgt, docs, groups=1):
    """the torch objective: mean over the `groups` draws (row groups) of model.forward's loss on each draw"""
    m.zero_grad()
    rows = idx.shape[0] // groups
    total = 0.0
    for gi in range(groups):
        sl = slice(gi * rows, (gi + 1) * rows)
        _, loss = m(torch.tensor(idx[sl]), torch.tensor(tgt[sl]), torch.tensor(docs[sl]))
        (loss / groups).backward()
        total += float(loss) / groups
    return total, {n: p.grad.detach().numpy().copy() for n, p in m.named_parameters()}


def jax_params(m, cfg, mesh, opts):
    params = J.from_torch_state({k: v.detach() for k, v in m.state_dict().items()}, cfg)
    specs = J.param_specs(cfg, mesh.size, opts.emb_cols)
    return jax.tree_util.tree_map(lambda a, s: jax.device_put(a, NamedSharding(mesh, s)), params, specs), specs


def jax_loss_grads(params, cfg, mesh, opts, idx, tgt, docs, groups=1):
    t = idx.shape[1]
    loss_fn = J.make_loss(cfg, mesh, opts, t)
    f = jax.jit(jax.value_and_grad(lambda p, i, y, d: loss_fn(p, i, y, d, groups, jax.random.PRNGKey(0)), has_aux=True))
    (loss, parts), g = f(params, jnp.asarray(idx, jnp.int32), jnp.asarray(tgt, jnp.int32), jnp.asarray(docs, jnp.int32))
    return float(loss), {k: float(v) for k, v in parts.items()}, J.to_torch_names(jax.device_get(g), cfg)


def compare_grads(gj, gt, tol):
    worst, wname = 0.0, ""
    for n, a in gt.items():
        r = rel(gj[n], a)
        if r > worst:
            worst, wname = r, n
    return worst <= tol, f"worst grad rel {worst:.2e} ({wname})"


def main() -> int:
    t0 = time.time()
    mesh = J.make_mesh()
    print("jax", jax.__version__, "devices", mesh.size, flush=True)
    J.COMPUTE["dtype"] = J.F32
    cfg = J.PRESETS["tiny"]
    tm = torch_model("tiny")
    idx, tgt, docs = batch(cfg, 8)

    # 1) loss + every gradient = torch (fp32), XLA attention, window < ctx (local and global layers differ)
    lt, gt = torch_loss_grads(tm, idx, tgt, docs)
    base = J.Opts(attn="xla", remat="none", chunk=16)
    params, specs = jax_params(tm, cfg, mesh, base)
    lj, parts, gj = jax_loss_grads(params, cfg, mesh, base, idx, tgt, docs)
    check("loss = torch (fp32)", abs(lj - lt) / abs(lt) < 1e-5, f"jax {lj:.6f} torch {lt:.6f}")
    ok, info = compare_grads(gj, gt, 2e-4)
    check("every gradient = torch (fp32)", ok, info)
    tm.eval()
    with torch.no_grad():
        tm(torch.tensor(idx), torch.tensor(tgt), torch.tensor(docs))
    tl = {k: float(v) for k, v in tm.last_losses.items()}
    tm.train()
    check("logged parts ce/z/mtp = torch", all(abs(parts[k] - tl[k]) / abs(tl[k]) < 1e-4 for k in tl),
          f"jax {parts} torch {tl}")

    # 2) speed options do not change the maths
    for name, o in [("remat full", J.Opts(attn="xla", remat="full", chunk=16)),
                    ("remat dots", J.Opts(attn="xla", remat="dots", chunk=16)),
                    ("remat ffn", J.Opts(attn="xla", remat="ffn", chunk=16)),
                    ("embedding by rows", J.Opts(attn="xla", remat="none", chunk=16, emb_cols=False)),
                    ("head chunk 7 (uneven)", J.Opts(attn="xla", remat="none", chunk=7)),
                    ("head chunk 64 (one piece)", J.Opts(attn="xla", remat="none", chunk=64))]:
        p2, _ = jax_params(tm, cfg, mesh, o)
        l2, _, g2 = jax_loss_grads(p2, cfg, mesh, o, idx, tgt, docs)
        ok, info = compare_grads(g2, gj, 1e-5)
        check(f"{name}: same loss + gradients", ok and abs(l2 - lj) / abs(lj) < 1e-6, f"loss {l2:.6f} {info}")

    # 3) draws: a micro-batch of 2 draws = the mean of the 2 draws' own losses (fast_v8 group weights)
    lt2, gt2 = torch_loss_grads(tm, idx, tgt, docs, groups=2)
    l3, _, g3 = jax_loss_grads(params, cfg, mesh, base, idx, tgt, docs, groups=2)
    ok, info = compare_grads(g3, gt2, 2e-4)
    check("2 draws per micro-batch = torch mean of draw losses", ok and abs(l3 - lt2) / abs(lt2) < 1e-5,
          f"jax {l3:.6f} torch {lt2:.6f} {info}")

    # 4) one optimizer step (clip + AdamW, decay groups) = torch, and micro-batching does not change it
    lr = 2e-4
    decay = J.decays(params)

    def torch_step(m, grads, step=1, b1=0.9, b2=0.95, eps=1e-8, wd=0.1):
        out = {}
        gn = float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads.values())))
        coef = min(1.0, 1.0 / (gn + 1e-6))
        for n, p in m.named_parameters():
            g = torch.tensor(grads[n]) * coef
            mm, vv = (1 - b1) * g, (1 - b2) * g * g
            w = p.detach().clone()
            if p.dim() >= 2 and not n.startswith("tok_emb"):
                w.mul_(1 - lr * wd)
            denom = (vv / (1 - b2 ** step)).sqrt().add_(eps)
            w.addcdiv_(mm, denom, value=-lr / (1 - b1 ** step))
            out[n] = w.numpy()
        return out, gn

    # (a) the optimizer maths alone, fed torch's own gradients: must match to rounding
    want, gn_t = torch_step(tm, gt2)
    gtree = J.from_torch_state(gt2, cfg)
    gtree = jax.tree_util.tree_map(lambda a, s_: jax.device_put(a, NamedSharding(mesh, s_)), gtree, specs)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    newp, _, _, gn_j = jax.jit(lambda p_, g_: J.adamw(p_, g_, zeros, zeros, jnp.int32(1), jnp.float32(lr), decay))(params, gtree)
    newp = J.to_torch_names(jax.device_get(newp), cfg)
    sd = {k: v.numpy() for k, v in tm.state_dict().items()}
    worst = max(rel(newp[n] - sd[n], want[n] - sd[n]) for n in want)
    check("AdamW + clip maths = torch (same gradients)", worst < 1e-4 and abs(float(gn_j) - gn_t) / gn_t < 1e-6,
          f"worst update rel {worst:.2e}, gnorm {float(gn_j):.6f} vs {gn_t:.6f}")

    # (b) the whole compiled step, 16 rows = 4 draws of 4: one pass of 16 vs 2 scanned micro-batches of 8, both
    #     = torch's mean over the 4 draws. Adam's first step is g/(|g|+1e-8): elements with |g| < 1e-6 turn rounding
    #     noise into big relative changes, so the update is compared where the gradient is meaningful.
    i16, t16, d16 = batch(cfg, 16, seed=7)
    lt4, gt4 = torch_loss_grads(tm, i16, t16, d16, groups=4)
    want4, gn4 = torch_step(tm, gt4)
    for name, (micro, n_micro) in [("1 x 16 rows", (16, 1)), ("2 x 8 rows, micro-batches scanned on device", (8, 2))]:
        step, _ = J.make_train_step(cfg, mesh, base, i16.shape[1], micro, n_micro, 4, decay, specs)
        r = lambda a: jnp.asarray(a.reshape(n_micro, micro, -1), jnp.int32)  # noqa: E731
        out = jax.jit(step)(params, zeros, zeros, jnp.zeros((), jnp.int32), (r(i16), r(t16), r(d16)),
                            jnp.float32(lr), jax.random.PRNGKey(0))
        got = J.to_torch_names(jax.device_get(out[0]), cfg)
        worst = 0.0
        for n in want4:
            big = np.abs(gt4[n]) > 1e-6
            if big.any():
                du_j, du_t = (got[n] - sd[n])[big], (want4[n] - sd[n])[big]
                worst = max(worst, float(np.abs(du_j - du_t).max() / (np.abs(du_t).max() + 1e-30)))
        check(f"compiled step = torch ({name})", worst < 1e-3 and abs(float(out[4]) - gn4) / gn4 < 1e-5
              and abs(float(out[5]) - lt4) / lt4 < 1e-5,
              f"update rel {worst:.2e}, gnorm {float(out[4]):.6f} vs {gn4:.6f}, loss {float(out[5]):.6f} vs {lt4:.6f}")

    # 5) splash attention (Pallas, interpret mode on CPU) = XLA attention; needs head_dim 128 + window >= ctx
    cs = J.PRESETS["small"]
    ts = torch_model("tiny")  # placeholder model for shapes is not needed: random JAX weights
    del ts
    ps = J.init_params(cs, jax.random.PRNGKey(3))
    ps["top"] = {k: (v + 0.02 * jax.random.normal(jax.random.PRNGKey(4), v.shape) if k.startswith("mtp.") else v)
                 for k, v in ps["top"].items()}
    i2, t2, d2 = batch(cs, 8, seed=5)
    res = {}
    for name, o in [("xla", J.Opts(attn="xla", remat="none", chunk=64)),
                    ("splash", J.Opts(attn="splash", remat="none", chunk=64, splash_block=128, interpret=True)),
                    ("splash+dots", J.Opts(attn="splash", remat="dots", chunk=64, splash_block=128, interpret=True))]:
        sp = J.param_specs(cs, mesh.size, o.emb_cols)
        pp = jax.tree_util.tree_map(lambda a, s: jax.device_put(a, NamedSharding(mesh, s)), ps, sp)
        try:
            res[name] = jax_loss_grads(pp, cs, mesh, o, i2, t2, d2)
        except Exception as e:  # noqa: BLE001
            res[name] = None
            check(f"splash path runs ({name})", False, repr(e)[:400])
    if res.get("xla") and res.get("splash"):
        for name in ("splash", "splash+dots"):
            if not res.get(name):
                continue
            ok, info = compare_grads(res[name][2], res["xla"][2], 1e-4)
            check(f"{name} attention = XLA attention", ok and abs(res[name][0] - res["xla"][0]) < 1e-5 * abs(res["xla"][0]),
                  f"loss {res[name][0]:.6f} vs {res['xla'][0]:.6f} {info}")

    # 6) bf16 (the TPU casts) stays close to torch fp32: sanity of the autocast mimic
    J.COMPUTE["dtype"] = J.BF16
    lb, _, gb = jax_loss_grads(params, cfg, mesh, base, idx, tgt, docs)
    va = np.concatenate([gb[n].ravel() for n in gt]).astype(np.float64)
    vb = np.concatenate([gt[n].ravel() for n in gt]).astype(np.float64)
    cos = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))
    ok, info = compare_grads(gb, gt, 0.15)     # tiny norm vectors (16 values) carry the most bf16 rounding
    check("bf16 compute close to fp32 torch", abs(lb - lt) / lt < 5e-3 and cos > 0.999 and ok,
          f"loss {lb:.5f} vs {lt:.5f}, gradient cosine {cos:.5f}, {info}")
    J.COMPUTE["dtype"] = J.F32

    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed in {time.time() - t0:.0f}s" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
