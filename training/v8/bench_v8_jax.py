"""
JAX speed bench for V8 (2026-12-30). The V8 1B model's training step in JAX (jax_v8.make_train_step: the torch
trainer's maths, checked by tests_jax_v8.py) on random weights and random tokens with documents, timed for
several settings on the TPU. Nothing here reads data or checkpoints: it only measures what one optimizer step
(64 sequences x 1024 tokens) costs per setting. Each setting runs in its own process, so an out-of-memory or a
crash costs only that setting.

  python training/v8/bench_v8_jax.py --out bench_jax.json [--settings a,b] [--time-min 20] [--preset 1B]
  (CPU check: --preset small --ctx 256 --interpret --steps 2, with 8 virtual devices)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# name: (micro-batch rows, micro-batches per step, options). Order = priority (the time cap drops the tail).
SETTINGS = {
    "m32_dots_splash": (32, 2, dict(attn="splash", remat="dots")),
    "m32_dots_splash_mtp4": (32, 2, dict(attn="splash", remat="dots", mtp_stride=4)),
    "m16_full_xla": (16, 4, dict(attn="xla", remat="full")),          # the s11 torch path's compute, in JAX
    "m64_dots_splash": (64, 1, dict(attn="splash", remat="dots")),
    "m16_none_splash": (16, 4, dict(attn="splash", remat="none")),
    "m32_ffnkv_splash": (32, 2, dict(attn="splash", remat="ffnkv")),
    "m32_dots_xla": (32, 2, dict(attn="xla", remat="dots")),
    "m32_dots_splash_xf": (32, 2, dict(attn="splash", remat="dots")),   # + collective-overlap XLA flags
    "m64_full_splash": (64, 1, dict(attn="splash", remat="full")),
}
# TPU compiler flags MaxText uses to overlap the FSDP all-gathers / reduce-scatters with compute (v5e)
OVERLAP_FLAGS = ("--xla_tpu_enable_data_parallel_all_reduce_opt=true --xla_tpu_data_parallel_opt_different_sized_ops=true "
                 "--xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
                 "--xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true "
                 "--xla_enable_async_all_gather=true")


def run_one(a) -> dict:
    t_start = time.time()
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    sys.path.insert(0, str(HERE))
    import jax_v8 as J

    micro, n_micro, kw = SETTINGS[a.one]
    cfg = J.PRESETS[a.preset]
    ctx = a.ctx
    mesh = J.make_mesh()
    n = mesh.size
    opts = J.Opts(interpret=a.interpret, chunk=a.chunk, splash_block=min(512, ctx), **kw)
    info = {"name": a.one, "jax": jax.__version__, "devices": n, "kind": jax.devices()[0].device_kind,
            "micro": micro, "n_micro": n_micro, "ctx": ctx, "opts": kw, "init_s": round(time.time() - t_start, 1)}
    print("setting", json.dumps(info), flush=True)
    specs = J.param_specs(cfg, n, opts.emb_cols)
    psh = jax.tree_util.tree_map(lambda s: NamedSharding(mesh, s), specs)
    params = jax.jit(lambda k: J.init_params(cfg, k), out_shardings=psh)(jax.random.PRNGKey(0))
    zeros = jax.jit(lambda p: jax.tree_util.tree_map(jnp.zeros_like, p), out_shardings=psh)
    m, v = zeros(params), zeros(params)
    count = jnp.zeros((), jnp.int32)
    decay = J.decays(params)
    draw = min(16, micro)
    step, _ = J.make_train_step(cfg, mesh, opts, ctx, micro, n_micro, draw, decay, specs)
    bsh = NamedSharding(mesh, P(None, J.AXIS, None))

    def make_batch(k):
        k1, k2, k3 = jax.random.split(k, 3)
        shape = (n_micro, micro, ctx)
        idx = jax.random.randint(k1, shape, 0, cfg.vocab_size, jnp.int32)
        tgt = jax.random.randint(k2, shape, 0, cfg.vocab_size, jnp.int32)
        docs = jnp.cumsum(jax.random.uniform(k3, shape) < 1 / 400, axis=-1).astype(jnp.int32)
        return idx, tgt, docs

    batch = jax.jit(make_batch, out_shardings=(bsh, bsh, bsh))(jax.random.PRNGKey(1))
    lr = jnp.float32(2e-4)
    jstep = jax.jit(step, donate_argnums=(0, 1, 2))
    tc = time.time()
    compiled = jstep.lower(params, m, v, count, batch, lr, jax.random.PRNGKey(2)).compile()
    info["compile_s"] = round(time.time() - tc, 1)
    try:
        ma = compiled.memory_analysis()
        info["mem_plan_gb"] = {k: round(getattr(ma, k) / 1e9, 3) for k in
                               ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes")
                               if hasattr(ma, k)}
    except Exception as e:  # noqa: BLE001
        info["mem_plan_gb"] = repr(e)[:120]
    print("compiled", info["compile_s"], "s", info.get("mem_plan_gb"), flush=True)
    keys = jax.random.split(jax.random.PRNGKey(3), a.warm + a.steps)
    losses = []
    for i in range(a.warm):
        params, m, v, count, gnorm, loss, parts, _gsq = compiled(params, m, v, count, batch, lr, keys[i])
        losses.append(float(loss))
    jax.block_until_ready(params)
    t0 = time.time()
    outs = []
    for i in range(a.steps):
        params, m, v, count, gnorm, loss, parts, _gsq = compiled(params, m, v, count, batch, lr, keys[a.warm + i])
        outs.append(loss)
    jax.block_until_ready((params, outs))
    dt = (time.time() - t0) / a.steps
    losses += [float(x) for x in outs]
    tokens = n_micro * micro * ctx
    stats = {}
    try:
        st = jax.devices()[0].memory_stats() or {}
        stats = {k: round(st[k] / 1e9, 2) for k in ("peak_bytes_in_use", "bytes_limit") if k in st}
    except Exception:  # noqa: BLE001
        pass
    info.update(ok=bool(np.isfinite(losses).all()), tok_s=round(tokens / dt), step_s=round(dt, 4), tokens_per_step=tokens,
                losses=[round(x, 4) for x in losses], gnorm=float(gnorm), parts={k: float(x) for k, x in parts.items()},
                mem_gb=stats, total_s=round(time.time() - t_start, 1))
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench_jax.json")
    ap.add_argument("--settings", default="", help="comma list (default: all, in priority order)")
    ap.add_argument("--time-min", type=float, default=20, help="stop starting new settings after this long")
    ap.add_argument("--per-min", type=float, default=7, help="kill one setting after this long")
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--interpret", action="store_true", help="Pallas interpret mode (CPU)")
    ap.add_argument("--one", default="", help="(internal) run one setting in this process")
    ap.add_argument("--one-json", default="")
    a = ap.parse_args()
    if a.one:
        try:
            res = run_one(a)
        except Exception as e:  # noqa: BLE001
            msg = repr(e)
            res = {"name": a.one, "ok": False, "oom": "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower(),
                   "msg": msg[:1500]}
        Path(a.one_json).write_text(json.dumps(res), encoding="utf-8")
        print("RESULT", json.dumps(res)[:600], flush=True)
        return 0 if res.get("ok") else 1

    names = [s for s in a.settings.split(",") if s] or list(SETTINGS)
    out, t0 = {"settings": {}}, time.time()
    for name in names:
        if (time.time() - t0) / 60 > a.time_min:
            print(f"JAXBENCH: time used up, skipping {name}", flush=True)
            out["settings"][name] = {"ok": False, "skipped": True}
            continue
        js = Path(a.out).with_suffix(f".{name}.json")
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--one", name, "--one-json", str(js),
               "--preset", a.preset, "--ctx", str(a.ctx), "--chunk", str(a.chunk), "--steps", str(a.steps),
               "--warm", str(a.warm)] + (["--interpret"] if a.interpret else [])
        env = dict(os.environ)
        if name.endswith("_xf"):
            env["LIBTPU_INIT_ARGS"] = (env.get("LIBTPU_INIT_ARGS", "") + " " + OVERLAP_FLAGS).strip()
        ts = time.time()
        try:
            rc = subprocess.run(cmd, env=env, timeout=a.per_min * 60).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        r = json.loads(js.read_text()) if js.exists() else {"ok": False, "msg": f"no result (exit {rc})"}
        r["wall_s"] = round(time.time() - ts, 1)
        out["settings"][name] = r
        print(f"JAXBENCH {name}: ok={r.get('ok')} tok/s={r.get('tok_s')} step_s={r.get('step_s')} "
              f"compile_s={r.get('compile_s')} mem={r.get('mem_gb')} {('' if r.get('ok') else str(r.get('msg'))[:300])}",
              flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    best = max((n for n, r in out["settings"].items() if r.get("ok")), key=lambda n: out["settings"][n]["tok_s"],
               default=None)
    out["best"] = best
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("JAXBENCH best:", best, out["settings"].get(best, {}).get("tok_s"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
