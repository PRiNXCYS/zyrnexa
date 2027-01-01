"""
ZYRNEXA V8 trainer - JAX edition (2026-12-30). A drop-in for train_v8_tpu.py on the same TPU, the same data and
the same checkpoints, built for speed: the whole optimizer step (all micro-batches, the optimizer, the clip) is
ONE compiled XLA program, so the host never traces anything per step (s11: the torch path spent 1.94 s of host
work per step against 1.20 s of TPU work).

Same as train_v8_tpu.py, so either trainer can follow the other:
  * maths: jax_v8.py (tests_jax_v8.py: loss + every gradient = the torch model, AdamW step = ShardedAdamW)
  * data: the same StaticSampler / Prefetcher / val windows (imported), seeded the same way -> the same batches
  * checkpoint: the same latest.pt (fp32 weights + bf16 moments, optimizer_name zx_adamw_spmd, config, step,
    tokens_seen, best, best16), so train_v8_tpu.py resumes a JAX checkpoint and this resumes a torch one
  * log lines (train_log.jsonl), exit codes (2 nan, 3 oom, 4 stall, 5 device), --bench-steps/--bench-json and
    --gate-dump files: the runner and tools/v8_gate.py treat it like any other trainer setting
Speed options instead of the torch ones: --attn xla|splash, --remat none|full|dots|ffn|ffnkv, --mtp-stride.
Torch-only flags (--prefetch is used; --fuse-opt, --emb-rows, --emb-shard, --scan-layers, --loss, --remat-layers,
--no-remat, --xla-cache's torch meaning) are accepted so a runner flag list never breaks it.
"""
from __future__ import annotations

import argparse
import dataclasses
import faulthandler
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OOM_EXIT, STALL_EXIT, NAN_EXIT, DEVICE_EXIT = 3, 4, 2, 5
OPT_NAME = "zx_adamw_spmd"     # = train_v8_tpu.OPT_NAME: same optimizer maths, same moment layout
GPU_TOKENS_PER_STEP = 1024 * 1 * 32
# MaxText's collective-overlap libtpu flags (= bench_v8_jax.py's *_xf settings)
OVERLAP_FLAGS = ("--xla_tpu_enable_data_parallel_all_reduce_opt=true --xla_tpu_data_parallel_opt_different_sized_ops=true "
                 "--xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
                 "--xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true "
                 "--xla_enable_async_all_gather=true")


def is_oom(e: BaseException) -> bool:
    s = str(e)
    return any(k in s for k in ("RESOURCE_EXHAUSTED", "Resource exhausted", "Out of memory", "out of memory",
                                "exceeds the available", "Ran out of memory"))


def build_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-roots", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="checkpoints/v8")
    ap.add_argument("--resume", default="")
    ap.add_argument("--preset", default="1B")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16, help="GLOBAL micro-batch (sequences)")
    ap.add_argument("--grad-accum", type=int, default=4, help="micro-batches per step (looped on the device)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-windows", type=int, default=16)
    ap.add_argument("--hq-share", type=float, default=0.0, help="sampling share of the high-quality sources (0 = manifests' mix)")
    ap.add_argument("--hq-prefixes", default="finemath4_,fwedu4_,cosmo2_", help="source-name prefixes of the high-quality data")
    ap.add_argument("--mix-json", default="")
    ap.add_argument("--save-every-min", type=float, default=45)
    ap.add_argument("--avg-last", type=int, default=0, help="as train_v8_tpu.py: avg.pt = mean weights of the last N "
                    "saves (host copies), plus final-vs-avg eval if it fits inside --time-budget-h (0 = off)")
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--decay-start", type=int, default=-1)
    ap.add_argument("--time-budget-h", type=float, default=8.0)
    ap.add_argument("--save-reserve-min", type=float, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tmp-dir", default="/tmp")
    ap.add_argument("--selfcheck-step", type=int, default=3)
    ap.add_argument("--watchdog-min", type=float, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--expect-devices", type=int, default=0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--attn", default="splash", choices=["xla", "splash", "sdpa", "flash"], help="sdpa = xla, flash = splash")
    ap.add_argument("--remat", default="dots", choices=["none", "full", "dots", "ffn", "ffnkv"])
    ap.add_argument("--loss-chunk", type=int, default=256, help="head + cross-entropy sequence chunk")
    ap.add_argument("--mtp-stride", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--save-local", action="store_true")
    ap.add_argument("--out-every-min", type=float, default=150)
    ap.add_argument("--xla-cache", default="", help="JAX persistent compile cache dir")
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--bench-json", default="")
    ap.add_argument("--gate-dump", default="")
    ap.add_argument("--interpret", action="store_true", help="(CPU tests) Pallas interpret mode")
    ap.add_argument("--tpu-flags", default="", choices=["", "overlap"], help="overlap: + OVERLAP_FLAGS in LIBTPU_INIT_ARGS")
    ap.add_argument("--fp32", action="store_true", help="(CPU tests) float32 matmuls, to compare with torch exactly")
    for f in ("--fuse-opt", "--no-remat"):                       # torch-only switches: accepted, no effect
        ap.add_argument(f, action="store_true")
    for f in ("--emb-rows", "--emb-shard", "--scan-layers", "--loss", "--remat-layers"):
        ap.add_argument(f, default=None)
    a = ap.parse_args(argv)
    a.attn = {"sdpa": "xla", "flash": "splash"}.get(a.attn, a.attn)
    if a.gate_dump:
        a.log_every = 1
    return a


def main(argv=None) -> int:
    a = build_args(argv)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    log_lock = threading.Lock()

    def log(rec):
        with log_lock:
            print(json.dumps(rec), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def phase(name, since):
        print(f"[startup] {name}: {time.time() - since:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
        return time.time()

    progress = {"t": time.time(), "what": "startup"}

    def watchdog():
        while True:
            time.sleep(30)
            idle = time.time() - progress["t"]
            if idle > a.watchdog_min * 60:
                print(f"WATCHDOG: no progress for {idle / 60:.0f} min (last: {progress['what']}); stacks:", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                sys.stdout.flush()
                os._exit(STALL_EXIT)

    threading.Thread(target=watchdog, daemon=True).start()

    def mark(what):
        progress["t"], progress["what"] = time.time(), what

    # JAX owns the TPU: it starts first, and torch (CPU only: data windows + checkpoint files) must not load
    # torch_xla through its device-backend autoload, or two runtimes would reach for the same chips
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    if a.tpu_flags == "overlap":   # read when the TPU client starts (jax.devices() below), so set before it
        os.environ["LIBTPU_INIT_ARGS"] = (os.environ.get("LIBTPU_INIT_ARGS", "") + " " + OVERLAP_FLAGS).strip()
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: PLC0415
    import jax_v8 as J  # noqa: PLC0415  (jax + numpy only)
    if a.xla_cache:
        try:
            jax.config.update("jax_compilation_cache_dir", os.path.join(a.xla_cache, "jax"))   # beside torch_xla's
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
            print(f"JAX compile cache: {a.xla_cache}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"JAX compile cache unavailable ({str(e)[:200]})", flush=True)
    try:
        devs = jax.devices()
        n_dev = len(devs)
        mesh = J.make_mesh(devs)
        jnp.zeros(n_dev).sum().block_until_ready()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("DEVICE INIT FAILED", flush=True)
        return DEVICE_EXIT
    if a.expect_devices and n_dev != a.expect_devices:
        print(f"DEVICE COUNT {n_dev} != expected {a.expect_devices}", flush=True)
        return DEVICE_EXIT
    import torch  # noqa: PLC0415  (after JAX has the devices)
    print(f"jax {jax.__version__} | {devs[0].platform} {devs[0].device_kind} x{n_dev} | torch {torch.__version__} (CPU, data + files)"
          f"{' | torch_xla loaded too!' if 'torch_xla' in sys.modules else ''}", flush=True)
    from train_v8 import load_parts  # noqa: PLC0415  (first: puts model/v8 + tokenizer/v8 on sys.path)
    import fast_v8  # noqa: PLC0415
    from train_v8_tpu import StaticSampler, pick_resume, peek_step, val_sets  # noqa: PLC0415
    from model_v8 import PRESETS, ZyrnexaConfigV8  # noqa: PLC0415
    from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: PLC0415
    draw = a.draw or a.batch
    if a.batch % n_dev or draw % n_dev or a.batch % draw or a.val_windows % draw:
        raise SystemExit(f"--batch {a.batch}, --draw {draw}, --val-windows {a.val_windows}: batch and draw must be "
                         f"multiples of {n_dev} cores, batch a multiple of draw, val windows a multiple of draw")
    groups = a.batch // draw

    tok = ZyrnexaTokenizerV8.load(Path(a.tokenizer))
    cfg: ZyrnexaConfigV8 = PRESETS[a.preset]
    if a.preset == "tiny":
        cfg = ZyrnexaConfigV8(**{**cfg.to_dict(), "vocab_size": tok.vocab_size, "context_length": max(cfg.context_length, a.ctx)})
    if cfg.vocab_size != tok.vocab_size:
        raise SystemExit(f"model vocab {cfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
    jcfg = J.cfg_from_torch(cfg.to_dict())
    if cfg.dropout != 0:
        raise SystemExit("the JAX trainer assumes dropout 0 (V8 trains with dropout 0)")
    byte_len = np.array([len(tok.id_to_bytes.get(i, b"")) for i in range(cfg.vocab_size)], dtype=np.float64)

    roots = [Path(p) for p in a.data_roots.split(",") if p]
    train_src, weights = load_parts(roots, "train")
    mix_info = None
    if a.mix_json:
        weights, mix_info = fast_v8.apply_mix(weights, {n: len(s) for n, s in train_src.items()},
                                              fast_v8.source_topics(roots), json.loads(Path(a.mix_json).read_text()))
        moved = sorted(mix_info["multipliers"].items(), key=lambda kv: -abs(math.log(kv[1])))[:8]
        print(f"data mix from {a.mix_json}: {len(mix_info['multipliers'])} topics reweighted, biggest {moved}"
              + (f" | UNKNOWN topics ignored: {mix_info['unknown_topics']}" if mix_info["unknown_topics"] else ""), flush=True)
    hq_info = None
    if a.hq_share > 0:                             # high-quality data share (docs/superpowers/specs/2026-12-31-v8-high-quality-data.md)
        weights, hq_info = fast_v8.apply_hq_share(weights, {n: len(s) for n, s in train_src.items()},
                                                  a.hq_prefixes.split(","), a.hq_share)
        print("high-quality share:", json.dumps({k: v for k, v in hq_info.items() if k != "hq_sources"}),
              f"| {len(hq_info['hq_sources'])} sources", flush=True)
    val_src, _ = load_parts(roots, "validation")
    print(f"sources: {len(train_src)} train | {sum(len(s) for s in train_src.values()) / 1e9:.2f}B tokens | "
          f"{len(val_src)} val", flush=True)
    tp = phase("device init + tokenizer + data index", t0)

    # ---- weights: from the checkpoint (torch layout) or torch's own init (tests)
    step, best2, best16, opt_start, tokens_seen = 0, float("inf"), float("inf"), 0, 0
    opt_t, mom_np = 0, None
    resume_path = pick_resume([p for p in a.resume.split(",") if p])
    if resume_path:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=False)
        tp = phase(f"checkpoint read ({os.path.getsize(resume_path) / 1e9:.1f} GB)", tp)
        if ck.get("config", cfg.to_dict()) != cfg.to_dict():
            raise SystemExit(f"checkpoint config differs from preset {a.preset}: {ck.get('config')}")
        if set(ck["model"]) != set(J.to_torch_names(J.from_torch_state(ck["model"], jcfg), jcfg)):
            raise SystemExit("checkpoint tensors differ from the model's")
        params_np = J.from_torch_state(ck["model"], jcfg)
        step = int(ck["step"])
        best2, best16 = float(ck.get("best", best2)), float(ck.get("best16", best16))
        tokens_seen = int(ck.get("tokens_seen", step * GPU_TOKENS_PER_STEP))
        if ck.get("optimizer_name") == OPT_NAME:
            mom_np = {"m": J.from_torch_state(ck["moments"]["m"], jcfg), "v": J.from_torch_state(ck["moments"]["v"], jcfg)}
            opt_t, opt_start = int(ck["opt_t"]), int(ck.get("opt_start", 0))
            print(f"resumed TPU run from {resume_path} at step {step} (optimizer step {opt_t}; was written by "
                  f"{ck.get('trainer', '?')})", flush=True)
        else:
            opt_start = step
            print(f"resumed weights from {resume_path} ({ck.get('optimizer_name')}) at step {step}; optimizer starts "
                  f"fresh, re-warmup {a.warmup} steps", flush=True)
        del ck
    else:
        from model_v8 import ZyrnexaModelV8  # noqa: PLC0415
        torch.manual_seed(a.seed)
        params_np = J.from_torch_state({k: v.detach() for k, v in ZyrnexaModelV8(cfg).state_dict().items()}, jcfg)
    tp = phase("weights read", tp)

    if a.fp32:
        J.COMPUTE["dtype"] = J.F32
    opts = J.Opts(attn=a.attn, remat=a.remat, chunk=a.loss_chunk, mtp_stride=max(1, a.mtp_stride), emb_cols=True,
                  splash_block=min(512, a.ctx), interpret=a.interpret)
    specs = J.param_specs(jcfg, n_dev, opts.emb_cols)
    psh = jax.tree_util.tree_map(lambda s_: NamedSharding(mesh, s_), specs)
    put = lambda tree: jax.tree_util.tree_map(lambda x_, sh_: jax.device_put(np.asarray(x_, np.float32), sh_), tree, psh)  # noqa: E731
    params = put(params_np)
    del params_np
    if mom_np is not None:
        m_, v_ = put(mom_np["m"]), put(mom_np["v"])
        del mom_np
    else:
        zeros = jax.jit(lambda p_: jax.tree_util.tree_map(jnp.zeros_like, p_), out_shardings=psh)
        m_, v_ = zeros(params), zeros(params)
    count = jnp.asarray(opt_t, jnp.int32)
    jax.block_until_ready((params, m_, v_))
    tp = phase("weights + moments -> TPU (sharded)", tp)
    mark("model on device")
    decay = J.decays(params)
    names_t = _torch_order(cfg)
    tshapes, bshapes = J.param_shapes(jcfg)
    if set(names_t) != set(tshapes) | {f"blocks.{i}.{k}" for i in range(jcfg.n_layers) for k in bshapes}:
        raise SystemExit("parameter names differ between the JAX and torch models")

    def build(opts_):
        fn_, _ = J.make_train_step(jcfg, mesh, opts_, a.ctx, a.batch, a.grad_accum, draw, decay, specs)
        return jax.jit(fn_, donate_argnums=(0, 1, 2)), jax.jit(J.make_eval(jcfg, mesh, opts_, a.ctx, chunk=a.loss_chunk))

    step_jit, eval_fn = build(opts)
    bsh = NamedSharding(mesh, P(None, J.AXIS, None))
    esh = NamedSharding(mesh, P(J.AXIS, None))

    sampler = StaticSampler(train_src, weights, a.ctx, draw, a.seed + step, a.fim_rate)
    source = fast_v8.Prefetcher(sampler, a.prefetch) if a.prefetch > 0 else sampler
    vsets = val_sets(val_src, a.ctx, a.val_windows)
    tokens_per_step = a.ctx * a.batch * a.grad_accum
    speed = {"trainer": "jax", "tpu_flags": a.tpu_flags, "draw": draw, "groups": groups, "attn": a.attn, "remat": a.remat, "loss_chunk": a.loss_chunk,
             "mtp_stride": a.mtp_stride, "prefetch": a.prefetch, "save_local": a.save_local}
    log({"event": "start", "step": step, "tokens_seen": tokens_seen, "opt_start": opt_start, "optimizer": OPT_NAME,
         "tokens_per_step": tokens_per_step, "batch": a.batch, "grad_accum": a.grad_accum, "cores": n_dev, "ctx": a.ctx,
         "params": int(sum(int(np.prod(x_.shape)) for x_ in jax.tree_util.tree_leaves(params))), "resume": resume_path,
         "lr": a.lr, "warmup": a.warmup, "speed": speed, "bench_steps": a.bench_steps,
         **({"mix": mix_info} if mix_info is not None else {}),
         **({"hq": hq_info} if hq_info is not None else {})})

    def mem_info():
        try:
            st = devs[0].memory_stats() or {}
            return {k: round(st[k] / 1e9, 2) for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in st}
        except Exception:  # noqa: BLE001
            return "n/a"

    def compiles():
        try:
            return int(step_jit._cache_size())
        except Exception:  # noqa: BLE001
            return -1

    decay_start = a.decay_start if a.decay_start >= 0 else step
    if a.decay_steps > 0:
        a.max_steps = min(a.max_steps, decay_start + a.decay_steps)
        print(f"cool-down: lr {a.lr:g} -> 0 over steps {decay_start}..{a.max_steps} (1 - sqrt)", flush=True)

    def lr_at(s):
        lr = a.lr * min(1.0, (s - opt_start + 1) / max(1, a.warmup))
        if a.decay_steps > 0:
            lr *= max(0.0, 1.0 - math.sqrt(min(1.0, (s - decay_start) / a.decay_steps)))
        return lr

    def next_batch():
        mb = [fast_v8.take(source, groups) for _ in range(a.grad_accum)]
        arr = [np.stack([t_[k].numpy() for t_ in mb]).astype(np.int32) for k in range(3)]
        return tuple(jax.device_put(x_, bsh) for x_ in arr)

    def evaluate():
        res = {}
        for name, (x_all, y_all, d_all) in vsets.items():
            rows = []
            for c0 in range(0, x_all.size(0), draw):
                x_, y_, d_ = (t_[c0:c0 + draw].numpy() for t_ in (x_all, y_all, d_all))
                nats = np.asarray(eval_fn(params, *(jax.device_put(z.astype(np.int32), esh) for z in (x_, y_, d_))),
                                  np.float64)
                msk = (y_ != -100).astype(np.float64)
                rows.append(np.stack([(nats * msk).sum(1), (byte_len[np.maximum(y_, 0)] * msk).sum(1), msk.sum(1)]))
            res[name] = np.concatenate(rows, 1)
            mark(f"eval {name}")
        out_ = {}
        for name, r in res.items():
            def agg(cols):
                n_, b_, k_ = r[0, cols].sum(), r[1, cols].sum(), r[2, cols].sum()
                return n_ / max(k_, 1), n_ / math.log(2) / max(b_, 1)
            l16, bpb16 = agg(slice(None))
            l2, _ = agg([0, r.shape[1] - 1])
            out_[name] = (l16, bpb16, l2)
        return out_

    # ---- checkpoints: the torch trainer's format, written in the background
    writer = {"thread": None, "out_t": time.time()}
    snaps: list = []                                   # (step, CPU weights) of the last --avg-last saves
    eval_s = [0.0]

    def average_tail():
        """avg.pt (bf16) = mean of the last --avg-last saved weights; final vs averaged eval if it fits the budget"""
        nonlocal params
        ta = time.time()
        steps_ = [st for st, _ in snaps]
        avg = {n: sum(sd[n].float() for _, sd in snaps) / len(snaps) for n in snaps[-1][1]}
        torch.save({"model": {n: t_.to(torch.bfloat16) for n, t_ in avg.items()}, "avg_of_steps": steps_,
                    "config": cfg.to_dict(), "tokenizer_vocab": tok.vocab_size, "trainer": "train_v8_jax"}, out / "avg.pt")
        probe = next(iter(avg))
        log({"event": "avg_saved", "steps": steps_, "sec": round(time.time() - ta, 1), "probe": probe,
             "probe_sums": [float(sd[probe].double().sum()) for _, sd in snaps], "probe_avg_sum": float(avg[probe].double().sum())})
        left = a.time_budget_h * 3600 - (time.time() - t0)
        if not eval_s[0] or left < 2.5 * eval_s[0] + 120:
            log({"event": "avg_eval_skipped", "left_s": round(left), "eval_s": round(eval_s[0])})
            return
        ev_last = evaluate()
        params = put(J.from_torch_state(avg, jcfg))       # the run is over: the device weights may be replaced
        ev_avg = evaluate()
        log({"event": "avg_eval", "steps": steps_,
             "final": {k: round(v[0], 4) for k, v in ev_last.items()}, "avg": {k: round(v[0], 4) for k, v in ev_avg.items()},
             "final_mean": round(float(np.mean([v[0] for v in ev_last.values()])), 4),
             "avg_mean": round(float(np.mean([v[0] for v in ev_avg.values()])), 4)})

    def ckpt_state():
        mark("saving: device -> host")
        host = jax.device_get({"p": params, "m": m_, "v": v_})
        sd = {k: torch.from_numpy(np.ascontiguousarray(x_)) for k, x_ in J.to_torch_names(host["p"], jcfg).items()}
        mom = {kk: {k: torch.from_numpy(np.ascontiguousarray(x_)).to(torch.bfloat16)
                    for k, x_ in J.to_torch_names(host[kk], jcfg).items()} for kk in ("m", "v")}
        return {"model": {n: sd[n] for n in names_t}, "moments": {kk: {n: mom[kk][n] for n in names_t} for kk in mom},
                "optimizer_name": OPT_NAME, "opt_t": int(count), "opt_start": opt_start, "step": step,
                "tokens_seen": tokens_seen, "best": best2, "best16": best16, "config": cfg.to_dict(),
                "tokenizer_vocab": tok.vocab_size, "trainer": "train_v8_jax"}

    def _write(state, size, tag, step_, ts, gather_s, to_out=True):
        try:
            t1 = time.time()
            if not to_out:
                part, dst = Path(a.tmp_dir) / f"{tag}.pt.part", Path(a.tmp_dir) / f"{tag}.pt"
                part.parent.mkdir(parents=True, exist_ok=True)
                torch.save(state, part)
                os.replace(part, dst)
                log({"event": "saved", "step": step_, "gb": round(size / 1e9, 2), "sec": round(time.time() - ts, 1),
                     "gather_s": round(gather_s, 1), "write_s": round(time.time() - t1, 1), "local": True, "path": str(dst)})
                return
            final = out / f"{tag}.pt"
            tmp_dir = Path(a.tmp_dir) if a.tmp_dir else out
            use_tmp = tmp_dir.resolve() != out.resolve() and tmp_dir.exists() and shutil.disk_usage(tmp_dir).free > size * 1.15
            if use_tmp:
                tmp = tmp_dir / f"{tag}.pt.tmp"
                torch.save(state, tmp)
                t2 = time.time()
                if final.exists():
                    final.unlink()
                shutil.move(str(tmp), str(final))
            else:
                if final.exists():
                    final.unlink()
                torch.save(state, out / f"{tag}.pt.part")
                t2 = time.time()
                os.replace(out / f"{tag}.pt.part", final)
            log({"event": "saved", "step": step_, "gb": round(size / 1e9, 2), "sec": round(time.time() - ts, 1),
                 "gather_s": round(gather_s, 1), "write_s": round(t2 - t1, 1), "move_s": round(time.time() - t2, 1),
                 "path": str(final)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            log({"event": "save_failed", "step": step_, "msg": str(e)[:500], "local": not to_out})

    def wait_writer(why: str):
        th = writer["thread"]
        if th is not None and th.is_alive():
            tw = time.time()
            print(f"waiting for the background save ({why})", flush=True)
            while th.is_alive():
                th.join(timeout=30)
                mark(f"waiting for background save ({why})")
            print(f"background save finished after {time.time() - tw:.0f}s wait", flush=True)
        writer["thread"] = None

    def save(tag="latest", block=False, final=True):
        if a.bench_steps:
            return None
        th = writer["thread"]
        if th is not None and th.is_alive() and not block:
            log({"event": "save_skipped", "step": step, "msg": "previous save still writing"})
            return None
        wait_writer("before a new save")
        ts = time.time()
        state = ckpt_state()
        if a.avg_last:                                   # host tensors the writer only reads
            if snaps and snaps[-1][0] == step:           # final save right after a periodic one: same weights
                snaps.pop()
            snaps.append((step, state["model"]))
            del snaps[:-a.avg_last]
        gather_s = time.time() - ts
        size = sum(t_.numel() * t_.element_size() for t_ in state["model"].values()) + \
            sum(t_.numel() * t_.element_size() for d_ in state["moments"].values() for t_ in d_.values())
        to_out = final or not a.save_local or time.time() - writer["out_t"] > a.out_every_min * 60
        if to_out:
            writer["out_t"] = time.time()
        th = threading.Thread(target=_write, args=(state, size, tag, step, ts, gather_s, to_out), daemon=False)
        del state
        th.start()
        writer["thread"] = th
        mark("saved (writing in background)")
        if block:
            wait_writer("blocking save")
        return out / f"{tag}.pt" if to_out else Path(a.tmp_dir) / f"{tag}.pt"

    def promote_local(why: str):
        src, dst = Path(a.tmp_dir) / "latest.pt", out / "latest.pt"
        if not a.save_local or not src.exists():
            return
        if dst.exists() and peek_step(str(dst)) >= peek_step(str(src)):
            return
        tm = time.time()
        if dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))
        log({"event": "promoted", "why": why, "step": peek_step(str(dst)), "sec": round(time.time() - tm, 1)})

    def selfcheck(path: Path):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        live = J.to_torch_names(jax.device_get(params), jcfg)
        for n_ in ("tok_emb.weight", "blocks.0.attn.q.weight", "head.weight", "norm_f.weight"):
            if not torch.equal(torch.from_numpy(np.ascontiguousarray(live[n_])), ck["model"][n_]):
                raise SystemExit(f"SELFCHECK FAILED: {n_} differs after save/load")
        lm = torch.from_numpy(np.ascontiguousarray(J.to_torch_names(jax.device_get(m_), jcfg)["head.weight"])).to(torch.bfloat16)
        if not torch.equal(lm, ck["moments"]["m"]["head.weight"]) or int(ck["step"]) != step:
            raise SystemExit("SELFCHECK FAILED: moments/step differ after save/load")
        if list(ck["model"]) != names_t:
            raise SystemExit("SELFCHECK FAILED: key set/order differs")
        log({"event": "selfcheck_ok", "step": step, "msg": "checkpoint save + reload verified"})

    budget_s = a.time_budget_h * 3600 - a.save_reserve_min * 60
    t_last, t_save = time.time(), time.time()
    session_steps, steps_since = 0, 0
    acc, acc_n = None, 0
    BENCH_WARM = 3
    bench = {"host_s": 0.0}
    gate = {"config": {**speed, "batch": a.batch, "grad_accum": a.grad_accum, "resume": resume_path}, "steps": []}
    key0 = jax.random.PRNGKey(a.seed)
    gnorm = None
    try:
        while step < a.max_steps:
            t_body = time.time()
            lr = lr_at(step)
            batch = next_batch()
            key = jax.random.fold_in(key0, step)
            try:
                out_ = step_jit(params, m_, v_, count, batch, jnp.float32(lr), key)
            except Exception as e:  # noqa: BLE001
                # the splash kernel was only ever run in Pallas interpret mode on CPU: if Mosaic rejects it on this TPU
                # (a compile error, so the donated buffers are untouched), carry on with XLA attention - same maths
                # (tests_jax_v8.py) - and say so in the speed record, which the bench and gate files carry
                leaves = jax.tree_util.tree_leaves((params, m_, v_))
                if session_steps or opts.attn != "splash" or is_oom(e) or any(x_.is_deleted() for x_ in leaves):
                    raise
                traceback.print_exc()
                print("splash attention failed on this TPU -> XLA attention", flush=True)
                log({"event": "attn_fallback", "step": step, "msg": str(e)[:800]})
                opts = dataclasses.replace(opts, attn="xla")
                speed["attn"] = "xla (splash failed)"
                gate["config"]["attn"] = speed["attn"]
                step_jit, eval_fn = build(opts)
                out_ = step_jit(params, m_, v_, count, batch, jnp.float32(lr), key)
            params, m_, v_, count, gnorm, loss, parts, gsq = out_
            step += 1
            tokens_seen += tokens_per_step
            session_steps += 1
            steps_since += 1
            acc = parts if acc is None else jax.tree_util.tree_map(lambda x_, y_: x_ + y_, acc, parts)
            acc_n += 1
            mark(f"step {step}")
            if session_steps == 1:
                jax.block_until_ready(loss)
                log({"event": "early", "step": step, "session_step": 1, "compiles": compiles(), "mem": mem_info(),
                     "elapsed_s": round(time.time() - t0)})
            if a.bench_steps:
                if session_steps > BENCH_WARM:
                    bench["host_s"] += time.time() - t_body
                if session_steps == BENCH_WARM:
                    jax.block_until_ready(params)
                    bench.update(t0=time.time(), c0=compiles(), host_s=0.0)
                elif session_steps == BENCH_WARM + a.bench_steps:
                    jax.block_until_ready(params)
                    dt = time.time() - bench["t0"]
                    n_ = a.bench_steps
                    res = {"event": "bench", "ok": True, "tok_s": round(tokens_per_step * n_ / dt), "step_s": round(dt / n_, 3),
                           "host_s_per_step": round(bench["host_s"] / n_, 3), "device_s_per_step": None,
                           "compiles_in_timed_steps": compiles() - bench["c0"], "compiles": compiles(), "mem": mem_info(),
                           "batch": a.batch, "grad_accum": a.grad_accum, **speed, "elapsed_s": round(time.time() - t0)}
                    log(res)
                    if a.bench_json:
                        Path(a.bench_json).write_text(json.dumps(res), encoding="utf-8")
                    if a.gate_dump:
                        Path(a.gate_dump).write_text(json.dumps(gate), encoding="utf-8")
                    return 0
            if a.gate_dump and session_steps == 1:
                g_host = jax.device_get(gsq)
                per = {k: float(v) for k, v in g_host["top"].items()}
                for k, v in g_host["blocks"].items():
                    for i, x_ in enumerate(np.asarray(v)):
                        per[f"blocks.{i}.{k}"] = float(x_)
                gate["grad_sq"], gate["names"] = [per[n] for n in names_t], names_t
            in_timed = a.bench_steps and session_steps > BENCH_WARM
            if session_steps in (2, 3, 5, 10, 20, 50, 100, 200) and not in_timed:
                jax.block_until_ready(loss)
                log({"event": "early", "step": step, "session_step": session_steps, "compiles": compiles(),
                     "mem": mem_info(), "elapsed_s": round(time.time() - t0)})
            if (step % a.log_every == 0 or session_steps == 1) and not (a.bench_steps and not a.gate_dump):
                vals = {k: float(v) / acc_n for k, v in jax.device_get(acc).items()}   # host sync
                if os.environ.get("ZX_TEST_NAN_LR") == f"{a.lr:g}":
                    vals["ce"] = float("nan")
                dt = time.time() - t_last
                log({"step": step, "tokens_b": round(tokens_seen / 1e9, 4), "lr": lr, "gnorm": round(float(gnorm), 3),
                     **{k: round(v, 4) for k, v in vals.items()},
                     "tok_s": round(tokens_per_step * steps_since / max(dt, 1e-6)), "compiles": compiles()})
                if a.gate_dump:
                    gate["steps"].append({"step": step, "lr": lr, "gnorm": float(gnorm), **vals})
                t_last, acc, acc_n, steps_since = time.time(), None, 0, 0
                if not all(math.isfinite(v) for v in vals.values()):
                    log({"event": "nan", "step": step, "msg": "non-finite loss: stopping WITHOUT saving (last good checkpoint kept)"})
                    wait_writer("nan exit")
                    promote_local("nan exit")
                    return NAN_EXIT
            if a.selfcheck_step and session_steps == a.selfcheck_step and not a.bench_steps:
                selfcheck(save(block=True, final=False))
                t_save = t_last = time.time()
                steps_since = 0
            if step % a.eval_every == 0 and not a.bench_steps:
                te = time.time()
                ev = evaluate()
                eval_s[0] = time.time() - te
                m16 = float(np.mean([v[0] for v in ev.values()]))
                m2 = float(np.mean([v[2] for v in ev.values()]))
                best16, best2 = min(best16, m16), min(best2, m2)
                log({"event": "eval", "step": step, "mean_loss": round(m16, 4), "best": round(best16, 4),
                     "mean_loss_gpu2": round(m2, 4), "best_gpu2": round(best2, 4),
                     "bpb": {k: round(v[1], 3) for k, v in ev.items()}})
                t_last, steps_since = time.time(), 0
            if not a.bench_steps and time.time() - t_save > a.save_every_min * 60 and \
                    budget_s - (time.time() - t0) > a.save_reserve_min * 60:
                if save(final=False) is not None:
                    t_save = t_last = time.time()
                    steps_since = 0
            if time.time() - t0 > budget_s:
                log({"event": "time_budget", "step": step})
                break
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if a.bench_steps:
            res = {"event": "bench", "ok": False, "oom": is_oom(e), "msg": str(e)[:1500], "batch": a.batch,
                   "grad_accum": a.grad_accum, **speed, "session_steps": session_steps}
            log(res)
            if a.bench_json:
                Path(a.bench_json).write_text(json.dumps(res), encoding="utf-8")
            return OOM_EXIT if is_oom(e) else 1
        if is_oom(e):
            log({"event": "oom", "step": step, "session_steps": session_steps, "batch": a.batch, "msg": str(e)[:2000]})
            if session_steps > a.selfcheck_step:
                try:
                    save(block=True)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            wait_writer("exit")
            return OOM_EXIT
        if session_steps > a.selfcheck_step:
            try:
                save(block=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        wait_writer("exit")
        return 1
    if a.bench_steps:
        log({"event": "bench", "ok": False, "msg": f"stopped at step {step} before the timed steps finished"})
        return 1
    save(block=True)
    if a.avg_last and len(snaps) >= 2:
        try:
            average_tail()
        except Exception as e:  # noqa: BLE001  (latest.pt is already written: never fail the session here)
            traceback.print_exc()
            log({"event": "avg_failed", "msg": str(e)[:500]})
    log({"event": "done", "step": step, "tokens_seen": tokens_seen, "best": best2, "best16": best16,
         "hours": round((time.time() - t0) / 3600, 2)})
    return 0


def _torch_order(cfg) -> list[str]:
    """ZyrnexaModelV8.named_parameters() order (the torch trainer's checkpoint + gate-dump order)."""
    names = ["tok_emb.weight"]
    blk = ["norm1.weight", "attn.q.weight", "attn.kvp.weight", "attn.proj.weight"]
    if cfg.qk_norm:
        blk += ["attn.q_norm.weight", "attn.k_norm.weight"]
    blk += ["norm2.weight", "mlp.w_gate.weight", "mlp.w_up.weight", "mlp.w_down.weight"]
    for i in range(cfg.n_layers):
        names += [f"blocks.{i}.{k}" for k in blk]
    names += ["norm_f.weight", "head.weight"]
    for k in range(cfg.mtp_heads):
        names += [f"mtp.{k}.0.weight", f"mtp.{k}.1.weight"]
    return names


if __name__ == "__main__":
    sys.exit(main())
