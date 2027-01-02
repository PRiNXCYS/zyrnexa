"""
bf16 agreement check (2027-01-02), CPU: does the JAX trainer in bf16 (as on the TPU) stay inside tools/v8_gate.py's
step-1 limits against the torch model in bf16 autocast, from the same checkpoint on the same batch?

tests_train_v8_jax.py proves the two are the same maths in float32. On the TPU both run in bf16, and bf16 rounds
differently in each program; if JAX put a cast where torch's autocast does not (or the other way), the gate would
fail it for that alone. This measures that gap next to the floor bf16 itself gives (each side vs its own float32).

  set PYTHONPATH=<dir with jax> & python training/v8/bf16_agree_jax.py [--out bf16_agree.json]
CPU eager bf16 is not the TPU's XLA bf16: a pass here is a good sign, not a proof; a gap here is a real bug to fix.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "tools"))
import torch  # noqa: E402
import tests_train_v8_jax as T  # noqa: E402
import v8_gate as G  # noqa: E402


def torch_dump(m, data, cfg, bf16: bool):
    if bf16:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            parts, gn, gsq = T.torch_step1(m, data, cfg, 64, 16, 2, 8, 77, 40, 0.5)
    else:
        parts, gn, gsq = T.torch_step1(m, data, cfg, 64, 16, 2, 8, 77, 40, 0.5)
    return {"config": {"trainer": f"torch {'bf16' if bf16 else 'fp32'}"},
            "steps": [{"step": 41, "lr": 0.0, "gnorm": gn, **parts}], "names": list(gsq), "grad_sq": list(gsq.values())}


def jax_dump(work: Path, data: Path, ck0: Path, fp32: bool):
    gd = work / f"gate_jax_{'fp32' if fp32 else 'bf16'}.json"
    args = ["--data-roots", str(data), "--tokenizer", str(T.TOK), "--preset", "tiny", "--ctx", "64", "--batch", "16",
            "--grad-accum", "2", "--draw", "8", "--val-windows", "8", "--warmup", "10", "--seed", "77",
            "--fim-rate", "0.5", "--attn", "xla", "--remat", "dots", "--loss-chunk", "16", "--prefetch", "2",
            "--out", str(work / gd.stem), "--resume", str(ck0), "--bench-steps", "2", "--gate-dump", str(gd)] + \
           (["--fp32"] if fp32 else [])
    rc, txt = T.run(args)
    if rc != 0 or not gd.exists():
        raise SystemExit(f"JAX run failed (exit {rc}):\n{txt[-3000:]}")
    g = json.loads(gd.read_text())
    s1 = dict(g["steps"][0], lr=0.0)
    return {"config": g.get("config"), "steps": [s1], "names": g["names"], "grad_sq": g["grad_sq"]}


def step1(base, cand):
    """the gate's step-1 checks only (these dumps hold one step): ce/mtp/z, gnorm, every tensor"""
    rep = G.compare(base, cand)
    keep = ("step1_ce_rel", "step1_mtp_rel", "step1_z_rel", "step1_gnorm_rel", "tensor_worst_rel", "tensor_worst",
            "norm_worst_rel", "norm_worst", "pass", "fails")
    return {k: rep.get(k) for k in keep}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bf16_agree.json")
    a = ap.parse_args()
    tok = T.ZyrnexaTokenizerV8.load(T.TOK)
    cfg = T.ZyrnexaConfigV8(**{**T.PRESETS["tiny"].to_dict(), "vocab_size": tok.vocab_size, "context_length": 64})
    work = Path(tempfile.mkdtemp(prefix="zxbf_", dir=os.environ.get("ZX_TEST_TMP") or None))
    try:
        data = work / "data"
        T.make_data(data, tok.vocab_size)
        ck0 = work / "start" / "latest.pt"
        ck0.parent.mkdir(parents=True)
        tm = T.make_ckpt(ck0, cfg)
        d = {"torch_fp32": torch_dump(tm, data, cfg, False), "torch_bf16": torch_dump(tm, data, cfg, True),
             "jax_fp32": jax_dump(work, data, ck0, True), "jax_bf16": jax_dump(work, data, ck0, False)}
        res = {"limits": {k: G.LIMITS[k] for k in ("step1_rel", "step1_z_rel", "gnorm_rel", "tensor_rel", "tensor_rel_norm")},
               "jax_fp32_vs_torch_fp32 (same maths)": step1(d["torch_fp32"], d["jax_fp32"]),
               "torch_bf16_vs_torch_fp32 (bf16 floor, torch)": step1(d["torch_fp32"], d["torch_bf16"]),
               "jax_bf16_vs_jax_fp32 (bf16 floor, jax)": step1(d["jax_fp32"], d["jax_bf16"]),
               "jax_bf16_vs_torch_bf16 (what the TPU gate sees)": step1(d["torch_bf16"], d["jax_bf16"])}
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        for k, v in res.items():
            if k != "limits":
                print(f"{k:50s} {'PASS' if v['pass'] else 'FAIL'} ce {v['step1_ce_rel']:.2e} z {v['step1_z_rel']:.2e} "
                      f"gnorm {v['step1_gnorm_rel']:.2e} tensor {v['tensor_worst_rel']:.2e} ({v['tensor_worst']}) "
                      f"norm {v['norm_worst_rel']:.2e} {v['fails']}", flush=True)
        ok = res["jax_bf16_vs_torch_bf16 (what the TPU gate sees)"]["pass"]
        print("BF16 AGREE", "PASS" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
