"""
Function-preserving depth growth for ZYRNEXA (V6 -> V7).

Each trained block i becomes two blocks: 2i is an exact copy, 2i+1 is a copy whose two residual output
projections (attn.proj, mlp.w_down) start at zero. A zero-output block adds nothing to the residual
stream, so the grown model computes EXACTLY the same function as the original at step 0; the new blocks
then learn their own job. Embeddings, final norm and the (tied) head are copied unchanged.

  python tools/grow_model.py --src checkpoints/v6_125m/best.pt --out checkpoints/v7_init/grown.pt
  python tools/grow_model.py --selftest
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "v5"))
from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5  # noqa: E402

ZERO_IN_COPY = ("attn.proj.weight", "mlp.w_down.weight")


def grow_state(state: dict, n_old: int) -> dict:
    out = {}
    for k, v in state.items():
        m = re.match(r"blocks\.(\d+)\.(.+)$", k)
        if not m:
            out[k] = v.clone()
            continue
        i, rest = int(m.group(1)), m.group(2)
        if i >= n_old:
            raise ValueError(f"unexpected block index {i}")
        out[f"blocks.{2 * i}.{rest}"] = v.clone()
        out[f"blocks.{2 * i + 1}.{rest}"] = torch.zeros_like(v) if rest in ZERO_IN_COPY else v.clone()
    return out


def grow_checkpoint(src: Path, out: Path) -> dict:
    ck = torch.load(src, map_location="cpu", weights_only=True)
    cfg = ZyrnexaConfigV5(**{**ck["config"], "gradient_checkpointing": False})
    new_cfg = replace(cfg, n_layers=cfg.n_layers * 2)
    state = grow_state(ck["model"], cfg.n_layers)
    model = ZyrnexaModelV5(new_cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if [m for m in missing if not m.startswith("head.")] or unexpected:
        raise SystemExit(f"grow failed: missing={missing[:4]} unexpected={unexpected[:4]}")
    n = sum(p.numel() for p in model.parameters())
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": "ZYRNEXA_V7_GROWN", "model": model.state_dict(), "config": new_cfg.to_dict(),
                "grown_from": str(src), "source_step": ck.get("step"), "tokenizer_sha256": ck.get("tokenizer_sha256")}, out)
    print(f"grown {cfg.n_layers} -> {new_cfg.n_layers} layers | {n / 1e6:.1f}M params | from step {ck.get('step')} -> {out}")
    return {"params": n, "cfg": new_cfg}


def selftest() -> None:
    torch.manual_seed(0)
    cfg = ZyrnexaConfigV5(vocab_size=500, context_length=64, d_model=64, n_layers=3, n_heads=4)
    small = ZyrnexaModelV5(cfg).eval()
    big = ZyrnexaModelV5(replace(cfg, n_layers=6)).eval()
    missing, unexpected = big.load_state_dict(grow_state(small.state_dict(), 3), strict=False)
    assert not [m for m in missing if not m.startswith("head.")] and not unexpected, (missing, unexpected)
    x = torch.randint(0, 500, (2, 40))
    with torch.no_grad():
        a, _ = small(x)
        b, _ = big(x)
    diff = (a - b).abs().max().item()
    print(f"[1] grown model == original at step 0: max |logit diff| = {diff:.2e}")
    assert diff < 1e-5, diff
    # the new blocks must start learning: after a few steps their zeroed projections become non-zero
    big.train()
    opt = torch.optim.AdamW(big.parameters(), lr=1e-3)
    for _ in range(3):
        _, loss = big(x, x)
        opt.zero_grad(); loss.mean().backward(); opt.step()
    moved = [big.blocks[j].attn.proj.weight.abs().sum().item() > 0 and big.blocks[j].mlp.w_down.weight.abs().sum().item() > 0
             for j in (1, 3, 5)]
    print(f"[2] new blocks learn after 3 steps: {moved}")
    assert all(moved)
    print("SELFTEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        grow_checkpoint(a.src, a.out)
