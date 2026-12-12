"""KV-cache wrapper around ZyrnexaModelV5 for fast generation + ONNX export (browser chat).
Reuses the model's own weights/submodules; does not modify model/v5/model_v5.py.

KVModel(input_ids [1,T], past_len scalar int64, past [L,2,1,H,P,hd]) -> (logits_last [1,vocab], present [L,2,1,H,P+T,hd])
RoPE angles are computed from positions (past_len + arange(T)) so the graph needs no sliced buffer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "v5"))
from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5, apply_rope  # noqa: E402


def load_v5(ckpt_path: str) -> ZyrnexaModelV5:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = ZyrnexaModelV5(ZyrnexaConfigV5(**ck["config"]))
    m.load_state_dict(ck["model"])
    return m.float().eval()


def empty_past(m: ZyrnexaModelV5, dtype=torch.float32) -> torch.Tensor:
    c = m.config
    return torch.zeros(c.n_layers, 2, 1, c.n_heads, 0, c.d_model // c.n_heads, dtype=dtype)


class KVModel(nn.Module):
    def __init__(self, model: ZyrnexaModelV5) -> None:
        super().__init__()
        self.m = model
        c = model.config
        self.h, self.hd = c.n_heads, c.d_model // c.n_heads
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, self.hd, 2).float() / self.hd))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, input_ids: torch.Tensor, past_len: torch.Tensor, past: torch.Tensor):
        b, t = input_ids.shape
        x = self.m.tok_emb(input_ids)
        pos = (past_len + torch.arange(t, device=x.device)).float()
        freqs = torch.outer(pos, self.inv_freq)
        cos = torch.cos(freqs).repeat_interleave(2, dim=-1).to(x.dtype)
        sin = torch.sin(freqs).repeat_interleave(2, dim=-1).to(x.dtype)
        p = past.shape[4]
        q_pos = torch.arange(t, device=x.device) + p
        mask = torch.arange(p + t, device=x.device)[None, :] <= q_pos[:, None]   # [T, P+T]
        presents = []
        for i, blk in enumerate(self.m.blocks):
            h = blk.norm1(x)
            q, k, v = blk.attn.qkv(h).split(h.shape[-1], dim=2)
            q = q.view(b, t, self.h, self.hd).transpose(1, 2)
            k = k.view(b, t, self.h, self.hd).transpose(1, 2)
            v = v.view(b, t, self.h, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            k = torch.cat([past[i, 0].to(k.dtype), k], dim=2)
            v = torch.cat([past[i, 1].to(v.dtype), v], dim=2)
            presents.append(torch.stack([k, v]))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + blk.attn.proj(y.transpose(1, 2).reshape(b, t, -1))
            x = x + blk.mlp(blk.norm2(x))
        logits = self.m.head(self.m.norm_f(x[:, -1]))
        return logits, torch.stack(presents)


@torch.no_grad()
def kv_generate(kv: KVModel, ids: list[int], n: int) -> list[int]:
    past = empty_past(kv.m)
    logits, past = kv(torch.tensor([ids]), torch.tensor(0), past)
    out = []
    for _ in range(n):
        nxt = int(logits[0].argmax())
        out.append(nxt)
        logits, past = kv(torch.tensor([[nxt]]), torch.tensor(past.shape[4]), past)
    return out
