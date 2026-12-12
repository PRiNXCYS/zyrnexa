"""
ZYRNEXA V8 model (docs/PLAN_V8.md section 5). Builds on V5 (RoPE, RMSNorm, SwiGLU, document masking) and adds:
  * GQA: n_heads query heads share n_kv_heads key/value heads (4x smaller KV cache for 32k context)
  * QK-norm: RMSNorm on q and k per head before RoPE (stability for long, large runs)
  * Sliding-window + global attention mix: every `global_every`-th layer sees the whole context,
    the others only the last `window` tokens (cheap long context)
  * Multi-token prediction (MTP): extra heads predict tokens t+2 .. t+1+mtp_heads (richer signal; draft heads)
  * z-loss on the main logits (stops logit blow-ups)
All masks are static-shape boolean tensors (TPU/XLA friendly); q/k/v always share one dtype (V7 lesson).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


@dataclass
class ZyrnexaConfigV8:
    vocab_size: int = 128000        # V8 tokenizer: tokenizer_v8_128k_g3.json (128k, up-to-3-digit numbers)
    context_length: int = 2048
    d_model: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    ff_hidden: int = 5120
    dropout: float = 0.0
    tie_embeddings: bool = False
    gradient_checkpointing: bool = False
    rope_theta: float = 500000.0
    qk_norm: bool = True
    window: int = 1024            # sliding-window size for local layers (<= 0 disables: all global)
    global_every: int = 4         # layers with (i + 1) % global_every == 0 are global
    mtp_heads: int = 2            # extra future-token heads (0 disables)
    mtp_weight: float = 0.3       # weight of the mean MTP loss
    z_loss: float = 1e-4

    def to_dict(self) -> dict:
        return asdict(self)

    def is_global(self, layer: int) -> bool:
        return self.window <= 0 or (layer + 1) % self.global_every == 0


PRESETS = {
    "tiny": ZyrnexaConfigV8(vocab_size=512, context_length=64, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2,
                            ff_hidden=128, window=16, global_every=2),
    "1B": ZyrnexaConfigV8(),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x * norm * self.weight.to(x.dtype)


def precompute_rope_cis(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    return torch.cos(freqs).repeat_interleave(2, dim=-1), torch.sin(freqs).repeat_interleave(2, dim=-1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return (x * cos + rotate_half(x) * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV8) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads or cfg.n_heads % cfg.n_kv_heads:
            raise ValueError("d_model % n_heads and n_heads % n_kv_heads must be 0")
        self.h, self.kv = cfg.n_heads, cfg.n_kv_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.q = nn.Linear(cfg.d_model, self.h * self.hd, bias=False)
        self.kvp = nn.Linear(cfg.d_model, 2 * self.kv * self.hd, bias=False)
        self.proj = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)
        self.proj.is_residual = True
        self.q_norm = RMSNorm(self.hd) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.hd) if cfg.qk_norm else nn.Identity()
        self.dropout = cfg.dropout

    def forward(self, x, mask, cos, sin):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k, v = self.kvp(x).view(b, t, 2, self.kv, self.hd).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        rep = self.h // self.kv
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        q, k, v = q.to(v.dtype), k.to(v.dtype), v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(b, t, self.h * self.hd))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV8) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ff_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ff_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ff_hidden, cfg.d_model, bias=False)
        self.w_down.is_residual = True

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV8, layer: int) -> None:
        super().__init__()
        self.is_global = cfg.is_global(layer)
        self.norm1, self.attn = RMSNorm(cfg.d_model), Attention(cfg)
        self.norm2, self.mlp = RMSNorm(cfg.d_model), SwiGLU(cfg)

    def forward(self, x, mask, cos, sin):
        x = x + self.attn(self.norm1(x), mask, cos, sin)
        return x + self.mlp(self.norm2(x))


class ZyrnexaModelV8(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV8) -> None:
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        # MTP: one small residual adapter + norm per extra offset, sharing the main output head
        self.mtp = nn.ModuleList([nn.Sequential(RMSNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model, bias=False))
                                  for _ in range(cfg.mtp_heads)])
        cos, sin = precompute_rope_cis(cfg.d_model // cfg.n_heads, cfg.context_length * 4, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        for m in self.mtp:  # start MTP adapters at zero so they cannot disturb the main path early on
            nn.init.zeros_(m[1].weight)
        self.last_losses: dict[str, float] = {}

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = 0.02 / (math.sqrt(2 * self.config.n_layers) if getattr(module, "is_residual", False) else 1.0)
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def num_parameters(self, non_embedding_only: bool = False) -> int:
        ps = [p for n, p in self.named_parameters() if not non_embedding_only or not n.startswith(("tok_emb", "head"))]
        return sum(p.numel() for p in ps)

    def masks(self, t: int, device, doc_ids: torch.Tensor | None):
        """(local, global) boolean masks (1|B, 1, T, T): causal [& window] [& same document]."""
        i = torch.arange(t, device=device)
        causal = i[:, None] >= i[None, :]
        local = causal & ((i[:, None] - i[None, :]) < self.config.window) if self.config.window > 0 else causal
        if doc_ids is not None:
            same = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
            return local[None, None] & same, causal[None, None] & same
        return local[None, None], causal[None, None]

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, doc_ids: torch.Tensor | None = None,
                pos_offset: int = 0):
        b, t = idx.shape
        x = self.tok_emb(idx)
        if pos_offset + t > self.rope_cos.size(0):
            cos, sin = precompute_rope_cis(self.config.d_model // self.config.n_heads, pos_offset + t + 1024,
                                           self.config.rope_theta)
            self.rope_cos, self.rope_sin = cos.to(x.device), sin.to(x.device)
        cos, sin = self.rope_cos[pos_offset:pos_offset + t], self.rope_sin[pos_offset:pos_offset + t]
        local, glob = self.masks(t, idx.device, doc_ids)
        for block in self.blocks:
            m = glob if block.is_global else local
            if self.config.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, m, cos, sin, use_reentrant=False)
            else:
                x = block(x, m, cos, sin)
        h = self.norm_f(x)
        logits = self.head(h)
        if targets is None:
            return logits, None
        v = logits.size(-1)
        ce = F.cross_entropy(logits.float().view(-1, v), targets.view(-1), ignore_index=-100)
        loss = ce
        losses = {"ce": ce.detach()}
        if self.config.z_loss > 0:
            valid = (targets.view(-1) != -100).to(logits.dtype)
            lse = torch.logsumexp(logits.float().view(-1, v), dim=-1)
            z = (lse.pow(2) * valid).sum() / valid.sum().clamp(min=1)
            loss = loss + self.config.z_loss * z
            losses["z"] = z.detach()
        if self.mtp and self.config.mtp_weight > 0:
            mtp_total = 0.0
            for k, adapter in enumerate(self.mtp, start=1):  # head k predicts the token k steps after the main target
                hk = self.norm_f(x[:, :-k] + adapter(x[:, :-k]))
                lk = self.head(hk).float()
                tk = targets[:, k:]
                mtp_total = mtp_total + F.cross_entropy(lk.reshape(-1, v), tk.reshape(-1), ignore_index=-100)
            mtp = mtp_total / len(self.mtp)
            loss = loss + self.config.mtp_weight * mtp
            losses["mtp"] = mtp.detach()
        self.last_losses = losses
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 100, temperature: float = 0.8,
                 top_k: int | None = 50, eos_id: int | None = 3) -> torch.Tensor:
        was = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -self.config.context_length:])
                logits = logits[:, -1].float()
                if temperature <= 0:
                    nxt = logits.argmax(-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k:
                        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                        logits = logits.masked_fill(logits < kth, float("-inf"))
                    nxt = torch.multinomial(F.softmax(logits, -1), 1)
                idx = torch.cat([idx, nxt], 1)
                if eos_id is not None and bool((nxt == eos_id).all()):
                    break
            return idx
        finally:
            self.train(was)
