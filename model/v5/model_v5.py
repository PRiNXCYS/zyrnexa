"""
ZYRNEXA V5 model - decoder-only transformer with modern architecture:
  * RoPE (Rotary Positional Embeddings) instead of learned absolute embeddings
  * RMSNorm instead of LayerNorm (faster, standard at scale)
  * SwiGLU activation in MLP (better empirical scaling)
  * Gradient checkpointing support for memory-efficient training
  * Configurable weight tying (tied by default)
  * Document masking: causal attention does not leak across documents
  * Presets for S, M, XL, 125M, 350M, and 1B
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


@dataclass
class ZyrnexaConfigV5:
    vocab_size: int = 16000
    context_length: int = 1024
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    ff_mult: float = 4.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    gradient_checkpointing: bool = False
    rope_theta: float = 10000.0

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "S": ZyrnexaConfigV5(vocab_size=8000, context_length=256, d_model=128, n_layers=4, n_heads=4),
    "M": ZyrnexaConfigV5(vocab_size=8000, context_length=256, d_model=256, n_layers=6, n_heads=8),
    "XL": ZyrnexaConfigV5(vocab_size=8000, context_length=512, d_model=512, n_layers=8, n_heads=8),
    "125M": ZyrnexaConfigV5(vocab_size=16000, context_length=1024, d_model=768, n_layers=12, n_heads=12),
    # V7: V6-125M grown to 24 layers (tools/grow_model.py), ~195M params with the 32k tokenizer
    "200M": ZyrnexaConfigV5(vocab_size=16000, context_length=1024, d_model=768, n_layers=24, n_heads=12),
    "350M": ZyrnexaConfigV5(vocab_size=16000, context_length=1024, d_model=1024, n_layers=24, n_heads=16),
    "1B": ZyrnexaConfigV5(vocab_size=32000, context_length=2048, d_model=2048, n_layers=20, n_heads=16, tie_embeddings=False),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope_cis(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin frequencies for Rotary Positional Embeddings."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
    cos = torch.cos(freqs).repeat_interleave(2, dim=-1)  # (max_seq_len, head_dim)
    sin = torch.sin(freqs).repeat_interleave(2, dim=-1)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply Rotary Positional Embedding to tensor x.
    x: (B, n_heads, T, head_dim)
    cos, sin: (T, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(1)  # (1, 1, T, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(1)
    return ((x * cos) + (rotate_half(x) * sin)).to(x.dtype)  # keep q/k in the same dtype as v (XLA autocast does not cast SDPA inputs)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV5) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.is_residual = True
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        shape = (b, t, self.n_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)  # (B, H, T, D)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)

        # Apply RoPE to query and key
        q = apply_rope(q, cos[:t], sin[:t])
        k = apply_rope(k, cos[:t], sin[:t])

        drop = self.dropout if self.training else 0.0
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop)
        return self.proj(y.transpose(1, 2).reshape(b, t, c))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV5) -> None:
        super().__init__()
        # Standard 2/3 scaling for SwiGLU to keep parameter count aligned with standard MLP
        hidden_dim = int(cfg.ff_mult * cfg.d_model * 2 / 3)
        # Round to multiple of 64 for optimal GPU tensor core performance
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.w_gate = nn.Linear(cfg.d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(cfg.d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, cfg.d_model, bias=False)
        self.w_down.is_residual = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV5) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), attn_mask, cos, sin))
        x = x + self.mlp(self.norm2(x))
        return x


class ZyrnexaModelV5(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV5) -> None:
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight

        # Precompute RoPE buffers for up to context_length * 2
        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = precompute_rope_cis(head_dim, cfg.context_length * 4, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = 0.02
            if getattr(module, "is_residual", False):
                std /= math.sqrt(2 * self.config.n_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_parameters(self, non_embedding_only: bool = False) -> int:
        if non_embedding_only:
            return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n and "head" not in n)
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def document_mask(doc_ids: torch.Tensor) -> torch.Tensor:
        """(B,T) document ids -> (B,1,T,T) bool mask: causal AND same document."""
        t = doc_ids.shape[1]
        causal = torch.ones(t, t, dtype=torch.bool, device=doc_ids.device).tril()
        same = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
        return (same & causal).unsqueeze(1)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                doc_ids: torch.Tensor | None = None,
                pos_offset: int = 0):
        b, t = idx.shape
        x = self.tok_emb(idx)

        # Slice RoPE buffer for current sequence
        if pos_offset + t > self.rope_cos.size(0):
            # Recompute on the fly if sequence exceeds precomputed length
            head_dim = self.config.d_model // self.config.n_heads
            cos, sin = precompute_rope_cis(head_dim, pos_offset + t + 1024, theta=self.config.rope_theta)
            self.rope_cos = cos.to(x.device)
            self.rope_sin = sin.to(x.device)

        cos = self.rope_cos[pos_offset:pos_offset + t]
        sin = self.rope_sin[pos_offset:pos_offset + t]

        mask = self.document_mask(doc_ids) if doc_ids is not None else None

        for block in self.blocks:
            if self.config.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, mask, cos, sin, use_reentrant=False)
            else:
                x = block(x, mask, cos, sin)

        logits = self.head(self.norm_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 100, temperature: float = 0.8,
                 top_k: int | None = 50, top_p: float | None = 0.95,
                 repetition_penalty: float = 1.1, eos_id: int | None = 3) -> torch.Tensor:
        # Restore the caller's mode afterwards. Leaving the model in eval mode
        # silently disabled gradient checkpointing (and dropout) for the rest of
        # V5 training after the first eval sample.
        was_training = self.training
        self.eval()
        try:
            return self._generate(idx, max_new_tokens, temperature, top_k, top_p, repetition_penalty, eos_id)
        finally:
            self.train(was_training)

    def _generate(self, idx, max_new_tokens, temperature, top_k, top_p, repetition_penalty, eos_id):
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.config.context_length:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                for row in range(idx.shape[0]):
                    prev = torch.unique(idx[row, -self.config.context_length:])
                    vals = logits[row, prev]
                    logits[row, prev] = torch.where(vals > 0, vals / repetition_penalty,
                                                    vals * repetition_penalty)
            if temperature <= 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p and top_p < 1.0:
                    sorted_logits, order = torch.sort(logits, descending=True)
                    cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cum - F.softmax(sorted_logits, dim=-1) > top_p
                    sorted_logits[remove] = float("-inf")
                    logits = torch.full_like(logits, float("-inf")).scatter(1, order, sorted_logits)
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        return idx
