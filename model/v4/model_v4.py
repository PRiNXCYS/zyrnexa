"""
ZYRNEXA V4 model - decoder-only transformer, randomly initialised.

Changes vs V3 (V3 files are untouched):
  * Pre-norm blocks + final LayerNorm (stable training).
  * Fused attention (F.scaled_dot_product_attention): faster on CPU, no stored
    mask buffer.
  * Optional document mask: tokens only attend to earlier tokens of the SAME
    document, fixing V3's cross-document attention leak.
  * Tied input/output embeddings (fewer parameters, usually better for small models).
  * Small init (std 0.02) and residual projections scaled by 1/sqrt(2*layers).
  * Generation with temperature, top-k, top-p and repetition penalty.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ZyrnexaConfigV4:
    vocab_size: int = 8000
    context_length: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "S": ZyrnexaConfigV4(d_model=128, n_layers=4, n_heads=4),
    "M": ZyrnexaConfigV4(d_model=256, n_layers=6, n_heads=8),
    "L": ZyrnexaConfigV4(d_model=384, n_layers=6, n_heads=6),
    "XL": ZyrnexaConfigV4(d_model=512, n_layers=8, n_heads=8),
}


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV4) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.is_residual = True
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        shape = (b, t, self.n_heads, c // self.n_heads)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        drop = self.dropout if self.training else 0.0
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop)
        return self.proj(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc = nn.Linear(cfg.d_model, cfg.ff_mult * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.ff_mult * cfg.d_model, cfg.d_model, bias=False)
        self.out.is_residual = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), attn_mask))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class ZyrnexaModelV4(nn.Module):
    def __init__(self, cfg: ZyrnexaConfigV4) -> None:
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = 0.02
            if getattr(module, "is_residual", False):
                std /= math.sqrt(2 * self.config.n_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def document_mask(doc_ids: torch.Tensor) -> torch.Tensor:
        """(B,T) document ids -> (B,1,T,T) bool mask: causal AND same document."""
        t = doc_ids.shape[1]
        causal = torch.ones(t, t, dtype=torch.bool, device=doc_ids.device).tril()
        same = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
        return (same & causal).unsqueeze(1)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                doc_ids: torch.Tensor | None = None):
        b, t = idx.shape
        if t > self.config.context_length:
            raise ValueError(f"sequence length {t} > context {self.config.context_length}")
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(t, device=idx.device))
        mask = self.document_mask(doc_ids) if doc_ids is not None else None
        for block in self.blocks:
            x = block(x, mask)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 100, temperature: float = 0.8,
                 top_k: int | None = 50, top_p: float | None = 0.95,
                 repetition_penalty: float = 1.1, eos_id: int | None = 3) -> torch.Tensor:
        self.eval()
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
