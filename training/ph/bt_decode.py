"""Batched greedy decoding with a KV cache, and teacher-forced scoring, for ZyrnexaModelV8 (the PH translator).

model.generate() re-runs the whole sequence for every new token and takes one sentence at a time; back-translating
hundreds of thousands of sentences needs a cache and big batches. Same maths as model.forward:
  * same weights and layers, called the same way (norms, QK-norm, RoPE, SwiGLU, final norm, head)
  * left padding, but every sentence keeps RoPE positions 0, 1, 2, ... (padding never shifts them)
  * pads are never attended to (a pad query sees only itself, so no row is empty and nothing turns NaN)
  * GQA without copying K/V: the query heads that share one K/V head are folded into the query axis
All-global attention only (the PH preset has window 0); with a window, sequences must fit inside it.
MTP heads are not used for decoding (the main head is the model's prediction).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from model_v8 import rotate_half


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """apply_rope with per-row positions: x (B, H, T, hd), cos/sin (B, T, hd)."""
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    return (x * cos + rotate_half(x) * sin).to(x.dtype)


class FastDecoder:
    def __init__(self, model, pad_id: int = 0) -> None:
        cfg = model.config
        self.model, self.cfg, self.pad_id = model, cfg, pad_id
        self.max_total = cfg.context_length if cfg.window <= 0 else min(cfg.context_length, cfg.window)
        self.compactions = 0

    # ------------------------------------------------------------------ one attention / block
    def _attn(self, blk, x, cos, sin, mask, cache, col: int):
        """x: (B, T, d) after norm1. cache: (k, v) tensors (B, kv, Tmax, hd) written at col..col+T, or None."""
        a = blk.attn
        b, t, _ = x.shape
        q = a.q(x).view(b, t, a.h, a.hd).transpose(1, 2)
        k, v = a.kvp(x).view(b, t, 2, a.kv, a.hd).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = _rope(a.q_norm(q), cos, sin), _rope(a.k_norm(k), cos, sin)
        q, k = q.to(v.dtype), k.to(v.dtype)
        if cache is not None:
            kc, vc = cache
            kc[:, :, col:col + t] = k
            vc[:, :, col:col + t] = v
            k, v = kc[:, :, :col + t], vc[:, :, :col + t]
        rep = a.h // a.kv
        # query head j*rep + r uses K/V head j (what repeat_interleave does in the model): fold r into the query axis
        qg = q.reshape(b, a.kv, rep * t, a.hd)
        mg = mask.repeat(1, 1, rep, 1) if rep > 1 else mask
        y = F.scaled_dot_product_attention(qg, k, v, attn_mask=mg)
        y = y.reshape(b, a.h, t, a.hd)
        return a.proj(y.transpose(1, 2).reshape(b, t, a.h * a.hd))

    def _layers(self, x, cos, sin, mask, caches, col: int):
        for i, blk in enumerate(self.model.blocks):
            x = x + self._attn(blk, blk.norm1(x), cos, sin, mask, caches[i] if caches is not None else None, col)
            x = x + blk.mlp(blk.norm2(x))
        return x

    def _rope_at(self, pos: torch.Tensor):
        m = self.model
        if int(pos.max()) >= m.rope_cos.size(0):
            raise ValueError("position beyond the model's RoPE table")
        return m.rope_cos[pos], m.rope_sin[pos]

    def _left_pad(self, seqs: list[list[int]]):
        dev = self.model.tok_emb.weight.device
        lens = torch.tensor([len(s) for s in seqs], device=dev)
        if int(lens.min()) < 1:
            raise ValueError("empty sequence")
        b, n = len(seqs), int(lens.max())
        ids = torch.full((b, n), self.pad_id, dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(s, dtype=torch.long, device=dev)
        start = n - lens                                                     # first real column of each row
        ar = torch.arange(n, device=dev)
        pos = (ar[None] - start[:, None]).clamp(min=0)
        valid = ar[None] >= start[:, None]                                   # (B, n) real tokens
        causal = ar[:, None] >= ar[None, :]
        mask = (causal[None] & valid[:, None, :]) | torch.eye(n, dtype=torch.bool, device=dev)[None]
        return ids, lens, start, pos, valid, mask[:, None]

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def generate(self, prompts: list[list[int]], max_new, eos_id: int):
        """Greedy decode every prompt until eos_id or its max_new (int or one per prompt).
        Returns one dict per prompt: tokens (without eos), logprob (sum over the scored tokens, eos included when
        reached), n (scored tokens), finished (eos reached)."""
        m = self.model
        was = m.training
        m.eval()
        try:
            b = len(prompts)
            limits = [int(max_new)] * b if isinstance(max_new, int) else [int(x) for x in max_new]
            if len(limits) != b or min(limits) < 1:
                raise ValueError("need one max_new >= 1 per prompt")
            ids, lens, start, pos, valid, mask = self._left_pad(prompts)
            dev, n = ids.device, ids.size(1)
            steps = max(limits)
            if n + steps > self.max_total:
                raise ValueError(f"prompt {n} + new {steps} tokens exceeds {self.max_total}")
            dt = m.tok_emb.weight.dtype
            a0 = m.blocks[0].attn
            caches = [(torch.zeros(b, a0.kv, n + steps, a0.hd, dtype=dt, device=dev),
                       torch.zeros(b, a0.kv, n + steps, a0.hd, dtype=dt, device=dev)) for _ in m.blocks]
            keyok = torch.ones(b, n + steps, dtype=torch.bool, device=dev)
            keyok[:, :n] = valid
            cos, sin = self._rope_at(pos)
            x = self._layers(m.tok_emb(ids), cos, sin, mask, caches, 0)
            logits = m.head(m.norm_f(x[:, -1]))
            rows = torch.arange(b, device=dev)                               # original index of each batch row
            out = [[] for _ in range(b)]
            lp_sum = [0.0] * b
            done = [False] * b
            finished = [False] * b
            for s in range(steps):
                lf = logits.float()
                nxt = lf.argmax(-1)
                lp = torch.log_softmax(lf, -1).gather(1, nxt[:, None])[:, 0]
                nl, ll, rl = nxt.tolist(), lp.tolist(), rows.tolist()
                live = []                                                    # batch rows still decoding
                for j, r in enumerate(rl):
                    if done[r]:                                              # finished earlier, not compacted yet
                        continue
                    lp_sum[r] += ll[j]
                    if nl[j] == eos_id:
                        done[r] = finished[r] = True
                        continue
                    out[r].append(nl[j])
                    if len(out[r]) >= limits[r]:
                        done[r] = True
                        continue
                    live.append(j)
                if not live:
                    break
                if len(live) <= len(rl) // 2:                                # compact: drop finished rows
                    kt = torch.tensor(live, device=dev)
                    caches = [(k.index_select(0, kt), v.index_select(0, kt)) for k, v in caches]
                    keyok, lens, rows, nxt = (keyok.index_select(0, kt), lens.index_select(0, kt),
                                              rows.index_select(0, kt), nxt.index_select(0, kt))
                    self.compactions += 1
                col = n + s
                cos, sin = self._rope_at((lens + s)[:, None])
                stepmask = keyok[:, None, None, :col + 1]
                x = self._layers(m.tok_emb(nxt[:, None]), cos, sin, stepmask, caches, col)
                logits = m.head(m.norm_f(x[:, -1]))
            return [{"tokens": out[i], "logprob": lp_sum[i], "n": len(out[i]) + (1 if finished[i] else 0),
                     "finished": finished[i]} for i in range(b)]
        finally:
            m.train(was)

    @torch.no_grad()
    def score(self, prompts: list[list[int]], answers: list[list[int]], head_chunk: int = 4096):
        """Teacher-forced: sum of log p(answer tokens | prompt, earlier answer tokens) and the answer length, per pair."""
        m = self.model
        was = m.training
        m.eval()
        try:
            seqs = [p + a for p, a in zip(prompts, answers)]
            if any(not a for a in answers):
                raise ValueError("empty answer")
            ids, lens, start, pos, valid, mask = self._left_pad(seqs)
            if ids.size(1) > self.max_total:
                raise ValueError(f"sequence {ids.size(1)} exceeds {self.max_total}")
            cos, sin = self._rope_at(pos)
            x = self._layers(m.tok_emb(ids), cos, sin, mask, None, 0)
            dev = ids.device
            ri, pi = [], []
            st = start.tolist()
            for r, (p, a) in enumerate(zip(prompts, answers)):
                first = st[r] + len(p)                                       # column of the first answer token
                ri.extend([r] * len(a))
                pi.extend(range(first, first + len(a)))
            ri_t = torch.tensor(ri, device=dev)
            pi_t = torch.tensor(pi, device=dev)
            sums = torch.zeros(len(seqs), dtype=torch.float64, device=dev)
            for c in range(0, len(ri), head_chunk):  # the head over all answer tokens at once can need GBs
                r_c, p_c = ri_t[c:c + head_chunk], pi_t[c:c + head_chunk]
                lf = m.head(m.norm_f(x[r_c, p_c - 1])).float()
                lp = torch.log_softmax(lf, -1).gather(1, ids[r_c, p_c][:, None])[:, 0]
                sums.index_add_(0, r_c, lp.double())
            return [{"logprob": float(sums[i]), "n": len(answers[i])} for i in range(len(seqs))]
        finally:
            m.train(was)
