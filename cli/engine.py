"""ZYRNEXA inference engine for the terminal app: loads a checkpoint, streams text with a KV cache (CPU-friendly).

Modes:  complete(text)            plain continuation (base model)
        fill(prefix, suffix)      fill-in-the-middle, PSM order as in training: <P> A <S> C <M> -> B
        chat(messages)            <|user|> .. <|end|> <|assistant|> .. <|end|>  (needs a chat-tuned checkpoint)
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Callable, Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cli.config import MODELS, Sampling, Stats, Step  # noqa: E402,F401
from model.v5.model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5, apply_rope  # noqa: E402
from tokenizer.v6.tokenizer_v6 import ZyrnexaTokenizerV6  # noqa: E402

EOS, FIM_P, FIM_M, FIM_S = 3, 4, 5, 6
USER, ASSISTANT, END = 8, 9, 10
SPECIAL_MAX = 15  # ids 0..15 are special tokens

TOKENIZER = ROOT / "work/v6_prep_out/zyrnexa/tokenizer/v6/tokenizer_v6.json"


def block_ends(prefix: str) -> Callable[[str], int | None]:
    """If prefix ends with a header such as "def f():", a rule that finds where its block is over."""
    header = next((ln for ln in reversed(prefix.splitlines()) if ln.strip()), "")
    indent = len(header) - len(header.lstrip()) if header.rstrip().endswith(":") else None

    def find(text: str) -> int | None:
        if indent is None:
            return None
        pos = 0
        lines = text.split("\n")
        for k, ln in enumerate(lines[:-1]):  # only judge finished lines
            if k > 0 and ln.strip() and len(ln) - len(ln.lstrip()) <= indent:
                return pos
            pos += len(ln) + 1
        return None

    return find


class Engine:
    def __init__(self, checkpoint: str | Path, tokenizer: str | Path = TOKENIZER, threads: int | None = None,
                 on_step: Callable[[str, str], None] = lambda key, detail: None):
        """on_step(key, detail) is called as each loading step finishes (keys: cli.config.LOAD_STEPS)."""
        if threads:
            torch.set_num_threads(threads)
        on_step("engine", f"PyTorch {torch.__version__.split('+')[0]} · {torch.get_num_threads()} threads")
        path = Path(checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        ck = torch.load(path, map_location="cpu", weights_only=True)
        on_step("weights", f"{path.stat().st_size / 1e6:,.0f} MB")
        self.tok = ZyrnexaTokenizerV6.load(Path(tokenizer))
        on_step("vocab", f"{ck['config']['vocab_size']:,} pieces")
        want = ck.get("tokenizer_sha256")
        if want and hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest() != want:
            raise ValueError("tokenizer file does not match the one this checkpoint was trained with")
        on_step("match", "fingerprints agree" if want else "no fingerprint stored")
        self.cfg = ZyrnexaConfigV5(**{**ck["config"], "dropout": 0.0, "gradient_checkpointing": False})
        self.model = ZyrnexaModelV5(self.cfg)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.step = ck.get("step")
        self.name = path.parent.name
        self.params = self.model.num_parameters()
        self.ctx = self.cfg.context_length
        on_step("network", f"{self.params / 1e6:.0f}M parameters · {len(self.model.blocks)} layers")
        st = Stats()  # a few throwaway words, so the first real answer starts at full speed
        for _ in self.stream(self.tok.encode("def main():\n"), Sampling(temperature=0, max_new_tokens=8), stats=st):
            pass
        on_step("warm", f"{st.tok_per_s:.0f} tokens per second")

    # ---- model forward with a KV cache --------------------------------------------------------------
    @torch.no_grad()
    def _forward(self, ids: list[int], cache: list, pos: int) -> torch.Tensor:
        """Run `ids` (new tokens at positions pos..) through the model, extending `cache`. Returns last logits."""
        m = self.model
        x = m.tok_emb(torch.tensor([ids]))
        t = len(ids)
        cos, sin = m.rope_cos[pos:pos + t], m.rope_sin[pos:pos + t]
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = blk.norm1(x)
            q, k, v = a.qkv(h).split(h.shape[-1], dim=2)
            shape = (1, t, a.n_heads, a.head_dim)
            q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            if i < len(cache):
                k = torch.cat([cache[i][0], k], dim=2)
                v = torch.cat([cache[i][1], v], dim=2)
                cache[i] = (k, v)
            else:
                cache.append((k, v))
            if t > 1:
                if k.shape[2] != t:
                    raise ValueError("multi-token steps must start from an empty cache")
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v)
            x = x + a.proj(y.transpose(1, 2).reshape(1, t, -1))
            x = x + blk.mlp(blk.norm2(x))
        return m.head(m.norm_f(x[:, -1]))[0].float()

    @staticmethod
    def _pick(logits: torch.Tensor, seen: list[int], s: Sampling) -> int:
        if s.repetition_penalty != 1.0 and seen:
            prev = torch.tensor(sorted(set(seen)))
            vals = logits[prev]
            logits[prev] = torch.where(vals > 0, vals / s.repetition_penalty, vals * s.repetition_penalty)
        if s.temperature <= 0:
            return int(logits.argmax())
        logits = logits / s.temperature
        if s.top_k:
            kth = torch.topk(logits, min(s.top_k, logits.numel())).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits, -1)
        if s.top_p and s.top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cut = torch.cumsum(sp, -1) - sp > s.top_p
            sp[cut] = 0
            probs = torch.zeros_like(probs).scatter(0, si, sp)
            probs /= probs.sum()
        return int(torch.multinomial(probs, 1))

    def _word(self, token: int) -> str:
        return "<end>" if token <= SPECIAL_MAX else self.tok.decode([token])

    # ---- streaming generation -----------------------------------------------------------------------
    def stream(self, prompt: list[int], s: Sampling, stop_ids: set[int] | None = None,
               stop_text: Callable[[str], int | None] | None = None,
               stats: Stats | None = None) -> Iterator[str]:
        """Yield decoded text pieces. stop_ids end generation (not emitted); stop_text(text) may return an
        index to cut the text at and stop. Prompt is trimmed from the left to fit the context window."""
        stats = stats if stats is not None else Stats()
        stop_ids = (stop_ids or set()) | {EOS}
        max_new = max(1, min(s.max_new_tokens, self.ctx // 2))
        prompt = prompt[-(self.ctx - max_new):]
        stats.prompt_tokens = len(prompt)
        t0 = time.perf_counter()
        cache: list = []
        logits = self._forward(prompt, cache, 0)
        seen = list(prompt[-256:])
        out: list[int] = []
        shown = ""
        stats.stop = "length"
        for _ in range(max_new):
            probs = torch.softmax(logits, -1)
            best = torch.topk(probs, 5)
            nxt = self._pick(logits, seen, s)
            if nxt in stop_ids or nxt <= SPECIAL_MAX:
                stats.stop = "end"
                break
            out.append(nxt)
            seen.append(nxt)
            stats.new_tokens = len(out)
            text = self.tok.decode(out)
            stats.steps.append(Step(self._word(nxt), float(probs[nxt]), [
                (self._word(i), p) for i, p in zip(best.indices.tolist(), best.values.tolist())], len(text)))
            if stop_text:
                cut = stop_text(text)
                if cut is not None:
                    if cut > len(shown):
                        yield text[len(shown):cut]
                    stats.stop = "stop"
                    break
            ready = text[:text.rfind("\n") + 1] if stop_text else text  # stop rules judge whole lines
            if not ready.endswith("�") and len(ready) > len(shown):  # hold back half a UTF-8 char
                yield ready[len(shown):]
                shown = ready
            if len(prompt) + len(out) >= self.ctx:
                stats.stop = "context"
                break
            logits = self._forward([nxt], cache, len(prompt) + len(out) - 1)
        if stats.stop != "stop" and out:
            tail = self.tok.decode(out)
            if len(tail) > len(shown):
                yield tail[len(shown):]
        stats.seconds = time.perf_counter() - t0

    # ---- modes --------------------------------------------------------------------------------------
    def complete(self, text: str, s: Sampling, stats: Stats | None = None, written: str = "",
                 one_block: bool = False) -> Iterator[str]:
        """one_block: if text ends with a header such as "def f():", stop when that function is finished."""
        ids = self.tok.encode(text + written)
        if not one_block or not text.rstrip().endswith(":"):
            return self.stream(ids, s, stats=stats)
        block = block_ends(text)

        def stop(new: str) -> int | None:
            cut = block(written + new)
            return None if cut is None else max(0, cut - len(written))

        return self.stream(ids, s, stop_text=stop, stats=stats)

    def fill(self, prefix: str, suffix: str, s: Sampling, stats: Stats | None = None,
             written: str = "") -> Iterator[str]:
        """Fill-in-the-middle. Training had no end-of-middle token, so stop when the model starts
        repeating the suffix's first line, or after a blank-line gap. `written` is an earlier, unfinished answer to go on from."""
        ids = [FIM_P, *self.tok.encode(prefix), FIM_S, *self.tok.encode(suffix), FIM_M, *self.tok.encode(written)]
        anchor = next((ln.strip() for ln in suffix.splitlines() if ln.strip()), "")
        block = block_ends(prefix)

        def stop(text: str) -> int | None:
            cut = block(text)
            if cut is not None:
                return cut
            if anchor:
                i = text.find(anchor)
                if i >= 0:
                    return text.rfind("\n", 0, i) + 1 if "\n" in text[:i] else i
            j = text.find("\n\n\n")
            return j + 1 if j >= 0 else None

        def stop_new(text: str) -> int | None:
            cut = stop(written + text)
            return None if cut is None else max(0, cut - len(written))

        return self.stream(ids, s, stop_text=stop_new, stats=stats)

    def chat(self, messages: list[tuple[str, str]], s: Sampling, stats: Stats | None = None,
             written: str = "") -> Iterator[str]:
        """messages: [("user"|"assistant", text), ...] ending with a user turn."""
        ids: list[int] = []
        for role, text in messages:
            ids += [USER if role == "user" else ASSISTANT, *self.tok.encode(text), END]
        ids += [ASSISTANT, *self.tok.encode(written)]
        return self.stream(ids, s, stop_ids={END}, stats=stats)
