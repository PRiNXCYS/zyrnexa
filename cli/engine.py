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
from model.v5.model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5, apply_rope, precompute_rope_cis  # noqa: E402,F401
from tokenizer.v6.tokenizer_v6 import ZyrnexaTokenizerV6  # noqa: E402

EOS, FIM_P, FIM_M, FIM_S = 3, 4, 5, 6
USER, ASSISTANT, END = 8, 9, 10
SPECIAL_MAX = 15  # ids 0..15 are special tokens

TOKENIZER = ROOT / "work/v6_prep_out/zyrnexa/tokenizer/v6/tokenizer_v6.json"


class _no_random_start:
    """While building a model whose weights are loaded right after: skip the random first values."""

    def __enter__(self):
        mods = (torch.nn.Linear, torch.nn.Embedding)
        self.saved = [(m, m.reset_parameters) for m in mods] + [(ZyrnexaModelV5, ZyrnexaModelV5._init_weights)]
        for m in mods:
            m.reset_parameters = lambda self: None
        ZyrnexaModelV5._init_weights = lambda self, module: None

    def __exit__(self, *_):
        for m, f in self.saved:
            if m is ZyrnexaModelV5:
                m._init_weights = f
            else:
                m.reset_parameters = f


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
        with _no_random_start():  # building would fill 110M weights with random numbers (2+ s)
            self.model = ZyrnexaModelV5(self.cfg)  # that the trained ones overwrite straight away
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.step = ck.get("step")
        self.name = path.parent.name
        self.params = self.model.num_parameters()
        self.ctx = self.cfg.context_length
        self._prepare()
        on_step("network", f"{self.params / 1e6:.0f}M parameters · {len(self.model.blocks)} layers · {self.ctx:,} context")
        draft, self.DRAFT = self.DRAFT, 0  # a few throwaway words, so the first real answer starts at full speed
        try:
            for _ in self.stream(self.tok.encode("def main():\n"), Sampling(temperature=0, max_new_tokens=4)):
                pass  # the very first passes are slow (caches are cold); the speed is measured after them
            st = Stats()
            for _ in self.stream(self.tok.encode("def main():\n"), Sampling(temperature=0, max_new_tokens=12), stats=st):
                pass
        finally:
            self.DRAFT = draft
        on_step("warm", f"{st.tok_per_s:.0f} tokens per second")

    # ---- model forward with a KV cache --------------------------------------------------------------
    DRAFT = 6  # most tokens guessed ahead and checked in one pass (0 = off)
    PRECISION = torch.float32  # number format of the layers' weights
    HEAD = torch.float32       # and of the word-choice layer (bfloat16 is a little faster for one token, but
                               # guessed passes would then use other numbers and could change an answer)

    def _prepare(self, precision: torch.dtype | None = None, head: torch.dtype | None = None) -> None:
        """Fixed buffers for the KV cache, and the weights of every multiply in one list: gate and up
        joined into one matrix (one big multiply is faster than two), in the chosen number format.
        Reading the weights from memory is what limits the speed on a CPU, so smaller numbers help."""
        m = self.model
        self.precision = precision or self.PRECISION
        a = m.blocks[0].attn
        shape = (len(m.blocks), 1, a.n_heads, self.ctx, a.head_dim)
        self._k, self._v = torch.zeros(shape), torch.zeros(shape)
        cast = lambda w: w.detach().to(self.precision).contiguous()  # noqa: E731
        self._w = [(cast(b.attn.qkv.weight), cast(b.attn.proj.weight),
                    cast(torch.cat([b.mlp.w_gate.weight, b.mlp.w_up.weight])), cast(b.mlp.w_down.weight))
                   for b in m.blocks]
        self._head = m.head.weight.detach().to(head or self.HEAD).contiguous()
        self._hidden = m.blocks[0].mlp.w_gate.out_features
        self._norms = [(b.norm1.weight.detach(), b.norm2.weight.detach(), b.norm1.eps) for b in m.blocks]
        half = m.rope_cos[:, 0::2]  # the rotation pairs dims (0,1), (2,3), ...: one angle per pair
        self._cos, self._sin = half.contiguous(), m.rope_sin[:, 0::2].contiguous()
        self._hit = 0.5  # how often a guessed token has been right lately

    @staticmethod
    def _norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    @staticmethod
    def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """The same rotation as model_v5.apply_rope, done on the (even, odd) pairs directly."""
        pair = x.unflatten(-1, (-1, 2))
        a, b = pair[..., 0], pair[..., 1]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)

    def _lin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(w.dtype), w).float()

    @torch.inference_mode()
    def _forward(self, ids: list[int], pos: int, last_only: bool = False) -> torch.Tensor:
        """Run `ids` (the tokens at positions pos..) through the model, writing their keys and values
        into the cache. Returns the logits for every one of them (or only the last), shape (n, vocab)."""
        m = self.model
        x = m.tok_emb(torch.tensor([ids]))
        t, end = len(ids), pos + len(ids)
        cos, sin = self._cos[pos:end], self._sin[pos:end]
        mask = None if t == 1 or pos == 0 else torch.ones(t, end, dtype=torch.bool).tril(pos)
        heads, size = m.blocks[0].attn.n_heads, m.blocks[0].attn.head_dim
        for i in range(len(m.blocks)):
            w_qkv, w_proj, w_gu, w_down = self._w[i]
            n1, n2, eps = self._norms[i]
            qkv = self._lin(self._norm(x, n1, eps), w_qkv).view(1, t, 3, heads, size).permute(2, 0, 3, 1, 4)
            qk = self._rope(qkv[:2], cos, sin)  # q and k turned together
            q = qk[0]
            self._k[i, :, :, pos:end] = qk[1]
            self._v[i, :, :, pos:end] = qkv[2]
            keys, values = self._k[i, :, :, :end], self._v[i, :, :, :end]
            if t > 1 and pos == 0:
                y = F.scaled_dot_product_attention(q, keys, values, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            x = x + self._lin(y.transpose(1, 2).reshape(1, t, -1), w_proj)
            g, u = self._lin(self._norm(x, n2, eps), w_gu).split(self._hidden, dim=-1)
            x = x + self._lin(F.silu(g) * u, w_down)
        if last_only:
            x = x[:, -1:]
        return self._lin(m.norm_f(x), self._head)[0]

    @staticmethod
    def _choices(logits: torch.Tensor, seen: list[int], s: Sampling) -> tuple[torch.Tensor, torch.Tensor] | int:
        """What the settings allow next: the best token (temperature 0), or candidate ids and their chances."""
        logits = logits.clone()
        if s.repetition_penalty != 1.0 and seen:
            prev = torch.tensor(sorted(set(seen)))
            vals = logits[prev]
            logits[prev] = torch.where(vals > 0, vals / s.repetition_penalty, vals * s.repetition_penalty)
        if s.temperature <= 0:
            return int(logits.argmax())
        logits = logits / s.temperature
        if s.top_k:
            vals, ids = torch.topk(logits, min(s.top_k, logits.numel()))  # sorted, best first
        else:
            vals, ids = torch.sort(logits, descending=True)
        probs = torch.softmax(vals, -1)
        if s.top_p and s.top_p < 1.0:
            probs = probs.masked_fill(torch.cumsum(probs, -1) - probs > s.top_p, 0.0)
            probs /= probs.sum()
        return ids, probs

    @classmethod
    def _pick(cls, logits: torch.Tensor, seen: list[int], s: Sampling, guess: int | None = None) -> int:
        """Choose the next token. With a guess the result has exactly the same odds as without one:
        the guess is kept with its own chance, otherwise the pick is made among the other tokens."""
        got = cls._choices(logits, seen, s)
        if isinstance(got, int):
            return got
        ids, probs = got
        if guess is not None:
            hit = (ids == guess).nonzero()
            if len(hit):
                j = int(hit[0])
                if float(torch.rand(())) < float(probs[j]):
                    return guess
                probs = probs.clone()
                probs[j] = 0.0
                if float(probs.sum()) <= 0:
                    return guess
        return int(ids[int(torch.multinomial(probs, 1))])

    PASS_COST = 0.07  # a pass gets this much slower for each extra token in it (measured on a 4-core laptop)

    def _worth(self) -> int:
        """How many tokens to guess: the most expected tokens per second of pass, given how often
        guesses have been right. Often right -> guess far ahead; seldom -> one or none."""
        if not self.DRAFT:
            return 0
        best, gain, keep, chance = 0, 1.0, 1.0, 1.0
        for k in range(1, self.DRAFT + 1):
            chance *= self._hit
            keep += chance
            if keep / (1 + self.PASS_COST * k) > gain:
                best, gain = k, keep / (1 + self.PASS_COST * k)
        return best

    @staticmethod
    def _lookup(seq: list[int], room: int) -> list[int]:
        """Guess the next tokens: find the last few tokens earlier in the text and copy what followed.
        Code repeats itself a lot (names, brackets, whole lines), so these guesses are often right."""
        if room <= 0:
            return []
        for n in (4, 3, 2):
            if len(seq) <= n:
                continue
            key = seq[-n:]
            first = key[0]
            for i in range(len(seq) - n - 1, -1, -1):
                if seq[i] == first and seq[i:i + n] == key:
                    return seq[i + n:i + n + room]
        return []

    def _word(self, token: int) -> str:
        return "<end>" if token <= SPECIAL_MAX else self.tok.decode([token])

    # ---- streaming generation -----------------------------------------------------------------------
    def stream(self, prompt: list[int], s: Sampling, stop_ids: set[int] | None = None,
               stop_text: Callable[[str], int | None] | None = None,
               stats: Stats | None = None) -> Iterator[str]:
        """Yield decoded text pieces. stop_ids end generation (not emitted); stop_text(text) may return an
        index to cut the text at and stop. Prompt is trimmed from the left to fit the context window.

        Each pass through the model takes the last token plus up to DRAFT guessed ones (see _lookup).
        On a CPU that costs about the same as one token, and every guess the model agrees with is a
        token gained. The answer is the same as without guessing (exactly, at temperature 0)."""
        stats = stats if stats is not None else Stats()
        stop_ids = (stop_ids or set()) | {EOS}
        max_new = max(1, min(s.max_new_tokens, self.ctx // 2))
        prompt = prompt[-(self.ctx - max_new):]
        stats.prompt_tokens = len(prompt)
        t0 = time.perf_counter()
        if len(prompt) > 1:
            self._forward(prompt[:-1], 0, last_only=True)
        done = len(prompt) - 1  # tokens already in the cache; the last prompt token goes in with the first pass
        tail = prompt[-1]
        seq = list(prompt)  # everything so far, where guesses are looked up
        seen = list(prompt[-256:])
        out: list[int] = []
        shown = ""
        stats.stop = "length"
        finished = False
        while not finished:
            room = min(self._worth(), max_new - len(out) - 1, self.ctx - done - 2)
            guesses = self._lookup(seq, room) if self.DRAFT else []
            rows = self._forward([tail, *guesses], done)
            stats.passes += 1
            stats.guessed += len(guesses)
            took = 0
            for j in range(len(rows)):
                guess = guesses[j] if j < len(guesses) else None
                logits = rows[j]
                nxt = self._pick(logits, seen, s, guess)
                if guess is not None and nxt == guess:
                    took += 1
                if nxt in stop_ids or nxt <= SPECIAL_MAX:
                    stats.stop, finished = "end", True
                    break
                out.append(nxt)
                seen.append(nxt)
                seq.append(nxt)
                stats.new_tokens = len(out)
                text = self.tok.decode(out)
                probs = torch.softmax(logits, -1)
                best = torch.topk(probs, 5)
                stats.steps.append(Step(self._word(nxt), float(probs[nxt]), [
                    (self._word(i), p) for i, p in zip(best.indices.tolist(), best.values.tolist())], len(text)))
                if stop_text:
                    cut = stop_text(text)
                    if cut is not None:
                        if cut > len(shown):
                            yield text[len(shown):cut]
                        stats.stop, finished = "stop", True
                        break
                ready = text[:text.rfind("\n") + 1] if stop_text else text  # stop rules judge whole lines
                if not ready.endswith("\ufffd") and len(ready) > len(shown):  # hold back half a UTF-8 char
                    yield ready[len(shown):]
                    shown = ready
                if len(prompt) + len(out) >= self.ctx:
                    stats.stop, finished = "context", True
                    break
                if len(out) >= max_new:
                    finished = True
                    break
                if guess is None or nxt != guess:
                    break  # the rest of the guesses no longer follow
            stats.accepted += took
            if guesses:  # each guess looked at counts: right ones, and the first wrong one
                for right in [1.0] * took + ([0.0] if took < len(guesses) else []):
                    self._hit += 0.1 * (right - self._hit)
            else:  # not guessing: drift back up slowly, so a new kind of text gets tried again
                self._hit += 0.02 * (0.5 - self._hit)
            done += 1 + took  # the last token and the guesses that were right are now in the cache
            tail = out[-1] if out else tail
        if stats.stop != "stop" and out:
            tail_text = self.tok.decode(out)
            if len(tail_text) > len(shown):
                yield tail_text[len(shown):]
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
