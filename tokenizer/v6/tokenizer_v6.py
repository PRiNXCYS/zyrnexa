"""
ZYRNEXA V6 tokenizer - byte-level BPE written from scratch (extends V4).

New in V6 (PLAN_V6 P2):
  * 32k vocab, trained on a domain-balanced ~200M-char sample of data/v6/raw
    (code ~55%, security/networking ~18%, Q&A ~10%, prose ~17%).
  * Special tokens for fill-in-the-middle and chat roles.
  * Forced first merges for indentation: runs of 2/4/8/16 spaces and 2/4 tabs
    always become single tokens, so deep indentation stays cheap. The learned
    merges build on top of these (e.g. 7 spaces = 4+2+1 or a learned 7-run).

Token ids:
  0 <PAD> 1 <UNK> 2 <BOS> 3 <EOS>                 (same as V4)
  4 <|fim_prefix|> 5 <|fim_middle|> 6 <|fim_suffix|>
  7 <|system|> 8 <|user|> 9 <|assistant|> 10 <|end|>
  11..15 <|reserved_0..4|>
  16..271 raw bytes, 272.. merges
Special tokens are never produced from text by encode(); use their ids directly
(or encode_with_special for strings that contain them literally).

Usage (from C:\\AI\\ZYRNEXA):
  python tokenizer/v6/tokenizer_v6.py train [--vocab-size 32000] [--sample-chars 2e8]
  python tokenizer/v6/tokenizer_v6.py compare        bytes/token vs V4 on held-out docs
  python tokenizer/v6/tokenizer_v6.py selftest
Env ZX_DATA_DIR overrides the data root (default <project>/data/v6).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v6"))
RAW_DIR = DATA_DIR / "raw"
TOKENIZER_PATH = Path(os.environ.get("ZX_TOKENIZER", Path(__file__).resolve().parent / "tokenizer_v6.json"))

SPECIAL_TOKENS = {
    "<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3,
    "<|fim_prefix|>": 4, "<|fim_middle|>": 5, "<|fim_suffix|>": 6,
    "<|system|>": 7, "<|user|>": 8, "<|assistant|>": 9, "<|end|>": 10,
    **{f"<|reserved_{i}|>": 11 + i for i in range(5)},
}
ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}
BYTE_OFFSET = 16
FIRST_MERGE_ID = BYTE_OFFSET + 256  # 272
EOS_ID, FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX = 3, 4, 5, 6

# Same pre-tokenizer as V4 (proven on V4/V5), merges never cross chunk borders.
PRETOKENIZE_PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[^\W\d]+"
    r"| ?\d{1,3}"
    r"| ?[^\s\w]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_SP, _TAB = 32 + BYTE_OFFSET, 9 + BYTE_OFFSET
# forced merges, in order: ids they create are FIRST_MERGE_ID + index
FORCED_MERGES = [
    (_SP, _SP),                                   # 272 = 2 spaces
    (FIRST_MERGE_ID, FIRST_MERGE_ID),             # 273 = 4 spaces
    (FIRST_MERGE_ID + 1, FIRST_MERGE_ID + 1),     # 274 = 8 spaces
    (FIRST_MERGE_ID + 2, FIRST_MERGE_ID + 2),     # 275 = 16 spaces
    (_TAB, _TAB),                                 # 276 = 2 tabs
    (FIRST_MERGE_ID + 4, FIRST_MERGE_ID + 4),     # 277 = 4 tabs
]

# Training-sample budgets (fraction of --sample-chars) per bucket of sources.
SAMPLE_MIX = {
    "python": (["code_python"], 0.22),
    "js_ts": (["code_javascript", "code_typescript"], 0.12),
    "c_go": (["code_c", "code_go"], 0.10),
    "sql_shell": (["code_sql", "code_shell", "postgres"], 0.08),
    "code_docs": (["python_docs", "cpython_lib", "nodejs_docs"], 0.04),
    "qa": (["se_security", "se_unix", "se_serverfault", "se_dba"], 0.10),
    "security": (["nvd_cve", "mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma"], 0.12),
    "networking": (["rfc_all"], 0.05),
    "prose": (["enwiki", "simplewiki"], 0.17),
}


class ZyrnexaTokenizerV6:
    def __init__(self, merges: list[tuple[int, int]] | None = None, pattern: str = PRETOKENIZE_PATTERN) -> None:
        self.pattern = pattern
        self._regex = re.compile(pattern)
        self.merges: list[tuple[int, int]] = list(merges if merges is not None else FORCED_MERGES)
        self._rebuild()

    def _rebuild(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.id_to_bytes: dict[int, bytes] = {i: bytes([i - BYTE_OFFSET]) for i in range(BYTE_OFFSET, FIRST_MERGE_ID)}
        for i, (a, b) in enumerate(self.merges):
            self.id_to_bytes[FIRST_MERGE_ID + i] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self.merges)

    @staticmethod
    def _apply(word: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out, i = [], 0
        while i < len(word):
            if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return out

    # ---------------- training (V4 algorithm + forced merges) ----------------
    def train_from_counts(self, chunk_counts: Counter, vocab_size: int, min_frequency: int = 2,
                          verbose: bool = True) -> None:
        words = [[b + BYTE_OFFSET for b in c.encode("utf-8")] for c in chunk_counts]
        freqs = list(chunk_counts.values())
        merges = list(FORCED_MERGES)
        for k, pair in enumerate(merges):
            words = [self._apply(w, pair, FIRST_MERGE_ID + k) if len(w) > 1 else w for w in words]
        if verbose:
            print(f"   unique chunks: {len(words):,}", flush=True)
        pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[wi]
                where[pair].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        target = vocab_size - FIRST_MERGE_ID
        t0 = time.perf_counter()
        while len(merges) < target and heap:
            neg, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -neg or pair in self.ranks and pair in FORCED_MERGES:
                continue
            if -neg < min_frequency:
                break
            new_id = FIRST_MERGE_ID + len(merges)
            merges.append(pair)
            changed: set[tuple[int, int]] = set()
            for wi in list(where.pop(pair, ())):
                word, f = words[wi], freqs[wi]
                for p in zip(word, word[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                merged = self._apply(word, pair, new_id)
                words[wi] = merged
                for p in zip(merged, merged[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    changed.add(p)
            pair_counts.pop(pair, None)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                elif p in pair_counts:
                    del pair_counts[p]
            if verbose and len(merges) % 2000 == 0:
                print(f"   merges {len(merges):,}/{target:,} ({time.perf_counter()-t0:.0f}s)", flush=True)
        self.merges = merges
        self._rebuild()

    # ---------------- encode / decode ----------------
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = [b + BYTE_OFFSET for b in chunk.encode("utf-8")]
        ranks = self.ranks
        while len(ids) >= 2:
            best = min(zip(ids, ids[1:]), key=lambda p: ranks.get(p, 1 << 30))
            rank = ranks.get(best)
            if rank is None:
                break
            ids = self._apply(ids, best, FIRST_MERGE_ID + rank)
        if len(self._cache) < 1_000_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode() expects str")
        out = [SPECIAL_TOKENS["<BOS>"]] if add_bos else []
        for chunk in self._regex.findall(text):
            out.extend(self._encode_chunk(chunk))
        if add_eos:
            out.append(EOS_ID)
        return out

    _SPECIAL_RE = re.compile("(" + "|".join(re.escape(k) for k in SPECIAL_TOKENS) + ")")

    def encode_with_special(self, text: str) -> list[int]:
        """Like encode(), but literal special-token strings become their ids (chat/FIM templates)."""
        out: list[int] = []
        for part in self._SPECIAL_RE.split(text):
            if part in SPECIAL_TOKENS:
                out.append(SPECIAL_TOKENS[part])
            elif part:
                out.extend(self.encode(part))
        return out

    def decode(self, ids, skip_special: bool = True) -> str:
        parts = []
        for i in ids:
            i = int(i)
            if i < BYTE_OFFSET:
                if not skip_special and i in ID_TO_SPECIAL:
                    parts.append(ID_TO_SPECIAL[i].encode())
                continue
            b = self.id_to_bytes.get(i)
            if b is None:
                raise ValueError(f"token id {i} out of range (vocab {self.vocab_size})")
            parts.append(b)
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---------------- persistence ----------------
    def to_dict(self) -> dict:
        return {"version": "ZYRNEXA_V6_TOKENIZER", "type": "byte_level_bpe", "vocab_size": self.vocab_size,
                "special_tokens": SPECIAL_TOKENS, "byte_offset": BYTE_OFFSET, "pattern": self.pattern,
                "forced_merges": len(FORCED_MERGES), "merges": [list(m) for m in self.merges]}

    def save(self, path: Path = TOKENIZER_PATH) -> str:
        data = json.dumps(self.to_dict(), separators=(",", ":"))
        Path(path).write_text(data, encoding="utf-8")
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: Path = TOKENIZER_PATH) -> "ZyrnexaTokenizerV6":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("version") != "ZYRNEXA_V6_TOKENIZER":
            raise ValueError(f"{path} is not a V6 tokenizer file")
        return cls(merges=[tuple(m) for m in d["merges"]], pattern=d["pattern"])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Corpus sampling
# --------------------------------------------------------------------------
def iter_source(source: str):
    for part in sorted((RAW_DIR / source).rglob("part-*.jsonl.gz")):
        with gzip.open(part, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def source_chars(source: str) -> int:
    done = RAW_DIR / source / "_done.json"
    return json.loads(done.read_text())["characters"] if done.exists() else 0


def sample_texts(total_chars: float, heldout: bool = False):
    """Deterministic strided sample per bucket. heldout=True takes the docs right after
    each sampled doc instead (disjoint from the training sample)."""
    report = {}
    for bucket, (sources, frac) in SAMPLE_MIX.items():
        budget = total_chars * frac
        avail = {s: source_chars(s) for s in sources}
        have = sum(avail.values())
        if not have:
            print(f"   WARNING: bucket {bucket} has no data", flush=True)
            continue
        used = 0
        for s in sources:
            if not avail[s]:
                continue
            share = budget * avail[s] / have
            stride = max(2, int(avail[s] // max(share, 1)))
            took = 0
            for k, text in enumerate(iter_source(s)):
                if k % stride == (1 if heldout else 0):
                    yield bucket, text
                    took += len(text)
                    if took >= share:
                        break
            used += took
        report[bucket] = used
    print("   sample: " + ", ".join(f"{k} {v/1e6:.1f}M" for k, v in report.items()), flush=True)


def cmd_train(a) -> int:
    t0 = time.perf_counter()
    tok = ZyrnexaTokenizerV6()
    counts: Counter = Counter()
    n = 0
    for _, text in sample_texts(a.sample_chars):
        counts.update(tok._regex.findall(text))
        n += len(text)
    print(f"-> counted {n/1e6:.0f}M chars in {time.perf_counter()-t0:.0f}s", flush=True)
    tok.train_from_counts(counts, a.vocab_size, min_frequency=2)
    out = Path(a.out) if a.out else TOKENIZER_PATH
    digest = tok.save(out)
    print(f"-> saved {out} | vocab {tok.vocab_size} | sha256 {digest} | {time.perf_counter()-t0:.0f}s")
    return 0


def cmd_compare(a) -> int:
    sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))
    from tokenizer_v4 import ZyrnexaTokenizerV4
    toks = {"v4": ZyrnexaTokenizerV4.load(), "v6": ZyrnexaTokenizerV6.load(Path(a.tok) if a.tok else TOKENIZER_PATH)}
    per: dict[str, list[str]] = defaultdict(list)
    sizes: dict[str, int] = defaultdict(int)
    for bucket, text in sample_texts(a.chars * len(SAMPLE_MIX), heldout=True):
        if sizes[bucket] < a.chars:
            per[bucket].append(text)
            sizes[bucket] += len(text)
    result = {}
    for bucket, texts in per.items():
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        row = {name: round(nbytes / sum(len(t.encode(x)) for x in texts), 3) for name, t in toks.items()}
        result[bucket] = row
        print(f"   {bucket:<11} bytes/token  v4 {row['v4']:.3f}  v6 {row['v6']:.3f}  "
              f"({'v6 better' if row['v6'] > row['v4'] else 'v4 better'})", flush=True)
    out = DATA_DIR / "tokenizer_compare_v6.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"-> {out}")
    return 0


def cmd_selftest(a) -> int:
    tok = ZyrnexaTokenizerV6()
    sample = Counter({"hello": 50, " world": 40, "    ": 30, "        ": 20, "def": 25, "\t\t": 10})
    tok.train_from_counts(sample, FIRST_MERGE_ID + 40, verbose=False)
    ok = True
    for s in ["hello world", "def f():\n        return 1\n", "\t\tx", "héllo ✓ 你好", "a <|user|> b", ""]:
        ids = tok.encode(s)
        ok &= tok.decode(ids) == s
        ok &= all(i >= BYTE_OFFSET for i in ids)  # specials never from text
    ok &= tok.encode("        ") == [FIRST_MERGE_ID + 2]  # 8 spaces = one token
    ok &= tok.encode("                ") == [FIRST_MERGE_ID + 3]
    ok &= tok.encode("\t\t\t\t") == [FIRST_MERGE_ID + 5]
    ok &= tok.encode_with_special("<|fim_prefix|>ab<|fim_suffix|>") == [4] + tok.encode("ab") + [6]
    ok &= tok.decode([4, *tok.encode("x")], skip_special=False) == "<|fim_prefix|>x"
    p = Path(os.environ.get("TEMP", "/tmp")) / "zx_tok_v6_selftest.json"
    tok.save(p)
    ok &= ZyrnexaTokenizerV6.load(p).merges == tok.merges
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="ZYRNEXA V6 tokenizer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--vocab-size", type=int, default=32000)
    t.add_argument("--sample-chars", type=float, default=2e8)
    t.add_argument("--out", default="")
    c = sub.add_parser("compare")
    c.add_argument("--chars", type=float, default=2e6, help="held-out chars per bucket")
    c.add_argument("--tok", default="")
    sub.add_parser("selftest")
    a = ap.parse_args()
    return {"train": cmd_train, "compare": cmd_compare, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
