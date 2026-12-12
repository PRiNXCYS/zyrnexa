"""
ZYRNEXA V4 tokenizer - byte-level BPE, written from scratch.

Differences from V3:
  * Pre-tokenization: text is first split into chunks (words, numbers,
    punctuation runs, whitespace runs) with a regex; merges never cross chunk
    borders. This gives cleaner tokens (" return", " SELECT") and makes
    training fast because identical chunks are counted once.
  * Fast training: pair counts are updated incrementally and the best pair is
    chosen with a lazy max-heap, instead of recounting the whole corpus
    after every merge.
  * Balanced training sample: equal-ish budgets per domain, so Wikipedia
    (86% of the corpus) does not dominate the merges.

Token ids:
  0 PAD, 1 UNK, 2 BOS, 3 EOS, 4..259 = raw bytes 0..255, 260.. = merges.
Byte-level => any string round-trips exactly; UNK is never produced.

Usage (from C:\\AI\\ZYRNEXA):
  train:  .venv\\Scripts\\python.exe tokenizer\\v4\\tokenizer_v4.py train
  count:  .venv\\Scripts\\python.exe tokenizer\\v4\\tokenizer_v4.py count
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "v4" / "raw"
TOKENIZER_PATH = Path(__file__).resolve().parent / "tokenizer_v4.json"
COUNTS_PATH = PROJECT_ROOT / "data" / "v4" / "token_counts.json"

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
BYTE_OFFSET = 4
FIRST_MERGE_ID = BYTE_OFFSET + 256  # 260

# Contractions | letters/underscore (optional leading space) | 1-3 digits |
# punctuation run (+ trailing newlines) | newline runs | spaces not before a word | other spaces
PRETOKENIZE_PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[^\W\d]+"
    r"| ?\d{1,3}"
    r"| ?[^\s\w]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Training-sample budgets in characters per domain bucket.
SAMPLE_BUDGET = {
    "general": ({"simplewiki"}, 8_000_000),
    "python": ({"python_docs", "cpython_lib"}, 8_000_000),
    "sql": ({"postgres"}, 6_000_000),
    "networking": ({"rfc"}, 5_000_000),
    "security": ({"owasp", "v3_corpus"}, 4_000_000),
}


class ZyrnexaTokenizerV4:
    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 pattern: str = PRETOKENIZE_PATTERN) -> None:
        self.pattern = pattern
        self._regex = re.compile(pattern)
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._rebuild()

    # ---------------- internal tables ----------------
    def _rebuild(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.id_to_bytes: dict[int, bytes] = {i: bytes([i - BYTE_OFFSET])
                                              for i in range(BYTE_OFFSET, FIRST_MERGE_ID)}
        for i, (a, b) in enumerate(self.merges):
            self.id_to_bytes[FIRST_MERGE_ID + i] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self.merges)

    # ---------------- training ----------------
    def train(self, texts, vocab_size: int, min_frequency: int = 2, verbose: bool = True) -> None:
        if vocab_size <= FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be > {FIRST_MERGE_ID}")
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            chunk_counts.update(self._regex.findall(text))
        words = [[b + BYTE_OFFSET for b in chunk.encode("utf-8")] for chunk in chunk_counts]
        freqs = list(chunk_counts.values())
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

        merges: list[tuple[int, int]] = []
        target = vocab_size - FIRST_MERGE_ID
        t0 = time.perf_counter()
        while len(merges) < target and heap:
            neg, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -neg:
                continue  # stale heap entry
            if -neg < min_frequency:
                break
            new_id = FIRST_MERGE_ID + len(merges)
            merges.append(pair)
            changed: set[tuple[int, int]] = set()
            for wi in list(where.pop(pair, ())):
                word, f = words[wi], freqs[wi]
                if len(word) < 2:
                    continue
                for p in zip(word, word[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                merged, i = [], 0
                while i < len(word):
                    if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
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
            if verbose and len(merges) % 1000 == 0:
                print(f"   merges {len(merges):,}/{target:,} ({time.perf_counter()-t0:.0f}s)", flush=True)
        self.merges = merges
        self._rebuild()

    # ---------------- encode / decode ----------------
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = [b + BYTE_OFFSET for b in chunk.encode("utf-8")]
        while len(ids) >= 2:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, 1 << 30))
            rank = self.ranks.get(best)
            if rank is None:
                break
            new_id, merged, i = FIRST_MERGE_ID + rank, [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == best[0] and ids[i + 1] == best[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode() expects str")
        out = [SPECIAL_TOKENS["<BOS>"]] if add_bos else []
        for chunk in self._regex.findall(text):
            out.extend(self._encode_chunk(chunk))
        if add_eos:
            out.append(SPECIAL_TOKENS["<EOS>"])
        return out

    def decode(self, ids, skip_special: bool = True) -> str:
        parts = []
        for i in ids:
            if i < BYTE_OFFSET:
                if not skip_special:
                    parts.append(next(k for k, v in SPECIAL_TOKENS.items() if v == i).encode())
                continue
            b = self.id_to_bytes.get(int(i))
            if b is None:
                raise ValueError(f"token id {i} out of range (vocab {self.vocab_size})")
            parts.append(b)
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---------------- persistence ----------------
    def to_dict(self) -> dict:
        return {"version": "ZYRNEXA_V4_TOKENIZER", "type": "byte_level_bpe",
                "vocab_size": self.vocab_size, "special_tokens": SPECIAL_TOKENS,
                "byte_offset": BYTE_OFFSET, "pattern": self.pattern,
                "merges": [list(m) for m in self.merges]}

    def save(self, path: Path = TOKENIZER_PATH) -> str:
        data = json.dumps(self.to_dict(), separators=(",", ":"))
        Path(path).write_text(data, encoding="utf-8")
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: Path = TOKENIZER_PATH) -> "ZyrnexaTokenizerV4":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("version") != "ZYRNEXA_V4_TOKENIZER":
            raise ValueError(f"{path} is not a V4 tokenizer file")
        return cls(merges=[tuple(m) for m in d["merges"]], pattern=d["pattern"])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Corpus helpers
# --------------------------------------------------------------------------

def iter_docs(source: str):
    path = RAW_DIR / f"{source}.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def balanced_sample() -> tuple[list[str], dict]:
    """Deterministic per-domain sample. Large sources are strided so the sample spans the file."""
    texts, report = [], {}
    for bucket, (sources, budget) in SAMPLE_BUDGET.items():
        total = sum(json.load(open(RAW_DIR / "manifest_raw.json", encoding="utf-8"))
                    ["sources"][s]["characters"] for s in sources)
        stride = max(1, int(total // budget))
        used = 0
        for src in sorted(sources):
            for k, doc in enumerate(iter_docs(src)):
                if k % stride == 0 and used < budget:
                    texts.append(doc["text"])
                    used += len(doc["text"])
        report[bucket] = used
    return texts, report


def cmd_train(args) -> int:
    t0 = time.perf_counter()
    texts, report = balanced_sample()
    print("-> training sample (chars): " + ", ".join(f"{k} {v/1e6:.1f}M" for k, v in report.items()))
    tok = ZyrnexaTokenizerV4()
    tok.train(texts, vocab_size=args.vocab_size)
    digest = tok.save()
    print(f"-> saved {TOKENIZER_PATH} | vocab {tok.vocab_size} | merges {len(tok.merges)} | "
          f"sha256 {digest} | {time.perf_counter()-t0:.0f}s")
    return 0


def cmd_count(args) -> int:
    tok = ZyrnexaTokenizerV4.load()
    manifest = json.loads((RAW_DIR / "manifest_raw.json").read_text(encoding="utf-8"))
    result = {"tokenizer_sha256": file_sha256(TOKENIZER_PATH), "sources": {}}
    total_tokens = total_chars = 0
    for src in manifest["sources"]:
        t0 = time.perf_counter()
        tokens = chars = docs = 0
        for doc in iter_docs(src):
            tokens += len(tok.encode(doc["text"])) + 1  # +1 EOS document separator
            chars += len(doc["text"])
            docs += 1
        result["sources"][src] = {"documents": docs, "characters": chars, "tokens": tokens,
                                  "chars_per_token": round(chars / tokens, 3)}
        total_tokens += tokens
        total_chars += chars
        print(f"   {src:<12}{docs:>9,} docs {tokens/1e6:>9.2f}M tokens "
              f"{chars/tokens:>6.2f} chars/tok ({time.perf_counter()-t0:.0f}s)", flush=True)
    result["total_tokens"] = total_tokens
    result["total_characters"] = total_chars
    COUNTS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"-> TOTAL {total_tokens/1e6:.2f}M tokens ({total_chars/total_tokens:.2f} chars/tok) "
          f"saved {COUNTS_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ZYRNEXA V4 tokenizer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train", help="train on a balanced sample of data/v4/raw")
    p_train.add_argument("--vocab-size", type=int, default=8000)
    sub.add_parser("count", help="count tokens per source with the saved tokenizer")
    args = parser.parse_args()
    return cmd_train(args) if args.cmd == "train" else cmd_count(args)


if __name__ == "__main__":
    sys.exit(main())
