"""
ZYRNEXA V8 tokenizer - byte-level BPE written from scratch (generated from V6 by make_tokenizer_v8.py).

New in V8 (docs/PLAN_V8.md section 5):
  * 64k vocab trained on the merged V6 + V7 + V7b + V8 raw corpora (ZX_RAW_DIRS), wider sample mix.
  * Numbers are split into SINGLE DIGITS (V6 grouped up to 3) -> better arithmetic for AFTERMATH physics/maths.
  * Special tokens for tools, memory and diffs; ids 0..63 are reserved for specials (byte tokens start at 64).
Kept from V6:
  * 32k vocab, trained on a domain-balanced ~200M-char sample of data/v6/raw
    (code ~55%, security/networking ~18%, Q&A ~10%, prose ~17%).
  * Special tokens for fill-in-the-middle and chat roles.
  * Forced first merges for indentation: runs of 2/4/8/16 spaces and 2/4 tabs
    always become single tokens, so deep indentation stays cheap. The learned
    merges build on top of these (e.g. 7 spaces = 4+2+1 or a learned 7-run).

Token ids:
  0 <PAD> 1 <UNK> 2 <BOS> 3 <EOS>                 (same as V4/V6)
  4 <|fim_prefix|> 5 <|fim_middle|> 6 <|fim_suffix|>
  7 <|system|> 8 <|user|> 9 <|assistant|> 10 <|end|>   (same ids as V6 chat format)
  11 <|tool_call|> 12 <|tool_result|> 13 <|memory|> 14 <|diff|> 15 <|file|>
  16..63 <|reserved_0..47|>
  64..319 raw bytes, 320.. merges
Special tokens are never produced from text by encode(); use their ids directly
(or encode_with_special for strings that contain them literally).

Usage (from C:\\AI\\ZYRNEXA):
  python tokenizer/v8/tokenizer_v8.py train [--vocab-size 64000] [--sample-chars 6e8]
  python tokenizer/v8/tokenizer_v8.py compare --v6 PATH   bytes/token vs V6 on held-out docs
  python tokenizer/v8/tokenizer_v8.py selftest
Env ZX_RAW_DIRS = comma list of raw corpus dirs (default <project>/data/{v6,v7,v7b,v8}/raw).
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
DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v8"))
RAW_DIRS = [Path(p) for p in (os.environ.get("ZX_RAW_DIRS") or ",".join(
    str(PROJECT_ROOT / "data" / v / "raw") for v in ("v6", "v7", "v7b", "v8"))).split(",") if p]
TOKENIZER_PATH = Path(os.environ.get("ZX_TOKENIZER", Path(__file__).resolve().parent / "tokenizer_v8.json"))

SPECIAL_TOKENS = {
    "<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3,
    "<|fim_prefix|>": 4, "<|fim_middle|>": 5, "<|fim_suffix|>": 6,
    "<|system|>": 7, "<|user|>": 8, "<|assistant|>": 9, "<|end|>": 10,
    "<|tool_call|>": 11, "<|tool_result|>": 12, "<|memory|>": 13, "<|diff|>": 14, "<|file|>": 15,
    **{f"<|reserved_{i}|>": 16 + i for i in range(48)},
}
ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}
BYTE_OFFSET = 64
FIRST_MERGE_ID = BYTE_OFFSET + 256  # 320
EOS_ID, FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX = 3, 4, 5, 6

# V4/V6 pre-tokenizer with ONE change: digits are single chunks (V6 had " ?\d{1,3}").
# Merges never cross chunk borders, so no token can ever contain two digits.
PRETOKENIZE_PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[^\W\d]+"
    r"|\d"
    r"| ?[^\s\w]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

DIGIT_PATTERNS = {
    "single": PRETOKENIZE_PATTERN,
    "group3": PRETOKENIZE_PATTERN.replace(r"|\d", r"| ?\d{1,3}", 1),
}

_SP, _TAB = 32 + BYTE_OFFSET, 9 + BYTE_OFFSET
# forced merges, in order: ids they create are FIRST_MERGE_ID + index
FORCED_MERGES = [
    (_SP, _SP),                                   # 320 = 2 spaces
    (FIRST_MERGE_ID, FIRST_MERGE_ID),             # 321 = 4 spaces
    (FIRST_MERGE_ID + 1, FIRST_MERGE_ID + 1),     # 322 = 8 spaces
    (FIRST_MERGE_ID + 2, FIRST_MERGE_ID + 2),     # 323 = 16 spaces
    (_TAB, _TAB),                                 # 324 = 2 tabs
    (FIRST_MERGE_ID + 4, FIRST_MERGE_ID + 4),     # 325 = 4 tabs
]

# Training-sample budgets (fraction of --sample-chars) per bucket of sources.
SAMPLE_MIX = {   # V8: roughly the PLAN_V8 4b pretraining mix, so common words of every domain get tokens
    "python": (["code_python", "jupyter"], 0.12),
    "js_ts": (["code_javascript", "code_typescript", "code_html", "code_css"], 0.08),
    "c_family": (["code_c", "code_cpp", "code_c-sharp", "code_java", "code_go", "code_rust"], 0.10),
    "other_code": (["code_php", "code_kotlin", "code_swift", "code_dart", "code_r", "code_sql", "code_shell",
                    "code_powershell", "postgres"], 0.05),
    "commits": (["commits_python", "commits_javascript", "commits_typescript", "commits_java", "commits_go",
                 "commits_rust", "commits_c", "commits_cpp"], 0.05),
    "docs": (["python_docs", "cpython_lib", "nodejs_docs", "docs_mdn", "docs_rust_book", "docs_go", "docs_kotlin",
              "docs_react", "docs_supabase"], 0.06),
    "qa": (["se_security", "se_unix", "se_serverfault", "se_dba", "se_askubuntu", "se_superuser", "se_codereview",
            "se_softwareengineering", "se_physics", "se_chemistry", "se_math", "se_electronics"], 0.08),
    "security": (["nvd_cve", "mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma", "ghsa",
                  "cisa_kev", "codeql", "nuclei"], 0.08),
    "networking": (["rfc_all"], 0.03),
    "web_edu": (["fineweb_edu_0", "fineweb_edu_1", "fineweb_edu_2", "fineweb_edu_3"], 0.15),
    "science_math": (["pes2o", "openstax", "openwebmath"], 0.10),
    "prose": (["enwiki", "simplewiki"], 0.10),
}


class ZyrnexaTokenizerV8:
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
        return {"version": "ZYRNEXA_V8_TOKENIZER", "type": "byte_level_bpe", "vocab_size": self.vocab_size,
                "special_tokens": SPECIAL_TOKENS, "byte_offset": BYTE_OFFSET, "pattern": self.pattern,
                "forced_merges": len(FORCED_MERGES), "merges": [list(m) for m in self.merges]}

    def save(self, path: Path = TOKENIZER_PATH) -> str:
        data = json.dumps(self.to_dict(), separators=(",", ":"))
        Path(path).write_text(data, encoding="utf-8")
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: Path = TOKENIZER_PATH) -> "ZyrnexaTokenizerV8":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("version") != "ZYRNEXA_V8_TOKENIZER":
            raise ValueError(f"{path} is not a V8 tokenizer file")
        return cls(merges=[tuple(m) for m in d["merges"]], pattern=d["pattern"])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Corpus sampling
# --------------------------------------------------------------------------
def iter_source(source: str):
    parts = [p for d in RAW_DIRS for p in sorted((d / source).rglob("part-*.jsonl.gz"))]
    for part in parts:
        with gzip.open(part, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def source_chars(source: str) -> int:
    total = 0
    for d in RAW_DIRS:
        done = d / source / "_done.json"
        if done.exists():
            total += json.loads(done.read_text())["characters"]
    return total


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
    tok = ZyrnexaTokenizerV8(pattern=DIGIT_PATTERNS[a.digits])
    print(f"   digits: {a.digits}", flush=True)
    counts: Counter = Counter()
    n = 0
    for _, text in sample_texts(a.sample_chars):
        counts.update(tok._regex.findall(text))
        n += len(text)
    print(f"-> counted {n/1e6:.0f}M chars in {time.perf_counter()-t0:.0f}s | unique {len(counts):,}", flush=True)
    if a.min_chunk_count > 1:
        counts = Counter({k: v for k, v in counts.items() if v >= a.min_chunk_count})
        print(f"   kept {len(counts):,} chunks seen >= {a.min_chunk_count} times", flush=True)
    tok.train_from_counts(counts, a.vocab_size, min_frequency=2)
    out = Path(a.out) if a.out else TOKENIZER_PATH
    digest = tok.save(out)
    print(f"-> saved {out} | vocab {tok.vocab_size} | sha256 {digest} | {time.perf_counter()-t0:.0f}s")
    return 0


def cmd_compare(a) -> int:
    sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v6"))
    from tokenizer_v6 import ZyrnexaTokenizerV6
    toks = {"v6": ZyrnexaTokenizerV6.load(Path(a.v6)), "v8": ZyrnexaTokenizerV8.load(Path(a.tok) if a.tok else TOKENIZER_PATH)}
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
        print(f"   {bucket:<13} bytes/token  v6 {row['v6']:.3f}  v8 {row['v8']:.3f}  "
              f"({'v8 better' if row['v8'] > row['v6'] else 'v6 better'})", flush=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "tokenizer_compare_v8.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"-> {out}")
    return 0


def cmd_selftest(a) -> int:
    tok = ZyrnexaTokenizerV8()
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
    # V8: single digits, tool/diff specials, byte offset 64
    ok &= tok._regex.findall("x = 12345") == ["x", " =", " ", "1", "2", "3", "4", "5"]
    ok &= tok.encode_with_special("<|tool_call|>{}<|tool_result|>ok<|diff|>") == [11, *tok.encode("{}"), 12, *tok.encode("ok"), 14]
    ok &= min(tok.encode("a")) >= 64 and SPECIAL_TOKENS["<|reserved_47|>"] == 63
    p = Path(os.environ.get("TEMP", "/tmp")) / "zx_tok_v8_selftest.json"
    tok.save(p)
    ok &= ZyrnexaTokenizerV8.load(p).merges == tok.merges
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="ZYRNEXA V8 tokenizer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--vocab-size", type=int, default=64000)
    t.add_argument("--sample-chars", type=float, default=6e8)
    t.add_argument("--min-chunk-count", type=int, default=2)
    t.add_argument("--digits", choices=sorted(DIGIT_PATTERNS), default="single",
                   help="single = one digit per chunk; group3 = up to 3 digits (V6 style, better for CVE ids/IPs)")
    t.add_argument("--out", default="")
    c = sub.add_parser("compare")
    c.add_argument("--chars", type=float, default=2e6, help="held-out chars per bucket")
    c.add_argument("--tok", default="")
    c.add_argument("--v6", required=True, help="path to the V6 tokenizer json (baseline)")
    sub.add_parser("selftest")
    a = ap.parse_args()
    return {"train": cmd_train, "compare": cmd_compare, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
