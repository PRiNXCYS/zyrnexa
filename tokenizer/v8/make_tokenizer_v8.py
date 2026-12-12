"""One-off generator: tokenizer/v6/tokenizer_v6.py -> tokenizer/v8/tokenizer_v8.py with the V8 changes
(docs/PLAN_V8.md section 5). Every replacement must match exactly once, so a changed V6 file fails loudly."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parent / "v6" / "tokenizer_v6.py").read_text(encoding="utf-8")


def rep(old: str, new: str, count: int = 1) -> None:
    global src
    n = src.count(old)
    if n != count:
        raise SystemExit(f"expected {count} match(es), found {n}: {old[:70]!r}")
    src = src.replace(old, new)


rep('''ZYRNEXA V6 tokenizer - byte-level BPE written from scratch (extends V4).

New in V6 (PLAN_V6 P2):''', '''ZYRNEXA V8 tokenizer - byte-level BPE written from scratch (generated from V6 by make_tokenizer_v8.py).

New in V8 (docs/PLAN_V8.md section 5):
  * 64k vocab trained on the merged V6 + V7 + V7b + V8 raw corpora (ZX_RAW_DIRS), wider sample mix.
  * Numbers are split into SINGLE DIGITS (V6 grouped up to 3) -> better arithmetic for AFTERMATH physics/maths.
  * Special tokens for tools, memory and diffs; ids 0..63 are reserved for specials (byte tokens start at 64).
Kept from V6:''')
rep('''Token ids:
  0 <PAD> 1 <UNK> 2 <BOS> 3 <EOS>                 (same as V4)
  4 <|fim_prefix|> 5 <|fim_middle|> 6 <|fim_suffix|>
  7 <|system|> 8 <|user|> 9 <|assistant|> 10 <|end|>
  11..15 <|reserved_0..4|>
  16..271 raw bytes, 272.. merges''', '''Token ids:
  0 <PAD> 1 <UNK> 2 <BOS> 3 <EOS>                 (same as V4/V6)
  4 <|fim_prefix|> 5 <|fim_middle|> 6 <|fim_suffix|>
  7 <|system|> 8 <|user|> 9 <|assistant|> 10 <|end|>   (same ids as V6 chat format)
  11 <|tool_call|> 12 <|tool_result|> 13 <|memory|> 14 <|diff|> 15 <|file|>
  16..63 <|reserved_0..47|>
  64..319 raw bytes, 320.. merges''')
rep('''  python tokenizer/v6/tokenizer_v6.py train [--vocab-size 32000] [--sample-chars 2e8]
  python tokenizer/v6/tokenizer_v6.py compare        bytes/token vs V4 on held-out docs
  python tokenizer/v6/tokenizer_v6.py selftest
Env ZX_DATA_DIR overrides the data root (default <project>/data/v6).''', '''  python tokenizer/v8/tokenizer_v8.py train [--vocab-size 64000] [--sample-chars 6e8]
  python tokenizer/v8/tokenizer_v8.py compare --v6 PATH   bytes/token vs V6 on held-out docs
  python tokenizer/v8/tokenizer_v8.py selftest
Env ZX_RAW_DIRS = comma list of raw corpus dirs (default <project>/data/{v6,v7,v7b,v8}/raw).''')
rep('''DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v6"))
RAW_DIR = DATA_DIR / "raw"
TOKENIZER_PATH = Path(os.environ.get("ZX_TOKENIZER", Path(__file__).resolve().parent / "tokenizer_v6.json"))''',
    '''DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v8"))
RAW_DIRS = [Path(p) for p in (os.environ.get("ZX_RAW_DIRS") or ",".join(
    str(PROJECT_ROOT / "data" / v / "raw") for v in ("v6", "v7", "v7b", "v8"))).split(",") if p]
TOKENIZER_PATH = Path(os.environ.get("ZX_TOKENIZER", Path(__file__).resolve().parent / "tokenizer_v8.json"))''')
rep('''    "<|system|>": 7, "<|user|>": 8, "<|assistant|>": 9, "<|end|>": 10,
    **{f"<|reserved_{i}|>": 11 + i for i in range(5)},
}''', '''    "<|system|>": 7, "<|user|>": 8, "<|assistant|>": 9, "<|end|>": 10,
    "<|tool_call|>": 11, "<|tool_result|>": 12, "<|memory|>": 13, "<|diff|>": 14, "<|file|>": 15,
    **{f"<|reserved_{i}|>": 16 + i for i in range(48)},
}''')
rep("BYTE_OFFSET = 16\nFIRST_MERGE_ID = BYTE_OFFSET + 256  # 272", "BYTE_OFFSET = 64\nFIRST_MERGE_ID = BYTE_OFFSET + 256  # 320")
rep('''# Same pre-tokenizer as V4 (proven on V4/V5), merges never cross chunk borders.''',
    '''# V4/V6 pre-tokenizer with ONE change: digits are single chunks (V6 had " ?\\d{1,3}").
# Merges never cross chunk borders, so no token can ever contain two digits.''')
rep('''    r"| ?\\d{1,3}"''', '''    r"|\\d"''')
rep('''    (_SP, _SP),                                   # 272 = 2 spaces
    (FIRST_MERGE_ID, FIRST_MERGE_ID),             # 273 = 4 spaces
    (FIRST_MERGE_ID + 1, FIRST_MERGE_ID + 1),     # 274 = 8 spaces
    (FIRST_MERGE_ID + 2, FIRST_MERGE_ID + 2),     # 275 = 16 spaces
    (_TAB, _TAB),                                 # 276 = 2 tabs
    (FIRST_MERGE_ID + 4, FIRST_MERGE_ID + 4),     # 277 = 4 tabs''', '''    (_SP, _SP),                                   # 320 = 2 spaces
    (FIRST_MERGE_ID, FIRST_MERGE_ID),             # 321 = 4 spaces
    (FIRST_MERGE_ID + 1, FIRST_MERGE_ID + 1),     # 322 = 8 spaces
    (FIRST_MERGE_ID + 2, FIRST_MERGE_ID + 2),     # 323 = 16 spaces
    (_TAB, _TAB),                                 # 324 = 2 tabs
    (FIRST_MERGE_ID + 4, FIRST_MERGE_ID + 4),     # 325 = 4 tabs''')
rep('''SAMPLE_MIX = {
    "python": (["code_python"], 0.22),
    "js_ts": (["code_javascript", "code_typescript"], 0.12),
    "c_go": (["code_c", "code_go"], 0.10),
    "sql_shell": (["code_sql", "code_shell", "postgres"], 0.08),
    "code_docs": (["python_docs", "cpython_lib", "nodejs_docs"], 0.04),
    "qa": (["se_security", "se_unix", "se_serverfault", "se_dba"], 0.10),
    "security": (["nvd_cve", "mitre_cwe", "capec", "attack", "owasp", "owasp_wstg", "owasp_asvs", "sigma"], 0.12),
    "networking": (["rfc_all"], 0.05),
    "prose": (["enwiki", "simplewiki"], 0.17),
}''', '''SAMPLE_MIX = {   # V8: roughly the PLAN_V8 4b pretraining mix, so common words of every domain get tokens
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
}''')
rep("class ZyrnexaTokenizerV6:", "class ZyrnexaTokenizerV8:")
rep('''        return {"version": "ZYRNEXA_V6_TOKENIZER",''', '''        return {"version": "ZYRNEXA_V8_TOKENIZER",''')
rep('''    def load(cls, path: Path = TOKENIZER_PATH) -> "ZyrnexaTokenizerV6":''', '''    def load(cls, path: Path = TOKENIZER_PATH) -> "ZyrnexaTokenizerV8":''')
rep('''        if d.get("version") != "ZYRNEXA_V6_TOKENIZER":
            raise ValueError(f"{path} is not a V6 tokenizer file")''', '''        if d.get("version") != "ZYRNEXA_V8_TOKENIZER":
            raise ValueError(f"{path} is not a V8 tokenizer file")''')
rep('''def iter_source(source: str):
    for part in sorted((RAW_DIR / source).rglob("part-*.jsonl.gz")):''', '''def iter_source(source: str):
    parts = [p for d in RAW_DIRS for p in sorted((d / source).rglob("part-*.jsonl.gz"))]
    for part in parts:''')
rep('''def source_chars(source: str) -> int:
    done = RAW_DIR / source / "_done.json"
    return json.loads(done.read_text())["characters"] if done.exists() else 0''', '''def source_chars(source: str) -> int:
    total = 0
    for d in RAW_DIRS:
        done = d / source / "_done.json"
        if done.exists():
            total += json.loads(done.read_text())["characters"]
    return total''')
rep('''    tok = ZyrnexaTokenizerV6()
    counts: Counter = Counter()''', '''    tok = ZyrnexaTokenizerV8()
    counts: Counter = Counter()''')
rep('''def cmd_compare(a) -> int:
    sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))
    from tokenizer_v4 import ZyrnexaTokenizerV4
    toks = {"v4": ZyrnexaTokenizerV4.load(), "v6": ZyrnexaTokenizerV6.load(Path(a.tok) if a.tok else TOKENIZER_PATH)}''',
    '''def cmd_compare(a) -> int:
    sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v6"))
    from tokenizer_v6 import ZyrnexaTokenizerV6
    toks = {"v6": ZyrnexaTokenizerV6.load(Path(a.v6)), "v8": ZyrnexaTokenizerV8.load(Path(a.tok) if a.tok else TOKENIZER_PATH)}''')
rep('''        print(f"   {bucket:<11} bytes/token  v4 {row['v4']:.3f}  v6 {row['v6']:.3f}  "
              f"({'v6 better' if row['v6'] > row['v4'] else 'v4 better'})", flush=True)
    out = DATA_DIR / "tokenizer_compare_v6.json"''', '''        print(f"   {bucket:<13} bytes/token  v6 {row['v6']:.3f}  v8 {row['v8']:.3f}  "
              f"({'v8 better' if row['v8'] > row['v6'] else 'v6 better'})", flush=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "tokenizer_compare_v8.json"''')
rep('''def cmd_selftest(a) -> int:
    tok = ZyrnexaTokenizerV6()''', '''def cmd_selftest(a) -> int:
    tok = ZyrnexaTokenizerV8()''')
rep('''    ok &= tok.decode([4, *tok.encode("x")], skip_special=False) == "<|fim_prefix|>x"
    p = Path(os.environ.get("TEMP", "/tmp")) / "zx_tok_v6_selftest.json"
    tok.save(p)
    ok &= ZyrnexaTokenizerV6.load(p).merges == tok.merges''', '''    ok &= tok.decode([4, *tok.encode("x")], skip_special=False) == "<|fim_prefix|>x"
    # V8: single digits, tool/diff specials, byte offset 64
    ok &= tok._regex.findall("x = 12345") == ["x", " =", " ", "1", "2", "3", "4", "5"]
    ok &= tok.encode_with_special("<|tool_call|>{}<|tool_result|>ok<|diff|>") == [11, *tok.encode("{}"), 12, *tok.encode("ok"), 14]
    ok &= min(tok.encode("a")) >= 64 and SPECIAL_TOKENS["<|reserved_47|>"] == 63
    p = Path(os.environ.get("TEMP", "/tmp")) / "zx_tok_v8_selftest.json"
    tok.save(p)
    ok &= ZyrnexaTokenizerV8.load(p).merges == tok.merges''')
rep('''    ap = argparse.ArgumentParser(description="ZYRNEXA V6 tokenizer")''', '''    ap = argparse.ArgumentParser(description="ZYRNEXA V8 tokenizer")''')
rep('''    t.add_argument("--vocab-size", type=int, default=32000)
    t.add_argument("--sample-chars", type=float, default=2e8)''', '''    t.add_argument("--vocab-size", type=int, default=64000)
    t.add_argument("--sample-chars", type=float, default=6e8)''')
rep('''    c.add_argument("--tok", default="")''', '''    c.add_argument("--tok", default="")
    c.add_argument("--v6", required=True, help="path to the V6 tokenizer json (baseline)")''')
# V8: drop chunks seen fewer than --min-chunk-count times before merging (memory: a 6e8-char web+code sample has
# millions of one-off identifiers/URLs; they cannot create a frequent merge on their own anyway)
rep('''    print(f"-> counted {n/1e6:.0f}M chars in {time.perf_counter()-t0:.0f}s", flush=True)''',
    '''    print(f"-> counted {n/1e6:.0f}M chars in {time.perf_counter()-t0:.0f}s | unique {len(counts):,}", flush=True)
    if a.min_chunk_count > 1:
        counts = Counter({k: v for k, v in counts.items() if v >= a.min_chunk_count})
        print(f"   kept {len(counts):,} chunks seen >= {a.min_chunk_count} times", flush=True)''')
rep('''    t.add_argument("--sample-chars", type=float, default=6e8)''', '''    t.add_argument("--sample-chars", type=float, default=6e8)
    t.add_argument("--min-chunk-count", type=int, default=2)''')

# V8 (2026-11-30): digit rule is a train option. Single digits cost security/networking text ~8%
# (CVE ids, IPs, ports, versions: 3.23 -> 2.98 bytes/token vs V6), so "group3" brings back V6's
# " ?\d{1,3}" chunks. The chosen pattern is saved in the tokenizer json, so load() uses it.
rep('''_SP, _TAB = 32 + BYTE_OFFSET, 9 + BYTE_OFFSET''', '''DIGIT_PATTERNS = {
    "single": PRETOKENIZE_PATTERN,
    "group3": PRETOKENIZE_PATTERN.replace(r"|\\d", r"| ?\\d{1,3}", 1),
}

_SP, _TAB = 32 + BYTE_OFFSET, 9 + BYTE_OFFSET''')
rep('''    t0 = time.perf_counter()
    tok = ZyrnexaTokenizerV8()
    counts: Counter = Counter()''', '''    t0 = time.perf_counter()
    tok = ZyrnexaTokenizerV8(pattern=DIGIT_PATTERNS[a.digits])
    print(f"   digits: {a.digits}", flush=True)
    counts: Counter = Counter()''')
rep('''    t.add_argument("--min-chunk-count", type=int, default=2)''', '''    t.add_argument("--min-chunk-count", type=int, default=2)
    t.add_argument("--digits", choices=sorted(DIGIT_PATTERNS), default="single",
                   help="single = one digit per chunk; group3 = up to 3 digits (V6 style, better for CVE ids/IPs)")''')

out = HERE / "tokenizer_v8.py"
out.write_text(src, encoding="utf-8")
print("wrote", out)
