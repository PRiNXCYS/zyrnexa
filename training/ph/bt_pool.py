"""Back-translation, step 1 of 4 (pool -> Kaggle GPU translate -> filter -> train): the sentence pool.

  en2ph  real English Wikipedia sentences, to be translated INTO a PH language by the current checkpoint. The pair
         then trains PH->English with a REAL English answer: the weak direction (s5 to_eng chrF 22-36, from_eng 29-50)
  ph2en  real PH Wikipedia sentences, translated into English by the checkpoint; trains English->PH, real PH answer

Groups of 1-2 sentences taken from whole paragraphs. Dropped: wiki markup, lists, anything codespan would mask
(code, URLs, paths, snake_case...), digit- or caps-heavy text, unbalanced quotes or brackets, wrong-language text
(char-trigram check, as in opus_clean.py), anything sharing a sentence or any 8 words in a row with the held-out
Bible test set, and every document that prepare_dataset_v8 puts in its validation split (validation stays unseen).
Output: <out>/bt_pool.jsonl.gz rows {id, dir, src_lang, tgt_lang, text}, shuffled so that a GPU run cut short still
covers every language evenly, + pool_stats.json + lid_profiles.json (reused by bt_filter.py).
Run: .venv/Scripts/python training/ph/bt_pool.py --out D:/zx_ph_bt/pool
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codespan  # noqa: E402
from corpus import EVAL, RAW, TEST_BOOKS, _key  # noqa: E402
from opus_clean import norm, profile, sim, trigrams  # noqa: E402

# sizes: GPU translation is cheap (~1 h per ~0.5M rows on 2x T4), and a bigger pool means the synthetic pairs are
# repeated less often in training. Small wikis (war, pam, pag, cbk) give what they have.
EN2PH = {"tgl": 50000, "ceb": 55000, "ilo": 70000, "hil": 85000, "klg": 75000, "abc": 75000,
         "war": 45000, "bcl": 45000, "pag": 45000, "pam": 40000}
PH2EN = {"tgl": 120000, "ceb": 40000, "ilo": 40000, "bcl": 50000, "war": 20000, "pam": 20000, "pag": 10000,
         "cbk": 5000}
MAX_CHARS = {"eng": 300}
DEFAULT_MAX = 350
MIN_CHARS, MIN_WORDS = 40, 6
PER_DOC = 20
VAL_PER_MILLE = {"enwiki": 5}  # prepare_dataset_v8.val_per_mille (test_bt checks they agree); others 10
BAD_CHARS = set("|{}[]<>=#@\\^~_*\t\u27e6\u27e7")
_PARA_SKIP = re.compile(r"^\s*([*\-|!{#:;=]|\d+\.\s)")
_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"\u201d\u2019)]))\s+")
_ABBR = re.compile(r"(?:^|\s)(?:[A-Z][a-z]{0,3}\.|(?:[A-Za-z]\.){2,}|(?:vs|ca|cf|al|approx)\.)$")
_WORD = re.compile(r"\w+", re.U)
ENG_RIVALS = ("tgl", "ceb", "ilo", "hil")  # English text must look more English than these


def is_validation_doc(text: str, source: str) -> bool:
    per_mille = VAL_PER_MILLE.get(source, 10)
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % 1000 < per_mille


def sentences(paragraph: str) -> list[str]:
    """Split on . ! ? (+ closing quote) and space; never after an abbreviation or initial (St. Dr. J. U.S.) or a
    tiny piece (1.), never before a lower-case start. A year ending a sentence (1861.) does split."""
    out: list[str] = []
    for piece in _SPLIT.split(paragraph.strip()):
        piece = piece.strip()
        if not piece:
            continue
        if out and (_ABBR.search(out[-1]) or len(out[-1]) < 4
                    or not (piece[0].isupper() or piece[0].isdigit() or piece[0] in "\"\u201c(")):
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    return out


def paragraphs(text: str):
    for p in text.split("\n"):
        p = p.strip()
        if len(p) >= 60 and p[-1] in ".!?\"\u201d)" and not _PARA_SKIP.match(p):
            yield p


def clean_group(g: str, lang: str) -> str | None:
    """None if the group is not clean prose; else the group itself."""
    if not (MIN_CHARS <= len(g) <= MAX_CHARS.get(lang, DEFAULT_MAX)):
        return None
    if len(_WORD.findall(g)) < MIN_WORDS:
        return None
    if any(c in BAD_CHARS for c in g) or "http" in g or "www." in g:
        return None
    if codespan.protect(g)[1]:
        return None
    chars = [c for c in g if not c.isspace()]
    letters = sum(c.isalpha() for c in chars)
    if letters < 0.75 * len(chars) or sum(c.isdigit() for c in chars) > 0.10 * len(chars):
        return None
    if sum(c.isupper() for c in chars) > 0.25 * max(letters, 1):
        return None
    if not (g[0].isupper() or g[0].isdigit() or g[0] in "\"\u201c("):
        return None
    if g.count("(") != g.count(")") or g.count("\u201c") != g.count("\u201d") or g.count('"') % 2:
        return None
    return g


def groups_of(text: str, lang: str, rng: random.Random):
    for p in paragraphs(text):
        ss = sentences(p)
        i = 0
        while i < len(ss):
            take = 2 if (i + 1 < len(ss) and rng.random() < 0.4) else 1
            g = " ".join(ss[i:i + take])
            if take == 2 and len(g) > MAX_CHARS.get(lang, DEFAULT_MAX):
                take, g = 1, ss[i]
            i += take
            c = clean_group(g, lang)
            if c:
                yield c


class EvalGuard:
    """Held-out Bible test set: no shared sentence (normalised) and no shared run of 8 words, either side."""

    def __init__(self, path: Path | None = None, n: int = 8) -> None:
        self.n, self.sents, self.grams = n, set(), set()
        for line in open(path or EVAL / "bible_test.jsonl", encoding="utf-8"):
            r = json.loads(line)
            for side in (r["src"], r["en"]):
                self.sents.add(norm(side))
                for s in re.split(r"(?<=[.!?;:])\s+", side):
                    if len(s) > 25:
                        self.sents.add(norm(s))
                self.grams.update(self._grams(side))

    def _grams(self, text: str):
        w = norm(text).split()
        return {" ".join(w[i:i + self.n]) for i in range(len(w) - self.n + 1)}

    def overlaps(self, text: str) -> bool:
        if norm(text) in self.sents or any(norm(s) in self.sents for s in sentences(text)):
            return True
        return not self.grams.isdisjoint(self._grams(text))


def raw_docs(source: str):
    for f in sorted((RAW / source).glob("part-*.jsonl.gz")):
        for line in gzip.open(f, "rt", encoding="utf-8"):
            yield json.loads(line)["text"]


def bible_texts(iso: str, chars: float, side: str = "src"):
    got = 0
    for f in sorted((RAW / "bible").glob(f"{iso}__*.jsonl.gz")):
        for line in gzip.open(f, "rt", encoding="utf-8"):
            r = json.loads(line)
            k = _key(r["ref"])
            if k is None or k[0] in TEST_BOOKS:
                continue
            yield r[side]
            got += len(r[side])
            if got >= chars:
                return


def first_chars(it, chars: float):
    got = 0
    for t in it:
        yield t
        got += len(t)
        if got >= chars:
            return


def lid_profiles(langs) -> dict[str, dict[str, float]]:
    """Char-trigram profile per language from its Wikipedia (non-validation docs) and Bible text (non-test books)."""
    prof = {}
    for iso in sorted(set(langs)):
        texts = []
        if (RAW / f"wiki_{iso}").exists():
            texts += list(first_chars((t for t in raw_docs(f"wiki_{iso}") if not is_validation_doc(t, f"wiki_{iso}")), 2e6))
        texts += list(bible_texts(iso, 2e6))
        if texts:
            prof[iso] = profile(texts)
    prof["eng"] = profile(list(first_chars((t for t in raw_docs("enwiki") if not is_validation_doc(t, "enwiki")), 2e6))
                          + list(bible_texts("tgl", 1e6, side="en")))
    return prof


def lid_ok(text: str, lang: str, prof: dict) -> bool:
    """The text looks most like its own language: more than English (for PH) / than any PH profile (for English),
    and for non-Tagalog PH text not clearly more like Tagalog (Tagalog is the usual leak)."""
    c = trigrams(text)
    own = sim(c, prof[lang])
    if lang == "eng":
        return own > max(sim(c, prof[k]) for k in ENG_RIVALS if k in prof)
    if sim(c, prof["eng"]) >= own:
        return False
    return lang == "tgl" or "tgl" not in prof or sim(c, prof["tgl"]) <= own + 0.05


def collect(source: str, lang: str, rng: random.Random, stats: collections.Counter):
    """Every clean candidate group of one Wikipedia source (cheap checks only): list of (doc_index, text)."""
    out = []
    for d, text in enumerate(raw_docs(source)):
        if is_validation_doc(text, source):
            stats[f"{lang}:val_doc"] += 1
            continue
        out.extend((d, g) for g in groups_of(text, lang, rng))
    return out


def take(cands, n: int, lang: str, rng: random.Random, seen: set, guard: EvalGuard, prof: dict,
         stats: collections.Counter, per_doc: int = PER_DOC):
    """n distinct groups that pass the eval guard and the language check (both run only on what is picked),
    at most per_doc from one document while possible."""
    rng.shuffle(cands)
    got, per, bad = [], collections.Counter(), set()
    for cap in (per_doc, 10**9):
        for i, (d, g) in enumerate(cands):
            if len(got) >= n:
                return got
            if i in bad or per[d] >= cap:
                continue
            key = norm(g)
            if key in seen:
                continue
            if guard.overlaps(g):
                stats[f"{lang}:eval_overlap"] += 1
                bad.add(i)
                continue
            if not lid_ok(g, lang, prof):
                stats[f"{lang}:lid"] += 1
                bad.add(i)
                continue
            seen.add(key)
            per[d] += 1
            got.append(g)
    return got


def build(out_dir: Path, en2ph: dict, ph2en: dict, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    stats: collections.Counter = collections.Counter()
    guard = EvalGuard()
    prof = lid_profiles(list(en2ph) + list(ph2en))
    missing = [k for k in list(en2ph) + list(ph2en) if k not in prof]
    if missing:
        raise SystemExit(f"no text to build a language profile for {missing}")
    rows, seen = [], set()
    eng = collect("enwiki", "eng", rng, stats)
    stats["eng:candidates"] = len(eng)
    eng_pick = take(eng, sum(en2ph.values()), "eng", rng, seen, guard, prof, stats)
    if len(eng_pick) < sum(en2ph.values()):
        raise SystemExit(f"only {len(eng_pick)} English groups for {sum(en2ph.values())} wanted")
    i = 0
    for lang, n in en2ph.items():
        for g in eng_pick[i:i + n]:
            rows.append({"dir": "en2ph", "src_lang": "eng", "tgt_lang": lang, "text": g})
        i += n
        stats[f"en2ph:{lang}"] = n
    for lang, n in ph2en.items():
        cands = collect(f"wiki_{lang}", lang, rng, stats)
        stats[f"{lang}:candidates"] = len(cands)
        got = take(cands, n, lang, rng, seen, guard, prof, stats)
        stats[f"ph2en:{lang}"] = len(got)
        rows += [{"dir": "ph2en", "src_lang": lang, "tgt_lang": "eng", "text": g} for g in got]
    rng.shuffle(rows)
    for k, r in enumerate(rows):
        r["id"] = f"bt{k:07d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "bt_pool.jsonl.gz.tmp", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "bt_pool.jsonl.gz.tmp").replace(out_dir / "bt_pool.jsonl.gz")
    (out_dir / "lid_profiles.json").write_text(json.dumps(prof), encoding="utf-8")
    summary = {"rows": len(rows), "seed": seed, "en2ph": en2ph, "ph2en": ph2en, "stats": dict(sorted(stats.items())),
               "chars": sum(len(r["text"]) for r in rows)}
    (out_dir / "pool_stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    s = build(Path(a.out), EN2PH, PH2EN, a.seed)
    print(json.dumps({k: v for k, v in s.items() if k != "stats"}, indent=1))
    print(json.dumps(s["stats"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
