"""Build the PH translator raw corpus (data/ph/raw/<source>/part-00000.jsonl.gz + _done.json, V8 raw layout):
  bible_pairs  verse groups (1-3 verses) as chat-format translation docs, both directions, some with placeholders
  bible_lid    language-ID docs from verses
  wiki_<iso>   Philippine Wikipedia editions, bot stubs filtered
  wiki_lid     language-ID docs from Wikipedia paragraphs
  enwiki       English Wikipedia (budgeted)
Held-out test books (TEST_BOOKS) never enter training; they go to data/ph/eval/bible_test.jsonl.
Run: .venv/Scripts/python training/ph/corpus.py [--only bible,wiki,enwiki]"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from languages import DATA_DIR  # noqa: E402

RAW = DATA_DIR / "raw"
EVAL = DATA_DIR / "eval"
UA = {"User-Agent": "zyrnexa-data/1.0"}
TEST_BOOKS = {"RUT", "JON", "PHM", "3JN", "JUD"}
WIKIS = {"tl": "tgl", "ceb": "ceb", "ilo": "ilo", "war": "war", "pam": "pam", "bcl": "bcl", "pag": "pag", "cbk-zam": "cbk"}
WIKI_URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.{code}/train-{i:05d}-of-{n:05d}.parquet"
WIKI_SHARDS = {"ceb": 10}
ENWIKI_CHARS = 150e6
PLACEHOLDER_RATE = 0.1
_REF = re.compile(r"^(\S+) (\d+):(\d+)$")
_SENT = re.compile(r"(?<=[.!?])\s+")
_CAP = re.compile(r"\b[A-Z\u00c0-\u00de][\w'\-]*")
_NUM = re.compile(r"\d+")


# Stock phrases of Lsjbot (mass-generated Cebuano/Waray geography + species stubs)
BOT_MARKERS = ("Nahimutang ni sa", "ngalan niining mga mosunod", "Una ning gihulagway", "Kaliwatan sa",
               "Matang sa", "Ang klima ", "kasarangang giiniton", "Gingsakopan ang", "Kondado ang",
               "Lungsod ang", "Bukid ang", "Pulo ang", "Suba ang", "Lanaw ang", "lat -", "lat 0", "Barangay ang",
               "An klima", "Ini nga species", "Waray hini subspecies", "in nahilalakip ha", "Ini nga",
               "Henero sa", "maoy pangalan sa mga sumusunod", "Matang nga nahiubos") + tuple(f"lat {d}" for d in range(10))
CAP_CHARS = 150e6  # per wiki edition


class StubFilter:
    """Drops short articles and mass-produced bot stubs: articles whose opening (proper nouns and numbers
    blanked out) repeats more than max_per_shape times."""

    def __init__(self, max_per_shape: int = 20, min_chars: int = 400, bot_markers: tuple[str, ...] = ()) -> None:
        self.max, self.min_chars, self.bot_markers = max_per_shape, min_chars, bot_markers
        self.shapes: collections.Counter = collections.Counter()

    def keep(self, text: str) -> bool:
        if len(text) < self.min_chars:
            return False
        if any(m in text for m in self.bot_markers):
            return False
        head = " ".join(_SENT.split(text.strip())[:2])
        shape = _NUM.sub("0", _CAP.sub("X", head)).lower()
        self.shapes[shape] += 1
        return self.shapes[shape] <= self.max


def format_pair(iso3: str, src: str, en: str, to_english: bool) -> str:
    if to_english:
        return f"<|user|>[{iso3}->eng]\n{src}<|assistant|>{en}<|end|>"
    return f"<|user|>[eng->{iso3}]\n{en}<|assistant|>{src}<|end|>"


def format_lid(iso3: str, text: str) -> str:
    return f"<|user|>[lang?]\n{text}<|assistant|>{iso3}<|end|>"


def _key(ref: str):
    m = _REF.match(ref)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def group_verses(recs, rng: random.Random, held_out: bool):
    """Consecutive verses joined into groups of 1-3 (never across a gap). held_out=True yields only TEST_BOOKS."""
    cur: list = []
    want = rng.randint(1, 3)

    def flush():
        if cur:
            yield {"ref": cur[0]["ref"], "src": " ".join(r["src"] for r in cur),
                   "en": " ".join(r["en"] for r in cur), "n": len(cur)}
    for r in recs:
        k = _key(r["ref"])
        if k is None or (k[0] in TEST_BOOKS) != held_out:
            continue
        if cur:
            p = _key(cur[-1]["ref"])
            if len(cur) >= want or (p[0], p[1], p[2] + 1) != k:
                yield from flush()
                cur, want = [], rng.randint(1, 3)
        cur.append(r)
    yield from flush()


def add_placeholders(src: str, en: str, rng: random.Random, k: int = 1) -> tuple[str, str]:
    """Same placeholders on both sides (prefix or suffix) so the model learns to copy ⟦n⟧ through."""
    for i in rng.sample(range(10), k):
        ph = f"\u27e6{i}\u27e7"
        if rng.random() < 0.5:
            src, en = f"{ph} {src}", f"{ph} {en}"
        else:
            src, en = f"{src} {ph}", f"{en} {ph}"
    return src, en


class RawWriter:
    def __init__(self, name: str) -> None:
        self.dir = RAW / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tmp = self.dir / "part-00000.jsonl.gz.tmp"
        self.fh = gzip.open(self.tmp, "wt", encoding="utf-8")
        self.docs = self.chars = 0

    def add(self, text: str, **meta) -> None:
        self.fh.write(json.dumps({"text": text, **meta}, ensure_ascii=False) + "\n")
        self.docs += 1
        self.chars += len(text)

    def close(self) -> None:
        self.fh.close()
        self.tmp.replace(self.dir / "part-00000.jsonl.gz")
        (self.dir / "_done.json").write_text(json.dumps({"documents": self.docs, "characters": self.chars}))
        print(f"-> {self.dir.name}: {self.docs:,} docs, {self.chars/1e6:.1f}M chars", flush=True)


def _fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest


def build_bible() -> None:
    rng = random.Random(1234)
    pairs, lid = RawWriter("bible_pairs"), RawWriter("bible_lid")
    EVAL.mkdir(parents=True, exist_ok=True)
    with open(EVAL / "bible_test.jsonl", "w", encoding="utf-8") as test:
        for f in sorted((RAW / "bible").glob("*.jsonl.gz")):
            iso3 = f.name.split("__")[0]
            recs = [json.loads(l) for l in gzip.open(f, "rt", encoding="utf-8")]
            for g in group_verses(recs, random.Random(f.name), held_out=True):
                test.write(json.dumps({"lang": iso3, "source": f.name, **g}, ensure_ascii=False) + "\n")
            for g in group_verses(recs, random.Random(f.name), held_out=False):
                src, en = g["src"], g["en"]
                if rng.random() < PLACEHOLDER_RATE:
                    src, en = add_placeholders(src, en, rng, k=rng.randint(1, 2))
                pairs.add(format_pair(iso3, src, en, to_english=rng.random() < 0.5), lang=iso3)
                if g["n"] == 1 and rng.random() < 0.15:
                    lid.add(format_lid(iso3, g["src"]), lang=iso3)
    pairs.close()
    lid.close()


def build_wiki() -> None:
    import pyarrow.parquet as pq
    rng = random.Random(99)
    lid = RawWriter("wiki_lid")
    for code, iso3 in WIKIS.items():
        w, filt = RawWriter(f"wiki_{iso3}"), StubFilter(bot_markers=BOT_MARKERS if iso3 in ("ceb", "war") else ())
        n = WIKI_SHARDS.get(code, 1)
        for i in range(n):
            local = _fetch(WIKI_URL.format(code=code, i=i, n=n), RAW / "_dl" / f"{code}-{i}.parquet")
            for batch in pq.ParquetFile(local).iter_batches(batch_size=2000, columns=["title", "text"]):
                d = batch.to_pydict()
                for title, text in zip(d["title"], d["text"]):
                    if w.chars < CAP_CHARS and filt.keep(text):
                        w.add(text, lang=iso3, title=title)
                        if rng.random() < 0.05:
                            para = next((p for p in text.split("\n") if 80 <= len(p) <= 400), None)
                            if para:
                                lid.add(format_lid(iso3, para), lang=iso3)
        w.close()
    lid.close()


def build_enwiki() -> None:
    import pyarrow.parquet as pq
    w = RawWriter("enwiki")
    for i in range(41):
        local = _fetch(f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{i:05d}-of-00041.parquet",
                       RAW / "_dl" / f"en-{i}.parquet")
        for batch in pq.ParquetFile(local).iter_batches(batch_size=2000, columns=["title", "text"]):
            d = batch.to_pydict()
            for title, text in zip(d["title"], d["text"]):
                if len(text) >= 400:
                    w.add(text, lang="eng", title=title)
            if w.chars >= ENWIKI_CHARS:
                break
        if w.chars >= ENWIKI_CHARS:
            break
    w.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="bible,wiki,enwiki")
    steps = {"bible": build_bible, "wiki": build_wiki, "enwiki": build_enwiki}
    for name in ap.parse_args().only.split(","):
        steps[name]()


if __name__ == "__main__":
    main()
