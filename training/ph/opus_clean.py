"""Clean the OPUS parallel data (D:/zx_ph_data_v2/raw/<corpus>/*.zip, moses format) into
data/ph/raw/opus_pairs/part-00000.jsonl.gz (same layout as corpus.py RawWriter), chat-format pairs both directions.
Filters: NLLB LASER score >= MIN_SCORE (files are sorted best-first), length ratio, verse-number noise,
char-trigram language check (English side must look English, PH side must not; non-Tagalog sides must not look
more Tagalog than their own language), dedup, and any sentence of the held-out eval set is dropped.
Per-language character caps keep Tagalog/Cebuano from drowning the rest.
Run: .venv/Scripts/python training/ph/opus_clean.py [--src D:/zx_ph_data_v2/raw]"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import math
import random
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import EVAL, RAW, RawWriter, format_pair  # noqa: E402

ISO = {"tl": "tgl", "ceb": "ceb", "ilo": "ilo", "hil": "hil", "war": "war", "bcl": "bcl", "pam": "pam",
       "pag": "pag", "cbk": "cbk", "krj": "krj", "mdh": "mdh", "tsg": "tsg", "akl": "akl"}
CAP = {"tgl": 150e6, "ceb": 100e6, "war": 60e6, "ilo": 60e6, "pag": 50e6}  # chars (src+en); others uncapped
MIN_SCORE = 1.06
NLLB_STRICT = {"tgl": (0.20, -1.0)}  # (min own-language similarity, min margin over the closest other PH language)
WIKI_PROFILE = ["tgl", "ceb", "ilo", "war", "pag", "pam", "bcl"]
_WS = re.compile(r"\s+")
_VERSE = re.compile(r"(^\d+\s)|\+|\[\d+\]")
_NORM = re.compile(r"[^\w]+")


def norm(s: str) -> str:
    return _NORM.sub(" ", s.lower()).strip()


def trigrams(s: str) -> collections.Counter:
    s = " " + _WS.sub(" ", s.lower()) + " "
    return collections.Counter(s[i:i + 3] for i in range(len(s) - 2))


def profile(texts, top: int = 4000) -> dict[str, float]:
    c = collections.Counter()
    for t in texts:
        c.update(trigrams(t))
    items = c.most_common(top)
    n = math.sqrt(sum(v * v for _, v in items))
    return {k: v / n for k, v in items}


def sim(c: collections.Counter, p: dict[str, float]) -> float:
    n = math.sqrt(sum(v * v for v in c.values())) or 1.0
    return sum(v * p.get(k, 0.0) for k, v in c.items()) / n


def raw_texts(name: str, chars: float = 3e6):
    got = 0
    for f in sorted((RAW / name).glob("*.jsonl.gz")):
        for line in gzip.open(f, "rt", encoding="utf-8"):
            t = json.loads(line)["text"]
            yield t
            got += len(t)
            if got >= chars:
                return


def build_profiles() -> dict[str, dict[str, float]]:
    prof = {iso: profile(raw_texts(f"wiki_{iso}")) for iso in WIKI_PROFILE}
    prof["eng"] = profile(raw_texts("enwiki"))
    return prof


def eval_blocklist() -> set[str]:
    block = set()
    for line in open(EVAL / "bible_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        for side in (r["src"], r["en"]):
            block.add(norm(side))
            for s in re.split(r"(?<=[.!?;:])\s+", side):
                if len(s) > 25:
                    block.add(norm(s))
    return block


def pairs_in(zpath: Path):
    """Yield (lang2, en, src, score) from one OPUS moses zip, streaming."""
    z = zipfile.ZipFile(zpath)
    names = [n for n in z.namelist() if n not in ("README", "LICENSE")]
    corp = names[0].split(".")[0]
    pair = names[0].split(".")[1]
    a, b = pair.split("-")
    lang = b if a == "en" else a
    fe = io.TextIOWrapper(z.open(f"{corp}.{pair}.en"), encoding="utf-8", errors="replace")
    fs = io.TextIOWrapper(z.open(f"{corp}.{pair}.{lang}"), encoding="utf-8", errors="replace")
    sc_name = f"{corp}.{pair}.scores"
    fsc = io.TextIOWrapper(z.open(sc_name), encoding="utf-8") if sc_name in z.namelist() else None
    for en, src in zip(fe, fs):
        score = float(next(fsc)) if fsc else 9.0
        yield lang, en.strip(), src.strip(), score, corp


def ok_shape(en: str, src: str) -> bool:
    if not (2 <= len(en) <= 600 and 2 <= len(src) <= 600):
        return False
    if len(en.split()) < 2 and len(src.split()) < 2:
        return False
    r = len(src) / max(1, len(en))
    if not (0.5 <= r <= 2.2):
        return False
    if _VERSE.search(en) or _VERSE.search(src) or "http" in en or "@" in src:
        return False
    return norm(en) != norm(src)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/zx_ph_data_v2/raw")
    args = ap.parse_args()
    prof, block = build_profiles(), eval_blocklist()
    print(f"profiles {list(prof)}; eval blocklist {len(block):,}", flush=True)
    rng = random.Random(4242)
    out = RawWriter("opus_pairs")
    seen: set[bytes] = set()
    chars = collections.Counter()
    stats = collections.Counter()
    zips = sorted(Path(args.src).glob("*/*.zip"), key=lambda p: (p.parent.name == "NLLB", p.stat().st_size))
    for zp in zips:
        for lang2, en, src, score, corp in pairs_in(zp):
            iso = ISO.get(lang2)
            if iso is None:
                break
            if iso in CAP and chars[iso] >= CAP[iso]:
                stats[f"{iso}:cap"] += 1
                break
            if score < MIN_SCORE:
                stats["low_score"] += 1
                break  # NLLB files are sorted best-first
            if not ok_shape(en, src):
                stats["shape"] += 1
                continue
            ne, ns = norm(en), norm(src)
            if ne in block or ns in block:
                stats["eval_overlap"] += 1
                continue
            h = hashlib.blake2b((iso + "\t" + ns).encode(), digest_size=12).digest()
            if h in seen:
                stats["dup"] += 1
                continue
            if len(en) >= 20:
                ce, cs = trigrams(en), trigrams(src)
                e_eng = sim(ce, prof["eng"])
                e_ph = max(sim(ce, prof[k]) for k in WIKI_PROFILE)
                s_eng = sim(cs, prof["eng"])
                s_ph = max(sim(cs, prof[k]) for k in WIKI_PROFILE)
                if e_eng < e_ph or s_eng > s_ph:
                    stats["lid"] += 1
                    continue
                if iso in prof and iso != "tgl" and sim(cs, prof["tgl"]) > sim(cs, prof[iso]) + 0.05:
                    stats["lid_tgl"] += 1
                    continue
                if corp == "NLLB" and iso in prof:
                    # mined web pairs are noisy for small languages: the PH side must clearly be its own language
                    own = sim(cs, prof[iso])
                    other = max(sim(cs, prof[k]) for k in WIKI_PROFILE if k != iso)
                    need, margin = NLLB_STRICT.get(iso, (0.30, 0.05))
                    if own < need or own - other < margin:
                        stats[f"lid_strict:{iso}"] += 1
                        continue
            elif corp == "NLLB":
                stats["short_nllb"] += 1
                continue
            seen.add(h)
            out.add(format_pair(iso, src, en, to_english=rng.random() < 0.5), lang=iso, corpus=corp)
            chars[iso] += len(en) + len(src)
            stats[f"keep:{iso}"] += 1
        print(f"{zp.parent.name}/{zp.name} done; kept so far {dict(chars)}", flush=True)
    out.close()
    (RAW / "opus_pairs" / "_stats.json").write_text(json.dumps({"chars": chars, "stats": stats}, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
