"""Back-translation, step 3 of 4: keep only good synthetic pairs and write them as training sources.

Hard rules (each counted in the stats):
  unfinished    no <|end|> before the length limit (usually a loop)          empty    empty translation
  ratio         translation length / original length outside the direction's band
  repeat        a 4-word run 3+ times, or too few distinct words (loops)
  copy          translation ~= original (left untranslated)
  lid           translation not in the target language (char-trigram profiles from bt_pool.py; also rejects text
                that looks more like another PH language than its own, e.g. Tagalog or Cebuano leaking in)
  numbers       the digits differ                                           dup      same translation twice
  names         most capitalised names of the original are missing from the translation
  bible         Bible words (Yahweh, Jesus, Panginoon, ...) in the translation but none in the original: the known
                s1-s5 failure of inventing Bible text
Soft rule: dual conditional cross-entropy (Junczys-Dowmunt 2018). Hf = per-token CE of the translation given the
original, Hb = per-token CE of the original given the translation (reverse direction). score = |Hf - Hb| +
(Hf + Hb) / 2, lower is better; the best --keep share of each (direction, language) survives.
Output (corpus.py RawWriter layout, tagged back-translation: <|reserved_0|> right after <|user|>, Caswell et al. 2019):
  data/ph/raw/bt_en2ph   "<|user|><|reserved_0|>[xx->eng]\\n<synthetic PH><|assistant|><real English><|end|>"
  data/ph/raw/bt_ph2en   "<|user|><|reserved_0|>[eng->xx]\\n<synthetic English><|assistant|><real PH><|end|>"
plus <out>/filter_stats.json and <out>/filter_samples.jsonl (kept and dropped examples for a human look).
Run: .venv/Scripts/python training/ph/bt_filter.py --pool D:/zx_ph_bt/pool --outputs D:/zx_ph_bt/out --report D:/zx_ph_bt
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus  # noqa: E402
from corpus import add_placeholders, format_pair  # noqa: E402
from eval_ph import chrf  # noqa: E402
from opus_clean import norm, sim, trigrams  # noqa: E402
from opus_split import numbers_agree  # noqa: E402

BT_TAG = "<|reserved_0|>"
RATIO = {"en2ph": (0.6, 2.2), "ph2en": (0.45, 1.6)}  # chars(translation) / chars(original)
COPY_CHRF = 60.0
PLACEHOLDER_RATE = 0.05
BIBLE = re.compile(r"\b(yahweh|jehovah|jesus|jesu|jisus|jisu|hesus|hesukristo|jesukristo|christ|cristo|kristo|kristu|"
                   r"israel|israelites?|israelita|israelinhon|jerusalem|j[e\u00e9]rusalim|moses|moises|pharaoh|faraon|"
                   r"paraon|lord|panginoon|panginuun|ginoo|diyos|dios|diosyo|diyus|tyumanem|mannakabalin|gods?|prophet|"
                   r"propeta|apostle|apostol|disciples|pharisees|pariseo|amen|levites?|levita|philistines?|filisteo|"
                   r"filistinhon|gentiles?|h[e\u00e9]ntil)\b", re.I)
# The original is about religion, so God/church words in the translation are expected, not invented.
_RELIGIOUS = re.compile(r"\b(goddess\w*|deit(?:y|ies)|divin\w*|heaven\w*|church\w*|cathedral\w*|bishop\w*|priest\w*|"
                        r"pope|saints?|temples?|relig\w*|bibl\w*|testament|gospel\w*|psalm\w*|cathol\w*|christian\w*|"
                        r"mosque\w*|allah|muslim\w*|islam\w*|worship\w*|pray\w*|holy|sacred|faith\w*|missionar\w*|"
                        r"evangel\w*|simbahan\w*|katedral|obispo|pari|langit|relihiyo\w*|kristiyan\w*|katoliko\w*|banal|"
                        r"sagrado|diwata|anito|bathala|kabunian|ebanghel\w*|misyonero\w*)\b", re.I)
# Same thing in other words: months, days and names that the PH languages translate (one group per line meaning).
_LEXICON = (
    "january enero", "february pebrero febrero", "march marso marzo", "april abril", "may mayo",
    "june hunyo junio", "july hulyo julio", "august agosto", "september setyembre septiyembre septiembre setiembre",
    "october oktubre octubre", "november nobyembre noviembre", "december disyembre diciembre desyembre",
    "monday lunes", "tuesday martes", "wednesday miyerkules miyerkoles miercoles", "thursday huwebes jueves",
    "friday biyernes bernes viernes", "saturday sabado", "sunday linggo domingo dominggo",
    "spain spanish spaniard spaniards kastila katsila kinatsila espanyol espanya espana castilian",
    "english england ingles inggles iningles ininggles inglatera", "christmas pasko paskwa pascua",
    "japan japanese hapon hapones haponesa japon japones", "manila maynila", "cebu sugbo",
    "germany german aleman alemanya", "netherlands dutch holland olandes olanda",
    "france french pranses pransiya", "britain british britanya",
)
_LEX = {w: i for i, g in enumerate(_LEXICON) for w in g.split()}
_CAPWORD = re.compile(r"\b[A-Z][a-z\u00e0-\u00ff]{2,}")
_SENT_END = re.compile(r"[.!?][\"\u201d\u2019)]?\s+$")
_WORDS = re.compile(r"\w+", re.U)


def lid_target_ok(text: str, lang: str, prof: dict, margin: float = 0.05) -> bool:
    """English: more English than any PH profile. PH: more own-language than English, and no other PH language
    beats its own by more than margin."""
    c = trigrams(text)
    own = sim(c, prof[lang])
    if lang == "eng":
        return own > max(sim(c, p) for k, p in prof.items() if k != "eng")
    if sim(c, prof["eng"]) >= own:
        return False
    return all(sim(c, p) <= own + margin for k, p in prof.items() if k not in (lang, "eng"))


def repeats(text: str) -> bool:
    """Loop signs: few distinct words, a 3-word run 3+ times, or a 5-word run twice."""
    w = _WORDS.findall(text.lower())
    if len(w) >= 10 and len(set(w)) < 0.4 * len(w):
        return True
    g3 = collections.Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2))
    g5 = collections.Counter(tuple(w[i:i + 5]) for i in range(len(w) - 4))
    return (bool(g3) and max(g3.values()) >= 3) or (bool(g5) and max(g5.values()) >= 2)


def _plain(w: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", w.lower()) if not unicodedata.combining(c))


def _fold(w: str) -> str:
    """Spelling-blind form, so Office/Opisina, Constitution/Konstitusyon, Philippines/Pilipinas, Catholic/Katoliko
    and Chavacano/Chabacano have the same first 4 letters."""
    w = re.sub(r"c(?=[eiy])", "s", w)
    for a, b in (("ph", "p"), ("th", "t"), ("ch", "ts"), ("qu", "k"), ("c", "k"), ("f", "p"), ("v", "b"), ("z", "s"),
                 ("x", "ks"), ("j", "h"), ("y", "i"), ("w", "u")):
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", w)


def name_key(w: str) -> str:
    p = _plain(w)
    for cand in (p, p[:-1] if p.endswith("s") else ""):
        if cand in _LEX:
            return f"#{_LEX[cand]}"
    return _fold(p)[:4]


def names_kept(orig: str, hyp: str) -> bool:
    """Capitalised words that are not sentence-initial (names); at least a third must reappear as a word of the
    translation with the same name_key (spelling-blind first 4 letters, or the same _LEXICON group: February/Pebrero,
    Saturdays/Sabado, Spanish/Kastila)."""
    names = {m.group(0) for m in _CAPWORD.finditer(orig)
             if m.start() > 0 and not _SENT_END.search(orig[:m.start()])}
    if len(names) < 2:
        return True
    keys = {name_key(w) for w in _WORDS.findall(hyp)}
    found = sum(1 for n in names if name_key(n) in keys)
    return found >= 0.34 * len(names)


def invented_bible(orig: str, hyp: str) -> bool:
    return bool(BIBLE.search(hyp)) and not BIBLE.search(orig) and not _RELIGIOUS.search(orig)


def hard_reason(o: dict, prof: dict) -> str | None:
    if not o["fin"]:
        return "unfinished"
    hyp, orig = o["hyp"], o["text"]
    if not hyp or o["b_lp"] is None or not o["b_n"] or not o["f_n"]:
        return "empty"
    lo, hi = RATIO[o["dir"]]
    if not lo <= len(hyp) / max(1, len(orig)) <= hi:
        return "ratio"
    if repeats(hyp):
        return "repeat"
    if norm(hyp) == norm(orig) or chrf([hyp], [orig]) > COPY_CHRF:
        return "copy"
    if not lid_target_ok(hyp, o["tgt_lang"], prof):
        return "lid"
    if not numbers_agree(hyp, orig):
        return "numbers"
    if not names_kept(orig, hyp):
        return "names"
    if invented_bible(orig, hyp):
        return "bible"
    return None


def dual_score(o: dict) -> tuple[float, float, float]:
    hf, hb = -o["f_lp"] / o["f_n"], -o["b_lp"] / o["b_n"]
    return abs(hf - hb) + 0.5 * (hf + hb), hf, hb


def training_doc(o: dict, rng: random.Random) -> tuple[str, str]:
    """(raw source name, chat doc). The synthetic side is always the prompt; the real side is the answer."""
    if o["dir"] == "en2ph":
        lang, ph, en = o["tgt_lang"], o["hyp"], o["text"]
        to_english, name = True, "bt_en2ph"
    else:
        lang, ph, en = o["src_lang"], o["text"], o["hyp"]
        to_english, name = False, "bt_ph2en"
    if rng.random() < PLACEHOLDER_RATE:
        ph, en = add_placeholders(ph, en, rng, k=1)
    doc = format_pair(lang, ph, en, to_english=to_english)
    return name, doc.replace("<|user|>", "<|user|>" + BT_TAG, 1)


def read_outputs(paths) -> list[dict]:
    rows, seen = [], set()
    for p in paths:
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut by a crash
                if o["id"] not in seen:
                    seen.add(o["id"])
                    rows.append(o)
    return rows


def select(rows: list[dict], prof: dict, keep: float):
    stats, groups, dropped = collections.Counter(), collections.defaultdict(list), []
    hyp_seen = set()
    for o in rows:
        g = (o["dir"], o["tgt_lang"] if o["dir"] == "en2ph" else o["src_lang"])
        stats[f"{g[0]}:{g[1]}:in"] += 1
        r = hard_reason(o, prof)
        if r is None:
            key = (g, norm(o["hyp"]))
            if key in hyp_seen:
                r = "dup"
            else:
                hyp_seen.add(key)
        if r:
            stats[f"{g[0]}:{g[1]}:{r}"] += 1
            dropped.append((r, o))
            continue
        s, hf, hb = dual_score(o)
        groups[g].append((s, o))
    kept = []
    for g, items in sorted(groups.items()):
        items.sort(key=lambda x: x[0])
        n = int(round(keep * len(items)))
        for s, o in items[n:]:
            stats[f"{g[0]}:{g[1]}:score"] += 1
            dropped.append(("score", o))
        kept += [o for _, o in items[:n]]
        stats[f"{g[0]}:{g[1]}:kept"] = n
        if items:
            cut = items[n - 1][0] if n else None
            stats[f"{g[0]}:{g[1]}:score_cut"] = round(cut, 4) if cut is not None else None
    return kept, dropped, stats


def write(kept: list[dict], seed: int = 77) -> dict:
    rng = random.Random(seed)
    writers = {n: corpus.RawWriter(n) for n in ("bt_en2ph", "bt_ph2en")}
    for o in kept:
        name, doc = training_doc(o, rng)
        lang = o["tgt_lang"] if o["dir"] == "en2ph" else o["src_lang"]
        writers[name].add(doc, lang=lang, bt_id=o["id"])
    for w in writers.values():
        w.close()
    return {n: {"docs": w.docs, "chars": w.chars} for n, w in writers.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="bt_pool.py output dir (lid_profiles.json)")
    ap.add_argument("--outputs", required=True, help="dir with bt_out_*.jsonl[.gz] from the GPU run")
    ap.add_argument("--report", required=True, help="where filter_stats.json and filter_samples.jsonl go")
    ap.add_argument("--keep", type=float, default=0.75)
    ap.add_argument("--dry-run", action="store_true", help="stats and samples only, write no training sources")
    ap.add_argument("--raw-dir", default="", help="where bt_en2ph/ and bt_ph2en/ go (default data/ph/raw)")
    a = ap.parse_args()
    if a.raw_dir:
        corpus.RAW = Path(a.raw_dir)
    prof = json.loads((Path(a.pool) / "lid_profiles.json").read_text(encoding="utf-8"))
    paths = sorted(Path(a.outputs).glob("bt_out_*.jsonl*"))
    if not paths:
        raise SystemExit(f"no bt_out_*.jsonl[.gz] in {a.outputs}")
    rows = read_outputs(paths)
    kept, dropped, stats = select(rows, prof, a.keep)
    rng = random.Random(5)
    rep = Path(a.report)
    rep.mkdir(parents=True, exist_ok=True)
    with open(rep / "filter_samples.jsonl", "w", encoding="utf-8") as f:
        for o in rng.sample(kept, min(300, len(kept))):
            f.write(json.dumps({"keep": True, **o}, ensure_ascii=False) + "\n")
        for r, o in rng.sample(dropped, min(300, len(dropped))):
            f.write(json.dumps({"keep": False, "reason": r, **o}, ensure_ascii=False) + "\n")
    out = {"rows": len(rows), "kept": len(kept), "keep_share": a.keep, "stats": dict(sorted(stats.items()))}
    if not a.dry_run:
        out["written"] = write(kept)
    (rep / "filter_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "stats"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
