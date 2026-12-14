"""Download licence-clean eBible texts and pair them verse-by-verse with the English WEB.
Run: .venv/Scripts/python training/ph/fetch_ebible.py   (reads data/ph/inventory.csv; resumable)"""
from __future__ import annotations

import csv
import gzip
import http.client
import io
import os
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from languages import DATA_DIR  # noqa: E402

UA = {"User-Agent": "zyrnexa-data/1.0"}
RAW = DATA_DIR / "raw" / "bible"
ENGLISH = "eng-web"
_LINE = re.compile(r"^([1-4A-Z]{3}) (\d+):(\d+) (.+)$")


def parse_vpl(text: str) -> dict[tuple[str, int, int], str]:
    out = {}
    for line in text.lstrip("\ufeff").splitlines():
        m = _LINE.match(line.strip())
        if m and m.group(4).strip():
            out[(m.group(1), int(m.group(2)), int(m.group(3)))] = m.group(4).strip()
    return out


def align(src: dict, eng: dict) -> list[dict]:
    """Pair shared refs. A source verse whose next English verse is missing in the source is a
    merged verse (holds two verses' text), so it is dropped rather than mis-paired."""
    out = []
    for (b, c, v) in src:
        if (b, c, v) not in eng:
            continue
        if (b, c, v + 1) in eng and (b, c, v + 1) not in src:
            continue
        out.append({"ref": f"{b} {c}:{v}", "src": src[(b, c, v)], "en": eng[(b, c, v)]})
    return out


def write_pairs(out: Path, iso3: str, tid: str, pairs: list[dict]) -> None:
    """Write via a temp file so a crash never leaves a partial file that looks done."""
    tmp = out.with_name(out.name + ".tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as g:
            for rec in pairs:
                g.write(json.dumps({"lang": iso3, "source": f"ebible:{tid}", **rec}, ensure_ascii=False) + "\n")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def fetch(tid: str, dest: Path) -> Path | None:
    """Download {tid}_vpl.zip into dest and return the .txt path; None on any network/zip error."""
    out = dest / f"{tid}_vpl.txt"
    if out.exists():
        return out
    try:
        req = urllib.request.Request(f"https://ebible.org/Scriptures/{tid}_vpl.zip", headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        name = next(n for n in z.namelist() if n.endswith("_vpl.txt"))
        dest.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(z.read(name).decode("utf-8-sig"), encoding="utf-8")
        os.replace(tmp, out)
        return out
    except (OSError, http.client.HTTPException, UnicodeDecodeError, zipfile.BadZipFile, StopIteration) as e:
        print(f"skip {tid}: {e}")
        return None


def main() -> None:
    cache = RAW / "_vpl"
    eng_path = fetch(ENGLISH, cache)
    if eng_path is None:
        sys.exit("English WEB download failed; rerun later")
    eng = parse_vpl(eng_path.read_text("utf-8"))
    with open(DATA_DIR / "inventory.csv", encoding="utf-8") as f:
        todo = [(r["iso3"], t) for r in csv.DictReader(f) for t in r["bibles_ok"].split()]
    for iso3, tid in todo:
        out = RAW / f"{iso3}__{tid}.jsonl.gz"
        if out.exists():
            continue
        p = fetch(tid, cache)
        if p is None:
            continue
        pairs = align(parse_vpl(p.read_text("utf-8")), eng)
        write_pairs(out, iso3, tid, pairs)
        print(f"{iso3} {tid}: {len(pairs)} pairs")


if __name__ == "__main__":
    main()
