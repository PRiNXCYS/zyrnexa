"""List eBible.org translations with language, licence class and book counts."""
from __future__ import annotations

import csv
import io
import urllib.request
from dataclasses import dataclass

from languages import canonical
from licences import classify_licence

URL = "https://ebible.org/Scriptures/translations.csv"
UA = {"User-Agent": "zyrnexa-data/1.0"}
# column names pinned from the real file (2026-12-14)
C_ID, C_LANG, C_TITLE, C_LICENCE, C_COPYRIGHT, C_NT, C_OT = (
    "translationId", "languageCode", "title", "license", "Copyright", "NTbooks", "OTbooks")


@dataclass
class EbibleEntry:
    translation_id: str
    iso3: str
    title: str
    licence: str
    licence_class: str
    nt_books: int
    ot_books: int


def _int(s: str) -> int:
    try:
        return int(s)
    except (TypeError, ValueError):
        return 0


def parse_translations_csv(text: str) -> list[EbibleEntry]:
    out = []
    for r in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        lic = (r.get(C_LICENCE) or "").strip() or (r.get(C_COPYRIGHT) or "").strip()
        out.append(EbibleEntry(r[C_ID], canonical(r[C_LANG]), r.get(C_TITLE, ""), lic,
                               classify_licence(lic), _int(r.get(C_NT)), _int(r.get(C_OT))))
    return out


def fetch_translations_csv() -> str:
    with urllib.request.urlopen(urllib.request.Request(URL, headers=UA), timeout=60) as r:
        return r.read().decode("utf-8-sig")
