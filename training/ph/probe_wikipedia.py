"""Which Philippine languages have an open Wikipedia, and how many articles."""
from __future__ import annotations

import json
import urllib.request

from languages import Language, canonical

UA = {"User-Agent": "zyrnexa-data/1.0"}
SITEMATRIX = ("https://meta.wikimedia.org/w/api.php?action=sitematrix&format=json&smtype=language"
              "&smlangprop=code|site&smsiteprop=code|dbname|url")
EXTRA = {"cbk-zam": "cbk"}


def _get(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_sitematrix(js: dict) -> list[str]:
    out = []
    for k, e in js["sitematrix"].items():
        if not k.isdigit():
            continue
        for s in e.get("site", []):
            if s.get("code") == "wiki" and "closed" not in s:
                out.append(e["code"])
    return out


def wiki_iso3(code: str) -> str:
    return EXTRA.get(code, canonical(code))


def article_count(code: str) -> int:
    js = _get(f"https://{code}.wikipedia.org/w/api.php?action=query&meta=siteinfo&siprop=statistics&format=json")
    return int(js["query"]["statistics"]["articles"])


def probe(langs: list[Language]) -> dict[str, int]:
    want = {l.iso3 for l in langs}
    counts = {iso: 0 for iso in want}
    for code in parse_sitematrix(_get(SITEMATRIX)):
        iso = wiki_iso3(code)
        if iso in want:
            counts[iso] = article_count(code)
    return counts
