"""
ZYRNEXA V4 - corpus fetcher with provenance tracking.

Purpose:
    Download openly licensed, human-written sources and convert each into a
    JSON Lines file (one document per line) under data/v4/raw/. Document
    boundaries are preserved: every JSONL record is exactly one document.

Outputs:
    data/v4/raw/_downloads/<file>      cached original downloads (never edited)
    data/v4/raw/<source>.jsonl         {"id","source","category","title","text"}
    data/v4/raw/manifest_raw.json      license, URLs, SHA-256 of every download
                                       and output, document/byte counts

This step does NOT deduplicate, split train/validation, or tokenize. That is
the job of the next pipeline step (prepare_dataset_v4.py). Nothing outside
data/v4/raw/ is written, and V1/V2/V3 data is only read (for the v3_corpus copy).

Usage (from C:\\AI\\ZYRNEXA):
    .venv\\Scripts\\python.exe training\\v4\\fetch_corpus_v4.py
    .venv\\Scripts\\python.exe training\\v4\\fetch_corpus_v4.py --only rfc,owasp
    .venv\\Scripts\\python.exe training\\v4\\fetch_corpus_v4.py --force    (rebuild JSONL)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "v4" / "raw"
DOWNLOAD_DIR = RAW_DIR / "_downloads"
V3_RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest_raw.json"

USER_AGENT = "ZYRNEXA-corpus-fetch/0.1 (research; python-urllib)"
MIN_CHARS = 200  # documents shorter than this are skipped as stubs

Doc = dict  # {"title": str, "text": str, "category": str}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, filename: str, retries: int = 3) -> Path:
    """Download url to the cache (skips if already present). Atomic via .part file."""
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = DOWNLOAD_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                for chunk in iter(lambda: resp.read(1 << 20), b""):
                    out.write(chunk)
                    done += len(chunk)
                    if total > 5_000_000:
                        print(f"\r   {filename}: {done/1e6:.1f}/{total/1e6:.1f} MB", end="", flush=True)
                if total > 5_000_000:
                    print()
            if total and part.stat().st_size != total:
                raise IOError(f"size mismatch {part.stat().st_size} != {total}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, IOError, TimeoutError) as exc:
            last_error = exc
            print(f"   download attempt {attempt} failed: {exc}")
            time.sleep(2 * attempt)
    if part.exists():
        part.unlink()
    raise RuntimeError(f"could not download {url}: {last_error}")


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    """NFC unicode, \\n line endings, no control chars, no trailing spaces, <=2 blank lines."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def decode_bytes(data: bytes) -> str | None:
    """Strict UTF-8 decode; None if the bytes are not valid UTF-8."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


class HTMLToText(HTMLParser):
    """Minimal HTML -> text: drops scripts/styles/navigation, keeps <pre> layout."""

    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
             "pre", "table", "dt", "dd", "blockquote", "section", "title",
             # DocBook (PostgreSQL SGML) block elements
             "para", "simpara", "listitem", "row", "term", "sect1", "sect2", "sect3",
             "refsect1", "refsect2", "chapter", "note", "tip", "warning", "entry"}
    PRE_TAGS = {"pre", "programlisting", "screen", "synopsis", "literallayout"}
    SKIP_TAGS = {"script", "style", "head", "indexterm", "comment"}
    SKIP_CLASSES = {"navheader", "navfooter", "toc"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.skip_tag: str | None = None
        self.pre_depth = 0

    def handle_starttag(self, tag, attrs):
        if self.skip_depth:
            if tag == self.skip_tag:
                self.skip_depth += 1
            return
        classes = set((dict(attrs).get("class") or "").split())
        if tag in self.SKIP_TAGS or (tag == "div" and classes & self.SKIP_CLASSES):
            self.skip_tag, self.skip_depth = tag, 1
            return
        if tag in self.PRE_TAGS:
            self.pre_depth += 1
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag):
        if self.skip_depth:
            if tag == self.skip_tag:
                self.skip_depth -= 1
            return
        if tag in self.PRE_TAGS and self.pre_depth:
            self.pre_depth -= 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth:
            return
        self.parts.append(data if self.pre_depth else re.sub(r"\s+", " ", data))

    def text(self) -> str:
        joined = "".join(self.parts)
        return "\n".join(line.strip() if not line.startswith(" ") else line.rstrip()
                         for line in joined.split("\n"))


def html_to_text(raw: str) -> str:
    parser = HTMLToText()
    parser.feed(raw)
    parser.close()
    return html.unescape(parser.text())


# --------------------------------------------------------------------------
# Sources: each yields Doc dicts and records which files it downloaded
# --------------------------------------------------------------------------

def src_simplewiki(dl: list[Path]) -> Iterator[Doc]:
    import pyarrow.parquet as pq  # local import: only this source needs it
    path = download(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
        "20231101.simple/train-00000-of-00001.parquet",
        "simplewiki_20231101.parquet")
    dl.append(path)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000, columns=["title", "text"]):
        cols = batch.to_pydict()
        for title, text in zip(cols["title"], cols["text"]):
            yield {"title": title, "text": text, "category": "general_language"}


def _find_python_docs_url() -> str:
    req = urllib.request.Request("https://docs.python.org/3/download.html",
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        page = resp.read().decode("utf-8", "replace")
    m = re.search(r'href="(archives/python-[\d.]+-docs-text\.zip)"', page)
    if not m:
        raise RuntimeError("docs-text.zip link not found on docs.python.org download page")
    return "https://docs.python.org/3/" + m.group(1)


def src_python_docs(dl: list[Path]) -> Iterator[Doc]:
    url = _find_python_docs_url()
    path = download(url, url.rsplit("/", 1)[1])
    dl.append(path)
    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist()):
            # changelog.txt is a huge list of issue numbers: low value, skip it.
            if not name.endswith(".txt") or name.endswith("changelog.txt"):
                continue
            text = decode_bytes(zf.read(name))
            if text is not None:
                yield {"title": name.split("/", 1)[-1], "text": text, "category": "python_docs"}


CPYTHON_SKIP = ("/test/", "/tests/", "/idle_test/", "/pydoc_data/", "/encodings/",
                "/lib2to3/", "/__phello__/")


def src_cpython_lib(dl: list[Path]) -> Iterator[Doc]:
    path = download("https://www.python.org/ftp/python/3.12.7/Python-3.12.7.tgz",
                    "Python-3.12.7.tgz")
    dl.append(path)
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            name = member.name
            if (not member.isfile() or "/Lib/" not in name or not name.endswith(".py")
                    or any(s in name for s in CPYTHON_SKIP) or member.size > 400_000):
                continue
            text = decode_bytes(tar.extractfile(member).read())
            if text is not None:
                yield {"title": name.split("/Lib/", 1)[1], "text": text, "category": "python_code"}


def src_postgres(dl: list[Path]) -> Iterator[Doc]:
    path = download("https://ftp.postgresql.org/pub/source/v17.2/postgresql-17.2.tar.bz2",
                    "postgresql-17.2.tar.bz2")
    dl.append(path)
    with tarfile.open(path, "r:bz2") as tar:
        for member in tar:
            name = member.name
            if not member.isfile():
                continue
            # 17.x tarballs ship DocBook SGML sources, not prebuilt HTML.
            if "/doc/src/sgml/" in name and name.endswith(".sgml"):
                raw = decode_bytes(tar.extractfile(member).read())
                if raw is not None:
                    yield {"title": name.rsplit("/", 1)[1], "text": html_to_text(raw),
                           "category": "sql_docs"}
            elif "/src/test/regress/sql/" in name and name.endswith(".sql"):
                # Note: regression tests intentionally include failing statements.
                raw = decode_bytes(tar.extractfile(member).read())
                if raw is not None:
                    yield {"title": "regress/" + name.rsplit("/", 1)[1], "text": raw,
                           "category": "sql_code"}


RFC_NUMBERS = [
    768, 791, 792, 826, 1034, 1035, 1122, 1918, 2104, 2131, 3339, 3986, 4253, 4271,
    4291, 4632, 4648, 5280, 5321, 5322, 5905, 6265, 6455, 6749, 6750, 6797, 7519,
    8200, 8259, 8446, 8484, 9000, 9110, 9111, 9112, 9113, 9293,
]
_RFC_FOOTER = re.compile(r"\[Page \d+\]\s*$")


def clean_rfc(text: str) -> str:
    """Remove page footers/headers around form feeds so text flows continuously."""
    pages = text.split("\f")
    cleaned = []
    for i, page in enumerate(pages):
        lines = page.split("\n")
        if i > 0:  # drop the running header (first non-blank line) of later pages
            for j, line in enumerate(lines):
                if line.strip():
                    if line.startswith("RFC "):
                        del lines[j]
                    break
        for j in range(len(lines) - 1, -1, -1):  # drop "[Page N]" footer
            if lines[j].strip():
                if _RFC_FOOTER.search(lines[j]):
                    del lines[j]
                break
        cleaned.append("\n".join(lines))
    return "\n".join(cleaned)


def src_rfc(dl: list[Path]) -> Iterator[Doc]:
    for num in RFC_NUMBERS:
        path = download(f"https://www.rfc-editor.org/rfc/rfc{num}.txt", f"rfc{num}.txt")
        dl.append(path)
        time.sleep(0.3)  # be polite to rfc-editor.org
        text = decode_bytes(path.read_bytes())
        if text is not None:
            yield {"title": f"RFC {num}", "text": clean_rfc(text), "category": "networking"}


def src_owasp(dl: list[Path]) -> Iterator[Doc]:
    path = download("https://github.com/OWASP/CheatSheetSeries/archive/refs/heads/master.zip",
                    "owasp_cheatsheetseries_master.zip")
    dl.append(path)
    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist()):
            if "/cheatsheets/" in name and name.endswith(".md"):
                text = decode_bytes(zf.read(name))
                if text is not None:
                    yield {"title": name.rsplit("/", 1)[1], "text": text,
                           "category": "cybersecurity"}


def src_v3_corpus(dl: list[Path]) -> Iterator[Doc]:
    if not V3_RAW_DIR.is_dir():
        raise RuntimeError(f"V3 raw directory not found: {V3_RAW_DIR}")
    for path in sorted(V3_RAW_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".sql", ".md", ".py"}:
            text = decode_bytes(path.read_bytes())  # read only, never modified
            if text is not None:
                rel = path.relative_to(V3_RAW_DIR).as_posix()
                yield {"title": rel, "text": text, "category": "v3_" + rel.split("/")[0]}


SOURCES: dict[str, dict] = {
    "simplewiki": {"fn": src_simplewiki, "license": "CC BY-SA 4.0 (and GFDL)",
                   "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                   "origin": "Simple English Wikipedia via huggingface wikimedia/wikipedia 20231101.simple"},
    "python_docs": {"fn": src_python_docs, "license": "PSF License (docs); examples 0BSD",
                    "license_url": "https://docs.python.org/3/license.html",
                    "origin": "docs.python.org plain-text archive"},
    "cpython_lib": {"fn": src_cpython_lib, "license": "PSF License Version 2",
                    "license_url": "https://docs.python.org/3/license.html",
                    "origin": "CPython 3.12.7 source, Lib/ (tests, encodings, generated data excluded)"},
    "postgres": {"fn": src_postgres, "license": "PostgreSQL License",
                 "license_url": "https://www.postgresql.org/about/licence/",
                 "origin": "PostgreSQL 17.2 source: DocBook SGML docs + regression-test SQL"},
    "rfc": {"fn": src_rfc, "license": "IETF Trust Legal Provisions (BCP 78) - review before redistributing",
            "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
            "origin": "rfc-editor.org plain-text RFCs (curated networking/security list)"},
    "owasp": {"fn": src_owasp, "license": "CC BY-SA 4.0",
              "license_url": "https://github.com/OWASP/CheatSheetSeries/blob/master/LICENSE.md",
              "origin": "OWASP Cheat Sheet Series (GitHub master)"},
    "v3_corpus": {"fn": src_v3_corpus, "license": "user-provided (V3 corpus)",
                  "license_url": "",
                  "origin": "copy of data/raw (V3 training documents), read-only"},
}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def build_source(name: str, spec: dict, force: bool) -> dict:
    out_path = RAW_DIR / f"{name}.jsonl"
    if out_path.exists() and not force:
        print(f"   {out_path.name} exists, skipping (use --force to rebuild)")
        return {}
    downloads: list[Path] = []
    gen: Callable[[list[Path]], Iterator[Doc]] = spec["fn"]
    stats = {"docs": 0, "chars": 0, "skipped_short": 0, "skipped_bad_encoding": 0}
    by_category: dict[str, int] = {}
    tmp_path = out_path.with_suffix(".jsonl.part")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as out:
        for doc in gen(downloads):
            text = normalize(doc["text"] or "")
            if len(text) < MIN_CHARS:
                stats["skipped_short"] += 1
                continue
            stats["docs"] += 1
            stats["chars"] += len(text)
            by_category[doc["category"]] = by_category.get(doc["category"], 0) + 1
            record = {"id": f"{name}-{stats['docs']:07d}", "source": name,
                      "category": doc["category"], "title": doc["title"], "text": text}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)
    return {
        "source": name,
        "origin": spec["origin"],
        "license": spec["license"],
        "license_url": spec["license_url"],
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "downloads": [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
                      for p in downloads],
        "output": {"file": out_path.name, "bytes": out_path.stat().st_size,
                   "sha256": sha256_file(out_path)},
        "documents": stats["docs"],
        "characters": stats["chars"],
        "skipped_short": stats["skipped_short"],
        "documents_by_category": by_category,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ZYRNEXA V4 raw corpus")
    parser.add_argument("--only", default="", help="comma list of sources: " + ",".join(SOURCES))
    parser.add_argument("--force", action="store_true", help="rebuild JSONL even if it exists")
    args = parser.parse_args()

    wanted = [s.strip() for s in args.only.split(",") if s.strip()] or list(SOURCES)
    unknown = [s for s in wanted if s not in SOURCES]
    if unknown:
        print(f"Unknown sources: {unknown}. Valid: {list(SOURCES)}")
        return 2

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"sources": {}}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    failures = []
    for name in wanted:
        print(f"-> {name}", flush=True)
        t0 = time.perf_counter()
        try:
            entry = build_source(name, SOURCES[name], args.force)
        except Exception as exc:  # keep going so one bad source doesn't block the rest
            failures.append(name)
            print(f"   FAILED: {type(exc).__name__}: {exc}")
            continue
        if entry:
            manifest["sources"][name] = entry
            MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"   {entry['documents']:,} docs | {entry['characters']/1e6:.1f}M chars | "
                  f"{entry['skipped_short']:,} short skipped | {time.perf_counter()-t0:.0f}s")

    print("\nSource        docs        chars(M)")
    total_docs = total_chars = 0
    for name, e in manifest["sources"].items():
        total_docs += e["documents"]
        total_chars += e["characters"]
        print(f"{name:<12}{e['documents']:>8,}{e['characters']/1e6:>14.1f}")
    print(f"{'TOTAL':<12}{total_docs:>8,}{total_chars/1e6:>14.1f}")
    print(f"\nManifest: {MANIFEST_PATH}")
    if failures:
        print(f"FAILED sources: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
