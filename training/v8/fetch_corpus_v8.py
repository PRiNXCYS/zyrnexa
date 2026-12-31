"""ZYRNEXA V8 corpus fetch: the NEW data on top of the V6/V7/V7b raw corpora (which V8 reuses as-is).

Extends training/v6/fetch_corpus_v6.py: same SourceWriter (licence check, secret scrub, junk-code reject,
exact dedup, eval decontamination, gzipped jsonl parts), same manifest, same CLI (--only/--scale/--list).
New in V8 (docs/PLAN_V8.md section 4b):
  code_*        more of the weak / new languages, Stack shards no earlier corpus touched (ZX_SHARD_START)
  commits_*     CommitPack commits rendered as "message + unified diff" (teaches editing)
  jupyter       notebooks (codeparrot/github-jupyter-code-to-text)
  fineweb_edu   educational web text (HuggingFaceFW/fineweb-edu sample-10BT)
  pes2o         science papers (allenai/peS2o v2)
  openwebmath   math web text (open-web-math)
  openstax_*    physics/chemistry/biology textbooks (CNXML -> text)
  docs_*        MDN, Rust book, Go, Kotlin, React, Supabase docs (GitHub zips)
  ghsa, cisa_kev, codeql, nuclei   security sources
  se_physics/chemistry/math/electronics   more Stack Exchange
Rule: human-written text or our own tool output only; no AI-generated datasets.
Usage: python training/v8/fetch_corpus_v8.py --list | --only fineweb_edu --scale 0.001
"""
from __future__ import annotations

import difflib
import gzip
import html
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v6"))
import fetch_corpus_v6 as base  # noqa: E402

UA = {"User-Agent": base.USER_AGENT}

# --------------------------------------------------------------------------
# Code: extra budgets (chars) from Stack shards V6/V7/V7b never used.
# Shard starts come from the V7 fetch manifests (V6 start + shards used), see PLAN_V8 / runner.
# --------------------------------------------------------------------------
V8_STACK_LANGS = {
    "python": (1.5e9, None), "typescript": (0.5e9, None),
    "java": (1.2e9, None), "c-sharp": (0.9e9, None), "cpp": (0.9e9, None), "php": (0.6e9, None),
    "rust": (0.6e9, None), "kotlin": (0.4e9, None), "swift": (0.3e9, None), "dart": (0.2e9, None),
    "html": (0.3e9, None), "css": (0.2e9, None), "powershell": (0.15e9, None), "r": (0.1e9, None),
}
V8_SHARD_START = {"code_python": 27, "code_typescript": 7, "code_java": 3, "code_c-sharp": 2, "code_cpp": 2,
                  "code_php": 2, "code_rust": 2, "code_kotlin": 1, "code_swift": 1, "code_dart": 1,
                  "code_html": 3, "code_css": 1, "code_powershell": 1, "code_r": 1}


# --------------------------------------------------------------------------
# Pure transforms (unit-tested in tests_v8.py)
# --------------------------------------------------------------------------
MAX_DIFF_CHARS = 12_000


_TRAILER = re.compile(r"^(signed-off-by|co-authored-by|reviewed-by|acked-by|tested-by|reported-by|cc|"
                      r"change-id|git-svn-id|convert_revision|bug|fixes-bug)\s*:", re.I)


def clean_commit_message(msg: str) -> str:
    """Drop VCS bookkeeping (Mercurial --HG-- blocks, sign-offs, svn ids): mostly names/emails, no meaning."""
    msg = msg.split("--HG--")[0]
    lines = [l for l in msg.splitlines() if not _TRAILER.match(l.strip())]
    return "\n".join(lines).strip()


def commit_to_text(rec: dict) -> str | None:
    """CommitPack row -> 'Commit message + unified diff', or None if unusable (empty, huge, binary)."""
    old, new = rec.get("old_contents") or "", rec.get("new_contents") or ""
    if old == new or "\x00" in old or "\x00" in new:
        return None
    path_old = rec.get("old_file") or rec.get("new_file") or "file"
    path_new = rec.get("new_file") or path_old
    diff = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        fromfile=f"a/{path_old}", tofile=f"b/{path_new}", n=3))
    if not diff or len(diff) > MAX_DIFF_CHARS:
        return None
    if not diff.endswith("\n"):
        diff += "\n"
    msg = clean_commit_message(rec.get("message") or rec.get("subject") or "")
    if len(msg) < 3:
        return None
    return f"Commit message:\n{msg}\n\nDiff:\n{diff}"


def osv_to_text(adv: dict) -> str | None:
    """GitHub Security Advisory (OSV JSON) -> readable advisory text."""
    summary, details = (adv.get("summary") or "").strip(), (adv.get("details") or "").strip()
    if not (summary or details):
        return None
    lines = [f"Security advisory {adv.get('id', '')}".strip()]
    aliases = [a for a in adv.get("aliases", []) if a]
    if aliases:
        lines.append("Aliases: " + ", ".join(aliases))
    if summary:
        lines.append("Summary: " + summary)
    sev = (adv.get("database_specific") or {}).get("severity")
    if sev:
        lines.append(f"Severity: {sev}")
    cwes = (adv.get("database_specific") or {}).get("cwe_ids") or []
    if cwes:
        lines.append("Weaknesses: " + ", ".join(cwes))
    for aff in adv.get("affected", [])[:10]:
        pkg = aff.get("package") or {}
        ranges = []
        for r in aff.get("ranges", []):
            ev = r.get("events", [])
            intro = next((e["introduced"] for e in ev if "introduced" in e), None)
            fixed = next((e["fixed"] for e in ev if "fixed" in e), None)
            ranges.append(f"introduced {intro}" + (f", fixed in {fixed}" if fixed else ", no fix yet"))
        lines.append(f"Affected: {pkg.get('ecosystem', '?')} package {pkg.get('name', '?')}"
                     + (f" ({'; '.join(ranges)})" if ranges else ""))
    if details:
        lines += ["", details]
    return "\n".join(lines)


_TAG = re.compile(r"<[^>]+>")


def cnxml_to_text(xml: str) -> tuple[str, str]:
    """OpenStax CNXML module -> (title, plain text). Keeps titles and paragraphs, drops markup and MathML."""
    title_m = re.search(r"<title>(.*?)</title>", xml, re.S)
    title = html.unescape(_TAG.sub("", title_m.group(1))).strip() if title_m else ""
    body = re.sub(r"<m:math.*?</m:math>|<math.*?</math>", " [math] ", xml, flags=re.S)
    body = re.sub(r"<metadata.*?</metadata>", "", body, flags=re.S)
    body = re.sub(r"</(para|title|item|caption|term|equation|note|example|exercise|problem|solution)>", "\n", body)
    text = _TAG.sub("", body)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return title, text


# --------------------------------------------------------------------------
# Generic readers
# --------------------------------------------------------------------------
def hf_files(dataset: str, folder: str, suffix: str, token: str | None) -> list[str]:
    files = base._hf_json(f"https://huggingface.co/api/datasets/{dataset}/tree/main/{folder}", token)
    return sorted(f["path"] for f in files if f["type"] == "file" and f["path"].endswith(suffix))


def hf_download(dataset: str, path: str, token: str | None, dl: list) -> Path:
    h = dict(UA)
    if token:
        h["Authorization"] = f"Bearer {token}"
    local = base.fetch(f"https://huggingface.co/datasets/{dataset}/resolve/main/{path}",
                       base.SCRATCH / dataset.replace("/", "__") / Path(path).name, h)
    dl.append({"file": f"{dataset}/{path}", "bytes": local.stat().st_size, "sha256": base.sha256_file(local)})
    return local


def parquet_source(dataset: str, folder: str, text_col: str, category: str, meta_cols: tuple = (),
                   title_col: str | None = None, license_col: str | None = None, files: slice = slice(None),
                   min_col: tuple | None = None) -> Callable:
    """Read parquet files one at a time (deleted after use) until the writer's budget is full.
    min_col=(column, value): keep only rows with column >= value (e.g. FineWeb-Edu int_score >= 4)."""
    def run(w, dl):
        import pyarrow.parquet as pq
        token = base.hf_token()
        for path in hf_files(dataset, folder, ".parquet", token)[files]:
            if w.full():
                break
            local = hf_download(dataset, path, token, dl)
            pf = pq.ParquetFile(local)
            cols = [text_col, *meta_cols] + ([title_col] if title_col else []) + ([license_col] if license_col else [])
            cols += [min_col[0]] if min_col and min_col[0] not in cols else []
            for batch in pf.iter_batches(batch_size=1000, columns=cols):
                d = batch.to_pydict()
                for i, text in enumerate(d[text_col]):
                    if min_col and (d[min_col[0]][i] is None or d[min_col[0]][i] < min_col[1]):
                        continue
                    if license_col and not base.license_ok([d[license_col][i]]):
                        w._drop("license")
                        continue
                    meta = {c: d[c][i] for c in meta_cols}
                    w.add(text or "", (d[title_col][i] if title_col else "") or "", category,
                          license=(d[license_col][i] if license_col else None), meta=meta)
                if w.full():
                    break
            pf.close()
            local.unlink(missing_ok=True)
    return run


def src_pes2o(w, dl):
    token = base.hf_token()
    for path in hf_files("allenai/peS2o", "data/v2", ".json.gz", token):
        if w.full():
            break
        local = hf_download("allenai/peS2o", path, token, dl)
        with gzip.open(local, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                w.add(r.get("text", ""), "", "science", meta={"id": r.get("id"), "source": r.get("source")})
                if w.full():
                    break
        local.unlink(missing_ok=True)


COMMIT_LANGS = {"python": 0.9e9, "javascript": 0.5e9, "typescript": 0.4e9, "java": 0.4e9, "go": 0.3e9,
                "rust": 0.25e9, "c": 0.25e9, "c++": 0.25e9, "c#": 0.2e9, "php": 0.2e9, "shell": 0.1e9,
                "sql": 0.05e9, "kotlin": 0.1e9, "swift": 0.1e9}


def commits_source(lang: str) -> Callable:
    def run(w, dl):
        token = base.hf_token()
        for path in hf_files("bigcode/commitpack", f"data/{lang}", ".jsonl", token):
            if w.full():
                break
            local = hf_download("bigcode/commitpack", path, token, dl)
            with open(local, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if not base.license_ok([r.get("license")]):
                        w._drop("license")
                        continue
                    text = commit_to_text(r)
                    if not text:
                        w._drop("commit_unusable")
                        continue
                    w.add(text, (r.get("subject") or "")[:120], "code_commit", path=r.get("new_file") or "",
                          license=r.get("license"), meta={"repo": r.get("repos"), "commit": r.get("commit")})
                    if w.full():
                        break
            local.unlink(missing_ok=True)
    return run


def github_zip(repo: str, branch: str = "main") -> str:
    return f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"


def zip_docs(repo: str, branch: str, keep: Callable[[str], bool], category: str) -> Callable:
    def run(w, dl):
        for n, t in base._zip_markdown(github_zip(repo, branch), repo.replace("/", "__") + ".zip", keep, dl):
            title = re.search(r"^title:\s*['\"]?(.+?)['\"]?\s*$", t, re.M) or re.search(r"^#\s+(.+)$", t, re.M)
            w.add(t, title.group(1) if title else n.split("/")[-1], category, meta={"path": n, "repo": repo})
            if w.full():
                return
    return run


def openstax_source(repos: tuple) -> Callable:
    def run(w, dl):
        for repo in repos:
            if w.full():
                return
            for n, t in base._zip_markdown(github_zip(repo), repo.replace("/", "__") + ".zip",
                                           lambda n: n.endswith("index.cnxml"), dl):
                title, text = cnxml_to_text(t)
                body = text if (not title or text.startswith(title)) else f"{title}\n\n{text}"
                w.add(body, title, "science", meta={"path": n, "repo": repo})
                if w.full():
                    return
    return run


def src_ghsa(w, dl):
    for n, t in base._zip_markdown(github_zip("github/advisory-database"), "advisory-database.zip",
                                   lambda n: "/advisories/github-reviewed/" in n and n.endswith(".json"), dl):
        try:
            text = osv_to_text(json.loads(t))
        except json.JSONDecodeError:
            continue
        if text:
            w.add(text, text.split("\n", 1)[0], "cybersecurity", meta={"path": n})


def src_cisa_kev(w, dl):
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    local = base.fetch(url, base.SCRATCH / "cache" / "kev.json")
    dl.append({"file": "kev.json", "bytes": local.stat().st_size, "sha256": base.sha256_file(local)})
    for v in json.loads(local.read_text(encoding="utf-8")).get("vulnerabilities", []):
        text = (f"Known exploited vulnerability {v.get('cveID')}: {v.get('vulnerabilityName')}\n"
                f"Vendor: {v.get('vendorProject')}  Product: {v.get('product')}\n"
                f"Added to the CISA KEV catalog: {v.get('dateAdded')}\n"
                f"Description: {v.get('shortDescription')}\nRequired action: {v.get('requiredAction')}")
        w.add(text, v.get("cveID", ""), "cybersecurity", meta={"cve": v.get("cveID")})


# --------------------------------------------------------------------------
# Registry (same tuple layout as base.SOURCES)
# --------------------------------------------------------------------------
ODC_BY = "https://opendatacommons.org/licenses/by/1-0/"
CC_BY = "https://creativecommons.org/licenses/by/4.0/"
V8_SOURCES: dict[str, tuple] = {
    "openwebmath": (parquet_source("open-web-math/open-web-math", "data", "text", "math", ("url",)),
                    "ODC-By 1.0", ODC_BY, "open-web-math/open-web-math", 4e9, True, 300),
    "pes2o": (src_pes2o, "ODC-By 1.0", ODC_BY, "allenai/peS2o v2", 5e9, True, 500),
    "jupyter": (parquet_source("codeparrot/github-jupyter-code-to-text", "data", "content", "code_notebook",
                               ("repo_name", "path"), license_col="license"),
                "permissive (per row)", "https://huggingface.co/datasets/codeparrot/github-jupyter-code-to-text",
                "codeparrot/github-jupyter-code-to-text", 1e9, True, 200),
    "openstax": (openstax_source(("openstax/osbooks-university-physics-bundle", "openstax/osbooks-college-physics-bundle",
                                  "openstax/osbooks-chemistry-bundle", "openstax/osbooks-biology-bundle")),
                 "CC BY 4.0", CC_BY, "OpenStax textbooks (GitHub osbooks bundles)", None, False, 200),
    "docs_mdn": (zip_docs("mdn/content", "main", lambda n: "/files/en-us/" in n and n.endswith(".md"), "docs"),
                 "CC BY-SA 2.5", "https://github.com/mdn/content/blob/main/LICENSE.md", "mdn/content", None, False, 200),
    "docs_rust_book": (zip_docs("rust-lang/book", "main", lambda n: "/src/" in n and n.endswith(".md"), "docs"),
                       "MIT OR Apache-2.0", "https://github.com/rust-lang/book", "rust-lang/book", None, False, 200),
    "docs_go": (zip_docs("golang/website", "master", lambda n: "/_content/" in n and n.endswith(".md"), "docs"),
                "CC BY 4.0 (text) / BSD", "https://go.dev/copyright", "golang/website _content", None, False, 200),
    "docs_kotlin": (zip_docs("JetBrains/kotlin-web-site", "master", lambda n: "/docs/topics/" in n and n.endswith(".md"), "docs"),
                    "Apache-2.0", "https://github.com/JetBrains/kotlin-web-site", "JetBrains/kotlin-web-site docs", None, False, 200),
    "docs_react": (zip_docs("reactjs/react.dev", "main", lambda n: "/src/content/" in n and n.endswith(".md"), "docs"),
                   "CC BY 4.0", CC_BY, "reactjs/react.dev content", None, False, 200),
    "docs_supabase": (zip_docs("supabase/supabase", "master", lambda n: "/apps/docs/content/" in n and n.endswith((".md", ".mdx")), "docs"),
                      "Apache-2.0", "https://github.com/supabase/supabase", "supabase/supabase apps/docs", None, True, 200),
    "ghsa": (src_ghsa, "CC BY 4.0", CC_BY, "github/advisory-database (reviewed advisories)", None, False, 150),
    "cisa_kev": (src_cisa_kev, "CC0 1.0 (US Gov)", "https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
                 "CISA Known Exploited Vulnerabilities catalog", None, False, 80),
    "codeql": (zip_docs("github/codeql", "main", lambda n: n.endswith((".qhelp", ".ql")) and "/test/" not in n, "cybersecurity"),
               "MIT", "https://github.com/github/codeql", "github/codeql queries + help", 0.3e9, True, 150),
    "nuclei": (zip_docs("projectdiscovery/nuclei-templates", "main", lambda n: n.endswith(".yaml"), "cybersecurity"),
               "MIT", "https://github.com/projectdiscovery/nuclei-templates", "nuclei-templates", 0.2e9, True, 150),
}
for _i in range(4):  # 4 independent sources (2 parquet files each, ~3 G chars per file) so a timeout loses little
    V8_SOURCES[f"fineweb_edu_{_i}"] = (
        parquet_source("HuggingFaceFW/fineweb-edu", "sample/10BT", "text", "web_edu", ("url",), files=slice(2 * _i, 2 * _i + 2)),
        "ODC-By 1.0", ODC_BY, f"HuggingFaceFW/fineweb-edu sample-10BT files {2*_i}-{2*_i+1}", 4e9, True, 300)
for _i in range(8):  # FineMath-4+ (2026-12-31 high-quality plan): 64 parquet files, 8 per source, ~1.2B tokens each
    V8_SOURCES[f"finemath4_{_i}"] = (
        parquet_source("HuggingFaceTB/finemath", "finemath-4plus", "text", "math", ("url",), files=slice(8 * _i, 8 * _i + 8)),
        "ODC-By 1.0", ODC_BY, f"HuggingFaceTB/finemath finemath-4plus files {8*_i}-{8*_i+7}", 7e9, True, 300)
for _i in range(8):  # FineWeb-Edu top slice: int_score >= 4 from sample-100BT (140 files ~2 GB), 8 files per source
    V8_SOURCES[f"fwedu4_{_i}"] = (
        parquet_source("HuggingFaceFW/fineweb-edu", "sample/100BT", "text", "web_edu", ("url", "int_score"),
                       files=slice(8 * _i, 8 * _i + 8), min_col=("int_score", 4)),
        "ODC-By 1.0", ODC_BY, f"HuggingFaceFW/fineweb-edu sample-100BT files {8*_i}-{8*_i+7}, int_score >= 4", 4e9, True, 300)
for _i in range(8):  # Cosmopedia v2 (synthetic textbooks by Mixtral-8x7B-Instruct, Apache-2.0 teacher), 4 files per source
    V8_SOURCES[f"cosmo2_{_i}"] = (
        parquet_source("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", "synthetic_textbook", ("format", "audience"),
                       files=slice(4 * _i, 4 * _i + 4)),
        "ODC-By 1.0", ODC_BY, f"HuggingFaceTB/smollm-corpus cosmopedia-v2 files {4*_i}-{4*_i+3}", 5e9, True, 300)
for _lang, _budget in COMMIT_LANGS.items():
    _name = "commits_" + _lang.replace("+", "p").replace("#", "sharp")
    V8_SOURCES[_name] = (commits_source(_lang), "permissive (per commit)", "https://huggingface.co/datasets/bigcode/commitpack",
                         f"bigcode/commitpack {_lang}", _budget, True, 80)
SE_SITES_V8 = {"physics.stackexchange.com": None, "chemistry.stackexchange.com": None,
               "electronics.stackexchange.com": None, "math.stackexchange.com": 1.2e9}
for _site, _budget in SE_SITES_V8.items():
    V8_SOURCES["se_" + _site.split(".")[0]] = (base.se_source(_site), "CC BY-SA 4.0", base.CC_BY_SA,
                                               f"archive.org/details/stackexchange {_site}.7z", _budget, True, 200)


def install() -> None:
    """Point the V6 fetcher at the V8 source list (code budgets, shard starts, new sources)."""
    base.STACK_LANGS = dict(V8_STACK_LANGS)
    if not base.SHARD_START:
        base.SHARD_START.update(V8_SHARD_START)
    base.SOURCES.clear()
    base.SOURCES.update(V8_SOURCES)
    base.CODE_SOURCES[:] = [f"code_{l}" for l in base.STACK_LANGS]
    base.ALL[:] = base.CODE_SOURCES + list(base.SOURCES)


if __name__ == "__main__":
    install()
    sys.exit(base.main())
