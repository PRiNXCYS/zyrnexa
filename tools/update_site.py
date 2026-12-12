"""
Keep the website's numbers in sync with the real results, with no hand-editing of HTML.

  python tools/update_site.py                 # rebuild site/public/data.json from local result files
  python tools/update_site.py --fetch         # first download the latest results from Kaggle
  python tools/update_site.py --fetch --deploy   # ...and publish the site (Cloudflare Wrangler)

Sources (all real outputs):
  work/v6_samples.json                       every eval + samples (training logs of sessions 1-4)
  <kaggle-ntl>/cmp_final/compare.json        bits-per-byte comparison (zyrnexa-v6-compare)
  kaggle competitions submissions            public leaderboard scores (Name That LLM)
"""
from __future__ import annotations

import argparse, ast, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NTL = Path("C:/AI/kaggle-ntl")
KAGGLE = str(ROOT / ".venv/Scripts/kaggle.exe")
OUT = ROOT / "site/public/data.json"
CMP_DIR = NTL / "cmp_final"
SUBS_CACHE = ROOT / "work/kaggle_submissions.json"

COLS = [("code_python", "Python"), ("code_javascript", "JS"), ("code_typescript", "TS"), ("code_c", "C"),
        ("code_sql", "SQL"), ("code_shell", "Shell"), ("nvd_cve", "CVE"), ("mitre_cwe", "CWE"), ("owasp", "OWASP"),
        ("se_security", "SE security"), ("enwiki", "Wikipedia")]
MODEL_LABELS = [("ZYRNEXA", "ZYRNEXA V6", None), ("gpt2", "GPT-2", "124M · OpenAI"), ("gpt-neo", "GPT-Neo", "125M · EleutherAI"),
                ("opt-125m", "OPT", "125M · Meta"), ("codeparrot", "CodeParrot-small", "111M · code only"),
                ("SmolLM", "SmolLM", "135M · Hugging Face")]
# notes for known leaderboard scores; new scores get their submission message
SCORE_NOTES = {0.307: "Classic text features, before ZYRNEXA was involved.",
               0.33: "Classic features, tuned.",
               0.352: "Adds frozen ZYRNEXA: how surprised it is by each passage.",
               0.481: "ZYRNEXA fine-tuned as a classifier on 231,000 public, labelled passages.",
               0.486: "Two fine-tuned ZYRNEXA runs blended with style features.",
               0.514: "Newer ZYRNEXA, plus a style model trained on the same passages.",
               0.52: "Stronger style model and simpler post-processing."}
# submissions from the forked PRETRAINED notebook (ntl-pretrained-blend / ntl-blend-zx) are NOT ZYRNEXA's score:
# the site only shows the pure, from-scratch climb
PRETRAINED_REFS = {"58745010", "58770571"}
PRETRAINED_MARKERS = ("blend-zx", "comp_stack", "pretrained")
VERSIONS = [  # from the checkpoints and logs; see PLAN_V6.md / memory
    {"v": "V1", "params": "0.9M", "data": "tiny", "val": None, "lesson": "The pipeline runs, but the model memorised its data"},
    {"v": "V2", "params": "1.1M", "data": "tiny", "val": 5.68, "lesson": "Memorised again: training loss 0.03, validation 8.35"},
    {"v": "V3", "params": "1.9M", "data": "116K tokens", "val": 5.29, "lesson": "A real tokenizer, still starved of data"},
    {"v": "V4", "params": "29M", "data": "300M tokens", "val": 2.80, "lesson": "First fluent text, and a chat version that knew Paris is France's capital"},
    {"v": "V5", "params": "91M", "data": "94M tokens", "val": 2.79, "lesson": "Read the same data ten times and memorised it: data, not size, was the limit"},
    {"v": "V6", "params": "110M", "data": "2.68B tokens", "val": None, "lesson": "28× more data. Improved at every single checkpoint, never memorised", "now": True}]


def kaggle(*args, tries=4):
    for i in range(tries):
        p = subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode == 0 and "SSLError" not in p.stdout + p.stderr:
            return p.stdout
        time.sleep(8)
    raise SystemExit(f"kaggle {' '.join(args)} failed: {(p.stdout + p.stderr)[-300:]}")


def fetch():
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", "princeajcuyos/zyrnexa-v6-compare", "-p", str(CMP_DIR), "--file-pattern", r".*\.json$|.*\.md$")
    out = kaggle("competitions", "submissions", "name-that-llm", "--csv")
    SUBS_CACHE.write_text(out, encoding="utf-8")
    print("fetched compare + submissions")


def clean(x):
    x = x.strip()
    if x[:1] in "'\"" and x[-1:] == x[:1]:
        try:
            x = ast.literal_eval(x)
        except Exception:
            pass
    return x[:210]


def build():
    S = json.load(open(ROOT / "work/v6_samples.json"))
    steps = sorted(S, key=int)
    final = S[steps[-1]]
    data = {"updated": time.strftime("%Y-%m-%d %H:%M"), "finalStep": int(steps[-1]), "finalVal": final["val"],
            "evals": [[int(k), S[k]["val"]] for k in steps],
            "bpbFinal": final.get("bpb", {}), "versions": VERSIONS}
    data["versions"][-1]["val"] = final["val"]
    show = [s for s in map(int, steps) if s in (1000, 2000, 3000, 5000, 7000, 10000, 13000, 16000, 20000, 23000,
                                                 26000, 32000, 40000, 48000, 56000, 64000, 70000, int(steps[-1]))]
    data["samples"] = [{"s": s, "val": S[str(s)]["val"], "en": clean(S[str(s)]["samples"][0]), "py": clean(S[str(s)]["samples"][1])}
                       for s in show if len(S[str(s)].get("samples", [])) >= 2]
    # comparison
    cj = CMP_DIR / "compare.json"
    if not cj.exists():
        cj = NTL / "cmp25_out/compare.json"
    cmp = json.load(open(cj))["results"]
    rows, zx_step = [], None
    for key, label, sub in MODEL_LABELS:
        name = next((n for n in cmp if key.lower() in n.lower()), None)
        if not name:
            continue
        if key == "ZYRNEXA":
            m = re.search(r"step (\d+)", name)
            zx_step = int(m.group(1)) if m else None
            sub = f"110M · step {zx_step:,}" if zx_step else "110M"
        rows.append({"name": label, "sub": sub, "vals": [cmp[name].get(c) for c, _ in COLS], "zx": key == "ZYRNEXA"})
    zx = next(r for r in rows if r["zx"])
    g2 = next((r for r in rows if r["name"] == "GPT-2"), None)
    best = [min(r["vals"][j] for r in rows if r["vals"][j] is not None) for j in range(len(COLS))]
    data["compare"] = {"cols": [c for _, c in COLS], "rows": rows, "zxStep": zx_step,
                       "beatsGpt2": sum(1 for a, b in zip(zx["vals"], g2["vals"]) if a is not None and b is not None and a < b) if g2 else None,
                       "bestOf": sum(1 for j, v in enumerate(zx["vals"]) if v is not None and v == best[j]), "n": len(COLS)}
    # Kaggle scores
    scores = []
    if SUBS_CACHE.exists():
        import csv, io
        for r in csv.DictReader(io.StringIO(SUBS_CACHE.read_text(encoding="utf-8"))):
            sc = r.get("publicScore") or r.get("public_score")
            ref = str(r.get("ref") or r.get("fileName") and r.get("ref") or "")
            if sc and ref not in PRETRAINED_REFS and not any(m in r.get("description", "") for m in PRETRAINED_MARKERS):
                scores.append((r.get("date", ""), float(sc), r.get("description", "")))
    else:
        scores = [("", s, "") for s in SCORE_NOTES]
    seen, ladder = set(), []
    for date, sc, desc in sorted(scores):
        if sc in seen:
            continue
        seen.add(sc)
        if not ladder or sc > ladder[-1]["score"]:   # show the climb: each new best
            ladder.append({"score": sc, "note": SCORE_NOTES.get(round(sc, 3), desc.split(":")[0][:90] or "New best.")})
    data["kaggle"] = {"ladder": ladder, "best": max(s for _, s, _ in scores) if scores else None}
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    c = data["compare"]
    print(f"data.json: final step {data['finalStep']} val {data['finalVal']} | compare step {c['zxStep']} beats GPT-2 {c['beatsGpt2']}/{c['n']}, best {c['bestOf']} | Kaggle best {data['kaggle']['best']} ({len(ladder)} steps)")


def deploy():
    import glob
    w = sorted(glob.glob(str(Path.home() / "AppData/Local/npm-cache/_npx/*/node_modules/wrangler/bin/wrangler.js")))
    cmd = ["node", w[0], "deploy"] if w else ["npx", "--yes", "wrangler@4", "deploy"]
    p = subprocess.run(cmd, cwd=ROOT / "site", capture_output=True, text=True, encoding="utf-8", errors="replace", shell=not w)
    print((p.stdout + p.stderr)[-400:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--deploy", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch()
    build()
    if a.deploy:
        deploy()
