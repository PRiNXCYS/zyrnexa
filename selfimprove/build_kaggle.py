"""Build the Kaggle kernels of the frozen exam.

python selfimprove/build_kaggle.py build
    -> kaggle/v8_exam_build: CPU only (no quota). Samples passages from the 9 data parts' validation splits,
       seals exam_v1.json (+ .lock.json) in its output. Run ONCE: the exam never changes after that.
python selfimprove/build_kaggle.py score --ckpts 10,11 [--refs Qwen/Qwen2.5-1.5B] [--minutes 28]
    -> kaggle/v8_exam_score: GPU (T4 x2). Scores the checkpoints of the given V8 sessions on the exam (every sealed
       half first, then the probe halves), then the outside measuring sticks on the probe half if time is left.
       Output: scores/scores_<label>.json, gate verdicts between consecutive sessions, the weak-topic table.
Push with: kaggle kernels push -p kaggle/v8_exam_build (or v8_exam_score)
"""
import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "princeajcuyos"
PARTS = ["v6", "v7p1a", "v7p1b", "v7p23", "v8web-a", "v8web-b", "v8scimath", "v8code", "v8misc"]
TOK_KERNEL = f"{USER}/zyrnexa-v8-tok-128g"
BUILD_KERNEL = f"{USER}/zyrnexa-v8-exam-build"
SCORE_KERNEL = f"{USER}/zyrnexa-v8-exam-score"
DATA_KERNEL = f"{USER}/zyrnexa-v8-data-summary"

DATA_BODY = r'''
import glob, json, os
INPUT, OUT = os.environ.get("ZX_INPUT", "/kaggle/input"), os.environ.get("ZX_OUT", "/kaggle/working")
mans, seen, rows = [], set(), {}
for m in sorted(glob.glob(os.path.join(INPUT, "**", "manifest_v8_*.json"), recursive=True)):
    if os.path.basename(m) not in seen:
        seen.add(os.path.basename(m)); mans.append(m)
assert len(mans) == NPARTS, mans
for mf in mans:
    m = json.load(open(mf, encoding="utf-8"))
    for name, e in m["sources"].items():
        rows[name] = {"part": m.get("part"), "topic": e.get("source", name), "weight": float(e.get("weight", 1.0)),
                      "train_tokens": int(e["train"]["tokens"]), "train_docs": int(e["train"].get("documents", 0)),
                      "val_tokens": int(e["validation"]["tokens"])}
json.dump({"parts": [os.path.basename(m) for m in mans], "sources": rows}, open(os.path.join(OUT, "data_summary.json"), "w"), indent=1)
tot = sum(r["train_tokens"] for r in rows.values()); mass = sum(r["train_tokens"] * r["weight"] for r in rows.values())
print(len(rows), "sources,", round(tot / 1e9, 3), "B train tokens, weighted mass", round(mass / 1e9, 3), flush=True)
'''
FILES = {"exam_core.py": "selfimprove/exam_core.py", "exam_worker.py": "selfimprove/exam_worker.py",
         "gate.py": "selfimprove/gate.py", "gaps.py": "selfimprove/gaps.py",
         "model_v8.py": "model/v8/model_v8.py", "tokenizer_v8.py": "tokenizer/v8/tokenizer_v8.py"}

BUILD_BODY = r'''
import glob, json, os, sys, time
sys.path.insert(0, WORK)
INPUT, OUT = os.environ.get("ZX_INPUT", "/kaggle/input"), os.environ.get("ZX_OUT", "/kaggle/working/exam")
os.makedirs(OUT, exist_ok=True)
tok_p = glob.glob(os.path.join(INPUT, "**", "tokenizer_v8_128k_g3.json"), recursive=True)
mans, seen = [], set()
for m in sorted(glob.glob(os.path.join(INPUT, "**", "manifest_v8_*.json"), recursive=True)):
    if os.path.basename(m) not in seen:
        seen.add(os.path.basename(m)); mans.append(m)
print(len(mans), "data parts:", [os.path.basename(m) for m in mans], flush=True)
assert tok_p and len(mans) == NPARTS, (tok_p, mans)
os.environ["ZX_TOKENIZER"] = tok_p[0]
import tokenizer_v8, exam_core
tok = tokenizer_v8.ZyrnexaTokenizerV8.load(tok_p[0])
t0 = time.time()
exam = exam_core.sample_exam(mans, tok, N_PROBE, N_EXAM, WINDOW, seed=SEED)
sha = exam_core.save_exam(exam, os.path.join(OUT, "exam_v1.json"))
ntok = {t: sum(len(tok.encode(p["text"])) + 1 for h in exam_core.HALVES for p in v[h]) for t, v in exam["topics"].items()}
summary = {"sha256": sha, "topics": len(exam["topics"]), "passages": len(exam_core.passages(exam)),
           "tokens": sum(ntok.values()), "build_s": round(time.time() - t0),
           "per_topic": {t: dict(exam["meta"][t], tokens=ntok[t]) for t in exam["topics"]}}
json.dump(summary, open(os.path.join(OUT, "exam_v1_summary.json"), "w"), indent=1)
ex2 = {t: v["probe"][0]["text"][:300] for t, v in exam["topics"].items()}       # a look at each topic (probe half)
json.dump(ex2, open(os.path.join(OUT, "probe_examples.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k != "per_topic"}), flush=True)
for t, m in summary["per_topic"].items():
    print(f"  {t:30s} docs {m['docs_available']:8d}  exam {m['exam']:3d}  probe {m['probe']:3d}  tokens {m['tokens']:7d}", flush=True)
'''

SCORE_BODY = r'''
import glob, json, os, subprocess, sys, time
T0 = time.time()
sys.path.insert(0, WORK)
import exam_core, gate, gaps
INPUT, OUT = os.environ.get("ZX_INPUT", "/kaggle/input"), os.environ.get("ZX_OUT", "/kaggle/working/scores")
os.makedirs(OUT, exist_ok=True)
exam_p = glob.glob(os.path.join(INPUT, "**", "exam_v1.json"), recursive=True)
tok_p = glob.glob(os.path.join(INPUT, "**", "tokenizer_v8_128k_g3.json"), recursive=True)
ck_p = sorted(glob.glob(os.path.join(INPUT, "**", "checkpoints", "v8", "latest.pt"), recursive=True))
assert exam_p and tok_p and ck_p, (exam_p, tok_p, ck_p)
os.environ["ZX_TOKENIZER"] = tok_p[0]
exam = exam_core.load_exam(exam_p[0])
assert exam["sha256"] == EXAM_SHA or not EXAM_SHA, ("not the locked exam", exam["sha256"])
print("exam", exam["sha256"][:16], len(exam["topics"]), "topics", len(exam_core.passages(exam)), "passages", flush=True)


def label_of(path):
    for slug, lab in CKPT_LABELS.items():
        if f"/{slug}/" in path.replace(os.sep, "/"):
            return lab
    return None


cks = sorted(((label_of(p), p) for p in ck_p if label_of(p)), key=lambda x: int(x[0][1:]))
print("checkpoints:", cks, flush=True)
import torch
ng = max(1, torch.cuda.device_count())
dev = "cuda" if torch.cuda.device_count() else "cpu"
models = [{"kind": "zyrnexa", "path": p, "label": l, "halves": ["exam"]} for l, p in cks]
models += [{"kind": "zyrnexa", "path": p, "label": l, "halves": ["probe"]} for l, p in cks]
models += [{"kind": "reference", "hf": h, "label": h.split("/")[-1], "halves": ["probe"]} for h in REFS]
job = {"work": WORK, "exam": exam_p[0], "tokenizer": tok_p[0], "device": dev, "max_batch_tokens": MAX_BATCH_TOKENS,
       "deadline": T0 + MINUTES * 60, "out": OUT, "models": models}
json.dump(job, open(os.path.join(OUT, "job.json"), "w"), indent=1)
procs = [subprocess.Popen([sys.executable, os.path.join(WORK, "exam_worker.py"), os.path.join(OUT, "job.json"), str(i),
                           str(ng)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(ng)]
codes = [p.wait() for p in procs]
print("workers exit codes", codes, f"{time.time() - T0:.0f}s", flush=True)
paths = exam_core.merge_parts(OUT)
S = {os.path.basename(p)[7:-5]: exam_core.load_scores(p) for p in paths}
for k, s in S.items():
    print(f"{k}: {s['passages_scored']}/{s['passages_listed']} passages scored, step {s.get('step')}", flush=True)
labs = [l for l, _ in cks if l in S]
report = []
for a, b in zip(labs, labs[1:]):
    try:
        v = gate.judge(S[a], S[b])
        json.dump(v, open(os.path.join(OUT, f"gate_{a}_{b}.json"), "w"), indent=1)
        report.append(gate.show(v))
    except Exception as e:
        report.append(f"gate {a}->{b} failed: {e!r}")
try:
    g = gaps.analyse(list(S.values()), json.load(open(exam_p[0], encoding="utf-8")))
    json.dump(g, open(os.path.join(OUT, "gaps.json"), "w"), indent=1)
    report.append(gaps.show(g))
except Exception as e:
    report.append(f"gaps failed: {e!r}")
open(os.path.join(OUT, "report.txt"), "w").write("\n\n".join(report) + "\n")
print("\n\n".join(report), flush=True)
print(f"done {time.time() - T0:.0f}s", flush=True)
'''


def header(doc: str) -> list[str]:
    h = [f'"""{doc} GENERATED by selfimprove/build_kaggle.py."""', "import base64, os",
         'WORK = os.environ.get("ZX_WORK", "/kaggle/working/zx")', "os.makedirs(WORK, exist_ok=True)"]
    for name, rel in FILES.items():
        h.append(f"open(os.path.join(WORK, {name!r}), 'wb').write(base64.b64decode("
                 f"{base64.b64encode((ROOT / rel).read_bytes()).decode()!r}))")
    return h


def meta(kid: str, code: str, gpu: bool, internet: bool, sources: list[str]) -> dict:
    m = {"id": kid, "title": kid.split("/")[1], "code_file": code, "language": "python", "kernel_type": "script",
         "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": internet,
         "dataset_sources": [], "competition_sources": [], "model_sources": [], "kernel_sources": sources}
    if gpu:
        m["machine_shape"] = "NvidiaTeslaT4"
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "score", "datasum"])
    ap.add_argument("--n-probe", type=int, default=24)
    ap.add_argument("--n-exam", type=int, default=40)
    ap.add_argument("--window", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--ckpts", default="", help="V8 session numbers whose latest.pt to score, e.g. 10,11")
    ap.add_argument("--refs", default="", help="comma list of outside models (Hugging Face ids) for the probe half")
    ap.add_argument("--minutes", type=float, default=28.0, help="scoring stops after this (the quota is the limit)")
    ap.add_argument("--max-batch-tokens", type=int, default=6144)
    ap.add_argument("--exam-sha", default="", help="refuse any exam but this one (from exam_v1.json.lock.json)")
    ap.add_argument("--kernel-dir", default="", help="score: write the kernel here (default kaggle/v8_exam_score)")
    a = ap.parse_args()
    if a.what == "datasum":
        out = ROOT / "kaggle" / "v8_data_summary"
        src = "\n".join(['"""ZYRNEXA V8 data summary: tokens and mix weight per source (CPU). GENERATED by selfimprove/build_kaggle.py."""',
                         f"NPARTS = {len(PARTS)}"]) + DATA_BODY
        md = meta(DATA_KERNEL, "run_data_summary.py", False, False, [f"{USER}/zyrnexa-v8-prep-{p}" for p in PARTS])
        code = "run_data_summary.py"
    elif a.what == "build":
        out = ROOT / "kaggle" / "v8_exam_build"
        src = "\n".join(header("ZYRNEXA frozen exam: sample and seal it (CPU).") +
                        [f"NPARTS = int(os.environ.get('ZX_EXPECT_PARTS', {len(PARTS)}))",
                         f"N_PROBE, N_EXAM, WINDOW, SEED = {a.n_probe}, {a.n_exam}, {a.window}, {a.seed}"]) + BUILD_BODY
        md = meta(BUILD_KERNEL, "run_exam_build.py", False, False,
                  [f"{USER}/zyrnexa-v8-prep-{p}" for p in PARTS] + [TOK_KERNEL])
        code = "run_exam_build.py"
    else:
        sess = [int(x) for x in a.ckpts.split(",") if x]
        if not sess:
            raise SystemExit("--ckpts is required for score")
        labels = {f"zyrnexa-v8-train-tpu-s{n}": f"s{n}" for n in sess}
        refs = [x for x in a.refs.split(",") if x]
        out = Path(a.kernel_dir) if a.kernel_dir else ROOT / "kaggle" / "v8_exam_score"
        src = "\n".join(header("ZYRNEXA frozen exam: score V8 checkpoints (GPU).") +
                        [f"CKPT_LABELS = {labels!r}", f"REFS = {refs!r}", f"MINUTES = {a.minutes!r}",
                         f"MAX_BATCH_TOKENS = {a.max_batch_tokens}", f"EXAM_SHA = {a.exam_sha!r}"]) + SCORE_BODY
        md = meta(SCORE_KERNEL, "run_exam_score.py", True, bool(refs),
                  [BUILD_KERNEL, TOK_KERNEL] + [f"{USER}/zyrnexa-v8-train-tpu-s{n}" for n in sess])
        code = "run_exam_score.py"
    compile(src, code, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / code).write_text(src, encoding="utf-8")
    json.dump(md, open(out / "kernel-metadata.json", "w"), indent=1)
    print("built", out, "| sources:", md["kernel_sources"])


if __name__ == "__main__":
    main()
