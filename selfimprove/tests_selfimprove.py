"""Tests for the frozen exam, the scorer, the gate and the gap finder (CPU, about a minute).
python selfimprove/tests_selfimprove.py
Builds small fake data parts in V8's on-disk format from this repo's own files (Python code, markdown, site
files), seals an exam on them, trains a tiny V8-shaped model a little, and runs the whole path the Kaggle kernels run.
"""
import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "selfimprove"), str(ROOT / "model" / "v8"), str(ROOT / "tokenizer" / "v8")]
TOKP = ROOT / "tokenizer" / "v8" / "tokenizer_v8_128k_g3.json"
os.environ.setdefault("ZX_TOKENIZER", str(TOKP))
import exam_core  # noqa: E402
import gaps  # noqa: E402
import gate  # noqa: E402
import tokenizer_v8  # noqa: E402
from model_v8 import PRESETS, ZyrnexaModelV8  # noqa: E402

TOK = tokenizer_v8.ZyrnexaTokenizerV8.load(str(TOKP))
TMP = Path(tempfile.mkdtemp(prefix="zx_selfimprove_"))
CFG = dataclasses.replace(PRESETS["tiny"], vocab_size=128000, context_length=256, window=256, mtp_heads=0,
                          gradient_checkpointing=False)


def _read(paths, n):
    out = []
    for p in paths:
        t = p.read_text(encoding="utf-8", errors="ignore")
        if len(t) > 1500:
            out.append(t[:8000])
        if len(out) >= n:
            break
    return out


def _corpus():
    skip = ("node_modules", "agi", ".git", "kaggle", "work")
    keep = lambda p: not any(s in p.parts for s in skip)
    py = _read([p for p in sorted(ROOT.glob("training/**/*.py")) if keep(p)], 40)
    md = _read([p for p in sorted(ROOT.rglob("*.md")) if keep(p)], 40)
    web = _read([p for p in sorted((ROOT / "site").rglob("*")) if p.suffix in (".html", ".css", ".js") and keep(p)], 40)
    study = _read([p for p in sorted(ROOT.glob("tools/*.py"))], 30)       # python NOT used for the exam
    return {"code_python": py, "md": md, "web": web}, study


def _write_part(root: Path, part: str, sources: dict) -> str:
    vd = root / part / "validation"
    vd.mkdir(parents=True)
    man = {"version": 8, "part": part, "dtype": "uint32", "sources": {}}
    for topic, docs in sources.items():
        name = f"{part}__{topic}"
        ids, starts = [], []
        for d in docs:
            starts.append(len(ids))
            ids += TOK.encode(d)
        np.array(ids, dtype=np.uint32).tofile(vd / f"{name}.bin")
        np.save(vd / f"{name}.idx.npy", np.array(starts, dtype=np.int64))
        man["sources"][name] = {"source": topic, "weight": 1.0 if topic != "md" else 0.5,
                                "train": {"documents": 0, "tokens": 0},
                                "validation": {"documents": len(docs), "tokens": len(ids)}}
    mf = root / part / f"manifest_v8_{part}.json"
    mf.write_text(json.dumps(man))
    return str(mf)


CORPUS, STUDY = _corpus()
MANS = [_write_part(TMP, "partA", {"code_python": CORPUS["code_python"], "md": CORPUS["md"][:20]}),
        _write_part(TMP, "partB", {"md": CORPUS["md"][20:], "web": CORPUS["web"]})]
EXAM_KW = dict(n_probe=6, n_exam=10, window=200, min_tokens=60, min_chars=150, seed=7, log=lambda *a: None)


def test_exam_is_seeded_sealed_and_topic_independent():
    ex = exam_core.sample_exam(MANS, TOK, **EXAM_KW)
    assert set(ex["topics"]) == {"code_python", "md", "web"}, ex["topics"].keys()
    ids = [p["id"] for p in exam_core.passages(ex)]
    assert len(ids) == len(set(ids)) and all(len(p["text"]) >= 150 for p in exam_core.passages(ex))
    for t, v in ex["topics"].items():
        assert len(v["exam"]) >= len(v["probe"]) > 0, (t, len(v["exam"]), len(v["probe"]))
        assert not {p["text"] for p in v["exam"]} & {p["text"] for p in v["probe"]}
    assert exam_core.canonical(ex) == exam_core.canonical(exam_core.sample_exam(MANS, TOK, **EXAM_KW))
    only_a = exam_core.sample_exam(MANS[:1], TOK, **EXAM_KW)        # a topic's sample ignores other topics
    assert only_a["topics"]["code_python"] == ex["topics"]["code_python"]
    path = str(TMP / "exam_v1.json")
    sha = exam_core.save_exam(ex, path)
    assert exam_core.load_exam(path, path + ".lock.json")["sha256"] == sha
    bad = json.load(open(path, encoding="utf-8"))
    bad["topics"]["md"]["exam"][0]["text"] += " "
    json.dump(bad, open(TMP / "tampered.json", "w", encoding="utf-8"))
    for args in ((str(TMP / "tampered.json"),), ):
        try:
            exam_core.load_exam(*args)
            raise AssertionError("tampered exam loaded")
        except ValueError:
            pass
    other = exam_core.sample_exam(MANS, TOK, **{**EXAM_KW, "seed": 8})
    exam_core.save_exam(other, str(TMP / "other.json"))
    try:
        exam_core.load_exam(str(TMP / "other.json"), path + ".lock.json")
        raise AssertionError("an exam that is not the locked one loaded")
    except ValueError:
        pass


def test_decontamination_finds_exam_text():
    ex = exam_core.load_exam(str(TMP / "exam_v1.json"))
    idx = exam_core.decontam_index(ex)
    p = ex["topics"]["md"]["exam"][0]["text"]
    assert exam_core.overlap(p, idx) == 1.0
    assert exam_core.overlap("a completely new sentence that is about cats and dogs and the weather " * 3, idx) == 0.0
    words = p.split()
    mixed = " ".join(words[:40] + ["zzq%d" % i for i in range(40)])
    assert 0.0 < exam_core.overlap(mixed, idx) < 1.0


def _model(seed=0):
    torch.manual_seed(seed)
    return ZyrnexaModelV8(CFG).eval()


def test_batched_scores_equal_one_by_one():
    m = _model()
    fwd, enc = exam_core.v8_fns(m, TOK)
    texts = [p["text"] for p in exam_core.passages(exam_core.load_exam(str(TMP / "exam_v1.json")))][:14]
    a = exam_core.score_texts(fwd, enc, texts, "cpu", max_batch_tokens=4096, ctx=CFG.context_length)
    b = exam_core.score_texts(fwd, enc, texts, "cpu", max_batch_tokens=1, ctx=CFG.context_length)
    for x, y in zip(a, b):
        assert x[1:] == y[1:] and abs(x[0] - y[0]) <= 1e-4 * abs(y[0]), (x, y)
    long = exam_core.score_texts(fwd, enc, [" ".join(texts)], "cpu", ctx=64)[0]   # longer than ctx: windows
    assert math.isfinite(long[0]) and long[0] > 0 and long[2] > 64
    assert exam_core.score_texts(fwd, enc, texts, "cpu", deadline=time.time() - 1) == [None] * len(texts)


def _train(m, texts, steps, lr=3e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = [t for d in texts for t in [2] + TOK.encode(d)]
    data = torch.tensor(ids)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    m.train()
    for _ in range(steps):
        s = torch.randint(0, len(data) - 129, (8,), generator=g)
        x = torch.stack([data[i:i + 128] for i in s]); y = torch.stack([data[i + 1:i + 129] for i in s])
        _, loss = m(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def _save(m, path, step, tokens):
    torch.save({"model": m.state_dict(), "config": CFG.to_dict(), "step": step, "tokens_seen": tokens,
                "best": None, "trainer": "test"}, path)


def test_worker_gate_and_gaps_end_to_end():
    ex_path = str(TMP / "exam_v1.json")
    a = _train(_model(), STUDY, 25)                                     # "s1": a little training (no exam text)
    _save(a, TMP / "ckA.pt", 100, 1_000_000_000)
    b = _train(a, STUDY, 40, seed=1)                                    # "s2": more of the same
    _save(b, TMP / "ckB.pt", 200, 2_000_000_000)
    out = TMP / "scores"; out.mkdir()
    for f in ("exam_core.py", "exam_worker.py"):
        (TMP / f).write_bytes((ROOT / "selfimprove" / f).read_bytes())
    for f, src in (("model_v8.py", "model/v8/model_v8.py"), ("tokenizer_v8.py", "tokenizer/v8/tokenizer_v8.py")):
        (TMP / f).write_bytes((ROOT / src).read_bytes())
    models = [{"kind": "zyrnexa", "path": str(TMP / f"ck{x}.pt"), "label": f"s{i}", "halves": ["exam"]}
              for i, x in ((1, "A"), (2, "B"))]
    models += [dict(m, halves=["probe"]) for m in models]
    job = {"work": str(TMP), "exam": ex_path, "tokenizer": str(TOKP), "device": "cpu", "max_batch_tokens": 2048,
           "deadline": time.time() + 600, "out": str(out), "models": models}
    (out / "job.json").write_text(json.dumps(job))
    procs = [subprocess.run([sys.executable, str(TMP / "exam_worker.py"), str(out / "job.json"), str(i), "2"],
                            capture_output=True, text=True, timeout=900) for i in range(2)]
    for p in procs:
        assert p.returncode == 0, p.stderr[-2000:]
    paths = sorted(exam_core.merge_parts(str(out)))
    s1, s2 = (exam_core.load_scores(p) for p in paths)
    n = len(exam_core.passages(exam_core.load_exam(ex_path)))
    assert s1["passages_scored"] == s2["passages_scored"] == n, (s1["passages_scored"], n)
    assert s1["step"] == 100 and s2["tokens_seen"] == 2_000_000_000
    v = gate.judge(s1, s2)
    assert v["topics"]["code_python"]["delta"] < 0, v["topics"]["code_python"]   # python study helped python
    back = gate.judge(s2, s1)                                                        # going back = forgetting python
    assert back["verdict"] == "FAIL" and any("code_python" in f for f in back["fails"]), back["fails"]
    ref = dict(s2, kind="reference", label="ref")
    g = gaps.analyse([s1, s2, ref], json.load(open(ex_path, encoding="utf-8")))
    assert set(g["topics"]) == {"code_python", "md", "web"} and g["prev"]["step"] == 100
    assert all(abs(r["behind"]) < 1e-9 for r in g["topics"].values())               # ours == the reference
    w0 = {t: m["mix_weight"] for t, m in json.load(open(ex_path, encoding="utf-8"))["meta"].items()}
    assert g["suggested_mix"] == {t: round(w, 4) for t, w in w0.items()}, (g["suggested_mix"], w0)   # nobody behind
    print(gate.show(v)); print(gaps.show(g))


def _fake_scores(ex, bpb_of, label, step, tokens, kind="zyrnexa", noise_seed=0, sha=None):
    rng = np.random.default_rng(noise_seed)
    per = {}
    for p in exam_core.passages(ex):
        nb = len(p["text"].encode("utf-8"))
        base = 1.0 + 0.2 * np.sin(hash(p["id"]) % 1000)                 # passage difficulty, same in every file
        per[p["id"]] = [nb * math.log(2) * base * bpb_of(p["topic"]) * (1 + 0.002 * rng.standard_normal()), nb, nb // 4]
    return {"exam_sha": sha or ex["sha256"], "kind": kind, "label": label, "step": step, "tokens_seen": tokens,
            "per_passage": per}


def test_gate_rules():
    ex = exam_core.load_exam(str(TMP / "exam_v1.json"))
    before = _fake_scores(ex, lambda t: 1.0, "a", 1, 1e9)
    better = _fake_scores(ex, lambda t: 0.97, "b", 2, 2e9, noise_seed=1)
    v = gate.judge(before, better)
    assert v["verdict"] == "PASS" and v["topics_better"] == 3, gate.show(v)
    forgot = _fake_scores(ex, lambda t: 1.06 if t == "web" else 0.97, "c", 2, 2e9, noise_seed=2)
    v = gate.judge(before, forgot)
    assert v["verdict"] == "FAIL" and any(f.startswith("forgot web") for f in v["fails"]), v["fails"]
    small = _fake_scores(ex, lambda t: 1.004 if t == "web" else 0.97, "d", 2, 2e9, noise_seed=3)
    v = gate.judge(before, small)
    assert v["verdict"] == "PASS" and v["notes"] and v["topics"]["web"]["flag"] == "worse (small)", gate.show(v)
    same_md = _fake_scores(ex, lambda t: 1.0 if t == "md" else 0.97, "e", 2, 2e9, noise_seed=4)
    v = gate.judge(before, same_md, targets=["md"])
    assert v["verdict"] == "FAIL" and any("target md" in f for f in v["fails"]), v["fails"]
    assert gate.judge(before, same_md, targets=["code_python"])["verdict"] == "PASS"
    worse = _fake_scores(ex, lambda t: 1.008, "f", 2, 2e9, noise_seed=5)        # each under the forget limit,
    v = gate.judge(before, worse)                                               # but worse everywhere
    assert v["verdict"] == "FAIL" and any(f.startswith("not better overall") for f in v["fails"]), v["fails"]
    for bad in (_fake_scores(ex, lambda t: 0.97, "x", 2, 2e9, sha="0" * 64),):
        try:
            gate.judge(before, bad)
            raise AssertionError("compared scores from different exams")
        except ValueError:
            pass
    shifted = json.loads(json.dumps(better))
    k = next(iter(shifted["per_passage"]))
    shifted["per_passage"][k][1] += 1
    try:
        gate.judge(before, shifted)
        raise AssertionError("compared different passages")
    except ValueError:
        pass


def test_gap_verdicts():
    ex = json.load(open(TMP / "exam_v1.json", encoding="utf-8"))
    s1 = _fake_scores(ex, {"code_python": 1.00, "md": 0.80, "web": 0.60}.get, "s1", 1, 1e9)
    s2 = _fake_scores(ex, {"code_python": 0.97, "md": 0.80, "web": 0.55}.get, "s2", 2, 2e9, noise_seed=1)
    ref = _fake_scores(ex, {"code_python": 0.90, "md": 0.70, "web": 0.56}.get, "ref", None, None, kind="reference",
                       noise_seed=2)
    g = gaps.analyse([s2, ref, s1], ex)
    t = g["topics"]
    assert list(t) == ["md", "code_python", "web"], list(t)                  # most behind first
    assert t["md"]["verdict"].startswith("behind, stalled")
    assert t["code_python"]["verdict"].startswith("behind, still improving")
    assert t["web"]["verdict"].startswith("level")
    mix, w0 = g["suggested_mix"], {t: m["mix_weight"] for t, m in ex["meta"].items()}
    assert mix["md"] > w0["md"] and mix["web"] < w0["web"], (mix, w0)          # most behind gains weight
    assert abs(sum(mix.values()) - sum(w0.values())) < 1e-3, (mix, w0)
    g1 = gaps.analyse([s2], ex)
    assert all(r["verdict"].startswith("one checkpoint") for r in g1["topics"].values())


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    order = ["test_exam_is_seeded_sealed_and_topic_independent"]          # writes the exam the others read
    tests.sort(key=lambda f: (f.__name__ not in order, f.__name__))
    for f in tests:
        f()
        print("ok", f.__name__, f"{time.time() - t0:.0f}s", flush=True)
    print(f"all {len(tests)} tests passed ({time.time() - t0:.0f}s)")
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)          # C: is short on space
