"""
ZYRNEXA scorecard: measures "smart", not just loss.

  .venv\\Scripts\\python.exe evaluation\\v6\\zx_eval.py --selftest              # harness check, no model
  .venv\\Scripts\\python.exe evaluation\\v6\\zx_eval.py --ckpt <best.pt> --name v5_step11k
  .venv\\Scripts\\python.exe evaluation\\v6\\zx_eval.py --download              # fetch HumanEval + MBPP once

Suites (pick with --suites, default code,sec,bpb):
  code       ZX-Code-50: 50 hand-written Python tasks with unit tests, greedy pass@1
  humaneval  OpenAI HumanEval (164), greedy pass@1       [needs --download]
  mbpp       MBPP sanitized test split (257), pass@1       [needs --download]
  sec        ZX-Sec-100: 4-option security/networking quiz, likelihood scoring (chance 25%)
  bpb        per-domain validation bits-per-byte on the training data's validation split

Generated code runs in a separate `python -I` process, in a fresh temp dir, with a timeout.
That is a guard against hangs and stray files, NOT a security sandbox. Only evaluate your own
checkpoints. Results are written to evaluation/v6/results/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EVAL_DATA = ROOT / "data" / "eval"
sys.path.insert(0, str(ROOT / "model" / "v5"))
sys.path.insert(0, str(ROOT / "tokenizer" / "v4"))
sys.path.insert(0, str(ROOT / "tokenizer" / "v6"))

DOWNLOADS = {
    "humaneval.parquet": "https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet",
    "mbpp_sanitized_test.parquet": "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/sanitized/test-00000-of-00001.parquet",
}


# ------------------------------------------------------------------ data
def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def download() -> None:
    EVAL_DATA.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        dst = EVAL_DATA / name
        if dst.exists():
            print("have", dst)
            continue
        print("downloading", url)
        req = urllib.request.Request(url, headers={"User-Agent": "zyrnexa-eval"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dst.write_bytes(r.read())
    print("done")


def humaneval_tasks() -> list[dict]:
    import pyarrow.parquet as pq
    rows = pq.read_table(EVAL_DATA / "humaneval.parquet").to_pylist()
    return [{"id": r["task_id"], "prompt": r["prompt"], "entry_point": r["entry_point"],
             "test_code": r["test"] + f"\ncheck({r['entry_point']})\n", "solution": r["canonical_solution"],
             "mode": "body"} for r in rows]


def mbpp_tasks() -> list[dict]:
    import pyarrow.parquet as pq
    rows = pq.read_table(EVAL_DATA / "mbpp_sanitized_test.parquet").to_pylist()
    out = []
    for r in rows:
        prompt = f'"""\n{r["prompt"]}\n{r["test_list"][0]}\n"""\n'
        setup = (r.get("test_imports") or [])
        out.append({"id": f"mbpp/{r['task_id']}", "prompt": prompt, "solution": r["code"],
                    "test_code": "\n".join(setup + r["test_list"]) + "\n", "mode": "program"})
    return out


def zx_code_tasks() -> list[dict]:
    return [dict(t, test_code="\n".join(f"assert {a}" for a in t["tests"]) + "\n", mode="body")
            for t in load_jsonl(HERE / "zx_code_50.jsonl")]


# ------------------------------------------------------------------ completion handling
def truncate(completion: str, mode: str) -> str:
    """Cut a raw completion where the solution ends.
    body:    keep the indented function body; stop at the first non-indented, non-empty line.
    program: keep top-level def/class/import blocks; stop at any other top-level statement."""
    lines, kept = completion.split("\n"), []
    for i, line in enumerate(lines):
        top = line[:1] not in ("", " ", "\t")
        if mode == "body" and top:
            break
        # program mode keeps defs, imports, constants and comments; it stops at test/usage code
        if mode == "program" and top and line.startswith(("assert", "print(", "if __name__", '"""', "'''")):
            break
        kept.append(line)
    return "\n".join(kept).rstrip() + "\n"


def run_program(code: str, timeout: float = 10.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="zx_eval_") as d:
        f = Path(d) / "prog.py"
        f.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, text=True,
                               timeout=timeout, encoding="utf-8", errors="replace")
            return p.returncode == 0, (p.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def program_for(task: dict, completion: str) -> str:
    if task["mode"] == "body":
        return task["prompt"] + completion + "\n\n" + task["test_code"]
    return completion + "\n\n" + task["test_code"]


# ------------------------------------------------------------------ model
class Model:
    def __init__(self, ckpt: Path, threads: int) -> None:
        from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5
        import importlib
        torch.set_num_threads(threads)
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        # pick the tokenizer whose file hash the checkpoint recorded (v4 for V4/V5, v6 for V6;
        # v6 path comes from ZX_TOKENIZER or tokenizer/v6/tokenizer_v6.json)
        want, self.tok, seen = ck.get("tokenizer_sha256"), None, []
        for ver in ("v4", "v6"):
            try:
                mod = importlib.import_module(f"tokenizer_{ver}")
                sha = mod.file_sha256(mod.TOKENIZER_PATH)
            except (FileNotFoundError, ImportError) as e:
                seen.append(f"{ver}: {e}")
                continue
            seen.append(f"{ver}: {sha[:12]}")
            if want is None or sha == want:
                self.tok = getattr(mod, f"ZyrnexaTokenizer{ver.upper()}").load()
                print(f"tokenizer: {ver} ({mod.TOKENIZER_PATH})", flush=True)
                break
        if self.tok is None:
            raise SystemExit(f"no tokenizer matches checkpoint sha {str(want)[:12]}; found {seen}")
        cfg = ZyrnexaConfigV5(**{**ck["config"], "gradient_checkpointing": False})
        self.m = ZyrnexaModelV5(cfg)
        missing, unexpected = self.m.load_state_dict(ck["model"], strict=False)
        if missing or unexpected:
            raise SystemExit(f"weights do not match model: {missing[:3]} {unexpected[:3]}")
        self.m.eval()
        self.ctx = cfg.context_length
        self.step = ck.get("step")
        self.bos = 2
        self.eos = 3

    @torch.no_grad()
    def complete(self, prompt: str, mode: str, max_new: int) -> str:
        ids = [self.bos] + self.tok.encode(prompt)
        start = len(ids)
        for i in range(max_new):
            x = torch.tensor([ids[-self.ctx:]])
            nxt = int(self.m(x)[0][0, -1].argmax())
            if nxt == self.eos:
                break
            ids.append(nxt)
            if i % 8 == 7:  # stop early once the solution is complete
                text = self.tok.decode(ids[start:])
                if truncate(text, mode) != text.rstrip() + "\n" and "\n" in text:
                    break
        return truncate(self.tok.decode(ids[start:]), mode)

    @torch.no_grad()
    def option_logprobs(self, prompt: str, options: list[str]) -> list[tuple[float, int]]:
        p = [self.bos] + self.tok.encode(prompt)
        out = []
        for o in options:
            oi = self.tok.encode(o)
            seq = (p + oi)[-self.ctx:]
            logits = self.m(torch.tensor([seq[:-1]]))[0][0].float()
            lp = F.log_softmax(logits, -1)
            n = len(oi)
            tgt = torch.tensor(seq[-n:])
            out.append((float(lp[-n:].gather(1, tgt[:, None]).sum()), len(o.encode("utf-8"))))
        return out


# ------------------------------------------------------------------ suites
def code_suite(model: Model | None, tasks: list[dict], max_new: int, label: str) -> dict:
    passed, details, t0 = 0, [], time.time()
    for i, t in enumerate(tasks):
        # selftest: reference solution + trailing junk must survive truncate() and pass the tests
        comp = model.complete(t["prompt"], t["mode"], max_new) if model else truncate(
            t["solution"].rstrip("\n") + "\n\n" + ("raise" if t["mode"] == "body" else "assert False, ") +
            " SystemExit('junk after solution was not cut')\n", t["mode"])
        ok, err = run_program(program_for(t, comp))
        passed += ok
        details.append({"id": t["id"], "pass": ok, "completion": comp[:600], "error": "" if ok else err})
        if (i + 1) % 10 == 0:
            print(f"  {label}: {i + 1}/{len(tasks)} done, {passed} passed ({time.time() - t0:.0f}s)", flush=True)
    return {"pass@1": passed / max(len(tasks), 1), "passed": passed, "total": len(tasks), "details": details}


def sec_suite(model: Model | None) -> dict:
    qs = load_jsonl(HERE / "zx_sec_100.jsonl")
    correct = correct_norm = correct_pmi = longest = 0
    details = []
    for q in qs:
        if model is None:  # selftest: oracle must score 100%
            pick = pick_norm = pick_pmi = q["answer"]
        else:
            lps = model.option_logprobs(f"Question: {q['question']}\nAnswer:", [" " + o for o in q["options"]])
            pick = max(range(4), key=lambda k: lps[k][0])
            pick_norm = max(range(4), key=lambda k: lps[k][0] / lps[k][1])
            # PMI: how much the QUESTION raises each option's likelihood. Cancels option length
            # and generic-phrase priors (the raw/norm scores are length-biased on this set).
            base = model.option_logprobs("Answer:", [" " + o for o in q["options"]])
            pick_pmi = max(range(4), key=lambda k: lps[k][0] - base[k][0])
        correct += pick == q["answer"]
        correct_norm += pick_norm == q["answer"]
        correct_pmi += pick_pmi == q["answer"]
        longest += max(range(4), key=lambda k: len(q["options"][k])) == q["answer"]
        details.append({"id": q["id"], "pick": pick, "pick_norm": pick_norm, "pick_pmi": pick_pmi, "answer": q["answer"]})
    n = len(qs)
    return {"acc_pmi": correct_pmi / n, "acc": correct / n, "acc_norm": correct_norm / n, "chance": 0.25,
            "pick_longest_baseline": longest / n, "total": n,
            "note": "acc_pmi is the headline (length-neutral). acc/acc_norm are length-biased: the correct "
                    "option is the longest in many questions, see pick_longest_baseline.", "details": details}


def bpb_suite(model: Model) -> dict:
    sys.path.insert(0, str(ROOT / "training" / "v5"))
    import train_v5 as tv
    names = list(json.loads((tv.DATA_DIR / "manifest_v4.json").read_text())["sources"])
    val = {n: tv.TokenSource("validation", n) for n in names}
    byte_len = torch.tensor([len(model.tok.id_to_bytes.get(i, b"")) for i in range(model.tok.vocab_size)],
                            dtype=torch.float64)
    batches = tv.fixed_val_batches(val, model.ctx, 8, 2)
    ev = tv.evaluate(model.m, batches, byte_len, torch.device("cpu"), None)
    model.m.eval()
    return ev


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--suites", default="code,sec,bpb")
    ap.add_argument("--limit", type=int, default=0, help="max tasks per code suite (0 = all)")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--selftest", action="store_true", help="score reference solutions / oracle answers")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        download()
        return 0

    suites = a.suites.split(",")
    model = None if a.selftest else Model(a.ckpt, a.threads)
    lim = (lambda xs: xs[:a.limit] if a.limit else xs)
    card = {"checkpoint": str(a.ckpt) if a.ckpt else "SELFTEST", "step": getattr(model, "step", None),
            "date": time.strftime("%Y-%m-%d %H:%M"), "greedy": True, "max_new_tokens": a.max_new}
    if "code" in suites:
        card["zx_code_50"] = code_suite(model, lim(zx_code_tasks()), a.max_new, "zx-code")
    if "humaneval" in suites:
        card["humaneval"] = code_suite(model, lim(humaneval_tasks()), a.max_new, "humaneval")
    if "mbpp" in suites:
        card["mbpp"] = code_suite(model, lim(mbpp_tasks()), a.max_new, "mbpp")
    if "sec" in suites:
        card["zx_sec_100"] = sec_suite(model)
    if "bpb" in suites and model is not None:
        card["val"] = bpb_suite(model)

    print("\n==== ZYRNEXA SCORECARD", card["checkpoint"], "step", card["step"])
    for k in ("zx_code_50", "humaneval", "mbpp"):
        if k in card:
            print(f"  {k:12s} pass@1 {card[k]['pass@1'] * 100:5.1f}%  ({card[k]['passed']}/{card[k]['total']})")
    if "zx_sec_100" in card:
        s = card["zx_sec_100"]
        print(f"  zx_sec_100   acc_pmi {s['acc_pmi'] * 100:5.1f}%  (chance 25%; raw {s['acc'] * 100:.0f}%, "
              f"norm {s['acc_norm'] * 100:.0f}%, pick-longest {s['pick_longest_baseline'] * 100:.0f}% are length-biased)")
    if "val" in card:
        print(f"  val loss     {card['val']['mean_loss']:.4f}  | " +
              " ".join(f"{n} {v['bpb']:.3f}" for n, v in card["val"].items() if n != "mean_loss"))
    name = a.name or ("selftest" if a.selftest else a.ckpt.stem)
    out = HERE / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(card, indent=1), encoding="utf-8")
    print("  saved", out)
    if a.selftest:
        bad = [k for k in ("zx_code_50", "humaneval", "mbpp") if k in card and card[k]["pass@1"] < 1.0]
        bad += ["zx_sec_100"] if "zx_sec_100" in card and card["zx_sec_100"]["acc_pmi"] < 1.0 else []
        for k in bad:
            if k != "zx_sec_100":
                for dd in card[k]["details"]:
                    if not dd["pass"]:
                        print("   FAIL", dd["id"], dd["error"][-200:])
        print("SELFTEST", "PASSED" if not bad else f"FAILED: {bad}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
