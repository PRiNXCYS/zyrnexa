"""ZYRNEXA Phase-1 scorecard: one number per checklist item, from standard public test sets the model never trains on.

  python evaluation/v8/scorecard.py --selftest                  # plumbing check: tiny random model, built-in rows
  (on Kaggle the builder tools/build_kaggle_scorecard.py embeds this file and runs it on the latest V8 checkpoint
   and on a few public models of similar size as measuring sticks)

Suite            checklist item              how it is scored                                   chance
arc_easy         Scientific reasoning        4-way multiple choice, length-normalised logprob   25%
arc_challenge    Scientific reasoning        same, harder questions                             25%
sciq             Scientific reasoning        4-way, with the support paragraph                  25%
hellaswag        Common sense / world model  pick the right ending of an everyday scene        25%
winogrande       Common sense / world model  fill the blank with the right person/thing        50%
boolq            Language understanding      yes/no about a passage                             ~62% (majority "yes")
lambada          Language understanding      predict the last word of a passage (greedy exact)   ~0%
gsm8k            Mathematical intelligence   grade-school word problems, 5 worked examples, final number  0%
humaneval        Programming intelligence    write the function, its tests are RUN, pass@1     0%
mbpp             Programming intelligence    same, short Python tasks                           0%
Multiple choice = the answer whose text the model finds most likely. Generated code runs in a separate `python -I`
process in a temp dir with a timeout (a hang guard, not a sandbox: only our own checkpoints / known public models).
"""
from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SUITES = {
    "arc_easy": ("Scientific reasoning", 0.25), "arc_challenge": ("Scientific reasoning", 0.25),
    "sciq": ("Scientific reasoning", 0.25), "hellaswag": ("Common sense / world model", 0.25),
    "winogrande": ("Common sense / world model", 0.5), "boolq": ("Language understanding", 0.62),
    "lambada": ("Language understanding", 0.0), "gsm8k": ("Mathematical intelligence", 0.0),
    "humaneval": ("Programming intelligence", 0.0), "mbpp": ("Programming intelligence", 0.0),
}
GEN_SUITES = ("gsm8k", "humaneval", "mbpp")
MAX_NEW = {"gsm8k": 256, "code": 384}          # new tokens per answer (the selftest makes these tiny)


# ------------------------------------------------------------------ models: anything with ids(), logits(), decode()
class LM:
    """wraps a causal LM: encode(text)->ids, forward(ids tensor)->logits, decode(ids)->text"""
    def __init__(self, name, encode, decode, forward, ctx, dev, bos=None, eos=None):
        self.name, self.encode, self.decode, self.fwd, self.ctx, self.dev = name, encode, decode, forward, ctx, dev
        self.bos, self.eos = bos, eos

    @torch.no_grad()
    def cont_logprob(self, ctx: str, cont: str):
        """(sum logprob of cont given ctx, all greedy?) ; ctx is cut from the left to fit"""
        a = ([self.bos] if self.bos is not None else []) + self.encode(ctx); b = self.encode(cont)
        if not b:
            return 0.0, True
        ids = (a + b)[-self.ctx:]
        nb = min(len(b), len(ids) - 1)
        x = torch.tensor([ids], device=self.dev)
        lg = self.fwd(x)[0, -nb - 1:-1].float()
        tgt = x[0, -nb:]
        lp = F.log_softmax(lg, -1).gather(1, tgt[:, None]).sum().item()
        return lp, bool((lg.argmax(-1) == tgt).all())

    @torch.no_grad()
    def generate(self, prompt: str, max_new: int, stop: tuple):
        ids = ([self.bos] if self.bos is not None else []) + self.encode(prompt)
        out = []
        for _ in range(max_new):
            x = torch.tensor([ids[-self.ctx:]], device=self.dev)
            nxt = int(self.fwd(x)[0, -1].argmax())
            if nxt == self.eos:
                break
            ids.append(nxt); out.append(nxt)
            if len(out) % 8 == 0:
                txt = self.decode(out)
                if any(s in txt for s in stop):
                    break
        txt = self.decode(out)
        for s in stop:
            if s in txt:
                txt = txt[:txt.index(s)]
        return txt


# ------------------------------------------------------------------ data (Hugging Face datasets; built-in rows for --selftest)
def _hf(path, name=None, split="test"):
    from datasets import load_dataset
    return load_dataset(path, name, split=split)


def _hs_clean(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def load(suite, n, seed=0):
    """multiple choice rows: dict(ctxs=[..] or ctx, choices=[..], gold=i); generation rows: suite-specific dicts"""
    rows = []
    if suite in ("arc_easy", "arc_challenge"):
        for r in _hf("allenai/ai2_arc", "ARC-Easy" if suite == "arc_easy" else "ARC-Challenge"):
            if r["answerKey"] in r["choices"]["label"]:
                rows.append(dict(ctx=f"Question: {r['question']}\nAnswer:", choices=[" " + c for c in r["choices"]["text"]],
                                 gold=r["choices"]["label"].index(r["answerKey"])))
    elif suite == "sciq":
        for r in _hf("allenai/sciq"):
            ch = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
            order = random.Random(r["question"]).sample(range(4), 4)
            rows.append(dict(ctx=f"{r['support'].strip()}\nQuestion: {r['question']}\nAnswer:".lstrip(),
                             choices=[" " + ch[i] for i in order], gold=order.index(3)))
    elif suite == "hellaswag":
        for r in _hf("Rowan/hellaswag", split="validation"):
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            rows.append(dict(ctx=_hs_clean(r["activity_label"] + ": " + ctx),
                             choices=[" " + _hs_clean(e) for e in r["endings"]], gold=int(r["label"])))
    elif suite == "winogrande":
        for r in _hf("allenai/winogrande", "winogrande_xl", split="validation"):
            i = r["sentence"].index("_")
            rows.append(dict(ctxs=[r["sentence"][:i] + r["option1"], r["sentence"][:i] + r["option2"]],
                             choices=[r["sentence"][i + 1:]] * 2, gold=int(r["answer"]) - 1))
    elif suite == "boolq":
        for r in _hf("google/boolq", split="validation"):
            rows.append(dict(ctx=f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:", choices=[" no", " yes"],
                             gold=int(r["answer"])))
    elif suite == "lambada":
        for r in _hf("EleutherAI/lambada_openai", "default"):
            t = r["text"]; i = t.rstrip().rfind(" ")
            rows.append(dict(ctx=t[:i], target=t[i:]))
    elif suite == "gsm8k":
        tr = _hf("openai/gsm8k", "main", split="train")
        shots = "".join(f"Question: {tr[i]['question']}\nAnswer: {tr[i]['answer']}\n\n" for i in range(5))
        for r in _hf("openai/gsm8k", "main"):
            rows.append(dict(prompt=shots + f"Question: {r['question']}\nAnswer:", gold=r["answer"].split("####")[-1].strip()))
    elif suite == "humaneval":
        for r in _hf("openai/openai_humaneval"):
            rows.append(dict(prompt=r["prompt"], test=r["test"] + f"\ncheck({r['entry_point']})\n", mode="body"))
    elif suite == "mbpp":
        for r in _hf("google-research-datasets/mbpp", "sanitized"):
            p = f'"""\n{r["prompt"]}\n{r["test_list"][0]}\n"""\n'
            rows.append(dict(prompt=p, test="\n".join(r["test_imports"] + r["test_list"]) + "\n", mode="program"))
    if n and len(rows) > n:
        rows = random.Random(seed).sample(rows, n)
    return rows


def selftest_rows(suite):
    mc = [dict(ctx="Question: What do plants need to make food?\nAnswer:", choices=[" sunlight", " rocks", " noise", " sand"], gold=0),
          dict(ctx="Question: Which is a liquid?\nAnswer:", choices=[" ice", " water", " wood", " iron"], gold=1)]
    return {"winogrande": [dict(ctxs=["The cup fell because the cup", "The cup fell because the table"], choices=[" was slippery."] * 2, gold=0)],
            "boolq": [dict(ctx="Water is wet.\nQuestion: is water wet?\nAnswer:", choices=[" no", " yes"], gold=1)],
            "lambada": [dict(ctx="She opened the door and walked into the", target=" room")],
            "gsm8k": [dict(prompt="Question: What is 2 plus 3?\nAnswer:", gold="5")],
            "humaneval": [dict(prompt='def add(a, b):\n    """return a + b"""\n', test="assert add(2, 3) == 5\n", mode="body"),
                          dict(prompt='def one():\n    """1"""\n', test="assert one() == 1\n", mode="body")],
            "mbpp": [dict(prompt='"""\nWrite a function to double x.\nassert dbl(2) == 4\n"""\n', test="assert dbl(2) == 4\n", mode="program")],
            }.get(suite, mc)


# ------------------------------------------------------------------ scoring
def run_code(code, timeout=10.0):
    with tempfile.TemporaryDirectory(prefix="zx_sc_") as d:
        f = Path(d) / "prog.py"; f.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def cut_code(c, mode):
    keep = []
    for line in c.split("\n"):
        top = line[:1] not in ("", " ", "\t")
        if mode == "body" and top:
            break
        if mode == "program" and top and line.startswith(("assert", "print(", "if __name__", '"""', "'''")):
            break
        keep.append(line)
    return "\n".join(keep).rstrip() + "\n"


def last_number(t):
    m = re.findall(r"-?\d[\d,]*\.?\d*", t.split("Question:")[0])
    return m[-1].replace(",", "").rstrip(".") if m else None


def score(lm: LM, suite, rows, deadline):
    t0 = time.time(); ok = okn = done = 0
    for r in rows:
        if done and time.time() > deadline:
            break
        if suite == "lambada":
            ok += lm.cont_logprob(r["ctx"], r["target"])[1]
        elif suite == "gsm8k":
            g = lm.generate(r["prompt"], MAX_NEW["gsm8k"], ("\n\nQuestion:", "\nQuestion:"))
            p = last_number(g)
            try:
                ok += p is not None and abs(float(p) - float(r["gold"].replace(",", ""))) < 1e-6
            except ValueError:
                pass
        elif suite in ("humaneval", "mbpp"):
            g = lm.generate(r["prompt"], MAX_NEW["code"], ("\ndef test", "\nif __name__", "\n#", "\nprint(") if r["mode"] == "body" else ("\nassert", "\nprint(", "\nif __name__"))
            code = (r["prompt"] + cut_code(g, "body")) if r["mode"] == "body" else cut_code(g, "program")
            ok += run_code(code + "\n" + r["test"])
        else:
            ctxs = r.get("ctxs") or [r["ctx"]] * len(r["choices"])
            lps = [lm.cont_logprob(c, ch)[0] for c, ch in zip(ctxs, r["choices"])]
            ok += int(max(range(len(lps)), key=lambda i: lps[i]) == r["gold"])
            norm = [lp / max(1, len(ch)) for lp, ch in zip(lps, r["choices"])]
            okn += int(max(range(len(norm)), key=lambda i: norm[i]) == r["gold"])
        done += 1
    res = dict(n=done, acc=round(ok / max(1, done), 4), sec=round(time.time() - t0, 1))
    if suite not in GEN_SUITES and suite != "lambada":
        res["acc_norm"] = round(okn / max(1, done), 4)
    res["score"] = res.get("acc_norm", res["acc"]) if suite in ("arc_easy", "arc_challenge", "sciq", "hellaswag") else res["acc"]
    res["item"], res["chance"] = SUITES[suite]
    return res


def card(lm: LM, suites, n_mc, n_gen, budget_s, data=load):
    out = {}; end = time.time() + budget_s
    for s in suites:
        rows = data(s) if data is selftest_rows else data(s, n_gen if s in GEN_SUITES else n_mc)
        share = (end - time.time()) / max(1, len(suites) - len(out))       # each suite gets a fair share of what is left
        out[s] = score(lm, s, rows, time.time() + share)
        print(f"  {lm.name} {s}: {out[s]}", flush=True)
    return out


def selftest():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model" / "v8"))
    from model_v8 import PRESETS as CONFIGS, ZyrnexaModelV8
    torch.manual_seed(0)
    cfg = CONFIGS["tiny"]; m = ZyrnexaModelV8(cfg).eval()
    enc = lambda t: [b % cfg.vocab_size for b in t.encode("utf-8")]          # byte "tokenizer" for the check
    dec = lambda ids: bytes(i for i in ids if i < 256).decode("utf-8", "replace")
    fwd = lambda x: m(x)[0] if isinstance(m(x), tuple) else m(x)
    lm = LM("tiny-random", enc, dec, fwd, cfg.context_length, "cpu", eos=None)
    MAX_NEW.update(gsm8k=12, code=12)
    res = card(lm, list(SUITES), 0, 0, 120, data=selftest_rows)
    assert set(res) == set(SUITES) and all(0 <= r["acc"] <= 1 and r["n"] >= 1 for r in res.values()), res
    assert run_code("assert 1 + 1 == 2\n") and not run_code("assert False\n"), "code runner"
    assert last_number("so the total is 1,234.\n\nQuestion: x") == "1234", last_number("so the total is 1,234.")
    print("selftest passed")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
