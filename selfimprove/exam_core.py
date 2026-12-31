"""ZYRNEXA self-improvement, part 1: the frozen exam.

The exam is a fixed set of text passages from V8's validation split (text the model never trains on), grouped by
topic (= the data source a passage came from: code_python, enwiki, nvd_cve ...). Every topic has two halves:
  probe  - used to FIND weak topics (gaps.py); fine to look at
  exam   - SEALED: used only by the gate (gate.py) to judge whether a change made the model better
The file is locked by a SHA-256 of its canonical form. Every score file records that hash, and the gate refuses
to compare scores taken on different exams. Anything the loop later studies is checked against the exam's
13-word shingles (decontamination), so the model is never trained on its own exam.

Scores are bits per byte (bpb): independent of the tokenizer, so later models (or outside measuring sticks) are
compared on exactly the same passages. Lower is better.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import time

import numpy as np

EXAM_VERSION = 1
BOS = 2
HALVES = ("exam", "probe")          # scoring order: the gate's half first


# ------------------------------------------------------------------ building the exam from validation splits
def _docs(vdir: str, name: str, dtype: str = "uint32"):
    arr = np.memmap(os.path.join(vdir, f"{name}.bin"), dtype=np.dtype(dtype), mode="r")
    off = np.load(os.path.join(vdir, f"{name}.idx.npy")).astype(np.int64).ravel()
    if off.size == 0 or off[-1] < arr.size:
        off = np.append(off, arr.size)
    if off[0] != 0:
        off = np.insert(off, 0, 0)
    return arr, off


def _trim(text: str, cut_start: bool, cut_end: bool) -> str:
    """drop the partial first / last line (or word) a window cut through"""
    if cut_start:
        j = text.find("\n")
        if 0 <= j < len(text) // 2:
            text = text[j + 1:]
        else:
            j = text.find(" ")
            if 0 <= j < len(text) // 5:
                text = text[j + 1:]
    if cut_end:
        j = text.rfind("\n")
        if j > len(text) // 2:
            text = text[:j]
        else:
            j = text.rfind(" ")
            if j > len(text) * 4 // 5:
                text = text[:j]
    return text.strip("\n")


def sample_exam(manifests: list[str], tok, n_probe: int = 24, n_exam: int = 40, window: int = 400,
                min_tokens: int = 120, min_chars: int = 300, seed: int = 20261230, log=print) -> dict:
    """Seeded sample of passages per topic. A topic's sample does not depend on which other topics exist."""
    entries: dict[str, list] = {}
    for mf in sorted(manifests):
        m = json.load(open(mf, encoding="utf-8"))
        vdir = os.path.join(os.path.dirname(mf), "validation")
        for name, e in sorted(m["sources"].items()):
            if e.get("validation", {}).get("tokens", 0) <= 0:
                continue
            entries.setdefault(e["source"], []).append((str(m.get("part", os.path.basename(mf))), name, vdir,
                                                        m.get("dtype", "uint32"), float(e.get("weight", 1.0))))
    topics, meta = {}, {}
    for topic in sorted(entries):
        r = random.Random(f"{seed}/{topic}")
        spans, arrs = [], {}
        for part, name, vdir, dt, _ in entries[topic]:
            arr, off = _docs(vdir, name, dt)
            arrs[(part, name)] = arr
            lens = off[1:] - off[:-1]
            for i in np.nonzero(lens >= min_tokens)[0].tolist():
                spans.append((part, name, i, int(off[i]), int(off[i + 1])))
        r.shuffle(spans)
        want, got, seen = n_probe + n_exam, [], set()
        for part, name, di, a, b in spans:
            if len(got) >= want:
                break
            start = a if b - a <= window else a + r.randrange(0, b - a - window + 1)
            end = min(b, start + window)
            ids = [int(x) for x in arrs[(part, name)][start:end] if int(x) > 3]
            text = _trim(tok.decode(ids), start > a, end < b)
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if len(text) < min_chars or h in seen:
                continue
            seen.add(h)
            got.append({"text": text, "src": [part, name, di, start - a]})
        if len(got) < 8:
            log(f"skip topic {topic}: only {len(got)} usable passages")
            continue
        k_exam = math.ceil(len(got) * n_exam / want)
        halves = {"exam": got[:k_exam], "probe": got[k_exam:]}
        for half, ps in halves.items():
            for k, p in enumerate(ps):
                p["id"] = f"{topic}/{half}/{k:03d}"
        topics[topic] = halves
        meta[topic] = {"docs_available": len(spans), "exam": len(halves["exam"]), "probe": len(halves["probe"]),
                       "chars": sum(len(p["text"]) for p in got),
                       "mix_weight": sum(w for *_, w in entries[topic])}
        log(f"{topic}: {len(spans)} docs -> exam {len(halves['exam'])} probe {len(halves['probe'])}")
    return {"version": EXAM_VERSION, "seed": seed, "window_tokens": window, "created": time.strftime("%Y-%m-%d %H:%M"),
            "topics": topics, "meta": meta}


# ------------------------------------------------------------------ the lock
def canonical(exam: dict) -> bytes:
    core = {"version": exam["version"],
            "topics": {t: {h: [[p["id"], p["text"]] for p in exam["topics"][t][h]] for h in HALVES}
                       for t in sorted(exam["topics"])}}
    return json.dumps(core, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def exam_sha(exam: dict) -> str:
    return hashlib.sha256(canonical(exam)).hexdigest()


def save_exam(exam: dict, path: str) -> str:
    exam["sha256"] = exam_sha(exam)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(exam, f, ensure_ascii=False)
    lock = {"sha256": exam["sha256"], "version": exam["version"], "created": exam["created"],
            "topics": {t: [len(v["exam"]), len(v["probe"])] for t, v in exam["topics"].items()}}
    with open(path + ".lock.json", "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=1)
    return exam["sha256"]


def load_exam(path: str, lock: str | None = None) -> dict:
    exam = json.load(open(path, encoding="utf-8"))
    sha = exam_sha(exam)
    if sha != exam.get("sha256"):
        raise ValueError(f"exam {path} was changed after it was sealed (sha {sha[:12]} != {str(exam.get('sha256'))[:12]})")
    if lock is not None:
        want = json.load(open(lock, encoding="utf-8"))["sha256"]
        if want != sha:
            raise ValueError(f"exam {path} is not the locked exam (sha {sha[:12]} != lock {want[:12]})")
    return exam


def passages(exam: dict, half: str | None = None) -> list[dict]:
    return [dict(p, topic=t, half=h) for t in sorted(exam["topics"]) for h in HALVES if half in (None, h)
            for p in exam["topics"][t][h]]


# ------------------------------------------------------------------ decontamination
def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def shingles(text: str, n: int = 13) -> set[int]:
    w = text.split()
    return {_h64(" ".join(w[i:i + n])) for i in range(max(0, len(w) - n + 1))}


def decontam_index(exam: dict, n: int = 13) -> set[int]:
    idx: set[int] = set()
    for p in passages(exam):
        idx |= shingles(p["text"], n)
    return idx


def overlap(text: str, index: set[int], n: int = 13) -> float:
    """share of the text's 13-word shingles that occur in the exam (0 = clean)"""
    s = shingles(text, n)
    return len(s & index) / len(s) if s else 0.0


# ------------------------------------------------------------------ scoring a model
def load_v8(ckpt_path: str, device: str = "cpu"):
    """V8 checkpoint (GPU or TPU format) -> fp32 eval model on `device`; weights stream from the mmapped file."""
    import torch
    from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    cfg = ZyrnexaConfigV8(**{**ck["config"], "gradient_checkpointing": False})
    with torch.device(device):
        m = ZyrnexaModelV8(cfg)
    m.load_state_dict(ck["model"], strict=True)
    info = {"step": ck.get("step"), "tokens_seen": ck.get("tokens_seen"), "best": ck.get("best"),
            "trainer": ck.get("trainer"), "params": sum(p.numel() for p in m.parameters())}
    del ck
    return m.float().eval(), cfg, info


def v8_fns(model, tok):
    """(forward, encode) for a ZYRNEXA V8 model: logits of the main head; <BOS> + text"""
    return (lambda x: model(x)[0]), (lambda t: [BOS] + tok.encode(t))


def hf_fns(model, htok):
    """(forward, encode) for an outside causal LM (measuring stick only), same convention as the compare runs"""
    bos = htok.bos_token_id if htok.bos_token_id is not None else htok.eos_token_id
    return (lambda x: model(x).logits), (lambda t: ([bos] if bos is not None else []) + htok(t, add_special_tokens=False)["input_ids"])


def score_texts(forward, encode, texts: list[str], device: str = "cpu", max_batch_tokens: int = 4096,
                ctx: int = 1024, deadline: float | None = None) -> list:
    """Per text: [nats, utf-8 bytes, tokens] of the model reading it. Batches are right-padded, which cannot change
    any real token's score in a causal model. None for texts not reached before `deadline` (time.time())."""
    import torch
    import torch.nn.functional as F
    enc = [encode(t) for t in texts]
    out: list = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    i = 0
    with torch.no_grad():
        while i < len(order):
            if deadline is not None and time.time() > deadline:
                break
            if len(enc[order[i]]) > ctx:                       # long text: overlapping windows, each token once
                j = order[i]
                out[j] = [_long_nats(forward, enc[j], ctx, device), len(texts[j].encode("utf-8")), len(enc[j]) - 1]
                i += 1
                continue
            grp = [order[i]]
            while i + len(grp) < len(order):
                nxt = order[i + len(grp)]
                if len(enc[nxt]) > ctx or len(enc[nxt]) * (len(grp) + 1) > max_batch_tokens:
                    break
                grp.append(nxt)
            L = len(enc[grp[-1]])
            x = torch.zeros((len(grp), L), dtype=torch.long)
            for r, j in enumerate(grp):
                x[r, :len(enc[j])] = torch.tensor(enc[j])
            x = x.to(device)
            logits = forward(x)
            for r, j in enumerate(grp):
                n = len(enc[j])
                out[j] = [float(F.cross_entropy(logits[r, :n - 1].float(), x[r, 1:n], reduction="sum")),
                          len(texts[j].encode("utf-8")), n - 1]
            del logits
            i += len(grp)
    return out


def _long_nats(forward, ids: list[int], ctx: int, device: str) -> float:
    import torch
    import torch.nn.functional as F
    total, scored, begin = 0.0, 1, 0
    while scored < len(ids):
        end = min(begin + ctx, len(ids))
        x = torch.tensor([ids[begin:end]], device=device)
        lg = forward(x)[0, :-1].float()
        off = scored - (begin + 1)
        total += float(F.cross_entropy(lg[off:], x[0, 1 + off:], reduction="sum"))
        scored = end
        begin = end - ctx // 2
    return total


# ------------------------------------------------------------------ reading score files
def load_scores(path: str) -> dict:
    s = json.load(open(path, encoding="utf-8"))
    for k in ("exam_sha", "per_passage"):
        if k not in s:
            raise ValueError(f"{path}: not a score file (no {k})")
    return s


def topic_bpb(scores: dict, half: str = "exam", ids: set | None = None) -> dict:
    """topic -> (bpb, passages used) over the passages of `half` present in the score file (and in `ids`)"""
    acc: dict[str, list] = {}
    for pid, v in scores["per_passage"].items():
        t, h, _ = pid.rsplit("/", 2)
        if h != half or v is None or (ids is not None and pid not in ids):
            continue
        a = acc.setdefault(t, [0.0, 0, 0])
        a[0] += v[0]; a[1] += v[1]; a[2] += 1
    return {t: (a[0] / math.log(2) / a[1], a[2]) for t, a in acc.items() if a[1]}


def merge_parts(out_dir: str) -> list[str]:
    """worker part files -> one scores_<label>.json per model (all halves and shards)"""
    merged: dict[str, dict] = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "part_*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        m = merged.setdefault(d["label"], {**{k: v for k, v in d.items() if k != "per_passage"}, "per_passage": {},
                                           "score_s": 0.0})
        if d["exam_sha"] != m["exam_sha"]:
            raise ValueError(f"{f}: part from another exam")
        m["per_passage"].update(d["per_passage"])
        m["score_s"] = round(m["score_s"] + d.get("score_s", 0.0), 1)
    paths = []
    for label, m in merged.items():
        m["passages_scored"] = sum(v is not None for v in m["per_passage"].values())
        m["passages_listed"] = len(m["per_passage"])
        path = os.path.join(out_dir, f"scores_{label}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(m, f)
        paths.append(path)
    return paths
