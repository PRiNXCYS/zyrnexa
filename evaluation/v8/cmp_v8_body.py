# ---------------- FAIR COMPARISON: ZYRNEXA V8 vs public models, bits per byte on identical held-out text ----------------
# Outside models are used ONLY as a measuring stick; nothing here trains ZYRNEXA.
# Expects (set by the generated header): WORK, SOURCES, HF_MODELS [(name, mode)], N_DOCS, CHARS, TIME_LIMIT_H
import os, sys, glob, time, json, math, shutil
import numpy as np, torch, torch.nn.functional as F
t0 = time.time()
sys.path.insert(0, WORK)
INPUT = os.environ.get("ZX_INPUT", "/kaggle/input")
OUTD = os.environ.get("ZX_OUT", "/kaggle/working")
tokp = glob.glob(os.path.join(INPUT, "**", "tokenizer_v8_128k_g3.json"), recursive=True)
ckps = glob.glob(os.path.join(INPUT, "**", "checkpoints", "v8", "latest.pt"), recursive=True)
mans = sorted(glob.glob(os.path.join(INPUT, "**", "manifest_v8_*.json"), recursive=True))
assert tokp and ckps and mans, (tokp, ckps, mans)
os.environ["ZX_TOKENIZER"] = tokp[0]
from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8
import tokenizer_v8
tok = tokenizer_v8.ZyrnexaTokenizerV8.load(tokp[0])
NG = torch.cuda.device_count()
DEV = "cuda" if NG else "cpu"
torch.set_num_threads(os.cpu_count() or 4)
results, meta = {}, {}


def save():
    srcs = list(texts)
    lines = ["| model | " + " | ".join(srcs) + " | avg |", "|---|" + "---|" * (len(srcs) + 1)]
    for m, r in results.items():
        vals = [r.get(s, float("nan")) for s in srcs]
        lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {np.nanmean(vals):.3f} |")
    table = "\n".join(lines)
    json.dump({"chars_per_passage": CHARS, "passages_per_source": N_DOCS, "results": results, "meta": meta},
              open(os.path.join(OUTD, "compare_v8.json"), "w"), indent=1)
    open(os.path.join(OUTD, "compare_v8.md"), "w").write(table + "\n")
    return table


# ---- 1. identical held-out passages (V8's validation split: never trained on) ----
texts = {}
for want in SOURCES:
    docs = []
    for mf in mans:
        m = json.load(open(mf))
        for name, e in m["sources"].items():
            if e.get("source") != want or e["validation"]["tokens"] <= 0 or len(docs) >= N_DOCS:
                continue
            vd = os.path.join(os.path.dirname(mf), "validation")
            arr = np.memmap(os.path.join(vd, f"{name}.bin"), dtype=np.uint32, mode="r")
            off = np.load(os.path.join(vd, f"{name}.idx.npy")).astype(np.int64).ravel()
            if off.size == 0 or off[-1] < arr.size:
                off = np.append(off, arr.size)
            if off[0] != 0:
                off = np.insert(off, 0, 0)
            for a_, b_ in zip(off[:-1], off[1:]):
                seg = [int(x) for x in arr[a_:min(b_, a_ + 1500)] if int(x) > 3]
                if len(seg) < 100:
                    continue
                t = tok.decode(seg)[:CHARS]
                if len(t) >= CHARS * 0.9:
                    docs.append(t)
                if len(docs) >= N_DOCS:
                    break
    if docs:
        texts[want] = docs
    print(f"{want}: {len(docs)} passages of ~{CHARS} chars", flush=True)
assert texts, "no passages found"
json.dump({k: v[:2] for k, v in texts.items()}, open(os.path.join(OUTD, "example_passages_v8.json"), "w"), indent=1)


def bpb_of(score_fn):
    out = {}
    for src, docs in texts.items():
        nats, nbytes = 0.0, 0
        for d in docs:
            nats += score_fn(d)
            nbytes += len(d.encode("utf-8"))
        out[src] = round(nats / math.log(2) / nbytes, 4)
    return out


# ---- 2. ZYRNEXA V8 (highest-step latest.pt attached) ----
def ck_step(p):
    try:
        return int(torch.load(p, map_location="cpu", weights_only=True, mmap=True).get("step", -1))
    except Exception:
        return -1


ckp = max(ckps, key=ck_step)
CK = torch.load(ckp, map_location="cpu", weights_only=True, mmap=True)
cfg = ZyrnexaConfigV8(**{**CK["config"], "gradient_checkpointing": False})
zx = ZyrnexaModelV8(cfg)
zx.load_state_dict({k: v.float() for k, v in CK["model"].items()}, strict=True)
ZX_STEP, ZX_TOK = CK.get("step"), CK.get("tokens_seen")
del CK
zx.eval().to(DEV)
CTX = cfg.context_length
print("ckpt", ckp, "step", ZX_STEP, "tokens", ZX_TOK, "ctx", CTX, flush=True)


@torch.no_grad()
def zx_nats(text):
    """Total nats; long texts use overlapping windows (stride ctx/2), every token scored once."""
    ids = [2] + tok.encode(text)
    total, scored, begin = 0.0, 1, 0
    while scored < len(ids):
        end = min(begin + CTX, len(ids))
        x = torch.tensor([ids[begin:end]], device=DEV)
        logits = zx(x)[0].float()[0, :-1]
        off = scored - (begin + 1)
        total += float(F.cross_entropy(logits[off:], x[0, 1 + off:], reduction="sum"))
        scored = end
        begin = end - CTX // 2
    return total


ZX_PARAMS = sum(p.numel() for p in zx.parameters())
key = f"ZYRNEXA-V8 {ZX_PARAMS/1e9:.2f}B (step {ZX_STEP})"
results[key] = bpb_of(zx_nats)
meta[key] = {"params_b": round(ZX_PARAMS / 1e9, 3), "tokens_seen": ZX_TOK, "ckpt": ckp}
print(key, results[key], f"{time.time()-t0:.0f}s", flush=True)
print(save(), flush=True)
del zx
torch.cuda.empty_cache()

# ---- 3. public models (measuring sticks), smallest first; partial results saved after each ----
from transformers import AutoTokenizer, AutoModelForCausalLM
HF_CACHE = os.path.expanduser("~/.cache/huggingface/hub")
for name, mode in HF_MODELS:
    if time.time() - t0 > TIME_LIMIT_H * 3600:
        print("time limit reached, skipping", name, flush=True)
        meta[name] = {"skipped": "time limit"}
        continue
    try:
        ht = AutoTokenizer.from_pretrained(name)
        kw = {"low_cpu_mem_usage": True}
        if mode == "fp32":
            kw["torch_dtype"] = torch.float32
        elif mode == "fp16":
            kw["torch_dtype"] = torch.float16
        elif mode == "int8":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        if NG and mode != "fp32":
            kw["device_map"] = "auto"
        hm = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
        if "device_map" not in kw:
            hm = hm.to(DEV)
        dev0 = next(hm.parameters()).device
        bos = ht.bos_token_id if ht.bos_token_id is not None else ht.eos_token_id
        maxctx = min(getattr(hm.config, "max_position_embeddings", None) or getattr(hm.config, "n_positions", 2048), 2048)

        @torch.no_grad()
        def hf_nats(text):
            ids = ([bos] if bos is not None else []) + ht(text, add_special_tokens=False)["input_ids"]
            stride, total, scored = maxctx // 2, 0.0, 1
            if len(ids) <= maxctx:
                x = torch.tensor([ids], device=dev0)
                logits = hm(x).logits.float()[0, :-1]
                return float(F.cross_entropy(logits, x[0, 1:], reduction="sum"))
            while scored < len(ids):
                end = min(scored + stride, len(ids))
                start = max(0, end - maxctx)
                x = torch.tensor([ids[start:end]], device=dev0)
                logits = hm(x).logits.float()[0, :-1]
                tgt, k = x[0, 1:], end - scored
                total += float(F.cross_entropy(logits[-k:], tgt[-k:], reduction="sum"))
                scored = end
            return total

        n = sum(p.numel() for p in hm.parameters()) / 1e9
        r = bpb_of(hf_nats)
        bad = [s for s, v in r.items() if not math.isfinite(v)]
        k_ = f"{name} ({n:.2f}B, {mode})"
        results[k_] = r
        meta[k_] = {"params_b": round(n, 3), "mode": mode, "nonfinite_sources": bad}
        print(k_, r, f"{time.time()-t0:.0f}s", flush=True)
        del hm
    except Exception as e:
        print("FAILED", name, repr(e)[:300], flush=True)
        meta[name] = {"failed": repr(e)[:300]}
    torch.cuda.empty_cache()
    shutil.rmtree(os.path.join(HF_CACHE, "models--" + name.replace("/", "--")), ignore_errors=True)
    save()

print("\nBITS PER BYTE (lower = better)\n" + save(), flush=True)
print(f"done {time.time()-t0:.0f}s", flush=True)
