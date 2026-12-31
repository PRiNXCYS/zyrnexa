"""One scoring worker: scores its shard of the frozen exam for every model in the job, one model at a time.

python exam_worker.py JOB.json SHARD N_SHARDS
JOB.json: {"work": dir with exam_core/model_v8/tokenizer_v8, "exam": exam_v1.json, "tokenizer": V8 tokenizer json,
           "device": "cuda" | "cpu", "max_batch_tokens": 4096, "deadline": unix time, "out": dir,
           "models": [{"kind": "zyrnexa", "path": latest.pt, "label": "s11"} |
                      {"kind": "reference", "hf": "Qwen/Qwen2.5-1.5B", "label": "Qwen2.5-1.5B", "halves": ["probe"]}]}
Writes OUT/part_<label>_<half>_<shard>.json after each half, so a deadline or a crash keeps what was done. The same
model may appear twice with different halves (the job lists every model's sealed half first: the gate needs those).
"""
import json
import os
import sys
import time

job = json.load(open(sys.argv[1], encoding="utf-8"))
shard, n_shards = int(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, job["work"])
os.environ.setdefault("ZX_TOKENIZER", job["tokenizer"])
import torch  # noqa: E402

import exam_core  # noqa: E402

torch.set_num_threads(max(1, (os.cpu_count() or 2) // n_shards))
exam = exam_core.load_exam(job["exam"])
SHA = exam["sha256"]
dev = job.get("device", "cuda")
mbt = int(job.get("max_batch_tokens", 4096))
v8tok = None

for spec in job["models"]:
    halves = spec.get("halves", list(exam_core.HALVES))
    t0 = time.time()
    if spec["kind"] == "zyrnexa":
        if v8tok is None:
            import tokenizer_v8
            v8tok = tokenizer_v8.ZyrnexaTokenizerV8.load(job["tokenizer"])
        model, cfg, info = exam_core.load_v8(spec["path"], dev)
        fwd, enc = exam_core.v8_fns(model, v8tok)
        ctx, name = cfg.context_length, f"ZYRNEXA-V8 {info['params'] / 1e9:.2f}B"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        htok = AutoTokenizer.from_pretrained(spec["hf"])
        model = AutoModelForCausalLM.from_pretrained(spec["hf"], torch_dtype=torch.float32, low_cpu_mem_usage=True)
        model = model.to(dev).eval()
        fwd, enc = exam_core.hf_fns(model, htok)
        mp = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", 2048)
        ctx, name = min(int(mp), 2048), spec["hf"]
        info = {"params": sum(p.numel() for p in model.parameters())}
    load_s = time.time() - t0
    for half in halves:
        mine = [p for p in exam_core.passages(exam, half)][shard::n_shards]
        res = exam_core.score_texts(fwd, enc, [p["text"] for p in mine], dev, mbt, ctx, job.get("deadline"))
        per = {p["id"]: r for p, r in zip(mine, res)}
        out = {"exam_sha": SHA, "kind": spec["kind"], "label": spec["label"], "model": name,
               "step": info.get("step"), "tokens_seen": info.get("tokens_seen"), "params": info.get("params"),
               "source": spec.get("path") or spec.get("hf"), "hw": f"{dev} fp32 ({torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'})",
               "load_s": round(load_s, 1), "score_s": round(time.time() - t0 - load_s, 1), "per_passage": per}
        json.dump(out, open(os.path.join(job["out"], f"part_{spec['label']}_{half}_{shard}.json"), "w", encoding="utf-8"))
        done = sum(v is not None for v in per.values())
        print(f"[shard {shard}] {spec['label']} {half}: {done}/{len(per)} passages, {time.time() - t0:.0f}s", flush=True)
    del model, fwd
    if dev == "cuda":
        torch.cuda.empty_cache()
