"""
Export a ZYRNEXA V5-architecture checkpoint (V6, later V7-chat) for the browser chat page.

  PYTHONIOENCODING=utf-8 .venv/Scripts/python tools/export_onnx.py --ckpt work/v6_final/zyrnexa/checkpoints/v6_125m/best.pt \
      --name v6 --display "ZYRNEXA V6 (125M)" --chat-trained 0

Writes site/public/models/<name>/{model-fp32.onnx, model-fp16.onnx, fp32/part-NNN.bin, fp16/part-NNN.bin, manifest.json}.
No quantization. Parity gate: greedy generation from the fp32 ONNX must be IDENTICAL to PyTorch fp32 on every gate
prompt (and max prefill logit diff <= 0.05), or nothing is written. --fp16 1 adds an fp16 variant (only if identical).
Exporter: torch.onnx.export(dynamo=True, opset 18) - handles the dynamic past length (probe 2026-11-30).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "onnx_chat"))
from kv_model import KVModel, empty_past, kv_generate, load_v5  # noqa: E402

GATE_MAX_LOGIT_DIFF = 0.05
CHUNK_BYTES = 20_000_000


class GateError(RuntimeError):
    pass


def export_graph(kv: KVModel, path: Path, dtype: torch.dtype) -> None:
    c = kv.m.config
    args = (torch.tensor([[1, 2, 3]]), torch.tensor(2),
            torch.zeros(c.n_layers, 2, 1, c.n_heads, 2, c.d_model // c.n_heads, dtype=dtype))
    t = torch.export.Dim("T", min=1, max=8192)
    p = torch.export.Dim("P", min=0, max=8192)
    torch.onnx.export(kv, args, str(path), dynamo=True, opset_version=18, external_data=True,
                      input_names=["input_ids", "past_len", "past"], output_names=["logits", "present"],
                      dynamic_shapes={"input_ids": {1: t}, "past_len": None, "past": {4: p}})


def make_session(graph: bytes, external_name: str, data: bytes) -> ort.InferenceSession:
    d = Path(tempfile.mkdtemp(prefix="zxonnx_"))
    (d / "model.onnx").write_bytes(graph)
    (d / external_name).write_bytes(data)
    return ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])


def ort_step(s: ort.InferenceSession, ids: list[int], past: np.ndarray):
    return s.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                        "past_len": np.array(past.shape[4], dtype=np.int64), "past": past})


def ort_generate(s: ort.InferenceSession, man: dict, ids: list[int], n: int, dtype) -> list[int]:
    past = np.zeros((man["n_layers"], 2, 1, man["n_heads"], 0, man["head_dim"]), dtype=dtype)
    logits, past = ort_step(s, ids, past)
    out = []
    for _ in range(n):
        nxt = int(logits[0].argmax())
        out.append(nxt)
        logits, past = ort_step(s, [nxt], past)
    return out


def split_chunks(data: Path, out_dir: Path, rel: str, chunk_bytes: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks, blob = [], data.read_bytes()
    for i in range(0, len(blob), chunk_bytes):
        part = blob[i:i + chunk_bytes]
        name = f"part-{i // chunk_bytes:03d}.bin"
        (out_dir / name).write_bytes(part)
        chunks.append({"file": f"{rel}/{name}", "bytes": len(part), "sha256": hashlib.sha256(part).hexdigest()})
    return chunks


def export(ckpt: str, name: str, out: Path, display: str, chat_trained: bool, prompts: list[list[int]],
           n_gen: int = 64, chunk_bytes: int = CHUNK_BYTES, fp16: bool = False) -> dict:
    out = Path(out)
    m32 = load_v5(ckpt)
    c = m32.config
    man = {"name": name, "display": display, "chat_trained": bool(chat_trained), "context_length": c.context_length,
           "vocab_size": c.vocab_size, "n_layers": c.n_layers, "n_heads": c.n_heads, "head_dim": c.d_model // c.n_heads,
           "eos_ids": [10, 3], "variants": {}, "gate": {}}
    kv32 = KVModel(m32)
    expect = [kv_generate(kv32, p, n_gen) for p in prompts]
    work = Path(tempfile.mkdtemp(prefix=f"zxexp_{name}_"))
    gate = {"prompts": [{"ids": p, "expect": e} for p, e in zip(prompts, expect)]}
    plan = [("fp32", torch.float32, np.float32)] + ([("fp16", torch.float16, np.float16)] if fp16 else [])
    for variant, dtype, npdt in plan:
        model = kv32 if variant == "fp32" else KVModel(load_v5(ckpt).half())
        graph = work / f"model-{variant}.onnx"
        export_graph(model, graph, dtype)
        ext = f"model-{variant}.onnx.data"
        s = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        same = all(ort_generate(s, man, p, n_gen, npdt) == e for p, e in zip(prompts, expect))
        if variant == "fp32":
            diff = 0.0
            with torch.no_grad():
                for p in prompts:
                    ref = kv32(torch.tensor([p]), torch.tensor(0), empty_past(m32))[0].numpy()
                    got = ort_step(s, p, np.zeros((c.n_layers, 2, 1, c.n_heads, 0, c.d_model // c.n_heads), np.float32))[0]
                    diff = max(diff, float(np.abs(ref - got).max()))
            gate["fp32_onnx_identical"], gate["max_logit_diff"] = same, diff
            if not same or diff > GATE_MAX_LOGIT_DIFF:
                shutil.rmtree(work, ignore_errors=True)
                raise GateError(f"fp32 ONNX differs from PyTorch (identical={same}, max logit diff={diff:.4g})")
        else:
            gate["fp16_identical"] = same
            if not same:
                print("fp16 export is not identical to fp32 PyTorch -> shipping fp32 only", flush=True)
                continue
        chunks = split_chunks(work / ext, work / "pkg" / variant, variant, chunk_bytes)
        shutil.copy2(graph, work / "pkg" / graph.name)
        man["variants"][variant] = {"graph": graph.name, "external_name": ext, "chunks": chunks,
                                    "total_bytes": sum(x["bytes"] for x in chunks)}
    man["gate"] = gate
    (work / "pkg" / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    dest = out / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work / "pkg", dest)
    shutil.rmtree(work, ignore_errors=True)
    return man


def gate_prompt_ids(path: Path) -> list[list[int]]:
    sys.path.insert(0, str(ROOT / "tokenizer" / "v6"))
    sys.path.insert(0, str(ROOT / "training" / "v7"))
    from tokenizer_v6 import ZyrnexaTokenizerV6
    from chat_format_v7 import DEFAULT_SYSTEM
    tok = ZyrnexaTokenizerV6.load(ROOT / "site" / "public" / "tokenizer.json")
    g = json.loads(path.read_text(encoding="utf-8"))
    sys_ids = [7, *tok.encode(DEFAULT_SYSTEM), 10]
    chats = [[2, *sys_ids, 8, *tok.encode(q), 10, 9] for q in g["chat"]]
    return chats + [[2, *tok.encode(t)] for t in g["text"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--display", default="")
    ap.add_argument("--chat-trained", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "site" / "public" / "models"))
    ap.add_argument("--fp16", type=int, default=0, help="also ship an fp16 variant (WebGPU only; off: it drifted on WebGPU)")
    ap.add_argument("--prompts", default=str(HERE / "onnx_chat" / "gate_prompts.json"))
    a = ap.parse_args()
    try:
        man = export(a.ckpt, a.name, Path(a.out), a.display or a.name, bool(a.chat_trained),
                     gate_prompt_ids(Path(a.prompts)), fp16=bool(a.fp16))
    except GateError as e:
        print("GATE FAIL:", e)
        return 1
    g = man["gate"]
    print(f"GATE PASS: fp32 identical={g['fp32_onnx_identical']} max logit diff={g['max_logit_diff']:.2e} "
          f"fp16 identical={g.get('fp16_identical')}")
    for v, x in man["variants"].items():
        print(f"  {v}: {x['total_bytes'] / 1e6:.0f} MB in {len(x['chunks'])} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
