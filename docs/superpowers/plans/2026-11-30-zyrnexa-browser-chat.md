# ZYRNEXA Browser Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public `/chat` page where ZYRNEXA (V6 now, V7-chat later) runs live in the visitor's browser with full-quality weights.

**Architecture:** A PyTorch wrapper adds a KV cache to the existing V5-architecture model and exports it to ONNX (fp32 + fp16, weights as external data split into ≤20 MB chunks). A static page loads onnxruntime-web in a Web Worker, rebuilds the weights from cached chunks, builds prompts in the exact V7 chat layout, and streams sampled tokens to the UI.

**Tech Stack:** Python 3.11 venv (`C:/AI/ZYRNEXA/.venv`, torch 2.15 CPU, onnxruntime; add `onnx`, `onnxscript`), onnxruntime-web (npm, self-hosted), plain JS, Cloudflare Workers static assets (wrangler).

**Spec:** `C:/AI/ZYRNEXA/docs/superpowers/specs/2026-11-30-zyrnexa-browser-chat-design.md`

## Global Constraints
- No quantization. Ship fp16 + fp32 exports of the same weights; nothing smaller.
- Every file in `site/public` ≤ 25 MiB; model chunks ≤ 20 MB.
- Chat token layout exactly `training/v7/chat_format_v7.py` (BOS 2, system 7, user 8, assistant 9, end 10; stop on 10 or EOS 3; `DEFAULT_SYSTEM` text).
- Tokenizer: existing `site/public/tokenizer.js` (`ZyrnexaTokenizer.create(merges, byteOffset)` → `{encode, decode}`) and `tokenizer.json`.
- No runtime CDN, no analytics, chat text never leaves the device.
- Model download only after the visitor taps "Load model (NN MB)".
- V6 shows the label: "Preview: V6 is not chat-trained yet, so it continues your text instead of answering. V7-chat is coming."
- ZYRNEXA is not a git repo: before modifying an existing file, copy it to `<file>.bak-2026-11-30`. No commit steps.
- Model code is `model/v5/model_v5.py` (do not modify it). V6 checkpoint: `work/v6_final/zyrnexa/checkpoints/v6_125m/best.pt` (`ckpt["model"]` state dict, `ckpt["config"]` dict; 32000 vocab, ctx 1024, d 768, 12 layers, 12 heads, tied embeddings).

## Review Focus
1. Conversation longer than the context (1024 tokens) → oldest turns dropped, reply still generated; never a crash or silent garbage. (Task 3 test `trims_oldest_turns`.)
2. Browser without WebGPU or without `shader-f16` → falls back to fp32 on WASM automatically with a visible "running on CPU" note. (Task 5 step: `?cpu=1` forced path.)
3. Interrupted / partial download or a corrupted chunk → sha256 mismatch is detected, the bad chunk is re-fetched once, then a clear error; never a half-loaded model. (Task 4 test `verify_chunk_rejects_bad_hash`.)
4. Stop pressed mid-reply, then a new message → generation stops within one token and the next turn uses only the text shown. (Task 5 browser step.)
5. Model emits a token id ≥ tokenizer vocab or a special id mid-reply → skipped in display, special ids 7/8/9 end the reply. (Task 4 test `sample_and_stop_rules`.)

---

### Task 1: KV-cache wrapper (PyTorch)

**Files:**
- Create: `tools/onnx_chat/kv_model.py`
- Test: `tools/onnx_chat/test_kv_model.py`

**Interfaces:**
- Consumes: `model.v5.model_v5.ZyrnexaModelV5`, `ZyrnexaConfigV5`, `apply_rope`, `precompute_rope_cis`.
- Produces:
  - `load_v5(ckpt_path: str) -> ZyrnexaModelV5` (eval mode, fp32).
  - `class KVModel(nn.Module)`: `__init__(model: ZyrnexaModelV5)`; `forward(input_ids: LongTensor[1,T], past_len: LongTensor[] (scalar), past: Tensor[L,2,1,H,P,hd]) -> (logits_last: Tensor[1,vocab], present: Tensor[L,2,1,H,P+T,hd])`.
  - `kv_generate(kv: KVModel, ids: list[int], n: int) -> list[int]` (greedy, prefill then 1 token per step).

- [ ] **Step 1: Write failing tests** in `test_kv_model.py` using a tiny random config (`ZyrnexaConfigV5(vocab_size=300, context_length=64, d_model=64, n_layers=2, n_heads=4)`, seed 0):
  - `test_prefill_matches_full_forward`: `KVModel(m)(ids, 0, empty_past)[0]` equals `m(ids)[0][:, -1]` (atol 1e-5).
  - `test_kv_generate_equals_recompute`: `kv_generate(kv, prompt, 20)` equals greedy generation by full recompute with `m` (argmax each step) — identical lists.
  - `test_present_shape`: present shape is `[2, 2, 1, 4, P+T, 16]`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -q tools/onnx_chat/test_kv_model.py` → FAIL (module missing).
- [ ] **Step 3: Implement** `kv_model.py`: reuse each block's `norm1`, `attn.qkv`, `attn.proj`, `norm2`, `mlp` and the model's `tok_emb`, `norm_f`, `head`; RoPE slice `rope_cos[past_len:past_len+T]` (use `torch.narrow`/index arithmetic that exports with a dynamic `past_len`); concat past k/v with new k/v; SDPA with an explicit causal mask of shape `[T, P+T]` (query i sees keys `≤ P+i`). Empty past = tensor with P=0.
- [ ] **Step 4: Run** the tests → PASS.

### Task 2: ONNX export, parity gate, chunks, manifest

**Files:**
- Create: `tools/export_onnx.py`, `tools/onnx_chat/test_export_onnx.py`, `tools/onnx_chat/gate_prompts.json`
- Output: `site/public/models/<name>/{model.onnx, fp32/part-000.bin…, fp16/part-000.bin…, manifest.json}` — `model.onnx` graph files per precision: `model-fp32.onnx`, `model-fp16.onnx` (graph only; weights external).

**Interfaces:**
- Consumes: Task 1 `load_v5`, `KVModel`, `kv_generate`.
- Produces: CLI `python tools/export_onnx.py --ckpt PATH --name NAME [--display "ZYRNEXA V6 (125M)"] [--chat-trained 0|1] [--out site/public/models]`, exit 0 only if the gate passes. `manifest.json` schema:
  `{name, display, chat_trained, context_length, vocab_size, n_layers, n_heads, head_dim, eos_ids:[10,3], variants:{fp32:{graph, external_name, chunks:[{file, bytes, sha256}], total_bytes}, fp16:{…}}, gate:{prompts:[{ids:[…], expect:[64 greedy ids]}], fp32_onnx_identical: true, max_logit_diff: float}}`.
  ONNX graph I/O names: inputs `input_ids` (int64 [1,T]), `past_len` (int64 scalar), `past` (float [L,2,1,H,P,hd]); outputs `logits` ([1,vocab]), `present`. Dynamic axes T and P.
- `gate_prompts.json`: 8 prompts — 3 chat (built with `chat_format_v7` layout + DEFAULT_SYSTEM), 3 code starts, 2 prose — as text.

- [ ] **Step 1: Write failing tests** (tiny random model saved to a temp checkpoint in the same dict format as V6):
  - `test_export_runs_and_onnx_matches_torch`: export → ORT CPU session on `model-fp32.onnx` with external data: greedy 20 tokens identical to `kv_generate`; max |logit diff| on prefill ≤ 1e-3.
  - `test_chunks_and_manifest`: every chunk ≤ 20_000_000 bytes; concatenated chunk bytes' sha256 values match manifest; `total_bytes` = sum; fp16 total ≈ half of fp32 (±1%).
  - `test_gate_refuses_mismatch`: monkeypatch the ORT run to flip one generated id → CLI returns non-zero and writes no manifest.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `export_onnx.py`: `torch.onnx.export` (opset 18, dynamo or legacy — whichever exports Task 1's dynamic `past_len`; record which in a comment), save external data as one file then split into 20 MB chunks; fp16 variant via `onnxconverter_common.float16.convert_float_to_float16(keep_io_types=True)` or by exporting `KVModel(model.half())` — pick the one that keeps `logits`/`present` I/O in fp32 for fp32 and fp16 for fp16 (record choice); gate = fp32 ONNX vs torch fp32 on all 8 prompts (64 greedy tokens identical, max logit diff ≤ 0.05) and store torch's 64 expected ids per prompt in the manifest for the browser self-test.
- [ ] **Step 4: Run** tests → PASS.
- [ ] **Step 5: Real export:** `.venv/Scripts/python tools/export_onnx.py --ckpt work/v6_final/zyrnexa/checkpoints/v6_125m/best.pt --name v6 --display "ZYRNEXA V6 (125M)" --chat-trained 0` → prints gate PASS, fp32 ≈ 0.5 GB, fp16 ≈ 0.25 GB.

### Task 3: Chat prompt builder (JS) with Python parity

**Files:**
- Create: `site/public/chat/prompt.js`, `tools/onnx_chat/make_prompt_fixtures.py`, `tools/onnx_chat/prompt_fixtures.json`, `tools/onnx_chat/test_prompt.mjs`

**Interfaces:**
- Consumes: `tokenizer.js` `{encode}`; Python `training/v7/chat_format_v7.py` + `tokenizer/v6/tokenizer_v6.py`.
- Produces: `buildPrompt(tok, system: string|null, turns: {role:'user'|'assistant', text:string}[], maxPromptTokens: number) -> {ids: number[], droppedTurns: number}` — layout identical to `chat_format_v7` for the conversation ending in a user turn, followed by `<|assistant|>` (9); drops whole oldest user+assistant pairs until `ids.length ≤ maxPromptTokens` (system kept); if even the last user turn doesn't fit, keep its LAST tokens.
  Exported as UMD like `tokenizer.js` (`self.ZxPrompt` / `module.exports`).

- [ ] **Step 1:** `make_prompt_fixtures.py` writes 3 conversations (1 turn, 3 turns, with emoji + code) and their Python ids (`chat_format_v7` layout + `9`) to `prompt_fixtures.json`.
- [ ] **Step 2: Write failing test** `test_prompt.mjs` (node, loads `site/public/tokenizer.json` + `tokenizer.js`):
  - `matches_python_fixtures`: ids equal fixture ids for all 3.
  - `trims_oldest_turns`: 30 long turns, `maxPromptTokens=200` → `ids.length ≤ 200`, starts with `[2, 7]`, ends with `[10, 9]`, `droppedTurns > 0`, last user text still present.
- [ ] **Step 3: Run** `node tools/onnx_chat/test_prompt.mjs` → FAIL; **implement** `prompt.js`; **run** → PASS.

### Task 4: Inference worker (load, verify, sample)

**Files:**
- Create: `site/public/chat/sample.js`, `site/public/chat/loader.js`, `site/public/chat/engine-worker.js`, `tools/onnx_chat/test_sample.mjs`
- Create: `site/public/vendor/ort/` (copy from `npm pack onnxruntime-web@<latest 1.x>` → `dist/ort.webgpu.min.mjs` / `ort.all` bundle + the `.wasm` files it needs; every file ≤ 25 MiB; record version in `site/public/vendor/ort/VERSION`)

**Interfaces:**
- `sample.js`: `sampleNext(logits: Float32Array, recent: number[], opts:{temperature:number, topK:number, repetitionPenalty:number, vocabLimit:number}, rand: () => number) -> number`. temperature 0 → argmax. Penalty divides positive / multiplies negative logits of ids in `recent` (last 64). Ids ≥ `vocabLimit` masked out.
  `isStop(id) -> boolean` true for 10, 3, 7, 8, 9.
- `loader.js`: `verifyChunk(bytes: Uint8Array, sha256hex: string) -> Promise<boolean>`; `loadVariant(baseUrl, variantManifest, onProgress(doneBytes,totalBytes)) -> Promise<Uint8Array>` — Cache API name `zyrnexa-models-v1`, re-fetch a bad chunk once, then throw `Error("Model file damaged: <file>")`.
- `engine-worker.js` messages:
  in `{type:'load', model:'v6', forceCpu:bool}` → out `{type:'progress', done, total}`, `{type:'ready', backend:'webgpu'|'wasm', precision:'fp16'|'fp32'}` or `{type:'error', message}`;
  in `{type:'generate', ids:number[], opts}` → out `{type:'token', id, text}` …, `{type:'done', reason:'stop'|'max'|'aborted', tokPerSec}`;
  in `{type:'abort'}`; in `{type:'selftest'}` → runs manifest gate prompts greedily, out `{type:'selftest', passed, details}`.
  Backend choice: WebGPU adapter with `shader-f16` → fp16 on webgpu; WebGPU without it → fp32 on webgpu; no WebGPU or `forceCpu` → fp32 on wasm. KV `present` is fed back as `past` each step; max new tokens from opts (default 256), prompt+reply ≤ `context_length`.

- [ ] **Step 1: Write failing tests** `test_sample.mjs`:
  - `sample_and_stop_rules`: temperature 0 picks argmax; topK 1 always argmax for 100 random draws; ids ≥ vocabLimit never chosen; `isStop` true for 10,3,7,8,9 and false for 11 and 500.
  - `verify_chunk_rejects_bad_hash`: (node 22 WebCrypto) correct hash → true, one flipped byte → false.
- [ ] **Step 2: Run** `node tools/onnx_chat/test_sample.mjs` → FAIL; **implement** `sample.js`, `loader.js`; **run** → PASS.
- [ ] **Step 3: Implement** `engine-worker.js` (module worker importing vendored ORT; `ort.env.wasm.wasmPaths = '/vendor/ort/'`; `externalData: [{path: variant.external_name, data: bytes}]`).

### Task 5: Chat page, headers, model list, browser verification, launch

**Files:**
- Create: `site/public/chat.html`, `site/public/chat/chat.js`, `site/public/chat/chat.css`, `site/public/models/models.json`, `site/public/_headers`
- Modify: home-page source in the site builder (`work/build_site_v4.py` / `work/site_v4_body.html`, whichever renders the nav/hero; back up first) to add the link "Chat with ZYRNEXA (runs on your device)" → `/chat`; rebuild `site/public/index.html` with it.

**Interfaces:**
- Consumes: Task 3 `buildPrompt`, Task 4 worker messages, `models.json` = `[{"name":"v6","display":"ZYRNEXA V6 (125M)","chat_trained":false,"default":true}]`.
- `_headers`: `/chat*` and `/vendor/*` and `/models/*` get `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`; `/models/*` also `Cache-Control: public, max-age=31536000, immutable`.

- [ ] **Step 1: Build the page:** same dark tokens as `index.html` (`--hair #23272d`, `--silver #dfe3e8`, `--silver-dim #9aa1ab`, display/body fonts). Elements: model picker, "Load model (NN MB)" button with size from manifest (fp16 size if WebGPU f16 else fp32), progress bar, status line ("Running on your GPU · fp16 · 23 tok/s"), V6 preview label (exact copy from Global Constraints) when `chat_trained` false, message list, input + Send (Enter sends, Shift+Enter newline), Stop, New chat, Settings (temperature 0.7, top-k 40, repetition penalty 1.1, max reply 256). `?cpu=1` forces WASM; `?selftest=1` runs the worker self-test after load and shows PASS/FAIL.
- [ ] **Step 2: Local run:** from `site/`, `node <cached wrangler.js> dev` (see `tools/update_site.py` `deploy()` for the path) → open `http://localhost:8787/chat?selftest=1` in Chrome (Claude in Chrome): expect load progress → "ready" → selftest PASS on WebGPU fp16.
- [ ] **Step 3: Browser checks** (Chrome): (a) 3-turn chat streams tokens; (b) Stop mid-reply ends within a token, then a new message works; (c) reload → loads from cache with no network chunk fetches (check `read_network_requests`); (d) `?cpu=1&selftest=1` → "Running on your CPU · fp32", selftest PASS; (e) `crossOriginIsolated === true` in console.
- [ ] **Step 4: Launch:** add the home link (Files above), `python tools/update_site.py --deploy`; open the live `/chat` and repeat check (a) + selftest on the live URL.
- [ ] **Step 5:** Append to memory `zyrnexa-ai-model.md`: page live, how to add V7-chat (`export_onnx.py --ckpt <v7 chat> --name v7-chat --chat-trained 1` + `models.json` entry with `default:true` + deploy).
