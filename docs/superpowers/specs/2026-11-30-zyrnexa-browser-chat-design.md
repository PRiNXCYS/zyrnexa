# ZYRNEXA browser chat — design (2026-11-30)
Status: APPROVED by Prince 2026-11-30 (option A, no quantization, public now with V6 preview label).

## Intent
A `/chat` page on the existing ZYRNEXA site where a visitor chats with ZYRNEXA **running live on their own device**
(no server, ₱0 hosting). Purpose: proof anyone can try that Prince's from-scratch model is real — the "get noticed"
goal. Built now and tested with V6; V7-chat (after V7 cooldown + chat SFT) drops in later by swapping the model files only.

## Goals
- Chat box: type a message, ZYRNEXA's reply streams in token by token, multi-turn, Stop button, New chat.
- Runs fully in the browser: WebGPU when available, CPU (WASM) fallback.
- Model is chosen from a list (`models.json`); adding V7-chat = run the export script + add one entry. No page code change.
- Shows honest status: which model, "running on your GPU/CPU", tokens/second, and for V6 a clear note:
  "Preview: V6 is not chat-trained yet, so it continues your text instead of answering. V7-chat is coming."

## Non-goals
- Server-side inference, accounts, saving chats to any server, analytics on chat content.
- V8 (later), code-completion box (possible later tab), our own WebGPU kernels (later flex).

## Anti-goals (failure even if it works)
- Any pre-recorded or other-AI answer shown as if ZYRNEXA wrote it live.
- Auto-downloading ~100 MB on a phone without the visitor tapping "Load model (NN MB)".
- Output that differs from the PyTorch model (broken export = garbage that makes ZYRNEXA look worse than it is).

## Constraints
- Hosting: existing Cloudflare Worker site (`C:/AI/ZYRNEXA/site`, `site/public`, deploy via `tools/update_site.py --deploy`).
  **Max 25 MiB per file** → model split into chunks.
- Tokenizer: existing `site/public/tokenizer.js` + `tokenizer.json` (V6 tokenizer; V7 uses the same one).
- Chat layout must be EXACTLY `training/v7/chat_format_v7.py`: `<BOS> [<|system|> sys <|end|>] (<|user|> q <|end|> <|assistant|> a <|end|>)* <|user|> q <|end|> <|assistant|>`;
  stop at `<|end|>` (10) or `<EOS>` (3). Default system line = `DEFAULT_SYSTEM` from that file.
- Model code: V6 = `model/v5/model_v5.py` (RoPE, RMSNorm, SwiGLU), weights `work/v6_final/zyrnexa/checkpoints/v6_125m/best.pt`,
  context 1024. V7 = same code, bigger config.
- ZYRNEXA folder is not a git repo; keep backups of files we change (`*.bak-2026-11-30`).

## Approaches (picked: A)
- **A. ONNX Runtime Web (picked by Prince).** Export our PyTorch model to ONNX with a KV cache; Microsoft's in-browser
  runtime runs it on WebGPU or WASM. Our model + our tokenizer, battle-tested runtime, fastest path.
- B. Transformers.js by mapping weights to a Llama layout — less code, but fiddly weight permutation and it presents ZYRNEXA as "a Llama".
- C. Our own WebGPU engine — biggest flex, weeks of work; kept as a later upgrade.

## Design (my calls, marked *call*)
1. **Export** `tools/export_onnx.py --ckpt PATH --name v6 --out site/public/models/v6`:
   - Wrapper module with inputs `input_ids [1,T]`, `past_k/past_v` per layer `[1,H,P,hd]`, `pos_offset`; outputs
     `logits` for the last position only and `present_k/present_v`. Two passes reuse one graph (prefill T>1, decode T=1). *call*
   - **No quantization (Prince, 2026-11-30: "it should be 100% quality").** Weights stored in fp16 (half the size of
     fp32, rounding only). If the fp16 export fails the parity gate, ship fp32 instead. If ORT's CPU (WASM) path cannot
     run the fp16 file, the CPU path downloads an fp32 copy of the same weights.
   - Splits the `.onnx` external-data into ≤ 20 MB chunks + `manifest.json` (file list, sha256 each, total bytes, config,
     precision (fp16/fp32), context length, chat-trained flag, display name).
   - **Parity gate (must pass or the export is refused):** for 8 fixed prompts (chat + code + prose), greedy
     generation of 64 tokens is IDENTICAL to PyTorch fp32, and max |logit difference| on the prompt tokens ≤ 0.05.
     Results written into the manifest.
2. **Page** `site/public/chat.html` + `chat.js` (plain JS, no framework, same dark style as index.html). *call*
   - Load button shows size; download with progress bar; chunks verified (sha256) and stored in the Cache API so a
     second visit loads offline.
   - `onnxruntime-web` pinned version, **self-hosted** under `site/public/vendor/ort/` (no CDN at runtime). *call*
   - Engine in a Web Worker (UI never freezes): prefill, then decode loop with temperature 0.7, top-k 40, repetition
     penalty 1.1, max 256 new tokens; sliders under "Settings". *call*
   - Context: keep system + newest turns that fit in the model's context minus the reply budget; drop oldest turns first.
   - WASM fallback uses threads when cross-origin isolated (`site/public/_headers` adds COOP/COEP), single-thread otherwise.
   - Chats live in memory only; nothing is sent anywhere.
3. **Site integration (Prince: "go public now", 2026-11-30):** goes live linked from the home page with the V6 preview label; link "Chat with ZYRNEXA (runs on your device)" from the home page; `models.json` lists models,
   newest chat-trained one is the default.
4. **V7 swap later:** after V7-chat exists, `python tools/export_onnx.py --ckpt <v7 chat ckpt> --name v7-chat` + entry in `models.json` + deploy.

## Testing
- Python: parity gate above (pytest `tools/test_export_onnx.py` on a tiny random model + the real V6 run).
- JS: tokenizer parity already exists; add a check that the chat prompt token ids equal `chat_format_v7` output for 3 conversations.
- Browser (Chrome, via Claude in Chrome): load, chat 3 turns, Stop mid-reply, reload → loads from cache; WASM path forced via `?cpu=1`.

## Left to the builder
Exact ORT version, UI copy details, chunk naming.
