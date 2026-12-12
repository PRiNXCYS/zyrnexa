# ZYRNEXA V4 — progress handoff (2026-11-17)

Rules unchanged: V1/V2/V3 files untouched; V4 isolated; random init only; no invented results.

## 1. Checkpoint audit (read-only, nothing deleted)
- `checkpoints\backup_v2\*.pt` are byte-identical (SHA-256) to root `zyrnexa_v2_*.pt`.
- `v3\best.pt` and `v3\latest.pt`: identical weights (epoch 5 was best). Keep `v3\best.pt` as baseline.
- `zyrnexa_bpe_v1.pt` / `zyrnexa_bpe_best.pt`: identical weights (V1, vocab 315, ctx 64).
- `zyrnexa_test.pt`: vocab 8000, 3.1M params, epoch 20, loss 0.046, no validation score → memorized.
- `zyrnexa_v2_latest.pt`: train 0.03 vs val 8.35 → heavy overfitting.
- V3 state dict has 2,112,256 values = 1,850,112 trainable + 4×256×256 causal-mask buffers.
- Main V3 problem: data (116K tokens for 1.85M params; roughly 37M tokens are needed).

## 2. CPU benchmark — `training\v4\benchmark_v4.py`
Results: `evaluation\v4\benchmark_cpu.json` (batch 16, ctx 256, 4 threads, random tokens, AdamW).

| size | params | tok/s | M tok/h | h for 20 tok/param |
|---|---:|---:|---:|---:|
| S (V3-size) | 1.33M | 7,624 | 27.4 | 1.0 |
| **M** d256 L6 h8 vocab 8000 | **6.84M** | **2,170** | **7.8** | **17.5** |
| L d384 L6 h6 | 13.80M | 993 | 3.6 | 77.2 |
| XL d512 L8 h8 | 29.41M | 460 | 1.7 | 355.2 |

- Design used: pre-norm blocks, `F.scaled_dot_product_attention(is_causal=True)`, tied embedding/head, GELU MLP.
- **Bug found:** default `nn.Embedding` init (std 1.0) + tied head → initial loss 85–268 (expected ln(vocab) ≈ 8–9), and training ran about 3× slower. Fix: init all Linear/Embedding weights `normal(0, 0.02)`. V4 must do this. Not yet checked whether V3 has the same issue.
- **Recommended V4 size: M (~7M params).**

## 3. Raw corpus — `training\v4\fetch_corpus_v4.py`
Output: `data\v4\raw\<source>.jsonl` (one document per line: id, source, category, title, text), originals in `data\v4\raw\_downloads\`, provenance (URL, license, SHA-256, counts) in `data\v4\raw\manifest_raw.json`.

| source | docs | chars | license |
|---|---:|---:|---|
| simplewiki (Simple English Wikipedia 20231101) | 195,880 | 260.6M | CC BY-SA 4.0 |
| python_docs (docs.python.org text) | 549 | 13.1M | PSF |
| postgres (17.2 SGML docs + regress SQL) | 605 | 10.5M | PostgreSQL |
| cpython_lib (3.12.7 Lib, no tests/encodings) | 471 | 9.2M | PSF v2 |
| rfc (37 networking/security RFCs) | 37 | 4.9M | IETF Trust (review before redistributing) |
| owasp (Cheat Sheet Series) | 137 | 2.6M | CC BY-SA 4.0 |
| v3_corpus (copy of data\raw) | 68 | 0.6M | user's own |

- Text is normalized (NFC, `\n` line endings, control characters stripped); docs under 200 chars are skipped; samples were spot-checked.
- TinyStories was rejected (GPT-generated; conflicts with the independent-model goal).
- PostgreSQL 17 tarballs have no prebuilt HTML, so its DocBook SGML is parsed instead.
- `pyarrow` was installed into `.venv` (needed for the Wikipedia parquet file).
- Not done here: dedup, train/val split, tokenization.

## 3b. V4 tokenizer — DONE, tested
- Code: `tokenizer\v4\tokenizer_v4.py` (`train` / `count` commands). Tests: `tokenizer\v4\test_tokenizer_v4.py` → ALL TESTS PASSED (edge cases incl. CRLF, tabs, emoji ZWJ, control chars; 50-doc round-trip per source; save/load; specials).
- File: `tokenizer\v4\tokenizer_v4.json`, sha256 `22450923b268dd98caa94337859a886fef647f9b31ac6b82c000a9a8324d4c28`.
- Byte-level BPE, vocab 8000 (0 PAD, 1 UNK, 2 BOS, 3 EOS, 4–259 bytes, 260+ merges), regex pre-tokenization, trained in 44s on a balanced 30M-char sample (general 8M, python 8M, sql 6M, networking 4.9M, security 3.2M).
- `" return"`, `" SELECT"`, `" function"`, `" password"` etc. are single tokens.
- API: `ZyrnexaTokenizerV4.load()`, `.encode(text, add_bos, add_eos)`, `.decode(ids, skip_special=True)`.

Real token counts (`data\v4\token_counts.json`, includes 1 EOS per doc):

| source | tokens | chars/tok |
|---|---:|---:|
| simplewiki | 82.76M | 3.15 |
| python_docs | 3.51M | 3.72 |
| postgres | 3.07M | 3.41 |
| cpython_lib | 2.54M | 3.62 |
| rfc | 1.23M | 3.95 |
| owasp | 0.69M | 3.81 |
| v3_corpus | 0.14M | 4.41 |
| **total** | **93.93M** | 3.21 |

Technical total ≈ 11.2M tokens. Suggested mix for the M model (~137M-token budget): Wikipedia × 1 (83M) + technical × 4 (45M) ≈ 128M tokens ≈ 16–17 h at the benchmark speed.

## 4. Known gaps
- 86% of the text is Wikipedia → upweight technical sources (e.g. 2–3× epochs on code/docs).
- No JS/TS, maths or reasoning data yet (candidates: TypeScript/Node docs, MIT).
- PostgreSQL regress SQL intentionally contains failing statements (category `sql_code`; consider downweighting).

## 5. Next steps (in order)
1. ~~V4 tokenizer~~ DONE (section 3b).
2. **`training\v4\prepare_dataset_v4.py`**: exact-hash + near-duplicate removal, document-level train/val split (no leakage, stratified by category), EOS between documents, per-category token stats, domain weights, reproducible manifest.
3. **`model\v4\`** M-size model (design above, std-0.02 init), and **`training\v4\train_v4.py`** with warmup + cosine LR, resume, periodic val loss, overnight-run friendly.
4. Evaluation v4 using the same prompts as V3; later, instruction-tuning data (User/Assistant, loss only on the assistant reply).

## 6. UPDATE (later 2026-11-17): full V4 pipeline built and TRAINING STARTED
Supersedes the "Next steps" list above for items 2–3.

| component | file | test evidence |
|---|---|---|
| Dataset prep | `training\v4\prepare_dataset_v4.py` | ran OK: train 91.93M tok, val 1.50M tok; 14 exact dups removed (incl. huge duplicate "List of minor planets" pages, which explains the 0.5M-token drop vs the count) |
| Model | `model\v4\model_v4.py` | `model\v4\test_model_v4.py` ALL PASSED (6,838,784 params, tied weights, init loss ≈ ln 8000, finite grads, causal, no cross-document attention, generation) |
| Training | `training\v4\train_v4.py` | 60-step smoke test: loss fell 9.0→7.2; eval/bpb/samples/checkpoints worked; resume from step 40 verified with `weights_only=True` |
| Inference | `inference\inference_v4.py` | needs `checkpoints\v4\best.pt` (written at first eval, step 500) |

Dataset files: `data\v4\train|validation\<source>.bin` (uint16 tokens, EOS after each doc) + `<source>.idx.npy` (doc start offsets); `data\v4\manifest_v4.json` (hashes, counts, split rule: sha256(text) → 1% val Wikipedia, 5% val technical).

Training setup (defaults): preset M, ctx 256, batch 16, 123M tokens = 30,030 steps, AdamW (0.9, 0.95) wd 0.1, lr 1e-3, warmup 300, cosine to 1e-4, clip 1.0. Sampling weights: Wikipedia ×1, technical ×4 (≈66% wiki / 34% technical). Attention masked per document; cross-document targets ignored. Eval every 500 steps: per-source val loss + bits-per-byte (bpb, tokenizer-independent → comparable with V3) + 2 text samples, all in `checkpoints\v4\train_log.jsonl`. `latest.pt` saved every 200 steps, `best.pt` on best mean val loss.

**The full run was launched 2026-11-17** in a minimized console window (python PID 8988 at launch). Measured speed 1,500–2,800 tok/s → expected ~15–22 h total. The laptop must stay on and plugged in (disable sleep).
- Progress: `Get-Content C:\AI\ZYRNEXA\checkpoints\v4\train_log.jsonl -Tail 3`
- Stop safely: press Ctrl+C in the minimized training window (saves latest.pt). Killing the process loses ≤200 steps.
- Resume: `cd C:\AI\ZYRNEXA; .venv\Scripts\python.exe training\v4\train_v4.py` (same command; auto-resumes).
- Try the model: `.venv\Scripts\python.exe inference\inference_v4.py --prompt "The internet is"` (it continues text; not instruction-tuned).

### Remaining after training finishes
1. `evaluation\v4\evaluate_v4.py`: bpb of V3 vs V4 on the same V4 validation text + V3's six evaluation prompts with the same decoding settings (repetition and unique-token metrics) + Python `ast.parse` rate on code completions.
2. Instruction tuning (Milestone 5): small, hand-written / openly licensed User/Assistant set, loss only on assistant tokens, fine-tune from `best.pt` with low lr.
3. More data if V4 underfits technical domains: JS/TS docs (MIT), maths/reasoning.

## 7. Instruction tuning (SFT) — built + tested 2026-11-17
- Data: `training\v4\prepare_sft_v4.py` → `data\v4\sft\train.jsonl` (17,953 convs) / `validation.jsonl` (524). Human-written only: Dolly-15k (CC BY-SA 3.0) + OASST1 English best-ranked paths (Apache 2.0). Manifest with SHA-256: `data\v4\sft\manifest_sft.json`.
- Format (shared module `training\v4\chat_format.py`): `<BOS>User: q\nAssistant: a<EOS>User: …`; loss only on assistant reply + EOS (verified by test).
- Fine-tune: `training\v4\finetune_sft_v4.py --base <base best.pt> --out <dir>` (lr 1e-4 cosine, 3 epochs, eval + 3 sample Q&As each eval → `sft_log.jsonl`). CPU smoke test passed (20 steps).
- Chat: `inference\inference_v4.py --chat --checkpoint <sft best.pt>` (/reset, /exit). Tested working.
- Kaggle: dataset `princeajcuyos/zyrnexa-v4-sft` uploaded; kernel files in `kaggle\sft_kernel\` (uses output of `zyrnexa-v4-train` as input). Push with `kaggle kernels push -p kaggle\sft_kernel` AFTER the XL base run completes.

## 8. RESULTS + STATE (night of 2026-11-17) — read this first
### What happened
- **Kaggle V4-XL base (29.34M params, ctx 512)**: kernel `princeajcuyos/zyrnexa-v4-train` v2 ran on a Tesla T4 (fp16 AMP) at ~49,000 tok/s; 18,311 steps (~300M tokens) in ~1h45m. Best mean val loss **2.80** (step 17,000; was 9.0 at start). Python ~0.95 bits/byte, Wikipedia ~1.18 bpb. Train loss 2.08 vs val 2.80 and val flat after ~15k steps → it started memorizing the technical data (seen ~4×). **More data, not more steps, is the next lever.**
  - Local copy: `checkpoints\kaggle_xl\zyrnexa\checkpoints\v4_xl\best.pt` (+ train_log.jsonl).
- **Chat fine-tune (SFT)**: kernel `princeajcuyos/zyrnexa-v4-chat-tune` (renamed: same slug as the dataset caused a 409 Conflict). 15,869 conversations fit in 512 tokens; 1,488 steps; val loss 3.24 → **2.91** (best at step 900).
  - Local copy: `checkpoints\kaggle_sft\zyrnexa\checkpoints\v4_xl_sft\best.pt`
  - Kaggle auto-extracts uploaded .tar files into folders — runner scripts must handle both (both now do).
- **Chat test results (honest)**: "capital of France" → "Paris" once, "Babylon" another time (sampling). Firewall → "a type of wood" / "a firewall is a firewall…". Add-two-numbers code has the right shape, wrong logic. Fluent assistant *style* ("Sure, here is an example…"), mostly wrong *facts*. In multi-turn it repeats/fixates on earlier answers (`/reset` helps).
- **Laptop CPU run (V4-M 7M) STOPPED by owner 2026-11-17 ~19:53** at step ~4,100 (last save step 4,000, train loss ~3.7, val 4.4–4.6). Resumable with `.venvScriptspython.exe training4	rain_v4.py` but not needed — XL is far better.
- Website https://zyrnexa.princeajycuyos28.workers.dev redesigned (black/silver/gold; logo = silver hexagon + gold 8-tick dial + serif Z, "EST. 2026 · MODEL V4"; OG preview image). Training numbers on the site are still the early CPU-run snapshot — update with the XL results above.
- AJAX project deleted (backups `C:\Backups\ajax-2026-11-17\`). Kaggle CLI now at `C:\AI\ZYRNEXA\.venv\Scripts\kaggle.exe`.

### Owner's firm rule (unchanged)
ZYRNEXA stays **100% from scratch — never build on someone else's pretrained model**. Long-term goal: strong at coding + defensive cybersecurity. No paid GPU for now (Kaggle free: 30 GPU-h/week; ~2 h used this week).

### Next steps (in order)
1. **SUPERSEDED BY V5** — see `HANDOFF_V5.md` for the active V5-125M training run, RoPE/SwiGLU architecture upgrade, and Google TPU Research Cloud (TRC) scaling roadmap to 1.14B parameters.
