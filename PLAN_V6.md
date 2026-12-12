# ZYRNEXA V6 plan: make it actually smarter

Written 2026-11-19 after V5 session 2. Rule unchanged: 100% from scratch, no pretrained weights, no LLM-generated training text.

## 1. What actually happened in the V5 30k steps

| Phase | Steps | What really happened |
|---|---|---|
| Session 1 | 0 to 6,000 | Normal training. Val 2.7994 at step 6k, train 2.04. |
| Resume | 6,000 | **Bug:** the model was wrapped in `DataParallel` *before* loading. The saved keys (`tok_emb.weight`) didn't match the wrapped keys (`module.tok_emb.weight`), and `strict=False` silently loaded **zero** weights. The model restarted from random weights; only the optimizer, step counter and RNG were restored. Proof: train loss 7.33 at step 6,050 (it had been 2.04). |
| Accidental fresh run | 6,000 to 11,000 | Relearned from scratch in about 5k steps and reached val **2.7881** (best). |
| Overfitting | 11,000 to 30,518 | Val rose to 3.99 while train fell to 1.22. The technical data is only **10.4M unique tokens**, weighted 4× per pass, so over 1B tokens the model saw the code and security text **about 30 times**. It memorised it. Simple Wikipedia (81.5M tokens, seen about 8 times) still improved slightly, which fits that explanation. |

Net: the 6k steps from session 1 were thrown away, and roughly 19k steps were spent memorising. The step-6k model (`checkpoints/kaggle_v5_125m/`) and step-11k model (`checkpoints/kaggle_v5_session2/`) are about equal (2.80 vs 2.79).

**Fixed 2026-11-19:** `training/v5/train_v5.py` now loads into the unwrapped model and aborts if any weight key is missing or unexpected. This was tested by reproducing the old failure, then the fix. Backup: `train_v5.py.bak-2026-11-19`. ⚠️ `kaggle/v5_kernel_resume/run_zyrnexa_v5.py` embeds its own copy of the trainer, so re-sync it before the next push.

## 2. The diagnosis in one line

**Compute isn't the bottleneck; unique data is.** A 125M model wants about 2.5B unique tokens (20 per parameter), and we have about 92M, mostly Simple Wikipedia. We can't train it smarter without more high-quality text.

Kaggle gives about 30 GPU-hours a week. At about 24k tok/s on 2×T4 that's around **2.5B tokens a week**, enough for one full 125M run per week once the data exists.

## 3. Phases

### P0: Trainer hardening (about 1 day, local CPU)
- [x] Fix the resume key bug (done).
- [x] Smoke test `tools/smoke_test_train_v5.py [--ddp]`: 60 straight steps == 30 + stop + resume (bitwise-identical weights), config-mismatch refusal, repeat guard, early stop, 2-process DDP. ALL PASS 2026-11-19.
- [x] Early stopping `--patience 4`. `best.pt` is always kept.
- [x] Repeat guard `--max-repeats 4`: prints planned passes per source and refuses to start above the cap.
- [x] DistributedDataParallel via torchrun (DataParallel is kept only as a fallback). The speed gain on Kaggle has NOT been measured yet.
- [x] `tools/build_kaggle_runner.py` generates the runner from the tested local files with sha256 checks; no more hand-copied blobs.
- [x] Also fixed: `generate()` left the model in eval mode, which silently disabled gradient checkpointing after the first eval (the cause of the 4 → 12 GB VRAM jump). The fp16 GradScaler state is now saved. Resume is fatal on a tokenizer or config mismatch.

### P1: V6 corpus, target about 3B unique tokens (1 to 2 weeks, mostly background downloads)
Target mix: **about 55% code, 20% security and infrastructure, 25% English prose.**

| Bucket | Sources (all human-written, permissive or CC licences) | Rough tokens |
|---|---|---|
| Code | The Stack v2 / the-stack-dedup (gated; accept the terms): Python, JS/TS, SQL, Shell, C, Go, HTML/CSS; codeparrot/github-code-clean as a fallback | 1.5B |
| Code Q&A | Stack Exchange data dump: Stack Overflow (top-voted Q plus accepted answer), Unix & Linux, Server Fault, DBA | 300M |
| Security | NVD CVE JSON (public domain), MITRE CWE, CAPEC, ATT&CK, OWASP Cheat Sheets + WSTG + ASVS, security.stackexchange, Sigma rules, CIS/NIST SP 800 text | 150 to 300M |
| Infrastructure docs | Python, Node, Go, Rust, Postgres, nginx and Docker docs; Linux man pages; all RFCs | 200M |
| Prose | Full English Wikipedia (not just Simple), Project Gutenberg (pre-1929), arXiv cs abstracts | 700M |

Pipeline (extend `fetch_corpus_v5.py` and `prepare_dataset_v4`):
1. Licence filter. Keep a per-file licence field for code and drop unknown licences.
2. Exact plus MinHash near-dedup (5-gram, Jaccard 0.8), including across sources.
3. Quality filters for code: drop auto-generated, minified, lockfile and vendored files, files over 100KB, lines over 1,000 chars, and low alphanumeric ratio.
4. Secret and PII scrub: API keys, private keys, emails, IPs in configs.
5. **Decontaminate** against the eval sets in P3 (drop any document sharing a 13-gram with an eval prompt or solution).
6. Write a per-source manifest with token counts and hashes (same format as V4).

Defensive-security focus: include vulnerability *descriptions*, detection rules and fixes. Skip weaponised exploit code.

### P2: Tokenizer v6 (about 1 day)
- Retrain BPE on a sample of the V6 mix. **32k vocab** (16k is too small for multi-language code).
- Dedicated tokens for runs of 2, 4, 8 and 16 spaces and for tabs, so indentation costs one token instead of four.
- Special tokens: `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, chat role tokens, `<|eos|>`.
- Check bytes per token on held-out Python and English against tokenizer v4 and keep whichever is better.

### P3: Eval that measures "smart", not just loss. BUILT 2026-11-19: `evaluation/v6/zx_eval.py`
Selftest (reference solutions and oracle answers) scores 100% on ZX-Code-50, HumanEval 164, MBPP 257 and ZX-Sec-100, so the harness itself is verified. Run `--selftest` after any harness change.
- **ZX-Code-50:** 50 small Python tasks written by us (user plus assistant), each with unit tests, run in a sandboxed subprocess with a timeout. Metric: pass@1 and pass@10.
- **MBPP and HumanEval**, used only as eval and decontaminated from training. They're human-written, so this is allowed.
- **ZX-Sec-100:** multiple-choice questions on CWE, OWASP and protocols, scored by which answer has the lowest loss. That works even on a base model.
- Per-domain val bpb, as now.
- Every checkpoint gets a scorecard JSON in `evaluation/v6/`. Never claim it's smart without the scorecard.

### P4: Pretrain V6-125M (about 1 Kaggle week)
- 125M, ctx 1024, 32k vocab, **2.5B tokens, at most 2 passes over any source**, with early stopping.
- **Fill-in-the-middle** on 50% of code documents (cheap, and a big win for code completion).
- LR 6e-4 peak, warmup 2k, cosine to 10%, weight decay 0.1, dropout 0 (dropout is unnecessary with enough data).
- Split into 12h sessions; the P0 smoke test plus the "Resume weights loaded" log line are required before trusting a session.
- **Expected outcome (honest):** val around 2.0 or lower; it finishes short functions sensibly. Roughly codeparrot-small level, maybe 3 to 8% HumanEval pass@1. Still not a chatbot.

### P5: Chat and instruction tuning (about 3 days)
- Human-written instruction data only: Stack Exchange Q→accepted-A pairs, docs Q&A, plus a hand-written set from the user (aim for 300+ high-quality examples covering coding and defensive security).
- Train with loss on the answer only, using the chat template from P2.
- Re-run P3. A drop in benchmark scores means over-tuning, so cut the epochs.

### P6: Scale (after P4 proves the data and pipeline)
| Model | Unique tokens needed | Compute |
|---|---|---|
| 350M | about 7B | Kaggle (about 3 weeks of quota) or Google TRC TPUs |
| 1B | 20B or more | TRC TPUs or the used 3090 (24GB, about 2 to 3 weeks with bf16 + FSDP-lite) |

The 1B model is where genuinely useful coding help starts. That's why P1's data pipeline matters most: it's reused at every scale.

## 3b. Audit notes 2026-11-19 (feasibility)
- The "125M" preset is really about **97M params** (16k vocab, tied embeddings). The token targets above still hold.
- **Disk:** C: has about 24 GB free. A 3B-token corpus is about 12 GB of raw text plus 6 GB of uint16 bins, which is too tight. **Do P1 on Kaggle CPU notebooks with internet on** (download, filter, dedup, tokenize, then save as a Kaggle dataset). That avoids the home upload and local disk entirely. Locally, only small samples are needed for the tokenizer.
- **Kaggle quota:** 2.5B tokens at about 24k tok/s is about 29 h, roughly one full weekly GPU quota across 3 sessions of at most 12 h. Resume is now verified, so splitting into sessions is safe.
- **The Stack** is gated: the user must accept its terms on Hugging Face and add an HF token as a Kaggle secret.
- **FIM is not implemented yet.** It needs the tokenizer v6 special tokens plus a trainer data transform (P2/P4 work).
- Per-source weights are currently hard-coded (`DEFAULT_EPOCHS`). V6 should read them from the manifest.
- The Python BPE trainer is slow, so train tokenizer v6 on a sample of about 200 MB, not the full corpus.

## 4. Order of work and checkpoints
1. P0 (trainer fixes + smoke test)
2. P3 eval harness. Build this early so V5's step-11k model gets a baseline scorecard.
3. P1 data (long downloads run in the background while doing 4)
4. P2 tokenizer
5. P4 pretrain, then P5 chat tune, then P6

## 5. Things that would make it dumber (avoid)
- Training past the point where val loss turns up (that was V5).
- Repeating small sources many times to "weight" them; get more unique data instead.
- LLM-generated text (user rule, and it also leaks benchmark answers).
- Scaling the model before scaling the data.

## 6. RESUME HERE (updated 2026-11-19 afternoon)
**User did:** accepted bigcode/the-stack-dedup terms; HF read token saved at C:/Users/User/.secrets/hf_token.txt and as Kaggle secret `HF_TOKEN` (a duplicate " HF_TOKEN" with a leading space also exists, harmless). The token was pasted in chat once, so rotate it after the pipeline finishes. The optional GPU check was declined.

**Built + tested locally (all on 1% dry runs in work/v6_dry, nothing in data/v6 yet):**
- `training/v6/filters_v6.py`: licence allow-list (deny-only copyleft for The Stack), code quality filter, secret/PII scrub, own MinHash LSH (uint32 sigs), 13-gram decontamination (ignores mostly-numeric eval n-grams; real contamination rate 2/8000). Tests: `tools/test_filters_v6.py` ALL PASS.
- `training/v6/fetch_corpus_v6.py`: 26 sources with real schemas verified: The Stack dedup py/js/ts/sql/shell/c/go (budgets 5.35G chars), enwiki 2.8G, simplewiki, NVD (fkie-cad feed, streamed), CWE, CAPEC, ATT&CK, OWASP cheat sheets/WSTG/ASVS, Sigma, all 7,561 current RFCs, Stack Exchange security/unix/serverfault/dba, python/node/postgres docs, cpython Lib. Resumable per source and per Stack shard.
- `tokenizer/v6/tokenizer_v6.py`: 32k BPE, FIM + chat special tokens, forced indentation merges, `compare` vs v4. Test tokenizer (19M chars) already beats v4 on every domain (python 3.73 vs 2.99 bytes/token).
- `training/v6/prepare_dataset_v6.py`: streaming, 4-process, cross-source MinHash, uint16 bins + manifest with per-source `weight`. ~450k tok/s on 4 cores.
- `training/v5/train_v5.py`: `ZX_DATA_VERSION=v6` + `--fim-rate` (token-level PSM on code_* sources), manifest weights. FIM windows verified to reassemble exactly; V5 smoke test still ALL PASS. Backup train_v5.py.bak-2026-11-19-prefim.
- ZX-Sec-100 v2: distractors length-matched (pick-longest 76% -> 28%). v1 kept as zx_sec_100_v1.jsonl; the v5 baseline sec numbers are v1 numbers, so re-run the baseline on v2.
- Kaggle notebooks generated by `tools/build_kaggle_data_runner.py`: kaggle/v6_fetch (CPU, internet, HF_TOKEN) and kaggle/v6_prep (reads fetch output: tokenizer 32k + compare + prepare).

**Status:** zyrnexa-v6-fetch v1 pushed and stopped as designed: "HF_TOKEN secret not attached". The user must attach the secret in the Kaggle UI and Save & Run All.
**Next:** monitor fetch (`kaggle kernels status princeajcuyos/zyrnexa-v6-fetch`); if it runs out of time, attach its output to a new version (the runner continues from it). Then push kaggle/v6_prep, check the tokenizer compare + manifest, rerun zx_eval baseline on v6 sec quiz, then build the V6-125M trainer runner (`build_kaggle_runner.py` with ZX_DATA_VERSION=v6, --fim-rate 0.5, kernel_sources = prep).

- 2026-11-19 evening: V6 TRAIN notebook BUILT + tested locally (kaggle/v6_train, kernel princeajcuyos/zyrnexa-v6-train, reads zyrnexa-v6-prep output in place, ZX_DATA_VERSION=v6, --fim-rate 0.5, 2.5B tokens). Generate with `tools/build_kaggle_runner.py --data-version v6 --kernels princeajcuyos/zyrnexa-v6-prep`; for session 2+ add the previous train notebook to --kernels and pass --require-resume. Fetch run at 3.2h: 6.4G chars collected before wiki/RFC, no failures.
- 2026-11-19 ~16:40: FETCH (zyrnexa-v6-fetch v371282880) at 13,300s: ALL sources done except rfc_all (7,561 RFCs, started 12,049s, ~1h). Totals 9.61G chars (code 5.35G all budgets full, nvd 409k docs, SE 0.95G, enwiki 2.8G, simplewiki 0.26G), no failures (serverfault download retried once OK). Kaggle output shows 0 B until the run ends - normal.
  NEXT: 1) confirm fetch COMPLETE, `kaggle kernels output princeajcuyos/zyrnexa-v6-fetch -p work/v6_fetch_out` (log only is enough; check rfc_all count, 'fetch exit 0'). 2) `kaggle kernels push -p kaggle/v6_prep` (CPU, ~2-4h) -> check tokenizer_compare_v6.json + manifest_v6.json totals (~2.5B tokens expected). 3) `kaggle kernels push -p kaggle/v6_train` (T4x2, ~2-3 sessions; session 2+: rebuild with --kernels prep,train --require-resume). 4) zx_eval v5 baseline on ZX-Sec v2. 5) remind user to rotate HF token.

- 2026-11-20: V6 SESSION 1 DONE (step 7000, best val 2.7880, exit 0; log work/v6_train_s1/log.txt). zx_eval.py now auto-picks the v4/v6 tokenizer by checkpoint sha (tested on v5 + fake v6). V5 step-11k re-scored on ZX-Sec v2: acc_pmi 38% (the 44% was v1). Kaggle CPU eval notebook princeajcuyos/zyrnexa-v6-eval pushed (tools/build_kaggle_eval_runner.py; code+sec on v6 step-7000 best.pt; results in its output results/v6_step7k.json).
  SESSION 2 READY, NOT PUSHED: kaggle/v6_train_s2 (kernel princeajcuyos/zyrnexa-v6-train-s2, inputs = prep + v6-train output, --require-resume, --stop-after-step 25000 ≈ 10.5h of the 12h limit; code hashes identical to session 1). Push AFTER the weekly GPU quota resets: `.venv/Scripts/kaggle.exe kernels push -p kaggle/v6_train_s2`. Session 3 = same builder with --kernels prep,v6-train-s2 and stop ~43000.
- 2026-11-20 later: V6 step-7k EVAL (Kaggle CPU zyrnexa-v6-eval): ZX-Code-50 0/50 (21 SyntaxError, 18 wrong answer), ZX-Sec v2 acc_pmi 38% = same as V5 step 11k (38%). Expected at 9% of training; re-eval after each session.
  V7 DATA part 1 pushed: kernel princeajcuyos/zyrnexa-v7-fetch-p1 (kaggle/v7_fetch_p1, built by `tools/build_kaggle_data_runner.py --v7-part 1`): code only, V6 budgets x3 (~16G chars ≈ 4.7 GB), skips the Stack shards V6 used (ZX_SHARD_START in fetch_corpus_v6.py; tested locally: shell skipped data-00002, took data-00006). Needs the HF_TOKEN secret attached in the Kaggle UI. Backups *.bak-2026-11-20-prev7. Part 2 = attach p1 output as input, the runner continues (done markers).
- 2026-11-20 22:00: V7 FETCH P1 COMPLETE (fetch exit 0, ~5h14m, 0 errors). 16.05G chars / 4.0 GB, all 7 code budgets full: python 7.2G (1.61M docs), js 2.4G, ts 1.5G, c 1.8G, go 1.5G, sql 0.9G, shell 0.75G. Log + manifest at work/v7_fetch_p1_out. NEXT: decide part 2 (non-code) / v7 prep; session 2 of V6 after quota reset; rotate HF token.
- 2026-11-20 night: V7 FETCH P2 pushed (kernel zyrnexa-v7-fetch-p2, kaggle/v7_fetch_p2, `build_kaggle_data_runner.py --v7-part 2`). Non-code that is actually new: 9 unused Stack Exchange sites (SE_SITES_V7 in fetch_corpus_v6.py: devops, reverseengineering, networkengineering, crypto, cs, softwareengineering, codereview, askubuntu, superuser; ~3.5 GB of 7z) + enwiki shards 7+ (2.8G chars). Security/docs sources NOT refetched (V6 took them in full). Dry run on se_devops OK. Backups *.bak-2026-11-20-prev7p2. Needs HF_TOKEN attached in UI if it stops. STATUS: v1 stopped as designed (HF_TOKEN not attached) — user must attach secret in UI + Save & Run All.
  2026-11-20 late: user attached HF_TOKEN, version 371837091 RUNNING. Next: check log for 'fetch exit 0', then V7 prep (p1+p2 as inputs).

- 2026-11-21 ~06:40 PH: V6 SESSION 2 PUSHED (zyrnexa-v6-train-s2 v1) with 1h28m old quota left, reset in ~1h24m (intent: run across the weekly reset). Check log for "resumed from step 7000".
- 2026-11-21 evening: SESSION 2 DONE (step 25000, val 2.4855 best at 24k). SESSION 3 READY, NOT PUSHED: kaggle/v6_train_s3 (princeajcuyos/zyrnexa-v6-train-s3, inputs prep + s2). Trainer upgrades (tests: tools/smoke_test_train_v5.py ALL PASS + tools/test_anneal_timestop.py ALL PASS; backup train_v5.py.bak-2026-11-21-s2):
  * --stop-after-seconds: session time budget instead of a fixed stop step (runner --session-seconds 41400), so each session uses all of its time.
  * runner --fast: tries [no grad-ckpt, batch 8 x accum 2, +torch.compile] -> [same without compile] -> [old safe settings]; a failed attempt resumes from latest.pt with the next one. Same effective batch, so the schedule doesn't change.
  * --anneal-start-step 68665 (last 10%): LR decays linearly to 0 + code/security x1.5, docs x1.2, simplewiki x0.5. Inactive until step 68665, so the same flags are reused for sessions 4/5.
  * NOT changed: --eval-batches (would change the val set vs the stored best_val -> fake "no gain" -> patience early stop).
  Push: `.venv/Scripts/kaggle.exe kernels push -p kaggle/v6_train_s3`; check the log for "ATTEMPT fast+compile", the tok/s vs 18.1k, and "Resumed ... at step 25000". Session 4 = same builder with --kernels prep,v6-train-s3.
- 2026-11-21 ~10:30 PM: V7 FETCH P2 confirmed COMPLETE (fetch exit 0, 4.44G chars: 9 new SE sites + enwiki 2.8G). V7 PREP PUSHED: kernel princeajcuyos/zyrnexa-v7-prep (kaggle/v7_prep, `tools/build_kaggle_data_runner.py --v7-prep`, new STAGE "prep7"). Inputs: v7-fetch-p1 + v7-fetch-p2 (merged per source by symlink) + v6-prep (its tokenizer is copied, NEVER retrained; sha256 25e8deff...). prepare_dataset_v6.py ORDER now includes the 9 new SE sites (backup .bak-2026-11-21-v7). Local test OK. Expect ~3-4h on CPU, output ~12 GB data/v7 (train/validation bins + manifest_v6.json). V7 plan default = Option A: continue V6-125M on V6+V7 data (~8.5B tokens, ~90 GPU-h, ~3 weeks of quota); Option C = 1B on TPU if TRC grants. The trainer will need multi-dir data support (v6 + v7 sources) before V7 training.
- 2026-11-22 04:30: SESSION 3 DONE: stopped at step 55,100 (time budget, exit 0, fast+compile ran the whole session), best val 2.2610 at step 55k (36k 2.3989). SESSION 4 PUSHED (zyrnexa-v6-train-s4, inputs prep + s3): finishes V6 at 76,294, anneal from 68,665.
- 2026-11-22 ~12:55: V6 COMPLETE. Session 4 ran 24,360 s, exit 0, step 76,294, FINAL best val 2.1410 (anneal 68,665 -> end: 2.1781 @70k -> 2.1410). Final bpb: python 0.574, js 0.519, ts 0.476, c 0.664, go 0.603, sql 0.650, shell 0.856, nvd_cve 0.730, mitre_cwe 0.738, rfc 0.714, enwiki 1.026. Final weights = output of princeajcuyos/zyrnexa-v6-train-s4 (checkpoints/v6_125m/best.pt). Launched: zyrnexa-v6-compare v3 (CPU) and name-that-llm-zyrnexa-pool4 (GPU, 1.3 epochs, seed 1) on the final V6.
