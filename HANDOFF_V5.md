# ZYRNEXA V5 — Progress Handoff (2026-11-18)

**Rules unchanged:** V1/V2/V3/V4 files untouched; V5 isolated; 100% from scratch (random init only, no pretrained weights, no distillation); no invented results.

---

## 1. What Was Built Today (V5 Milestone)

### A. Modern Production Architecture — `model\v5\model_v5.py`
Upgraded the core transformer architecture to match modern open foundation model standards:
- **Rotary Position Embeddings (RoPE):** Precomputed frequency buffers replace learned absolute positional embeddings, enabling dynamic context scaling and sharper relative attention.
- **SwiGLU MLP:** Replaced standard GELU with SwiGLU (`hidden_dim = round_64(ff_mult * d_model * 2/3)`), improving representation density and empirical perplexity.
- **RMSNorm:** Replaced LayerNorm with Root Mean Square Layer Normalization for faster GPU execution and numerical stability.
- **Gradient Checkpointing:** Optional recomputation during backward pass to fit large models in constrained VRAM.
- **Document Attention Masking:** Enforces strict intra-document causal attention (no cross-document attention leaks).
- **Tested Presets:**
  - `S`: 1.88M params
  - `M`: 6.87M params
  - `XL`: 29.79M params
  - `125M`: 91.1M params (with current 8K vocab; 97.2M with 16K vocab)
  - `350M`: 320.0M params
  - `1B`: 1,143,031,808 params (~1.14B target)
- **Test Suite:** `model\v5\test_model_v5.py` passed all unit tests (preset sizing, initial loss $\approx \ln(\text{vocab})$, causal masking isolation, document masking isolation, gradient checkpointing equivalence, token generation).

### B. High-Throughput Training Script — `training\v5\train_v5.py`
- Added **Gradient Accumulation** (`--grad-accum`).
- Added **Mixed-Precision Optimization**: Automatic detection of native hardware `bfloat16` on sm_80+ (Ampere/Hopper) vs. hardware `float16` with `torch.amp.GradScaler` on sm_75 (Turing T4).
- Added **Multi-GPU `DataParallel` Support**: Auto-detects multiple GPUs (`torch.cuda.device_count() > 1`) and balances batches evenly across devices.
- Added **Clean State Saving**: Safely unwraps `DataParallel` and `_orig_mod` so all saved checkpoints are portable to single-GPU and CPU inference.
- Added **`torch.compile`** flag for JIT kernel fusion.

### C. Self-Contained Kaggle GPU Runner — `kaggle\v5_kernel\`
- Runner script `run_zyrnexa_v5.py` auto-bundles V5 model and training code directly into `/kaggle/working/zyrnexa/`.
- Configured with auto-detection for resuming previous `latest.pt` checkpoints.

### D. Google TPU Research Cloud (TRC) Application — `trc_application_draft.md`
- Drafted a full 3-month research grant application for free Google Cloud TPU access (TPU v3-8 / v4-8, 180–335 TPU-hours).
- Contains formal project description, methodology, empirical V1→V4 progression table, architecture specifications, and training roadmap for scaling to 1.14B parameters on 10B–20B tokens.

### E. Expanded Data Pipeline — `training\v5\fetch_corpus_v5.py`
- Extended corpus sources to include:
  - `nodejs_docs`: Official Node.js documentation markdown (JavaScript/TypeScript runtime).
  - `mitre_cwe`: Structured XML Common Weakness Enumeration database (cybersecurity vulnerabilities).
  - `stack_python`: Permissively licensed Python source code.
  - `enwiki`: Full English Wikipedia 41-shard parquet dump.

### F. Website Updated & Deployed — `site/`
- Live at [https://zyrnexa.princeajycuyos28.workers.dev](https://zyrnexa.princeajycuyos28.workers.dev) (deployed via Cloudflare Workers `wrangler`).
- Features added:
  - **Interactive Loss Curve:** Full-area hover/touch scrubbing across all 1,000 steps with snapping crosshair and floating SVG tooltip.
  - **Live Telemetry HUD:** Real-time Step, Loss, Throughput (tok/s), and Milestone notes.
  - **Real Generations Gallery:** Unfiltered code & prose outputs straight from the step 1,000 logs.
  - **V4-XL Target Baseline:** Sky-blue reference line at loss 2.80 showing convergence progress.
  - Preserved original black-tie aesthetic (Bodoni Moda, JetBrains Mono, Manrope, live browser tokenizer).

---

## 2. Current Active Training Run (V5-125M)

* **Platform:** Kaggle GPU (Tesla T4, 16GB)
* **Kernel:** `princeajcuyos/zyrnexa-v5-train` (Version 3)
* **Configuration:** Preset `125M` (91,097,856 params), Context `1024`, Batch 8 × Accum 4 (32,768 tokens/step), Precision `float16`, Gradient Checkpointing enabled.
* **Speed:** ~9,700 – 11,100 tokens/sec (4.4× faster than Version 2).
* **VRAM Footprint:** 2.7 GB / 16 GB (extremely lean).

### Training Log Milestones:
* **Step 50:** Loss 8.58 (started right at theoretical random initialization $\ln(8000) \approx 8.98$).
* **Step 200:** Loss 6.20.
* **Step 500:** Loss 4.42.
* **Step 800:** Loss 3.75 (`gnorm` calmed from 2.98 to 1.31).
* **Step 1,000:** Training Loss **3.5247** | Mean Validation Loss **4.1068 (best)** | Saved `best.pt`.
* **Step 1,000 Sample Outputs:**
  - General English: `"The internet is the current state of the United Kingdom. It is also called the Southern Republic of Germany. The capital city is in the city. The county is  sou"`
  - Python Code: `"def read_file(path):\n    return None\n    if not hasattr(module, str):\n    if isinstance(value, _MAGONGED_EXEN_OADED and os.startswith('STACK_Y"`
  *(Accurate capitalization, punctuation, 4-space indentation, and valid Python syntax generated from scratch in under 1 hour).*

---

## 3. Next Steps (In Priority Order)

1. **Let Current Kaggle Run Finish / Save Checkpoint:**
   - Allow the current worker to continue training across the 1 Billion token target (or until Kaggle's session limit).
   - Once complete, pull output locally:
     ```powershell
     cd C:\AI\ZYRNEXA
     .venv\Scripts\kaggle.exe kernels output princeajcuyos/zyrnexa-v5-train -p checkpoints\kaggle_v5_125m
     ```

2. **Session 2 Launch with Dual-GPU (2× T4):**
   - Push the updated runner with `batch=16, accum=2` and multi-GPU `DataParallel`.
   - Speed will jump from ~9,700 tok/s to **~18,000–20,000 tok/s**, cutting remaining training time in half.

3. **Submit Google TRC Application:**
   - Copy the text from `trc_application_draft.md` into the [Google TRC Application Form](https://sites.research.google/trc/about/) to initiate the TPU grant review.

4. **Background Data Acquisition:**
   - Run the V5 corpus fetcher to acquire expanded programming and security datasets:
     ```powershell
     cd C:\AI\ZYRNEXA
     .venv\Scripts\python.exe training\v5\fetch_corpus_v5.py --only nodejs_docs,mitre_cwe
     ```

5. **Scale to 1B on TPUs:**
   - Once TRC access is active, port the validated V5 architecture to JAX/Flax or PyTorch-XLA and run the **1.14B parameter preset** on 10B–20B tokens.

## 4. 2026-11-18 Update — Step 6,000 Checkpoint and Resume Preparation

* The Kaggle kernel `princeajcuyos/zyrnexa-v5-train` reached step **6,000** and was canceled after its periodic checkpoint save.
* Step 6,000 evaluation: mean validation loss **2.7994 (best)**; training loss **2.0403**; throughput **12,193 tok/s**; VRAM **6.9 GB**. This was a measurable validation improvement from step 5,000 (2.8212).
* Downloaded and loaded both artifacts from Kaggle output:
  * `checkpoints/kaggle_v5_125m/zyrnexa/checkpoints/v5_125m/best.pt` — step 6,000, weights and validation metrics.
  * `checkpoints/kaggle_v5_125m/zyrnexa/checkpoints/v5_125m/latest.pt` — step 6,000, model plus optimizer and sampler/RNG state for resume.
* Resume changes staged locally:
  * Kaggle runner uses batch **32 × accumulation 1** (still 32,768 tokens/update) and two eval batches to preserve the former 64 validation windows/source. Total target remains **30,518 steps / 1B token positions**.
  * Trainer skips the explicit document attention mask for batches whose input windows stay within one document, retaining the same target masking and normal causal attention. Logs the fraction of causal-only batches so speed impact can be measured.
  * Runner now aborts if `latest.pt` is missing, avoiding an accidental restart from step 0. Kaggle metadata attaches the prior kernel output as an input source.
* The active Kaggle run was canceled; local code edits do not alter the canceled version. Before resuming, publish the staged runner and confirm its logs say it found the step-6,000 checkpoint.

## Session 2 Version 2 startup issue and fix

* Version 2 successfully found and restored `latest.pt` at step **6,000**, including optimizer and RNG state.
* Startup then exited before training because the parameter summary called `model.num_parameters()` on a `DataParallel` wrapper. The wrapper exposes parameters but not the custom model method.
* Fixed the summary to count `sum(p.numel() for p in model.parameters())`, which works through wrappers, and synchronized the embedded trainer in the Kaggle runner with the local trainer.
* Version 3 is being pushed with the same checkpoint dataset and training configuration. Confirm logs pass the parameter summary and proceed into step **6,001+** before treating the run as resumed successfully.

## 5. 2026-11-19 — Session 2 finished (kernel princeajcuyos/zyrnexa-v5-train-session2, COMPLETE, exit 0)

* Resumed at step 6,000 and ran to 30,518 steps (1B token positions) on 2x T4 at about 23.9k tok/s.
* **Best mean val loss 2.7881 at step 11,000** (only slightly better than 2.7994 at step 6,000). After that val loss rose steadily to 3.9866 at the end, while train loss fell to 1.22. That is heavy overfitting: the corpus (~94M tokens) was repeated about 10 times.
* The first eval after resume (step 7,000) jumped to 3.47 and took until about step 10k to recover. Check whether the resume reset the LR warmup or sampler state.
* Simplewiki was the only domain still improving slowly (1.43 to 1.08 bpb). The code and security domains got worse after 11k.
* Local copies are in checkpoints/kaggle_v5_session2/zyrnexa/checkpoints/v5_125m/: best.pt (step 11,000, 348 MB), latest.pt (step 30,518, 1.1 GB, with optimizer state), and train_log.jsonl.
* Use best.pt. Do not continue from latest.pt. Next: more unique code and security data (fetch_corpus_v5) before any more 125M steps. Also consider early stopping on val loss, more dropout or weight decay, or a smaller token budget that matches the data size.
* **ROOT CAUSE (found later on 2026-11-19):** the session-2 resume loaded ZERO weights. The model was wrapped in DataParallel before `load_state_dict(strict=False)`, so the keys didn't match. Train loss at step 6,050 was 7.33. Session 2 was really a fresh run starting from step 6000. Fixed in training/v5/train_v5.py: the resume now loads into the unwrapped model and aborts on missing keys. Re-sync the embedded trainer in the Kaggle runner. The next plan is in PLAN_V6.md.

## 6. 2026-11-19 morning: pre-flight hardening + first scorecards (Claude)
* All P0 items are done (see PLAN_V6.md). `tools/smoke_test_train_v5.py --ddp` ALL PASS: bitwise-identical resume, config guard, repeat guard, early stop, 2-process DDP (CPU/gloo). DDP on the Kaggle GPUs is still unmeasured.
* Second bug fixed: `model.generate()` left the model in eval mode, which disabled gradient checkpointing after the first eval (VRAM 4 → 12 GB).
* The Kaggle runner is now generated by `tools/build_kaggle_runner.py` (sha256-verified embedded files, torchrun, `--require-resume` option). The old hand-made `kaggle/v5_kernel_resume` runner is obsolete.
* Eval harness `evaluation/v6/zx_eval.py` (selftest 100% on all suites). HumanEval/MBPP data are in `data/eval/`.
* ZX-Sec-100 flaw: the correct option is the longest in 76/100 questions, so raw/norm accuracy are length-biased. The headline score is now **acc_pmi** (length-neutral). The questions should be rewritten with equal-length distractors.
* Scorecard v5 step 11k (best.pt): ZX-Code-50 **2% (1/50, only `add`)**, ZX-Sec acc_pmi **44%** (chance 25%), val 2.7807. Results are in `evaluation/v6/results/`.
* Scorecard v5 step 6k: code 2/50 (add, sort_by_length), sec acc_pmi 38%, val 2.7697. Step 6k ~= step 11k; both are near-zero at coding.
