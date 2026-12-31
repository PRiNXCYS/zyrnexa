# V8 high-quality data plan (2026-12-31)

Goal (user): stop spending the token budget on ordinary text. Train V8 on high-quality tokens, as many as we can get
(no cap), without ever lowering training quality. Speed and quality rules from the user still apply: no closed-model
data (no Claude / GPT / Gemini output), licence-OK sources only, every change checked by the exam gate.

## Where we are

V8 has read 3.9B of a 17.62B-token corpus (step 60,169). The corpus by size:

| group | tokens | quality today |
|---|---|---|
| raw GitHub code (python, js, c, go, java, ts, sql, shell, ...) | ~7.0B | NOT filtered for quality |
| FineWeb-Edu (4 parts) | 3.3B | filtered (edu score >= 3) |
| Wikipedia | 1.2B | good |
| OpenWebMath | 1.0B | mixed (raw math pages) |
| peS2o (papers) | 1.0B | good, dense |
| commits, StackExchange, docs, security sources | rest | good; security already beats Qwen2.5-1.5B on 6 topics |

The biggest part of the corpus (code) is the least filtered. That is the first thing to fix.

## Why quality beats quantity (published results)

- FineWeb-Edu: the same model trained on edu-filtered web beats raw web by a wide margin on knowledge tests at the same token count.
- DCLM: model-based quality filtering was the single biggest gain of everything they tried.
- Phi-1 / "Textbooks are all you need": small models on textbook-quality code beat models trained on 10x more raw code.
- SmolLM2: Stack-Edu (classifier-filtered code) and FineMath beat their raw versions on code and math tests.
- Muennighoff et al. 2023: repeating good data up to ~4 times is almost as good as fresh data, so a smaller
  high-quality set can be read several times instead of padding with weak text.

## Sources (all licence-checked on the Hugging Face API, 2026-12-31)

| tier | source | licence | what it adds | notes |
|---|---|---|---|---|
| 1 | HuggingFaceTB/finemath (finemath-4plus, infiwebmath-4plus) | ODC-By | high-quality math pages | replaces most of OpenWebMath's weight |
| 1 | HuggingFaceTB/smollm-corpus cosmopedia-v2 | ODC-By (teacher Mixtral-8x7B, Apache-2.0) | synthetic textbooks, stories, how-tos | open teacher: allowed by the hybrid rule |
| 1 | HuggingFaceFW/fineweb-edu, int_score >= 4 only | ODC-By | the top slice of edu web | we already hold score >= 3 |
| 1 | OpenCoder-LLM/opc-fineweb-code-corpus | MIT | code-related web pages (tutorials, docs) | |
| 2 | our own raw GitHub code, re-scored | as before | keeps only the educational / well-written files | see the code scorer below |
| 2 | HuggingFaceTB/stack-edu | ODC-By (files keep their own permissive licences) | the classifier-filtered Stack v2 | holds blob ids only: contents come from Software Heritage, needs a separate fetch path; check access first |
| 3 | OpenCoder-LLM/opc-annealing-corpus (algorithmic + synthetic code) | ODC-By | for the cooldown at the end | which model wrote the synthetic parts is NOT stated on the card: check the paper before use |
| 3 | our own lessons (Habagat plan), open teachers only | own | targeted code + security exercises | small amounts (GPU-bound), after tier 1 |

## The code scorer (tier 2)

The Stack-Edu classifiers are open but too slow to run over 7B tokens on free GPUs. Plan:
1. Label a sample (~200k files) with the open Stack-Edu classifier on a short GPU session.
2. Distil those labels into a hashed n-gram linear model (fastText-style) that runs fast on CPU.
3. Score all of our code on free Kaggle CPU sessions (no GPU/TPU quota).
4. Write new parts: top bucket (read up to 2-3x), middle (1x), bottom (dropped or 0.25x).
5. Check: the CPU scorer must agree with the real classifier on held-out files (target >= 0.8 rank correlation).

## How it joins training (no shock, no quality loss)

- New data goes in as new prep parts in the same format (V8 128k tokenizer, uint32, train/val split, manifest).
  The trainer already reads several parts and takes a per-topic mix (--mix-json, built and tested 2026-12-30).
- Every new source gets its own validation split, added to the exam as new topics, so the gate sees it.
- Ramp: high-quality share 25% -> 50% -> 75% over three sessions. Each step is kept only if the exam gate passes
  (no topic forgets more than 0.01 bpb at 99%, overall not worse at 95%). A failed gate goes back to the last good mix.
- Decontamination before any upload: 13-word shingle check against the exam and the public test sets we will use
  (HumanEval, MBPP, ARC-easy/challenge, GSM8K, MMLU, CyberMetric).
- The cooldown at the end of the 20B pass uses the best tier (FineMath-4+, top code bucket, security, annealing data).

## What has to be checked before building

1. DONE 2026-12-31: tokenizer ~80k tok/s per core (cache warm, measured locally) -> 10B tokens ~ 9 h on one 4-core
   Kaggle CPU session; a Rust (HF tokenizers) port gave identical ids but no speed-up, so it was dropped.
2. Kaggle dataset size limits (10B tokens at uint32 = ~40 GB).
3. Software Heritage access for Stack-Edu contents (else tier 2 = our own re-scored code only).
4. The opc-annealing-corpus teacher model.

## Order of work

1. Tokenizer speed + storage check (CPU, local + one free CPU session).
2. FineMath-4+ part (smallest, clearest win) -> exam topic -> join at 25% in the first steered session.
3. Cosmopedia-v2 + FineWeb-Edu >= 4 parts.
4. Code scorer (tier 2) -> re-scored code parts.
5. Stack-Edu fetch if access works.
6. Own lessons (Habagat pipeline) for code + security gaps found by the exam.
