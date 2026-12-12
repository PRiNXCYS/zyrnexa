# Paper outline (draft 0, 2026-11-22)

Working title: **ZYRNEXA: Training a Code-and-Security Language Model from Scratch on Free Cloud Compute**
Alt: *Beating GPT-2 on a $0 Budget: Lessons from Training a 110M Code Model on Free Kaggle GPUs*

Author: Prince AJ Y. Cuyos (University of Mindanao Tagum College). AI tools are NOT authors; disclose AI-assisted
coding/writing in the acknowledgements (arXiv policy: authors take full responsibility for all content).
Target: arXiv cs.CL or cs.LG (first submission needs an endorsement), later a workshop (efficient ML / low-resource).

## Abstract (draft, fill numbers at the end)
We train ZYRNEXA, a 110M-parameter decoder-only language model for source code and security text, entirely from
random initialization on free cloud accelerators (Kaggle, 2x T4), with a total compute budget of $0. We build a
2.68B-token corpus from 26 openly licensed sources, a 32k byte-level BPE tokenizer with fill-in-the-middle tokens,
and a fault-tolerant training pipeline that survives 9-12 hour session limits. On 11 held-out sets ZYRNEXA V6 reaches
lower bits-per-byte than GPT-2 (124M) on all 11 and is best among five public ~110-135M models on 8 of 11.
We also report document-aligned batching, which raises throughput by 17% at equal validation loss, and model growth
(12 -> 24 layers) to continue training at 195M. We discuss limitations honestly: functional code generation is weak
(0/50 on our small pass@1 suite at step 7k), and our comparison sets are drawn from our own validation split.

## 1. Introduction
- Motivation: small labs and students cannot afford pretraining; how far can free quotas go?
- Contributions (bullet list): (1) full open recipe on free compute; (2) evaluation vs 5 public small models;
  (3) document-aligned batching (+17% tok/s, same loss); (4) growth V6 -> V7; (5) failure log (what broke and why).

## 2. Related work
GPT-2, GPT-Neo, OPT, CodeParrot, SmolLM (baselines); nanoGPT/modded-nanoGPT; data quality (The Stack, licence
filtering); FIM (Bavarian et al. 2022); document masking/packing; model growth (stacking, e.g. Gong et al. 2019;
Du et al. 2024); WSD schedules; low-resource training. (Verify every citation before use.)

## 3. Data
26 sources, licence filter, secret scrubbing, dedup; token counts per source (2,678.4M train / 27.9M val);
tokenizer v6 32k + FIM; table of sources with licences. [HAVE: manifests; NEED: final table]

## 4. Model and training
Architecture (RoPE, RMSNorm, SwiGLU, tied embeddings, 12 layers d=768); preset table; WSD/cosine; FIM rate 0.5;
DDP on 2x T4 fp16, ~16.9k tok/s; 4 sessions, 76,294 steps, final val 2.141; resume/checkpoint design and the bug
we hit (silent weight-load failure, now guarded). [HAVE: logs per session]

## 5. Document-aligned batching
Problem: short documents (SimpleWiki median 194 tokens) make 98.5% of random 1024-token batches cross a document
boundary -> dense document mask -> slow attention path. Method: each micro-batch is either all in-document windows
from long documents (plain causal attention) or mixed (masked), chosen by token share so the source mix is unchanged.
Results (V7 195M, Kaggle 2x T4, 15 min/variant): mask 7,620 tok/s val@150 2.2598 vs aligned 8,934 tok/s (+17%)
val@150 2.2605; ~74% fast-path batches on V6+V7 data. [NEED: longer run + repeat seeds for error bars]

## 6. Evaluation
- Bits-per-byte on identical 1500-char passages from 11 held-out sets vs GPT-2, GPT-Neo, OPT, CodeParrot-small,
  SmolLM (table from zyrnexa-v6-compare). [HAVE]
- NEED before submission: an OUTSIDE test set none of the models trained on (e.g. code/security text published
  after all baselines' release dates), plus contamination check.
- Functional tests: pass@1 suite, ZX-Sec multiple choice (38% at 7k). [NEED: rerun on final V6 and V7]
- Kaggle "Name That LLM": ZYRNEXA as a feature extractor/classifier, 0.307 -> 0.520 (secondary result).

## 7. Model growth to V7 (if ready)
24-layer growth from V6, loss starts ~1.82 after growth; training results on GPU/TPU. [PENDING V7]

## 8. Limitations and ethics
Home-field eval sets; small model invents facts; weak functional code; security text dual-use; data licences;
compute disclosure; AI-assisted engineering disclosed.

## 9. Conclusion + release
Open weights / code / data recipe (licence TBD, see ROADMAP release checklist).

## TODO to reach submission
1. Outside test set + rerun the comparison (biggest credibility item).
2. Repeat the doc-aligned benchmark longer, 2-3 seeds.
3. Final V6 functional evals; V7 results if available.
4. Figures: loss curves, bpb table, throughput bar chart.
5. Write in LaTeX (arXiv template); the user writes the intro/conclusion in their own words.
6. Find an arXiv endorser (cs.CL/cs.LG); verify every citation.
