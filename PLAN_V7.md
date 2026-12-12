# ZYRNEXA V7 plan (2026-11-21; the user said GO)

Rule unchanged: 100% from scratch (no pretrained weights from anyone else), no LLM-generated pretraining text.

## Decision: V7-200M, grown from V6 (depth up-scaling)
- Copy V6's 12 trained layers into a 24-layer model (SOLAR-style depth up-scaling): 109.5M -> ~195M params.
  Embeddings and tokenizer unchanged (V6 32k tokenizer, sha256 25e8deff...), so V7 starts from everything V6 learned.
- Why not the alternatives: 125M is too small to use ~8.5B tokens well; 350M+ from scratch stays undertrained on
  ~30 GPU-h/week; ~1B needs TPU Research Cloud (would become V8).

## Compute budget (Kaggle 2x T4, ~30 GPU-h/week)
- V6-125M: ~24-25k tok/s. Expected V7-195M: ~13-14k tok/s (to be measured) -> ~5.5B tokens in ~4 weeks.
- The competition shares the quota: max ~1 competition GPU run per week while V7 trains.

## Data
- V6: 2.68B tokens (26 sources). V7 prep (kernel zyrnexa-v7-prep): ~6B new tokens = code in 7 languages from
  unused Stack shards, 9 new Stack Exchange sites, more enwiki. Mix both; cap repeats (repeat guard) at <= 2 passes.

## Training recipe
1. Growth: new model = V6 final weights with layers duplicated (layer i -> layers 2i, 2i+1, or the SOLAR overlap
   variant); short warmup.
2. Schedule: warmup -> stable (constant LR) -> decay (WSD). Decay phase (last ~10-15%) on the best data
   (code + security + docs boosted, simplewiki down), LR -> 0.
3. Context extension: the last ~5% at ctx 2048 (RoPE), with long documents preferred.
4. Same resumable sessions, time budget, fast-mode fallback, and bit-exact resume tests as V6.

## Post-training
- Chat SFT on human-written instruction data only (OpenAssistant OASST1, Dolly-15k; check licences), with
  <|system|>/<|user|>/<|assistant|> tokens (already in the tokenizer). Record the "first reply" for the site/intro.

## Targets (honest ranges)
- Val loss ~2.12-2.20 (V6 end expected ~2.30). Python bpb ~0.53-0.56. Beat GPT-2 on ~10 of 11 domains.
- Code-exec benchmark: a few of 50. Chat: simple coding/security answers.

## Engineering TODO (no GPU)
- [x] model growth: tools/grow_model.py (function-preserving: copy + zero-output twin per layer; selftest max logit diff 0.0). 24 layers = 194.5M params
- [x] trainer --extra-data-dirs (sources join as name@dir, tokenizer sha checked) + --init-from + --n-layers + preset 200M
- [x] --schedule wsd (constant after warmup, anneal phase decays to 0); cosine stays the default
- [x] --ctx-switch-step/--ctx2 (half micro-batch, same tokens/step). Tests: tools/test_v7_trainer.py ALL PASS (11). Trainer backup train_v5.py.bak-2026-11-21-v7. Session 4 kernel embeds the OLD trainer (built before), unaffected.
- [ ] throughput benchmark of the 195M config on Kaggle (short run) before committing
- [ ] eval: bpb comparison vs GPT-2/Neo/OPT/CodeParrot/SmolLM (+ Pythia-160M), ZX-Code-50, ZX-Sec

## Next steps (after V6 session 4 + V7 prep finish)
1. Download V6 final best.pt -> grow -> checkpoints/v7_init/grown.pt, then upload it as a Kaggle dataset (or a notebook output) for V7 training.
2. Throughput benchmark: a short V7-200M run (batch 8 x accum 2 per GPU, fast mode) -> tokens/s -> set max-tokens and the session count.
3. Session plan: --preset 200M --init-from grown.pt --extra-data-dirs <v7 prep data> --schedule wsd --anneal-start-step ~85-90% --ctx-switch-step ~95%.

## Data status
- 2026-11-22 01:20: zyrnexa-v7-prep COMPLETE (exit 0, 11,300 s): 5,572.5M train tokens + 52.9M val, 17 sources, tokenizer sha 25e8deff (same as V6). Python 1,892M, JS 647M, C 541M, Go 473M, TS 388M, SQL 282M, shell 233M, enwiki 705M, SE codereview 130M, superuser 100M, askubuntu 95M, softwareengineering 39M, cs 18M, crypto 15M, networkengineering 7M, reverseengineering 5M, devops 2M. V6 + V7 = 8.25B tokens. Output = notebook princeajcuyos/zyrnexa-v7-prep (data/v7, manifest_v6.json); manifest copy in work/v7_prep_out.

## Lesson from the V6 anneal (2026-11-22)
- The anneal multipliers (x1.5) barely changed tiny sources: mitre_cwe/capec/attack/owasp* showed 0.000 of the mix (a few hundred K tokens out of 2.68B). For V7: add a "floor" option (e.g. --anneal-floor 0.005 per boosted source, capped by the repeat guard) so small high-value sources really appear in the decay phase. The training-loss drop at the anneal is partly the easier code-heavy mix; judge annealing by val loss only.

## Learn-faster experiments (A/B on Kaggle, ~20 min each, before committing V7) - user asked 2026-11-22; QUALITY FIRST: adopt only if val loss at equal tokens is >= as good
Implemented 2026-11-22 (all OFF by default; backup train_v5.py.bak-2026-11-22-speed): --no-doc-mask, --fused-adamw, --optimizer muon (+ --muon-lr 0.02; MuonWithAdam = Muon for block matrices, AdamW for tied embeddings/norms; one optimizer object so resume works). tools/test_v7_speed.py: Muon trains (tiny S: val 7.18 vs AdamW 7.31 at the same steps), stop/resume reaches the same val 7.1760; occasional silent subprocess kills = laptop RAM pressure, not code.
Throughput:
- [ ] attention fast path: V6 logs show "causal-only 0%" (nearly every window crosses a document, so SDPA runs with a dense mask). Options: (a) document-aligned windows, (b) no cross-doc mask (GPT-2/3 style, EOS separator). Measure tok/s + loss at N steps.
- [ ] fused AdamW (torch.optim.AdamW(fused=True)).
- [ ] bigger micro-batch (VRAM 7.2/15 GB at 125M; recheck for 195M).
Sample efficiency:
- [ ] Muon optimizer for 2D weight matrices (AdamW for embeddings/norms/head), as in modded-nanoGPT; compare val loss at equal tokens.
- [ ] anneal floor for small high-value sources (see the anneal lesson above).
