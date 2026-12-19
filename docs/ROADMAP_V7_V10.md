# ZYRNEXA roadmap V7 -> V10 (agreed with the user 2026-11-22)

Rules unchanged: no pretrained weights from anyone else; no text written by an outside AI in training data.
Focus first on KNOWLEDGE (Bisaya/Filipino support parked for later).

## Chosen ideas
| # | Idea | Target version | Notes |
|---|---|---|---|
| 1 | Run ZYRNEXA in the browser (WebGPU/ONNX, int8 ~100 MB) on the website | V7 | no server cost; live completion demo |
| 2 | VS Code extension: local fill-in-the-middle autocomplete | V7 | uses the FIM training; local inference (ONNX/llama.cpp-style runtime) |
| 3 | Open weights + model card on Hugging Face | V7 (user decides when) | the TRC text already promises open weights; confirm with the user first |
| 4 | Code-runner tool: write -> run in a sandbox -> read the error -> fix | V8 | needs tool-call format + sandbox (no network, time/memory limits) |
| 5 | Security modes: explain CVE, review code for vulnerabilities, log -> Sigma rule | V7 chat SFT (simple), V8+ (good) | data: human-written SE Code Review / Security answers, NVD, MITRE, Sigma |
| 7 | Human feedback loop on the website (thumbs / pick the better of two) | V8 | human preferences only -> DPO-style tuning; needs storage + abuse protection |
| 8 | Long-context repo mode (read a whole project) | V8-V9 | ctx 8k-32k, RoPE scaling, repo-level data ordering |
| - | Retrieval: trusted local docs index first (NVD, MITRE, OWASP, official docs, RFCs), web search with citations later | V7 index, V8 web | web pages are untrusted input: prompt-injection defence, always cite |
| - | Self-training on verified code (runs tests, keeps only passes) | V9 | disclose it on the site |

## Agent mode (the user asked: "like Claude, with access to my Supabase and git commit/push")
How it works: the model outputs structured tool calls (e.g. JSON), a harness program executes them
(git CLI, Supabase via its MCP server, file edits), returns the result, and the loop continues until done.
- Protocol: MCP (Model Context Protocol, open standard), so ZYRNEXA can reuse existing servers (Supabase, GitHub, files).
- Training: tool-use examples written by us (hand-written + programmatically templated from real tool runs), never by an outside AI.
- Safety by design: secrets stay in the harness (never in the model's context); read-only tools first; every
  write/destructive action (commit, push, migration, delete) needs the user's confirmation; sandbox and allow-lists; audit log.
- Realistic timing: simple read-only tools (read files, run tests, query docs) at V8 (~1B); reliable multi-step
  coding agent with commit/push and database access at V9-V10 (3-7B). Below ~1B, tool calls are too unreliable.
- Can start early as a harness project: build the agent loop + MCP client now, test it with V7 on harmless tools.

## Naming (agreed 2026-11-22)
- Engineering keeps version numbers (V6, V7...). Public SIZE TIERS get Philippine/Visayan mythology names, reused across versions (like Haiku/Sonnet/Opus):
  Tala (small, "star") -> Amihan (mid, "northeast wind") -> Habagat (large, "monsoon") -> Bakunawa (flagship, the moon-swallowing serpent).
  Special editions can use epic heroes: Agyu (Manobo hero, security edition), Bantugan (Maranao Darangen hero). Avoid sacred deities (e.g. Bathala).
- V7 (195M) = "ZYRNEXA 7 Tala" = FIRST PUBLIC RELEASE (target late Dec 2026, before the Kaggle deadline 2027-01-14).

## First public release checklist (ZYRNEXA 7 Tala)
- [ ] Browser demo on the website (int8/WebGPU), chat version, VS Code FIM extension.
- [ ] Open weights on Hugging Face under the user's own account (HF only HOSTS ZYRNEXA's own files): huggingface.co/<user>/zyrnexa-7-tala
      with weights (safetensors), tokenizer, model card, run example.
- [ ] Licence: recommended Apache-2.0 (user to confirm). Model card credits every data source; note that CC BY-SA share-alike for weights is legally unsettled (not legal advice).
- [ ] Model card: training data + sizes, method (from scratch, growth from V6), evals with caveats, limitations (invents facts, small), intended use, security disclaimer.
- [ ] Launch posts: website, LinkedIn, Kaggle write-up, TRC update.

## North star: 1T parameters (user, firm; 2026-11-22)
- Realistic route: a Mixture-of-Experts (~1T total, tens of billions active) once funding/partners exist.
- Ladder: V7 195M public (Tala) -> V8 ~1B (Kaggle TPU 20 h/wk + GPU 30 h/wk, or TRC) -> grants/compute programs -> V9-V10 3-7B (sponsors/investors) -> 1T MoE with a partner lab.
- Kaggle TPU quota discovered 2026-11-22: 20 h/week (separate from GPU 30 h/week). Needs a PyTorch/XLA port of the trainer (static shapes: use --no-doc-mask; bf16).

## V7 mission: champion of its weight class (set with the user 2026-11-22)
Goal: ZYRNEXA 7 Tala beats EVERY comparison model on ALL 11 held-out sets (bits per byte, lower is better),
same notebook and passages as zyrnexa-v6-compare. V6 already wins 8/11; V7 must take the last three:

| Set | V6 (step 76,294) | Best rival today | V7 target |
|---|---|---|---|
| Python | 0.717 | CodeParrot-small 0.664 (SmolLM 0.674) | < 0.66 |
| OWASP | 0.977 | SmolLM 0.878 | < 0.87 |
| Wikipedia | 1.034 | SmolLM 0.996 (GPT-Neo 1.014) | < 0.99 |
| other 8 sets | already best | - | stay best |

Rivals: GPT-2 124M, GPT-Neo 125M, OPT 125M, CodeParrot-small 111M, SmolLM 135M (measuring sticks only, never weights).
Honesty caveat for any claim: these passages come from ZYRNEXA's own validation split (home field). Before calling it
"champion" publicly, add at least one outside test set no model trained on (e.g. fresh code/security text written after
the rivals' release dates), and say "on my 11 held-out sets" in every headline.
Levers if a set falls short: anneal-phase mix boost (code_python, owasp, enwiki), more Python/OWASP data in v7-prep, longer run.

## Long-term invention: a model built and trained by its users (user, 2026-11-22)
Two parts that combine:
1. **People's Supercomputer** (compute): volunteers install a small app; idle laptops/PCs do part of the training math,
   like Folding@home. Research base: DiLoCo (low-communication training), Hivemind / Petals (training and serving over
   the internet). Hard parts: slow home links, untrusted workers (verify their gradients), dropouts, fairness.
   First demo: two computers on normal internet training one small ZYRNEXA together, matching single-machine loss.
2. **Learning from chats** (usefulness): people chat with ZYRNEXA and rate answers; the model learns from those human
   preferences (RLHF/DPO style, see idea #7 above). Design rules from day one: consent + no storing private details,
   learn only from trusted/aggregated feedback, abuse and poisoning filters (Microsoft Tay 2016 lesson), no text from
   outside AIs.
Order: V7 champion -> chat-tuned V7 + feedback site (V8) -> two-computer DiLoCo demo -> volunteer network -> bigger tiers
(Amihan, Habagat, Bakunawa) -> 1T north star.

## Picked inventions (user, 2026-11-22)
| Pick | Idea | When | Notes |
|---|---|---|---|
| 2 | **Brain scan** (interpretability): find neurons/features that fire for Python indentation, SQL injection, secrets, languages; interactive page where visitors type text and watch the model react | NOW on V6 (inference only) | own weights = full access; start with neuron activation stats + logit lens; later sparse autoencoder features |
| 5 | **Self-growing trainer**: detect a learning plateau, then grow the model mid-run (layer stacking / width growth, like V6 -> V7), carry optimizer state, keep going | V7.x / V8 | builds on tools/grow_model.py; needs plateau detector + growth schedule tests |
| 1 | **ZYRNEXA learns to think**: RL with verifiable rewards (math with checked answers, code that must pass tests), reasoning written by the model itself, no outside-AI text | after V7 (needs chat/instruction format) | small-scale R1-Zero style; reward = checker only |
| A | **AI breeding** (evolutionary model merging): mix weights of own checkpoints (V6 sessions, V7 runs), evaluate children on the 11 sets, keep the best, repeat | after V7 (cheap: eval only) | own checkpoints only; Sakana-style evolutionary merge |
| B | **Honest AI**: calibrated confidence + "I don't know" when unsure (abstain on low confidence) | V7 chat SFT / V8 | measure calibration (ECE) on held-out QA; refusal must not hurt correct answers |
| C | **Infinite memory**: searchable notebook the model reads/writes (retrieval over trusted docs + past chats) | V7 index, V8 write-memory | links to the Retrieval row; memory = untrusted input, guard against injection |
| D | **AI immune system**: detect prompt injection, hidden instructions in pages, jailbreak attempts | V8 security edition (Agyu) | human-written / programmatically generated attack examples, never outside-AI text |
| E | **ZYRNEXA Vision**: small image encoder trained from scratch; first use = reading payment receipts for a fraud check | V8+ | own data only; receipts need consent + redaction |
| F | **ZYRNEXA-AJ**: fine-tune on the user's own code (SCRAPFALL, fCC and other own projects) to code in AJ's style | after V7 | user's own repos only; never commit secrets/.env into the dataset |
| G | **Skill library**: the model saves working solved functions as reusable tools and calls them later (Voyager-style) | V8-V9 (with agent harness) | only keep skills that pass tests |
