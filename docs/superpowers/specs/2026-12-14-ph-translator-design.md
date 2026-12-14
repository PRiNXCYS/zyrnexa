# Philippine-language translator agent (new bloodline) — design

Status: draft for Prince's approval (2026-12-14). Name: not chosen yet (Prince names the family).

## Intent
Let anyone in the Philippines use ZYRNEXA in their own language. A Filipino types a request in Tagalog,
Cebuano/Bisaya, Hiligaynon, a Mindanao language (Maranao, Maguindanaon, Tausug) or another Philippine
language. The translator agent turns it into a clear English request that ZYRNEXA can build from; when
ZYRNEXA finishes, the agent translates the result back into the user's language and shows it.

Why (Prince's words, condensed): an AI should assist people; someone who writes in Hiligaynon or a Muslim
Mindanao language must still be able to ask for coding or cybersecurity work, and get the answer back in the
language they started in. It is also the play to beat the Philippine AI efforts (DOST-ASTI Itanong, FiLLM,
Makata) on Filipino languages.

## Goals
- Two jobs, both directions: **PH language -> English request** and **English result -> the user's language**.
- Detect the user's language (needed to answer back in it). Taglish / mixed Bisaya-English, slang, typos and
  texting spelling must be understood.
- **Code-safe:** code, commands, file paths, identifiers, URLs, error messages, numbers and CVE/CWE IDs pass
  through unchanged in both directions. Technical terms with no common local word stay in English.
- A new bloodline: our own weights from scratch, own tokenizer. No open-model base (ZYRNEXA rule).
- Trains on the Kaggle GPU quota (2x T4, ~30 h/week). The TPU stays with V8 -> V9 -> V10; if this model ever
  needs TPU, it waits.
- Scoreboards: translation quality on standard test sets where they cover the language (e.g. FLORES-style
  sets; check per language), held-out sets we build, and Philippine benchmarks where they include
  translation/understanding (BATAYAN, Kalahi). Published numbers beat the Philippine efforts' published numbers
  where a fair comparison exists.

## Non-goals
- It does not do the coding/security work itself and does not decide how to solve the task (ZYRNEXA does).
- No general chat persona; it is an agent in the pipeline, not a chatbot.
- Not every one of the 180+ Philippine languages in the first release.

## Anti-goals (failure even if it "works")
- Changing code, commands or numbers while translating (breaks ZYRNEXA's work).
- Confident wrong translations in low-resource languages with no warning: if unsure, it says so and keeps the
  English term.
- Training data we are not allowed to use (licence/terms unchecked), or test sets leaking into training.

## Languages: ALL Philippine languages (Prince, 2026-12-14)
Goal = every living Philippine language: Ethnologue lists ~175 living indigenous languages (the count varies
by edition; KWF counts 135). Coverage is decided by **licence-clean data per language**, built in tiers:
1. **Major** (~10, most of the population): Tagalog/Filipino, Cebuano/Bisaya, Ilocano, Hiligaynon, Waray,
   Central Bikol, Kapampangan, Pangasinan, Maranao, Maguindanaon, Tausug. Full quality target.
2. **Mid** (languages with a Bible/NT or other open texts, dictionaries, some web text): translated in both
   directions, quality reported per language.
3. **Long tail** (little or no usable data): language ID + best effort, relying on transfer from related
   Philippine languages (one Austronesian family, shared grammar); when unsure the agent says so and offers to
   continue in Filipino/English. Never invents confident translations.
- First build step = a **language inventory**: every language (ISO 639-3 code) with its data sources, licences
  and token counts. That table sets each language's tier.
- Licences: use public-domain / CC BY / CC BY-SA and similar. **Exclude NoDerivatives and NonCommercial texts**
  (e.g. some eBible portions) from training. Attribution list kept in the repo.
- English is in every pair. Native-speaker checks: Prince for Bisaya; community feedback later (a "fix this
  translation" button in the browser page) for the rest.
- Capacity note: ~150M parameters spread over many related languages; the speed/size bench and per-language
  scores decide whether the browser model needs to grow.

## Approaches considered
| Approach | Trade-off | Decision |
|---|---|---|
| A. Grow from V7 (219M, own weights) + extend vocab | fastest, already knows English/code; but English/code vocab, ties it to the V-line | rejected by Prince: wants a separate bloodline |
| **B. New decoder-only model from scratch, own PH+English tokenizer** | most efficient on PH text, separate lineage, reuses our trainer stack; must learn English too (more training) | **chosen (Prince)** |
| C. New encoder-decoder (translation-style) model | translation-native; but new architecture + new trainer, weaker on messy requests | rejected: new stack for little gain |

## The model (builder's starting point; sizes to confirm by a speed bench)
- **Runs in the visitor's browser** (Prince, 2026-12-14), next to ZYRNEXA's browser chat
  (onnxruntime-web, as V6 chat). ZYRNEXA is Prince's own project, not Bizoft/PKC. So: ~150M parameters
  target (fast download + usable speed on ordinary laptops/phones), hard ceiling set by a browser load/speed
  test. Decoder-only, V-series architecture family (reuse model code/trainer), context 1024 tokens.
- New BPE tokenizer trained on a balanced mix of Philippine languages + English + a small code slice, so code
  tokens survive intact. Vocabulary size decided by a tokenizer comparison (bytes/token per language), as done
  for V8.
- Task format with control tokens: `<from=hil> <to=en>` ... and a language-ID output; protected spans (code,
  paths, IDs) can be marked so the model learns to copy them.

## Data
1. **Monolingual PH text** (teaches the languages): Wikipedia editions that exist (tl, ceb, ilo, war, pam,
   bcl, ...), web corpora with permissive terms, government and public-domain texts, Bible translations where
   licence allows. English from our existing V8 corpus.
2. **Parallel text** (teaches translation): public parallel corpora that cover PH languages (licence checked
   per source), Bible verse alignments, government bilingual documents.
3. **Hybrid AI-written data** (the ZYRNEXA hybrid idea): tech requests and results written in English, then
   translated by teacher models into each language, plus the reverse. Covers coding/security vocabulary the
   public corpora lack. Teacher providers' terms checked before use.
4. **Quality checks:** back-translation agreement, code-span-unchanged test on every pair, dedup, removal of all
   test-set sentences, human spot-checks (Prince for Bisaya; native speakers for others when available).
   Unverified low-resource data is marked and weighted down.

## Training plan
1. Tokenizer + data prep (Kaggle CPU sessions, as for V8 prep).
2. Pretrain on monolingual + parallel text (GPU, our GPU trainer).
3. Task training on the two jobs + language ID, heavy on code-safe examples.
4. Evaluate after each session; release when wave 1 beats published Filipino baselines where comparable.

## Pipeline position
User (any PH language) -> translator (detect language, -> English request) -> ZYRNEXA (does the work) ->
translator (-> user's language, code untouched) -> user. Fits the planned "Datu" router: Datu can sit after
the translator to pick which ZYRNEXA model handles the English request.

## Left to the builder
Exact size and vocab (from benches), data source list per language with licences, mix ratios, teacher models
(terms-checked), eval sets per language, hyperparameters, Kaggle runner scripts.
