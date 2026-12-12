# Prompt for ChatGPT: enhance the ZYRNEXA website

Copy everything below the line into ChatGPT, then attach or paste `public/index.html`.

---

You are helping me improve the website for **ZYRNEXA**, a small language model I am building from random weights (no pretrained base model). Act as a senior front-end developer and designer. Be honest and don't invent facts or numbers.

## What ZYRNEXA is (true facts only, don't add new claims)
- Built in Python + PyTorch on a Windows laptop (Intel i5-8365U, 16 GB RAM, no GPU) plus a free Kaggle GPU.
- I built it with AI coding assistants as pair programmers. Never write that I coded everything alone.
- Own byte-level BPE tokenizer: 8,000 tokens (0 PAD, 1 UNK, 2 BOS, 3 EOS, 4–259 bytes, 260+ merges).
- Training data: 93.9M tokens from 7 openly licensed, human-written sources: Simple English Wikipedia 82.76M (CC BY-SA 4.0), Python docs 3.51M (PSF), PostgreSQL docs + tests 3.07M (PostgreSQL License), CPython standard library 2.54M (PSF v2), 37 RFCs 1.23M (IETF Trust), OWASP Cheat Sheets 0.69M (CC BY-SA 4.0), original notes 0.14M. No AI-generated training data.
- Models: V3 = 1.85M params (old). V4-M = 6.84M params, 6 layers, 256 context, training on the laptop CPU. V4-XL = 29.34M params, 8 layers, 8 heads, d=512, 512 context, training on a Kaggle GPU.
- Architecture: decoder-only transformer, pre-norm, tied embeddings, causal attention masked per document, GELU MLP 512→2048→512.
- Next step: instruction tuning on 17,953 human-written conversations (Dolly-15k + OpenAssistant) so it can chat.
- Honest limits: small, often wrong, sees only 256–512 tokens at once. Goals: 125M params, later 1B on a 24 GB GPU.

## Current status (November 2026)
- V4-M CPU run: at step ~1,500 of 30,030, training loss 4.56 (started ~9.0), validation loss 5.15. Finishes in about a day.
- V4-XL Kaggle GPU run: in progress.
- Chat fine-tuning: built and tested, runs after the base model finishes.

## The website
- Files: `public/index.html` (single page, inline CSS + JS), `public/tokenizer.js` (JS port of the tokenizer), `public/tokenizer.json` (the 7,740 merges).
- Live at https://zyrnexa.princeajycuyos28.workers.dev (Cloudflare Workers static assets; deploy with `npx wrangler@4 deploy` from the `site` folder).
- Sections: hero with a live tokenizer playground, model architecture, training loss chart, data sources, version timeline, scope, footer linking my portfolio.
- Design (Nov 17 redesign, keep it): elegant black-tie look. Colors: black #060708, onyx #0d0f12, silver text #dfe3e8, gold signature #d6b25e, and green #4fc28a / sky blue #7cc8f2 / orange #f0904a used ONLY where they mean something (token types in the playground, chart lines, data sources). Fonts: Bodoni Moda (headings, gold italic accents), Manrope (body), JetBrains Mono (data). The token-box logo "Z Y R N EX A" is the brand mark: the real tokens of the word ZYRNEXA (ids 94 93 86 82 2070 69). An older ChatGPT version is saved in versions/ for reference; don't revert to it (it had empty hero space, phone overflow and repeated sections).

## Rules
1. Do NOT change `tokenizer.js` or `tokenizer.json`. The playground is verified to match the Python tokenizer exactly on 277 real documents.
2. Keep the page fast: plain HTML/CSS/JS, no frameworks, no build step, no external scripts except Google Fonts.
3. It must work on phones (about 400px wide) with no horizontal scrolling, and respect `prefers-reduced-motion`.
4. Don't invent numbers, benchmarks, users or quotes. If you need a number I didn't give, leave a clear TODO.
5. Give me the complete updated `index.html`, not fragments, and list what you changed.

## What I want improved
[Write your ideas here, for example: a "Try the model" sample-outputs section, a better mobile layout, a light mode, an FAQ, an OG preview image, nicer animations.]

## /clean/ page ("Would you keep it?", added 2026-12-11, NOT YET DEPLOYED)
- Files: `public/clean/index.html`, `clean.js` (score logic), `samples.json` (copy of cheap-dev `episodes/ep09/clean_samples.json`), `clean.test.mjs`.
- Test: `node --test public/clean/clean.test.mjs` (Node 22 does not accept the folder form).
- Deploy waits for Prince's OK (Ep 9 plan, Task 7). Do not edit samples.json by hand: regenerate with cheap-dev `tools/ep09_samples.py`.
