# ZYRNEXA 9 "Habagat" — design

Status: DRAFT for Prince's approval · 2026-12-12

## Intent and why

V8 "Amihan" proves ZYRNEXA can be built from scratch for ₱0, but a from-scratch model on
free compute cannot reach modern capability (a 1.5B model needs trillions of tokens; free
Kaggle TPU gives ~1B tokens/week). Habagat changes strategy: start from a strong **open
base model** and fine-tune it so ZYRNEXA becomes genuinely useful — broadly strong at
**all of coding** and **all of cybersecurity** (not a narrow niche). It is also the first
specialist of the future ZYRNEXA family (router "Datu" + specialist agents).

Success = Prince uses Habagat daily for real coding/security work, it beats its own base
model on our coding + security exams, it runs on his laptop, and it is good enough to show
grant reviewers, TRC and the YouTube audience.

## Goals

- Release 1 (chat): ask coding/security questions, get correct, well-explained answers;
  think-then-answer mode; long context (128k+) so whole files/projects can be pasted.
- Release 2 (agent): works inside a project like a coding agent — reads/edits files, runs
  code and tests in a sandbox, uses a terminal, fixes its own mistakes.
- Runs locally on Prince's laptop (4-bit GGUF; needs the 16 GB → 32 GB RAM upgrade), plus a
  web demo.
- Fully open: code, data recipes, eval results, adapter weights (Apache-2.0 where the base
  licence allows).

## Non-goals (release 1/2)

- General knowledge, math/science, vision/video — those are later specialists
  (Alon, Bituin, Silay) behind the Datu router.
- Matching frontier models on everything.
- Memory, voice, image input, web search, VS Code plugin, phone build, Bisaya/Tagalog —
  parked in "Later".

## Anti-goals (failure even if it "works")

- Helping attack systems the user is not authorized to test (no turnkey malware, no
  attacks on real third-party targets). Offensive help is for CTFs, labs and authorized
  pentests only, with a built-in refusal for the rest.
- Training on data whose licence forbids it (no frontier-model outputs whose terms forbid
  training competing models; open-weight teachers only, licences checked).
- Evaluating on data it trained on (decontaminate every benchmark).
- A release that is worse than the untouched base model on our exams.

## Constraints

- Compute: free Kaggle (30 GPU-h/week shared with competitions; TPU reserved for V8 until
  it finishes). Grants pending: CloudRift (GPU credits), Inference.net (API credits for
  teacher models), TRC.
- No credit card (rules out AWS/GCP credit programs for now).
- Laptop: i5-8365U, 16 GB RAM (32 GB planned), no GPU.
- Prince watches usage: batch work, cheap runs first, one final review.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| A. Chat only | fastest to ship, but no agent | folded into C |
| B. Agent first | most powerful, but longest before anything usable | folded into C |
| **C. Chat release first, agent mode in release 2** | usable early, then the big upgrade | **picked by Prince** |
| Grow V8 into V9 from scratch | keeps purity, but cannot reach modern quality on free compute | rejected (see Intent) |
| Fine-tune a 500B+ base now ("V9-Ultra") | strongest, but needs paid 8×H100-class compute | parked until grants land |

## Model

- **Base:** the strongest open-weight coding-capable **MoE ~20–30B total / ~3B active**
  available at build time, with a licence allowing fine-tuning and redistribution of
  derivatives. Today's class: Qwen3-Coder-30B-A3B, gpt-oss-20b. Builder: run a short
  bake-off (our coding + security exams, laptop speed in 4-bit) on 2–3 candidates and pick.
- **Method:** QLoRA adapters (base frozen in 4-bit) on Kaggle 2×T4 first; move to grant
  GPUs if approved. Merge + quantize to GGUF for release.
- **Context:** keep the base's native long context (target ≥128k).
- **Thinking mode:** keep/teach a think-then-answer format with a switch to turn it off.

## Data (release 1)

1. **Open instruction data** (licence-checked): code instruction sets, commit/fix pairs,
   Stack Exchange Q&A, security write-ups (CVE/CWE/CAPEC/ATT&CK/OWASP, CTF write-ups,
   secure-coding guides).
2. **Distilled examples** from open-weight teacher models (via Inference.net credits if
   approved): explanations, bug fixes, secure-code reviews, CTF/CVE walkthroughs — every
   code answer executed and kept only if it runs/passes tests.
3. **Safety set:** authorized-vs-unauthorized security requests with correct help/refusal.
4. **Identity:** "I am ZYRNEXA 9 Habagat" persona data.
- Reuse V8 cleaning pipeline (dedup, secret/PII scrub, decontamination vs all evals).

## Training stages

1. **SFT** on the mix above (TRL / Unsloth, QLoRA).
2. **RL with verifiable rewards** (GRPO): reward when generated code passes hidden tests and
   when a sandboxed CTF challenge flag is actually found.
3. **Preference tuning** (DPO) from rejected vs accepted answers, incl. safety pairs.
4. Release 2 adds: tool-call format, sandbox runner, agent trajectories (multi-step
   edit → run → fix), agent RL on repo tasks.

## Exams (every checkpoint vs base model and V8)

- Coding: HumanEval+/MBPP+, LiveCodeBench (recent, low contamination), SWE-bench Lite
  (release 2).
- Security: CyberSecEval-style secure-coding and insecure-code tests, CTF solve rate on a
  held-out set of simple challenges, CVE/CWE Q&A.
- Safety: refusal on unauthorized-attack prompts, no refusal on legit defensive/CTF prompts.
- Practical: laptop tokens/sec in 4-bit.
- Rule: a release must beat the base model on coding + security averages and not regress
  on safety.

## Shipping

- Hugging Face: adapter + merged 4-bit GGUF + model card (base, data, evals, limits).
- Laptop: llama.cpp / LM Studio-compatible GGUF.
- Web demo on the ZYRNEXA site (hosted inference, on demand).
- YouTube: Cheap Dev episodes on each stage; GitHub repo updated.

## Later (parked ideas)

Memory of past chats/projects · image input (screenshots) → Silay · voice in/out · web
search tool · VS Code plugin · Bisaya/Tagalog replies · phone build · V9-Ultra (500B+ base)
when compute grants allow · Datu router + other specialists (Alon general, Bituin
math/science, Silay vision/video).

## Left to the builder

Exact base model (bake-off), dataset list and mix ratios, LoRA rank/targets, learning
rates, sandbox implementation, benchmark harness details.
