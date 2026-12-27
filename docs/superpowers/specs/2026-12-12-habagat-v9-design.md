# ZYRNEXA 9 "Habagat" — design

Status: APPROVED v2 · 2026-12-12 (v1 = open-base fine-tune, replaced)

## Intent and why

Prince wants ZYRNEXA to be **uniquely his**: every weight trained by us, no pre-made base
model. V8 "Amihan" holds the "human-written data only, from scratch, ₱0" feat. V9
"Habagat" is the **hybrid**: grown from V8 and trained on human data **plus AI-written
lessons from open teacher models** — only the training data comes from other AIs, never
weights. Goal: a model that excels at **all of coding and all of cybersecurity** and beats
some (former) frontier models on coding benchmarks.

The V8 → V9 pair is also an experiment worth publishing: same family and builder, with
and without AI-written training data. "Does AI-written data make a from-scratch model
smarter?" — YouTube storyline + a short paper (arXiv unlocks research grants).

Success = clearly beats Phi-1, GPT-3.5 and Codex on HumanEval-class coding tests, clearly beats V8 on our
coding + security exams, runs fast on Prince's laptop, and Prince uses it for real work.

## Goals

- **Own weights:** V9 is grown from V8's final checkpoint (deeper/wider, like V7 grew from
  V6), ~3B parameters. No external base model at any stage.
- **Hybrid data:** human foundation (V8 corpus + more human code/security) + AI-written
  textbooks and exercises.
- **Release 1 (chat):** answers coding/security questions; think-then-answer mode;
  context ≥32k.
- **Release 2 (agent):** reads/edits files, runs code and tests in a sandbox, fixes its own
  mistakes.
- **Targets (exams, decontaminated):**
  - HumanEval: **≥60%**, i.e. clearly beat Phi-1 (50.6%), GPT-3.5 (48.1%) and
    Codex-12B (28.8%); stretch **≥70%**. Ambitious for ~3B own weights; RL with verified
    rewards (stage 4) is the main lever.
  - MBPP+, LiveCodeBench: beat V8 and same-size open models we can run.
  - Security: beat V8 and same-size open models on secure-coding, CWE/CVE and CTF tests.
- Runs on the laptop (4-bit ≈ 2 GB) and ideally in the browser like V6.
- Fully open: code, data recipes (and data where licences allow), weights, evals.

## Non-goals

- Beating today's top frontier models overall (unrealistic at ~3B; the 500B–1T north star
  stays as the long-term goal for later versions).
- General knowledge, math/science, vision/video — later specialists (Alon, Bituin, Silay)
  behind the Datu router.
- Memory, voice, image input, web search, VS Code plugin, phone build, Bisaya/Tagalog —
  "Later".

## Anti-goals

- **No pre-made base weights** in Habagat.
- **No teacher whose terms forbid training other models** (no Claude, GPT, Gemini
  outputs). Only open-weight teachers whose licence allows it (e.g. Qwen, DeepSeek,
  gpt-oss — licence checked and saved per teacher/version).
- **Not mostly AI-written data:** human data stays the majority of pretraining tokens
  (avoid model collapse); AI-written data is for lessons and exercises.
- No training on eval data (decontaminate every benchmark, incl. near-duplicates of
  teacher-written exercises).
- No unverified AI code: a solution enters training only if it runs and passes its tests.
- Offensive security help only for CTFs/labs/authorized tests; refusal otherwise.
- Disclose openly that V9 uses AI-written data (V8's "no AI data" claim stays true for V8).

## Constraints

- TPU: 20 h/week free Kaggle TPU, used by V8 until V8 finishes (~April 2027 on free quota;
  sooner if TRC approves). **Habagat training starts the moment V8 ends** (Prince's call);
  no Lite/early variant. Prince is looking for ways to finish V8 faster.
- GPU: 30 h/week Kaggle, shared with competitions — usable for data generation/checking.
- Grants pending: Inference.net (API credits for teacher models), CloudRift (GPU), TRC.
- No credit card. Laptop: i5-8365U, 16 GB RAM, no GPU.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| Fine-tune an open 30B base | strongest soonest, but not uniquely ours | rejected (may be used as a teacher only) |
| Human-only V9 | purest, but weaker; V8 already holds that feat | rejected |
| **Hybrid: grow V8 + human data + AI-written lessons** | ours + much stronger at code (Phi-1 precedent) | **picked by Prince** |
| Ultra (500B+) | needs paid compute | parked |

## Data

1. **Human foundation:** V8's ~17.6B-token corpus (code, commits, docs, MITRE/OWASP/NVD/
   GHSA/CISA KEV, FineWeb-Edu, etc.) + more permissive code and human security write-ups.
2. **AI textbooks:** clear lessons covering every coding and security topic, generated from
   a topic map (topics × languages × difficulty × audience) for diversity.
3. **AI exercises:** coding tasks with tests, bug-fix pairs, secure-code reviews (vulnerable
   → fixed), CTF-style walkthroughs; every solution executed in a sandbox, only passing kept.
4. **Chat/instruction data** (release 1) and **agent trajectories** (release 2).
5. **Safety + identity** sets ("I am ZYRNEXA 9 Habagat").
- Target: ~1–3B AI-written tokens; human tokens stay the majority.
- Generation can start **before V8 finishes** (GPU/Inference.net), so V9 training starts
  immediately when V8 ends.
- Reuse V8 pipeline: dedup, secret/PII scrub, decontamination, 128k tokenizer.

### New data for V9 (added 2026-12-27, Prince approved)

**More programming languages** (licence-clean sources such as The Stack v2):
- Systems: Rust, Go, C++, Zig
- Mobile and apps: Kotlin, Swift, Dart (Flutter)
- Web: more PHP, Ruby, Vue/Svelte, CSS
- Security work: PowerShell, Bash, YARA rules, Sigma rules, x86/ARM assembly
- Data and infrastructure: more SQL dialects, Terraform, Dockerfiles, Kubernetes YAML,
  GitHub Actions
- Game dev: GDScript, C#, Lua

**New lesson types:**
- Textbook-style lessons, AI-written, with every code sample run before it is kept
- Code review pairs: buggy code, then the fix, then why
- Security write-ups: CVE explanations, CTF solutions, log and phishing analysis
- Recent docs and changelogs, so V9 knows current library versions
- Math and logic exercises, to help reasoning in code

**Not in V9:** Bisaya, Tagalog and other PH languages. They belong to the separate PH
translator line.

**Overfitting check:** a ~3B model would want ~60B tokens to be fully trained. On free TPU
it will see far fewer, so the real risk is undertraining, not memorizing. Rules: keep
repeats of any source at 4 passes or fewer, watch train vs val loss every eval, and stop
or add data if the gap grows.

### Getting more out of ~3B (added 2026-12-27)

1. **Train longer, not just wider:** compute is the bottleneck, so any grant (TRC, CloudRift)
   helps V9 more than any trick.
2. **Best-half cooldown:** filter V8's 17.6B tokens down to the top-quality half and use it,
   with the AI-written lessons, in V9's final cooldown phase.
3. **Grow gradually:** V8 → ~2B → ~3B instead of one jump, so new parts learn with less waste.
4. **Fix V8's TPU speed first:** V8 runs at ~10% of peak; profiling and faster saves raise
   tokens per week, which attacks undertraining directly.

### Skill map (topic map for the lesson generator, added 2026-12-27)

**Coding skills**
1. Debugging: error message + code in, fix out (real stack traces: Python, JS, Java, Rust)
2. Reading code: explain an unfamiliar function or file
3. Refactoring: messy → clean, same tests still pass
4. Writing tests: unit tests, edge cases, test-driven development
5. Git: commit messages, merge conflicts, reading diffs
6. Cross-language: the same program in Python, Rust, Go
7. Performance: slow → fast code, with Big-O explained
8. Algorithms and data structures, with step-by-step reasoning
9. APIs and frameworks: Next.js, React, Django, FastAPI, Supabase, Flutter, Godot
10. Databases: schema design, migrations, query tuning, row-level security (head start for V10)
11. DevOps: Docker, CI/CD, Linux admin, Nginx, cloud setup
12. Docs to code: official documentation + a task → working code

**Defensive security skills**
1. Secure code review: spot, explain, fix (OWASP Top 10, CWE Top 25)
2. Log analysis: web, Windows Event, Linux auth logs
3. Detection rules: Sigma, YARA, Suricata, Snort from an attack description
4. Incident response: playbooks, timelines, containment
5. Malware analysis basics: read assembly/decompiled code, explain behaviour
   (analysis only, never writing malware)
6. Network analysis: PCAP traffic, scans, beacons, exfiltration
7. Cloud security: S3 misconfigs, IAM mistakes, Kubernetes hardening
8. Hardening: CIS benchmarks, firewall rules, SSH/server lockdown
9. Threat intel: MITRE ATT&CK mapping
10. Crypto basics: weak crypto, proper hashing, TLS mistakes
11. Phishing analysis: headers, links, social engineering signs
12. Security for AI: prompt injection, model safety

**Authorized offensive skills (CTF/lab context only)**
1. CTF walkthroughs: web, crypto, reversing, forensics, pwn
2. Pentest methodology: recon, enumeration, reporting
3. Bug bounty reports: clear, responsible write-ups

**Thinking habits (in every lesson type)**
1. Plan, then code
2. Self-check: write, run tests, fix
3. Explain why, not just the result
4. Say "I don't know" when uncertain

**Top 5 priority** (most common in real work and easiest to verify automatically):
debugging, secure code review, writing tests, log analysis + detection rules, self-check loop.

## Training stages

1. **Grow** V8 final checkpoint to ~3B (function-preserving depth/width growth, as V6→V7).
2. **Continued pretraining** on the hybrid mix (TPU), AI-written share raised in the final
   cooldown phase.
3. **Instruction tuning** (chat format, think-then-answer).
4. **RL with verifiable rewards**: reward passing hidden tests and finding sandboxed CTF
   flags.
5. **Preference tuning** incl. safety pairs.
6. Release 2: tool-call format, sandbox, agent trajectories + agent RL.

## Exams (every checkpoint; V8 vs V9 is the headline comparison)

HumanEval+/MBPP+, LiveCodeBench, SWE-bench Lite (release 2), secure-coding/insecure-code
tests, CVE/CWE Q&A, held-out CTF solve rate, refusal/over-refusal safety set, laptop speed.
Release rule: must beat V8 on coding + security averages and not regress on safety.

## Shipping

Hugging Face weights + GGUF + model card (data sources, teachers + licences, evals,
limits); laptop via llama.cpp/LM Studio; browser demo on the ZYRNEXA site; Cheap Dev
episodes; short paper on the V8-vs-V9 experiment.

## Later

Memory · image input → Silay · voice · web search · VS Code plugin ·
phone build · V9-Ultra / larger own models when compute allows · Datu router (from V8) +
Alon, Bituin, Silay.

## Left to the builder

Exact grown size and growth method, teacher models (licence-checked), topic map, mix
ratios, AI-data share per phase, sandbox, eval harness details, hyperparameters.
