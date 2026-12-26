# ZYRNEXA

A large language model built **from scratch by one student developer, for ₱0**, on free Kaggle GPUs and TPUs.

Every piece is hand-built: the tokenizer, the transformer, the data pipeline, the trainer, and the evaluations.
The whole journey is documented on YouTube in the **Cheap Dev** series.

## Try it in your terminal

`cli/` is ZYRNEXA's own terminal app: it boots the model on your CPU with a live control-room intro,
then writes code or text as you type, guessing ahead to answer faster.

![ZYRNEXA terminal app starting up](docs/img/terminal.png)

## Versions

| Version | Size | Notes |
|---|---|---|
| V1–V3 | up to ~1.85M params | first brains, a few pages of text |
| V4–V5 | small GPT | first chat tune, Kaggle T4 training |
| V6 | GPT-2-small class | 26 cleaned data sources, 32k tokenizer, val loss 2.14 |
| V7 | ~195M | 24 layers, 12 languages, WSD schedule + cooldown (1.99 → 1.89) |
| **V8 "Amihan"** | **~1.5B** | 128k tokenizer, GQA + QK-norm, sliding-window attention, multi-token prediction, z-loss, ~20B-token mix (40% code, 8% security). Training now on Kaggle TPU v5e-8. |

V8 progress (Dec 2026): step 15,468 · 947M tokens read · validation loss 3.61 → 2.34 · total spent ₱0.

## Repository layout

- `model/` — model definitions per version
- `tokenizer/` — BPE tokenizers (V6, V8)
- `training/` — data fetching, cleaning filters, trainers
- `tools/` — Kaggle runner builders, ONNX export, utilities
- `evaluation/` — held-out evals and comparisons
- `inference/`, `cli/` — running the models
- `site/` — the ZYRNEXA website and in-browser chat (runs the model fully in your browser)
- `docs/` — plans and roadmaps

Model weights, datasets and checkpoints are not in this repo (they are tens of GB); they are produced by the Kaggle runners in `tools/`.

## Links

- Website + in-browser chat: https://zyrnexa.princeajycuyos28.workers.dev
- YouTube: Cheap Dev (@CheapDev)

## Roadmap

- **V8 "Amihan"** — finish pretraining, chat + tool tuning.
- **V9** — fine-tune a strong open base model (~30B MoE) for coding and cybersecurity.
- **V9-Ultra** — LoRA on an open 500B+ model, when compute grants allow.

## License

Apache-2.0. Built by Prince AJ Cuyos.
