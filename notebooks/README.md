# Kaggle notebooks

Every Kaggle run that trained, fed or tested ZYRNEXA, one folder per run, with its `kernel-metadata.json`.
All of them ran on Kaggle's free GPU and TPU hours.

Many runners carry the project code inside them as a base64 `BLOB` (a gzipped tar of `model/`, `training/`
and `tokenizer/`), so each notebook runs on its own. The scripts in `tools/build_kaggle_*.py` generate them
from the code in this repo.

| Folders | What they did |
|---|---|
| `v6_fetch`, `v7_fetch_*`, `v8_fetch_*` | Download, filter and de-duplicate training data |
| `v6_prep`, `v7_prep`, `v7b_prep` | Tokenize the data into training shards |
| `v6_train*`, `v7_train_tpu_*`, `v8_train*` | Training sessions; each resumes from the last checkpoint |
| `v6_eval`, `v8_compare`, `ph_compare` | Held-out evaluation and comparisons with other models |
| `ph_train_s*` | The Philippine-language translator |

Training data and checkpoints are not in this repo. The write-up with results is at
https://alea-labs-ai.princeajycuyos28.workers.dev/research
