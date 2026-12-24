# PH translator: back-translation round 1 (s5 translates, s6 trains)

Why: s5 tied s4 (mean chrF 34.38 vs 34.30) and the 0.17B-token ph2 data is used up (3.6 epochs). The weak
direction is PH -> English (s5 to_eng chrF 22-36, it invents Bible text; from_eng 29-50). Back-translation gives
new pairs whose ANSWER side is real text:
- en2ph: real English Wikipedia -> s5 translates into a PH language -> trains PH -> English (real English answer)
- ph2en: real PH Wikipedia -> s5 translates into English -> trains English -> PH (real PH answer)
Pairs are tagged `<|user|><|reserved_0|>[xx->yy]` (tagged back-translation), and the loss is only on the answer
(`--mask-prompt`), so the model never learns to write like the synthetic side.

## Files (all in training/ph, tests: `.venv/Scripts/python -m pytest -q training/ph/test_bt.py`)
| step | file | what |
|---|---|---|
| 1 | bt_pool.py | sentence pool from data/ph/raw (no validation docs, no test-set overlap, LID, clean prose) |
| 2 | bt_run.py + bt_decode.py | GPU worker: batched KV-cache greedy translation + reverse score; resumable |
| 2 | eval_fast.py | fast eval; `--mode picks --ref eval_ph.json` = the gate, `--mode full` = every test sentence |
| 2 | tools/build_kaggle_ph_bt.py | Kaggle notebook: gate -> full eval of s5 -> 2 workers (1 per T4) |
| 3 | bt_filter.py | hard rules + dual conditional CE; writes data/ph/raw/bt_en2ph + bt_ph2en |
| 4 | bt_dataset.py | prep part ph3, checks (same tokenizer as ph2 ...), shares, stage Kaggle dataset |
| 5 | tools/build_kaggle_ph_runner.py | s6 = resume s5 on ph2 + ph3, then eval_ph.json + eval_full.json |
| 6 | compare_eval.py | s5 vs s6 per sentence: paired bootstrap 95% interval per language/direction |

## Steps (Kaggle CLI = C:/AI/ZYRNEXA/.venv/Scripts/kaggle.exe)
GPU quota resets Saturday 08:00 PHT (it was 37.3/30 h on 2026-12-24, so nothing could start before).
1. Pool: `python training/ph/bt_pool.py --out D:/zx_ph_bt/pool` (DONE 2026-12-24: 866,020 rows, 137M chars) and its
   private dataset `princeajcuyos/zyrnexa-ph-bt-pool` (DONE: version 2 = plain bt_pool.jsonl, 212.7 MB).
   Kaggle CLI gotchas: Kaggle UNPACKS .gz files inside datasets (v1 became `bt_pool.jsonl/bt_pool.jsonl.gz.tmp`), so
   upload plain JSONL; and run it from the parent folder with a RELATIVE `-p pool_ds` (an absolute `-p D:/...`
   crashes the CLI's upload-resume file name).
2. `python tools/build_kaggle_ph_bt.py --from-session 5` then `kaggle kernels push -p kaggle/ph_bt_s5`.
   Check: gate.json `report.gate.ok` true (exact_share_fp32 >= 0.9, chrF mean |diff| <= 0.75, max <= 3).
   If the gate fails the notebook stops after ~10 min and nothing else ran. No GPU in the session (quota) = it stops
   at once ("NO GPU"); one worker per GPU it finds (T4 x2 = 2 workers, chunk k -> worker k % n).
   CPU preview of s5 (540 rows): 97% finished, filter keeps ~49% (hard rules + keep 0.75 of the rest).
3. `kaggle kernels output princeajcuyos/zyrnexa-ph-bt-s5 -p D:/zx_ph_bt/out` then
   `python training/ph/bt_filter.py --pool D:/zx_ph_bt/pool --outputs D:/zx_ph_bt/out --report D:/zx_ph_bt --dry-run`,
   read filter_stats.json + filter_samples.jsonl, then run again without --dry-run.
4. Set `bt_en2ph` / `bt_ph2en` in prepare_ph.WEIGHTS (aim: BT ~20-25% of sampled tokens), then
   `python training/ph/bt_dataset.py --ph2-manifest D:/zx_ph_dataset_v2/manifest_v8_ph2.json --tokenizer D:/zx_ph_dataset_v2/tokenizer_ph_32k.json --prep D:/zx_ph_bt/prep_ph3 --stage D:/zx_ph_dataset_bt1`
   and `kaggle datasets create -p D:/zx_ph_dataset_bt1`.
   Weight: prepare_ph.WEIGHTS bt_en2ph/bt_ph2en = 1.3 (guess for ~22%); bt_dataset prints the exact weight for 22%
   (`bt_weight_for_22%_share`): if it is far off, edit WEIGHTS and rerun with `--no-prep --reweight`.
5. `python tools/build_kaggle_ph_runner.py --session 6 --resume-from 5 --dataset zyrnexa-ph-data-v2,zyrnexa-ph-data-bt1 --part ph2,ph3 --extra "--mask-prompt --anneal-frac 0.35 --anneal-min 0.1"`
   then `kaggle kernels push -p kaggle/ph_train_s6` (~11.3 h). s5 trained with bitsandbytes AdamW8bit: if the pip
   install fails, train_v8 starts a fresh optimizer and now warms the LR up again (train_log start event
   `rewarm_from` > 0) instead of shaking the s5 weights at full LR.
6. `python training/ph/compare_eval.py D:/zx_ph_bt/out/eval_full_s5.json <s6 out>/eval_full.json`.
   Keep s6 only if it is better where it counts (to_eng) and not worse elsewhere beyond noise.
   Note: s6's val mean_loss includes the two new sources, so it is NOT comparable with s5's; compare per-source bpb.
