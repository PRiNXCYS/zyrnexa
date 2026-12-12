#!/bin/bash
# Faithful pre-flight for the Kaggle TPU run, inside Kali WSL:
# same train_v5.py, --device xla, torch_xla.launch with 2 fake cores (PJRT CPU), bf16,
# the same flags as kaggle/v7_train_tpu_s1 (doc-aligned + doc mask, extra data dir, init-from),
# tiny model/data so it finishes in minutes. Then a second run to test resume from latest.pt.
set -u
ROOT=/mnt/c/AI/ZYRNEXA
DRY=$ROOT/work/v6_dry
OUT=/tmp/zx_xla_test
rm -rf $OUT; mkdir -p $OUT
export PJRT_DEVICE=CPU CPU_NUM_DEVICES=2 PYTHONIOENCODING=utf-8 \
       ZX_DATA_VERSION=v6 ZX_DATA_DIR=$DRY ZX_TOKENIZER=$DRY/tok_test.json
COMMON="--preset S --ctx 128 --batch 4 --grad-accum 1 --eval-every 10 --save-every 10 --eval-batches 1
        --no-samples --threads 2 --warmup 4 --patience 0 --max-repeats 0
        --device xla --precision bf16 --lr 1.5e-4 --doc-aligned --max-tokens 1e6"
cd $ROOT
echo "== run 1: 25 steps (crosses warmup, 2 evals, 2 saves)"
python3 -u training/v5/train_v5.py $COMMON --out $OUT/run --stop-after-step 25 > $OUT/run1.log 2>&1
echo "exit=$?"; grep -iE "error|traceback|nan" $OUT/run1.log | head -5; tail -4 $OUT/run1.log
echo "== run 2: resume to step 40"
python3 -u training/v5/train_v5.py $COMMON --out $OUT/run --stop-after-step 40 > $OUT/run2.log 2>&1
echo "exit=$?"; grep -iE "error|traceback|nan|resum" $OUT/run2.log | head -5; tail -4 $OUT/run2.log
ls -la $OUT/run
