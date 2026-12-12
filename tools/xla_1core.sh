#!/bin/bash
# Counts XLA compiles over 110 steps with the TPU s1 flags (doc-aligned, wsd, bf16) on PJRT CPU, 2 fake cores.
ROOT=/mnt/c/AI/ZYRNEXA; DRY=$ROOT/work/v6_dry; OUT=/tmp/zx_xla_1core
rm -rf $OUT; mkdir -p $OUT
export PJRT_DEVICE=CPU CPU_NUM_DEVICES=1 PYTHONIOENCODING=utf-8 ZX_DATA_VERSION=v6 ZX_DATA_DIR=$DRY ZX_TOKENIZER=$DRY/tok_test.json
cd $ROOT
timeout 1500 python3 -u training/v5/train_v5.py --preset S --ctx 128 --batch 4 --grad-accum 1 --eval-every 1000 \
  --save-every 1000 --eval-batches 1 --no-samples --threads 2 --warmup 4 --patience 0 --max-repeats 0 --device xla \
  --precision bf16 --lr 1.5e-4 --doc-aligned --max-tokens 1e6 --schedule wsd --out $OUT/run --stop-after-step 55 > $OUT/log 2>&1
echo exit=$?
grep -E "XLA compiles|core |step +(50|100)/|rror|Traceback" $OUT/log | head -20
tail -3 $OUT/log
