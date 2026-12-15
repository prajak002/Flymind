#!/usr/bin/env bash
# FlyFormer-2 gate G3: + mushroom-body memory (C3), 3 seeds, plus the GRU baseline the plan still lacks.
# Waits for G2 so the GPU is not oversubscribed.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
until grep -q "G2 DONE" status_g2.log 2>/dev/null; do sleep 60; done
OUT=runs_g3; mkdir -p $OUT; LOG=status_g3.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
FF2="--cx-at 2,4,6 --mb-at 1,4 --compile 1"
one () {
  local p=$1 name=$2 C="$BASE --work runs/g3_cache_$2 $3"
  echo "[$(date)] start $name" >> $LOG
  python src/flymind.py pretrain --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  python src/flymind.py eval --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name exit $?" >> $LOG
}
( one s-flyformer-1 ff2-s1234 "$FF2 --seed 1234" ) &
( one s-flyformer-1 ff2-s2 "$FF2 --seed 2" ) &
( one s-flyformer-1 ff2-s3 "$FF2 --seed 3" ) &
( one s-gru gru-s1234 "--batch 4 --seed 1234" ) &
wait
echo "[$(date)] G3 DONE" >> $LOG
