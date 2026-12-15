#!/usr/bin/env bash
# 300M-token pretraining for the deployed clinical models: FlyFormer-1 and the size-matched transformer-5L control.
# Medical-heavy mix (PMC 45%), batch 16 x 512 tokens, same lr schedule as the 10M benchmark.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_300m; mkdir -p $OUT
BASE="--data-dir data/male_cns --mix pmc=0.45,fineweb=0.35,dolma=0.12,sangraha=0.08 --pretrain-tokens 3e8 --batch 16 --milestones 1e7,1e8,3e8 --eval-every 2000 --save-every 1000 --snapshot-every 0 --amp bf16"
one () {
  local p=$1 name=$2 extra=$3
  echo "[$(date)] start $name" >> status_300m.log
  python src/flymind.py pretrain --preset $p --out $OUT/$name $BASE --work runs/cache300_$name $extra >> $OUT/$name.log 2>&1
  echo "[$(date)] pretrain $name exit $?" >> status_300m.log
  python src/flymind.py eval --preset $p --out $OUT/$name $BASE --work runs/cache300_$name $extra >> $OUT/$name.log 2>&1
  echo "[$(date)] eval $name exit $?" >> status_300m.log
}
one s-flyformer-1 s-flyformer-1 "" &
one s-transformer s-transformer-5L "--layers 5" &
wait
echo "[$(date)] ALL DONE" >> status_300m.log
