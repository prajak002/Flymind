#!/usr/bin/env bash
# FlyFormer vs size-matched transformer at 10M tokens, identical protocol to results/10m-benchmark/v0.1.0.
# All four runs share one H200 NVL.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_bench; mkdir -p $OUT
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250"
one () {  # one <preset> <name> <extra flags>
  local p=$1 name=$2 extra=$3
  local C="$BASE --work runs/bench_cache_$name $extra"
  echo "[$(date)] start $name" >> status.log
  python src/flymind.py pretrain --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] pretrain $name exit $?" >> status.log
  python src/flymind.py eval --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] eval $name exit $?" >> status.log
}
one s-flyformer-1 s-flyformer-1 "" &
one s-flyformer-2 s-flyformer-2 "" &
one s-flyformer-1 s-flyformer-1-shuffled "--wiring shuffled" &
one s-transformer s-transformer-5L "--batch 4 --layers 5" &
wait
echo "[$(date)] ALL DONE" >> status.log
