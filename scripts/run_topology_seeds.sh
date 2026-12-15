#!/usr/bin/env bash
# Plan rule 3 (topology): FlyFormer-FF real vs shuffled wiring, Track A protocol, 3 seeds each.
# Seed 1234 real already exists (runs_trackA/s49-flyformer-ff).
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_topo; mkdir -p $OUT; LOG=status_topo.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
one () {  # one <name> <extra>
  local name=$1 extra=$2 C="$BASE --work runs/topo_cache_$1 $2"
  echo "[$(date)] start $name" >> $LOG
  python src/flymind.py pretrain --preset s-flyformer-1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  python src/flymind.py eval --preset s-flyformer-1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name exit $?" >> $LOG
}
( one ff-real-s2 "--seed 2"; one ff-shuf-s3 "--seed 3 --wiring shuffled" ) &
( one ff-real-s3 "--seed 3"; one ff-shuf-s1234 "--seed 1234 --wiring shuffled" ) &
( one ff-shuf-s2 "--seed 2 --wiring shuffled" ) &
wait
echo "[$(date)] TOPO DONE" >> $LOG
