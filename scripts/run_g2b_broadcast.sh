#!/usr/bin/env bash
# Ablation for G2: central-complex attention that broadcasts to all populations. Tests whether token mixing is the
# bottleneck at 10M tokens at all. Paired seeds with ff-real / ff-cx. Waits for G3.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
until grep -q "G3 DONE" status_g3.log 2>/dev/null; do sleep 60; done
OUT=runs_g2b; mkdir -p $OUT; LOG=status_g2b.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
one () {
  local name=$1 C="$BASE --work runs/g2b_cache_$1 $2"
  echo "[$(date)] start $name" >> $LOG
  python src/flymind.py pretrain --preset s-flyformer-1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  python src/flymind.py eval --preset s-flyformer-1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name exit $?" >> $LOG
}
for s in 1234 2 3; do ( one cxall-s$s "--cx-at 2,4,6 --cx-write all --compile 1 --seed $s" ) & done
wait
echo "[$(date)] G2B DONE" >> $LOG
