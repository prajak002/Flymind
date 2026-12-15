#!/usr/bin/env bash
# FlyFormer-2 gate G2: FlyFormer-FF + central-complex global mixer (C2) vs Transformer-5L, Track A protocol, 3 seeds.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_g2; mkdir -p $OUT; LOG=status_g2.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
CX="--cx-at 2,4,6 --compile 1"
one () {  # one <preset> <name> <extra>
  local p=$1 name=$2 C="$BASE --work runs/g2_cache_$2 $3"
  echo "[$(date)] start $name" >> $LOG
  python src/flymind.py pretrain --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  python src/flymind.py eval --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name exit $?" >> $LOG
}
( one s-flyformer-1 ff-cx-s1234 "$CX --seed 1234"; one s-transformer t5-s2 "--batch 4 --layers 5 --seed 2" ) &
( one s-flyformer-1 ff-cx-s2 "$CX --seed 2"; one s-transformer t5-s3 "--batch 4 --layers 5 --seed 3" ) &
( one s-flyformer-1 ff-cx-s3 "$CX --seed 3"; one s-flyformer-1 ff-cxmlp-s1234 "$CX --cx-mlp 1 --seed 1234" ) &
wait
echo "[$(date)] G2 DONE" >> $LOG
