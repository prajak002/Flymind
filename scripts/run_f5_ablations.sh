#!/usr/bin/env bash
# FlyMind-5 ablations of proposal section 4.1 that the code already supports, Track A protocol, 3 seeds each.
# Starts after scripts/run_f5_g1g2.sh has finished (same output folder).
#   one     model 5:  --f5-brains 1 (one brain, no partition)
#   fixed   model 12: --f5-gates fixed (frozen synapse strengths, no per-token gates)
#   nopred  model 13: --f5-pred 0 (no predictive-state objective)
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_f5; mkdir -p $OUT; LOG=status_f5.log
until grep -q "F5 G1G2 DONE" $LOG 2>/dev/null; do sleep 60; done
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
one () {  # one <name> <extra>
  local name=$1 C="$BASE --work runs/f5_cache_$1 $2"
  echo "[$(date)] start $name" >> $LOG
  python src/flymind.py pretrain --preset s-flymind5 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  python src/flymind.py eval --preset s-flymind5 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
lane () {  # lane <seed>
  local s=$1
  one one-s$s    "--seed $s --f5-brains 1"
  one fixed-s$s  "--seed $s --f5-gates fixed"
  one nopred-s$s "--seed $s --f5-pred 0"
}
lane 1234 & lane 2 & lane 3 &
wait
echo "[$(date)] F5 ABLATIONS DONE" >> $LOG
