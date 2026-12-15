#!/usr/bin/env bash
# FlyMind-5 gates G1 (stability) and G2 (topology), Track A protocol (10M tokens, 49k vocab, bf16), 3 seeds each.
#   real    connectome wiring, connectome communities as brains
#   shuf    --wiring shuffled (same degrees and weights, random targets)
#   rand    --f5-partition random (same brain sizes, random membership)
#   nohpa   --f5-hpa 0 (no cross-brain routing)
#   zero    --f5-prior zero (routing bias learned from zero)
# Baselines for the same protocol: runs_g2/t5-s* and runs_topo/ff-real-s*.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_f5; mkdir -p $OUT; LOG=status_f5.log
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
  one real-s$s  "--seed $s"
  one shuf-s$s  "--seed $s --wiring shuffled"
  one rand-s$s  "--seed $s --f5-partition random --f5-part-seed $s"
  one nohpa-s$s "--seed $s --f5-hpa 0"
  one zero-s$s  "--seed $s --f5-prior zero"
}
lane 1234 & lane 2 & lane 3 &
wait
echo "[$(date)] F5 G1G2 DONE" >> $LOG
