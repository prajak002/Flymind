#!/usr/bin/env bash
# FlyFormer-S (sliced stream), Track A protocol (10M tokens, 49k vocab, bf16), 3 seeds each.
#   real     full model, real wiring
#   shuf     --wiring shuffled (same degrees and weights, random targets)
#   nostate  --fs-state 0 (no synaptic recurrent state)
#   dense    --fs-mask dense (state path ignores the wiring)
#   strict   --fs-io strict (tokens enter sensory slices only, logits read from descending slices only)
#   lean     --mlp-mult 2.65 (stored parameter count equal to transformer-5L)
# Baseline for the same protocol: runs_g2/t5-s2, t5-s3 and runs_trackA/s49-transformer-5L.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
FLY=${FLY:-src/flymind.py}
OUT=runs_fs; mkdir -p $OUT; LOG=status_fs.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
one () {  # one <name> <extra>
  local name=$1 C="$BASE --work runs/fs_cache_$1 $2"
  echo "[$(date)] start $name" >> $LOG
  python $FLY pretrain --preset s-flyslice --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  python $FLY eval --preset s-flyslice --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
lane () {  # lane <seed>
  local s=$1
  one real-s$s    "--seed $s"
  one shuf-s$s    "--seed $s --wiring shuffled"
  one nostate-s$s "--seed $s --fs-state 0"
  one dense-s$s   "--seed $s --fs-mask dense"
  one strict-s$s  "--seed $s --fs-io strict"
  one lean-s$s    "--seed $s --mlp-mult 2.65"
}
lane 1234 & lane 2 & lane 3 &
wait
echo "[$(date)] FLYSLICE DONE" >> $LOG
