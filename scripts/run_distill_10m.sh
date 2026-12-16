#!/usr/bin/env bash
# Pretraining distillation, Track A protocol (10M tokens, smol49k vocabulary, bf16), 3 seeds each.
# Teacher: HuggingFaceTB/SmolLM2-1.7B (frozen, same 49,152-token tokenizer), loss = 0.5 CE + 0.5 KL(teacher || student).
#   fs-real-kd    FlyFormer-S, real wiring
#   fs-shuf-kd    FlyFormer-S, shuffled wiring (connectome control)
#   t5-kd         transformer 5L (size-matched control)
# Baselines without distillation, same protocol and seeds: runs_fs/real-*, runs_fs/shuf-*, runs_trackA/s49-transformer-5L
# and runs_g2/t5-s2, t5-s3. The question: does a teacher close the gap, and does the connectome still matter under it?
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
TEACHER=${TEACHER:-HuggingFaceTB/SmolLM2-1.7B}
ALPHA=${ALPHA:-0.5}
FLY=${FLY:-src/flymind.py}
OUT=runs_kd; mkdir -p $OUT; LOG=status_kd.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
KD="--distill-teacher $TEACHER --distill-alpha $ALPHA --distill-temp 1.0"
one () {  # one <preset> <name> <extra>
  local name=$2 C="$BASE --work runs/kd_cache_$2 $KD $3"
  echo "[$(date)] start $name" >> $LOG
  python $FLY pretrain --preset $1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  python $FLY eval --preset $1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
for s in 1234 2 3; do
  ( one s-flyslice fs-real-kd-s$s "--seed $s"
    one s-flyslice fs-shuf-kd-s$s "--seed $s --wiring shuffled"
    one s-transformer t5-kd-s$s "--seed $s --batch 4 --layers 5" ) &
done
wait
echo "[$(date)] KD DONE" >> $LOG
