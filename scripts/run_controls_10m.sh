#!/usr/bin/env bash
# Controls at 10M tokens, same data/schedule/probe as the FF, MoE and attnff runs:
#   GPU 0: s-transformer (standard decoder-only transformer), batch 4 to match the fly runs' step count
#   GPU 1: s-ff-1 with --wiring shuffled (same neurons, degrees, weights; random targets)
set -uo pipefail
cd /workspace/flymind
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
PY=/workspace/fmenv/bin/python
$PY -c "import torch;print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.device_count())" | tee -a status.log
OUT=runs_bench; mkdir -p $OUT
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250"
one () {  # one <gpu> <preset> <name> <extra flags>
  local gpu=$1 p=$2 name=$3 extra=$4
  local C="$BASE --work runs/bench_cache_$name $extra"
  echo "[$(date)] start $name on GPU $gpu" >> status.log
  CUDA_VISIBLE_DEVICES=$gpu $PY flymind.py pretrain --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] pretrain $name exit $?" >> status.log
  CUDA_VISIBLE_DEVICES=$gpu $PY flymind.py eval --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] eval $name exit $?" >> status.log
}
one 0 s-transformer s-transformer "--batch 4" &
one 1 s-ff-1 s-ff-1-shuffled "--wiring shuffled" &
wait
$PY bench_report.py $OUT/*/ >> status.log 2>&1
echo "[$(date)] CONTROLS DONE" >> status.log
