#!/usr/bin/env bash
# Track A: 49k vocabulary, FlyFormer-FF vs FlyFormer-MoE vs transformers (active- and total-parameter matched).
# Same 10M-token protocol as run_flyformer_10m.sh, bf16, plus bits-per-byte. Two lanes so the 300M runs keep going.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_trackA; mkdir -p $OUT
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
one () {  # one <preset> <name> <extra flags>
  local p=$1 name=$2 extra=$3
  local C="$BASE --work runs/trackA_cache_$name $extra"
  echo "[$(date)] start $name" >> status_trackA.log
  python src/flymind.py pretrain --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] pretrain $name exit $?" >> status_trackA.log
  python src/flymind.py eval --preset $p --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] eval $name exit $?" >> status_trackA.log
}
old_bpb () {  # bits/byte for the earlier 151k-vocabulary runs (eval only, no training)
  local p=$1 name=$2 extra=$3
  python src/flymind.py eval --preset $p --out runs_bench/$name --data-dir data/male_cns --work runs/bench_cache_$name $extra >> $OUT/oldbpb_$name.log 2>&1
  echo "[$(date)] old-bpb $name exit $?" >> status_trackA.log
}
( one s-flyformer-1 s49-flyformer-moe "--pop-experts 8 --pop-topk 2"
  one s-transformer s49-transformer-5L "--batch 4 --layers 5"
  old_bpb s-flyformer-1 s-flyformer-1 "" ) &
( one s-flyformer-1 s49-flyformer-ff ""
  one s-transformer s49-transformer-13L "--batch 4 --layers 13"
  old_bpb s-transformer s-transformer-5L "--batch 4 --layers 5" ) &
wait
echo "[$(date)] ALL DONE" >> status_trackA.log
