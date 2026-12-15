#!/usr/bin/env bash
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
OUT=runs_trackA; name=s49-flyformer-moe
C="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0 --work runs/trackA_cache_$name --pop-experts 8 --pop-topk 2"
echo "[$(date)] start $name (dropless)" >> status_trackA.log
python src/flymind.py pretrain --preset s-flyformer-1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
echo "[$(date)] pretrain $name exit $?" >> status_trackA.log
python src/flymind.py eval --preset s-flyformer-1 --out $OUT/$name $C >> $OUT/$name.log 2>&1
echo "[$(date)] eval $name exit $?" >> status_trackA.log
echo "[$(date)] MOE DONE" >> status_trackA.log
