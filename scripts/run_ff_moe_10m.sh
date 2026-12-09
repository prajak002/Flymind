#!/usr/bin/env bash
# FF (GPU 0) and MoE (GPU 1), 1 brain, 10M tokens, same settings as the s-attnff-1 run
set -uo pipefail
cd /workspace/flymind
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
echo "[$(date)] setup start" | tee -a status.log
[ -x /workspace/fmenv/bin/python ] || python3 -m venv /workspace/fmenv
PY=/workspace/fmenv/bin/python
$PY -c "import torch, transformers, datasets, zstandard, pyarrow, pandas, safetensors" 2>/dev/null || \
  $PY -m pip install -q torch transformers huggingface_hub zstandard pyarrow pandas safetensors datasets 2>&1 | tail -3
$PY -c "import torch;print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.device_count())" | tee -a status.log
[ -f data/male_cns/edges.npz ] || $PY prepare_male_flybrain.py data/male_cns 2>&1 | tee -a prepare.log
echo "[$(date)] setup done" | tee -a status.log
OUT=runs_bench; mkdir -p $OUT
one () {  # one <gpu> <preset>
  local gpu=$1 p=$2
  local C="--data-dir data/male_cns --work runs/bench_cache_$p --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250"
  echo "[$(date)] start $p on GPU $gpu" >> status.log
  CUDA_VISIBLE_DEVICES=$gpu $PY flymind.py pretrain --preset $p --out $OUT/$p $C >> $OUT/$p.log 2>&1
  echo "[$(date)] pretrain $p exit $?" >> status.log
  CUDA_VISIBLE_DEVICES=$gpu $PY flymind.py eval --preset $p --out $OUT/$p $C >> $OUT/$p.log 2>&1
  echo "[$(date)] eval $p exit $?" >> status.log
}
one 0 s-ff-1 &
one 1 s-moe-1 &
wait
$PY bench_report.py $OUT/*/ >> status.log 2>&1
echo "[$(date)] ALL DONE" >> status.log
