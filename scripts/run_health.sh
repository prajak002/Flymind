#!/usr/bin/env bash
# Healthcare FlyFormer (docs/HEALTH_SPEC.md): biomedical pretraining with distillation, then clinical fine-tuning.
#   fsr   FlyFormer-S, real male-CNS wiring, d_emb 768, 6 layers (103.3M parameters)
#   fss   FlyFormer-S, shuffled wiring (connectome control)
#   tf    transformer, d_emb 768, 7 layers (103.9M, size-matched control)
# Each: 300M tokens of PMC 70% / FineWeb-Edu 30%, smol49k vocabulary, bf16, distillation from SmolLM2-1.7B
# (0.5 CE + 0.5 KL), seeds 1234, 2, 3. Then flytasks fine-tuning, 3 seeds per backbone, and a TF-IDF baseline.
# A run starts only when the GPU has NEED + HEADROOM GiB free, so it cannot push other batches into out-of-memory.
#   nohup bash scripts/run_health.sh > runs_health/launcher.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate >/dev/null
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs_health; ST=$OUT/status.log; mkdir -p $OUT
LANES=${LANES:-9}; NEED=${NEED:-35}; HEADROOM=${HEADROOM:-12}
TEACHER=${TEACHER:-HuggingFaceTB/SmolLM2-1.7B}
BASE="--data-dir data/male_cns --mix pmc=0.7,fineweb=0.3 --pretrain-tokens 3e8 --batch 16 --seq-len 512
 --milestones 1e7,5e7,1e8,2e8,3e8 --eval-every 1000 --amp bf16 --tokenizer smol49k --save-every 2000 --snapshot-every 0
 --distill-teacher $TEACHER --distill-alpha 0.5 --distill-temp 1.0 --d-emb 768"
declare -A ARM=([fsr]="s-flyslice --layers 6" [fss]="s-flyslice --layers 6 --wiring shuffled" [tf]="s-transformer --layers 7")

free_gib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }

one() {   # one <arm> <seed>
  local arm=$1 seed=$2 name=$1-s$2
  local preset=${ARM[$arm]%% *} extra=${ARM[$arm]#* }
  [ -f $OUT/$name/eval.json ] && return 0
  mkdir $OUT/$name.claim 2>/dev/null || return 0
  while true; do                                  # memory gate, one starter at a time
    exec 9>$OUT/.memlock; flock 9
    [ "$(free_gib)" -ge $((NEED + HEADROOM)) ] && break
    flock -u 9; sleep 120
  done
  echo "[$(date)] start $name ($(free_gib) GiB free)" >> $ST
  local C="$BASE --work runs/health_cache_$name --seed $seed $extra"
  python src/flymind.py pretrain --preset $preset --out $OUT/$name $C >> $OUT/$name.log 2>&1 &
  local pid=$!; sleep 300; flock -u 9            # keep the lock until the run (and its teacher) hold their memory
  wait $pid; local rc=$?
  if [ $rc -eq 0 ]; then
    python src/flymind.py eval --preset $preset --out $OUT/$name $C >> $OUT/$name.log 2>&1
    echo "[$(date)] done $name pretrain exit 0 eval exit $?" >> $ST
  else
    echo "[$(date)] FAILED $name pretrain exit $rc (no eval; claim removed for a rerun)" >> $ST
    rmdir $OUT/$name.claim
  fi
}

finetune() {   # finetune <backbone run> <task seed>
  local name=$1 s=$2 out=$OUT/tasks/$1-t$2
  [ -f $out/metrics.json ] && return 0
  [ -f $OUT/$name/pretrain/final.pt ] || { echo "[$(date)] skip tasks $name t$s: no final.pt" >> $ST; return 0; }
  mkdir -p $out
  python src/flytasks.py train --ckpt $OUT/$name/pretrain/final.pt --out $out --seed $s --data-dir data/male_cns > $out.log 2>&1
  echo "[$(date)] tasks $name t$s exit $?" >> $ST
}

echo "[$(date)] healthcare batch: 9 pretraining runs, LANES $LANES, NEED $NEED GiB" >> $ST
jobs=()
for seed in 1234 2 3; do for arm in fsr tf fss; do jobs+=("$arm $seed"); done; done
for pass in 1 2; do                               # pass 2 reruns anything that failed
  i=0
  for j in "${jobs[@]}"; do
    one $j &
    i=$((i + 1)); [ $((i % LANES)) -eq 0 ] && wait
    sleep 10
  done
  wait
done
echo "[$(date)] pretraining done; fine-tuning" >> $ST
mkdir -p $OUT/tasks
[ -f $OUT/tasks/tfidf/metrics.json ] || python src/flytasks.py baseline --out $OUT/tasks/tfidf > $OUT/tasks_tfidf.log 2>&1
for arm in fsr fss tf; do                         # 3 fine-tunes at a time, one per arm
  ( for seed in 1234 2 3; do for t in 0 1 2; do finetune $arm-s$seed $t; done; done ) &
done
wait
echo "[$(date)] HEALTH DONE" >> $ST
