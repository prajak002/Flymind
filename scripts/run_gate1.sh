#!/usr/bin/env bash
# Gate 1 (docs/GATE1_SPEC.md): FlyFormer-S vs a tuned transformer, a deep-thin transformer, generic block sparsity and a
# dense recurrence, about 103M parameters each, healthcare protocol (300M tokens, distilled from SmolLM2-1.7B).
#   phase 1  lr 5e-4 / 1e-3 / 2e-3 per arm, seed 0, 50M tokens (one more value if the best is at the grid edge)
#   phase 2  seeds 1234, 2, 3 at each arm's best lr, 300M tokens (healthcare fsr runs reused if fsr's best is 1e-3)
#   phase 3  flytasks fine-tunes, 3 task seeds per test backbone
# Run on the box from its own folder (/workspace/gate1, with its own src copy):
#   nohup bash scripts/run_gate1.sh > runs_gate1/launcher.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate >/dev/null
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs_gate1; ST=$OUT/status.log; mkdir -p $OUT
LANES=${LANES:-8}; NEED=${NEED:-20}; HEADROOM=${HEADROOM:-12}
HEALTH=${HEALTH:-/workspace/health/runs_health}
TEACHER=${TEACHER:-HuggingFaceTB/SmolLM2-1.7B}
COMMON="--data-dir data/male_cns --mix pmc=0.7,fineweb=0.3 --batch 16 --seq-len 512 --eval-every 1000 --amp bf16
 --tokenizer smol49k --save-every 2000 --snapshot-every 0 --distill-teacher $TEACHER --distill-alpha 0.5 --distill-temp 1.0"
declare -A ARM=(
  [fsr]="s-flyslice --d-emb 768 --layers 6"
  [tf]="s-transformer --d-emb 768 --layers 7"
  [tfdeep]="s-transformer --d-emb 512 --layers 19"
  [bsr]="s-flyslice --d-emb 768 --layers 6 --fs-mask random --fs-cx 0 --fs-dan 0"
  [dns]="s-flyslice --d-emb 768 --layers 6 --fs-mask dense --fs-cx 0 --fs-dan 0"
)
ARMS="fsr tf tfdeep bsr dns"

free_gib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }

one() {   # one <run name> <arm> <seed> <lr> <tokens> <milestones>
  local name=$1 arm=$2 seed=$3 lr=$4 tok=$5 ms=$6
  local preset=${ARM[$arm]%% *} extra=${ARM[$arm]#* }
  [ -f $OUT/$name/eval.json ] && return 0
  mkdir $OUT/$name.claim 2>/dev/null || return 0
  while true; do                                  # memory gate, one starter at a time
    exec 9>$OUT/.memlock; flock 9
    [ "$(free_gib)" -ge $((NEED + HEADROOM)) ] && break
    flock -u 9; sleep 120
  done
  echo "[$(date)] start $name ($(free_gib) GiB free)" >> $ST
  local C="$COMMON --pretrain-tokens $tok --milestones $ms --lr $lr --work runs/gate1_cache_$name --seed $seed $extra"
  python src/flymind.py pretrain --preset $preset --out $OUT/$name $C >> $OUT/$name.log 2>&1 &
  local pid=$!; sleep 300; flock -u 9            # keep the lock until the run (and its teacher) hold their memory
  wait $pid; local rc=$?
  if [ $rc -eq 0 ]; then
    python src/flymind.py eval --preset $preset --out $OUT/$name $C >> $OUT/$name.log 2>&1
    local erc=$?
    echo "[$(date)] done $name pretrain exit 0 eval exit $erc" >> $ST
    [ $erc -eq 0 ] && rm -f $OUT/$name/pretrain/latest.pt          # 1.2 GB resume file, not needed once evaluated
  else
    echo "[$(date)] FAILED $name pretrain exit $rc (no eval; claim removed for a rerun)" >> $ST
    rmdir $OUT/$name.claim
  fi
}

run_jobs() {   # lines "name arm seed lr tokens milestones" on stdin, LANES at a time, 2 passes (pass 2 = reruns)
  local list; list=$(cat)
  for pass in 1 2; do
    while read -r j; do
      [ -z "$j" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge $LANES ]; do sleep 30; done
      one $j &
      sleep 20
    done <<< "$list"
    wait
  done
}

echo "[$(date)] Gate 1 start: arms $ARMS, LANES $LANES" >> $ST

# phase 1: lr tuning
for arm in $ARMS; do for lr in 5e-4 1e-3 2e-3; do echo "$arm-tune-lr$lr $arm 0 $lr 5e7 5e7"; done; done | run_jobs
python scripts/score_gate1.py --tune-extra > $OUT/tune_extra.txt       # one more lr for arms whose best is at an edge
echo "[$(date)] phase 1 grid done; extra lr runs: $(wc -l < $OUT/tune_extra.txt)" >> $ST
[ -s $OUT/tune_extra.txt ] && run_jobs < $OUT/tune_extra.txt
python scripts/score_gate1.py --best > $OUT/best_lr.txt                # lines "arm lr"
echo "[$(date)] phase 1 done: $(tr '\n' ' ' < $OUT/best_lr.txt)" >> $ST

# phase 2: test seeds
while read -r arm lr; do
  for seed in 1234 2 3; do
    if [ "$arm" = fsr ] && [ "$lr" = 1e-3 ] && [ -f $HEALTH/fsr-s$seed/eval.json ]; then
      [ -e $OUT/fsr-s$seed ] || { ln -s $HEALTH/fsr-s$seed $OUT/fsr-s$seed; ln -s $HEALTH/fsr-s$seed.log $OUT/fsr-s$seed.log; }
      echo "[$(date)] fsr-s$seed: healthcare run reused (same protocol, lr 1e-3)" >> $ST
      continue
    fi
    echo "$arm-s$seed $arm $seed $lr 3e8 3e8"   # one milestone: the box disk is 111 GB
  done
done < $OUT/best_lr.txt | run_jobs
echo "[$(date)] phase 2 done" >> $ST

# phase 3: fine-tunes (3 at a time)
ft() {
  local name=$1 s=$2 out=$OUT/tasks/$1-t$2
  [ -f $out/metrics.json ] && return 0
  [ -f $OUT/$name/pretrain/final.pt ] || { echo "[$(date)] skip tasks $name t$s: no final.pt" >> $ST; return 0; }
  mkdir -p $out
  python src/flytasks.py train --ckpt $OUT/$name/pretrain/final.pt --out $out --seed $s --data-dir data/male_cns > $out.log 2>&1
  local rc=$?
  echo "[$(date)] tasks $name t$s exit $rc" >> $ST
  [ $rc -eq 0 ] && [ -f $out/metrics.json ] && rm -f $out/tasks.pt    # scoring reads metrics.json only
}
for arm in $ARMS; do for seed in 1234 2 3; do for t in 0 1 2; do
  name=$arm-s$seed
  if [ "$arm" = fsr ] && [ -L $OUT/$name ] && [ -f $HEALTH/tasks/$name-t$t/metrics.json ]; then continue; fi
  while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 30; done
  ft $name $t &
  sleep 5
done; done; done
wait
python scripts/score_gate1.py > $OUT/score.txt 2>&1
echo "[$(date)] GATE 1 DONE" >> $ST
