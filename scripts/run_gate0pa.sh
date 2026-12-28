#!/usr/bin/env bash
# Gate 0-A: does the real wiring beat shuffled wiring inside the October-plan neuron-level architectures?
# Only ff and moe: attnff, state, attn and spiking train at under 100 tok/s, so a fair test of them needs weeks.
#   <arch>-real-s<seed>   1 brain, real male CNS wiring
#   <arch>-shuf-s<seed>   neuron-level shuffle, a new graph per seed (every neuron keeps its numbers of inputs and
#                         outputs; fair here because these models use the neuron graph directly, not populations)
#   tf5-s<seed>           size-matched transformer (5 layers, 46.2M), the reference the repo rules require
# 25M tokens, 3 seeds (1234, 2, 3), fp32 (the neuron-level code fails under bf16), Track A data and tokenizer.
# Same queue and claim mechanism as run_gate0a.sh; safe to run beside it.   LANES=4 scripts/run_gate0pa.sh
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
TOKENS=${TOKENS:-2.5e7}; LANES=${LANES:-4}
OUT=${OUT:-runs_gate0pa}; mkdir -p $OUT; LOG=status_gate0pa.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens $TOKENS --milestones 1e7,2.5e7 --eval-every 1000 --amp off --tokenizer smol49k --save-every 1000 --snapshot-every 0 --probe off --recall-pairs 64"
QUEUE=()
q () { QUEUE+=("$1|$2|$3"); }
for s in 1234 2 3; do q ff-real-s$s s-ff-1 "--seed $s"; q ff-shuf-s$s s-ff-1 "--seed $s --wiring shuffled --shuffle-seed $s"; done
for s in 1234 2 3; do q tf5-s$s s-transformer "--seed $s --batch 4 --layers 5"; done
for s in 1234 2 3; do q moe-real-s$s s-moe-1 "--seed $s"; q moe-shuf-s$s s-moe-1 "--seed $s --wiring shuffled --shuffle-seed $s"; done
one () {  # one <name> <preset> <extra>
  local name=$1 preset=$2 C="$BASE --work runs/gate0pa_cache_$1 $3"
  [ -f $OUT/$name/eval.json ] && return
  mkdir $OUT/$name.claim 2>/dev/null || return
  echo "[$(date)] start $name (worker $W)" >> $LOG
  python src/flymind.py pretrain --preset $preset --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  [ $rc -eq 0 ] && python src/flymind.py eval --preset $preset --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
worker () { W=$1; for item in "${QUEUE[@]}"; do IFS='|' read -r n p x <<< "$item"; one "$n" "$p" "$x"; done; }
for w in $(seq 1 $LANES); do worker $w-$$ & sleep 20; done
wait
left=0; for item in "${QUEUE[@]}"; do [ -f $OUT/${item%%|*}/eval.json ] || left=$((left + 1)); done
echo "[$(date)] workers of $$ finished; runs without eval.json: $left" >> $LOG
[ $left -eq 0 ] && echo "[$(date)] GATE0PA DONE" >> $LOG
