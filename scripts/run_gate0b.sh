#!/usr/bin/env bash
# Gate 0b (docs/GATE0_SPEC.md): does the fly graph beat other graphs inside a modern hybrid (Gated DeltaNet +
# attention every 4th layer, s-hybrid, 47.8M parameters, matched to s-flymind5)? Run ONLY if Gate 0a passes.
#   plain     dense MLPs: the plain hybrid
#   fly       real population graph masks the recurrent layers' MLPs, blocks start at synapse strength
#   flymask   real links, equal starts
#   rewK      population-level rewiring k (degrees, weights, signs kept), 3 graphs
#   random    the real link count placed uniformly at random
# Same queue and claim mechanism as run_gate0a.sh. Needs flash-linear-attention on the box.
#   LANES=4 scripts/run_gate0b.sh            TOKENS=1e9 scripts/run_gate0b.sh   (the spec's 1B-token budget)
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
python -c "import fla" 2>/dev/null || { echo "install flash-linear-attention first"; exit 1; }
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
TOKENS=${TOKENS:-1e8}; LANES=${LANES:-4}
OUT=${OUT:-runs_gate0b}; mkdir -p $OUT; LOG=status_gate0b.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens $TOKENS --milestones 1e7,2.5e7,5e7,1e8 --eval-every 1000 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0 --recall-pairs 64"
QUEUE=()
q () { QUEUE+=("$1|$2"); }
for s in 1234 2 3; do q fly-s$s "--seed $s --hy-graph fly"; done
for s in 1234 2 3; do q rew1-s$s "--seed $s --hy-graph rewired --rewire-seed 1"; done
for s in 1234 2 3; do q plain-s$s "--seed $s --hy-graph plain"; done
for s in 1234 2 3; do q random-s$s "--seed $s --hy-graph random --hy-graph-seed $s"; done
for k in 2 3; do q rew$k-s1234 "--seed 1234 --hy-graph rewired --rewire-seed $k"; done
for s in 1234 2 3; do q flymask-s$s "--seed $s --hy-graph flymask"; done
one () {
  local name=$1 C="$BASE --work runs/gate0b_cache_$1 $2"
  [ -f $OUT/$name/eval.json ] && return
  mkdir $OUT/$name.claim 2>/dev/null || return
  echo "[$(date)] start $name (worker $W)" >> $LOG
  python src/flymind.py pretrain --preset s-hybrid --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  [ $rc -eq 0 ] && python src/flymind.py eval --preset s-hybrid --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
worker () { W=$1; for item in "${QUEUE[@]}"; do one "${item%%|*}" "${item#*|}"; done; }
for w in $(seq 1 $LANES); do worker $w-$$ & sleep 20; done
wait
left=0; for item in "${QUEUE[@]}"; do [ -f $OUT/${item%%|*}/eval.json ] || left=$((left + 1)); done
echo "[$(date)] workers of $$ finished; runs without eval.json: $left" >> $LOG
[ $left -eq 0 ] && echo "[$(date)] GATE0B DONE" >> $LOG
