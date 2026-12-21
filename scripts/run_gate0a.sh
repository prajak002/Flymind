#!/usr/bin/env bash
# Gate 0a (docs/GATE0_SPEC.md): does the fly graph beat other graphs inside FlyMind-5?
# 25 runs, 100M tokens each, Track A data and tokenizer, seeds 1234 / 2 / 3.
#   real      A   fly graph
#   nograph   B   5 equal random groups, every link inside a group, no routing prior
#   rewK      C   population graph rewired (degrees, weights, signs kept), links inside brains matched to real;
#                 5 graphs on seed 1234, graph 1 on all three seeds
#   randpart  D   random partition with the real brain sizes (a new one per seed), links matched
#   maskonly  E   fly links and signs, no fly starting strengths
#   prioronly F   every link allowed, fly starting strengths
#   shuf      G   old neuron-level shuffle (a new graph per seed), for continuity with the 10M results
# One queue, deciding arms first; LANES workers claim runs with mkdir, so running the script again adds workers
# without duplicating runs. A claimed run that crashed keeps its claim: delete $OUT/<name>.claim to rerun it.
#   LANES=4 scripts/run_gate0a.sh            TOKENS=1e7 OUT=runs_gate0a_rehearsal scripts/run_gate0a.sh
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
TOKENS=${TOKENS:-1e8}; LANES=${LANES:-3}
OUT=${OUT:-runs_gate0a}; mkdir -p $OUT; LOG=status_gate0a.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens $TOKENS --milestones 1e7,2.5e7,5e7,1e8 --eval-every 1000 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0 --recall-pairs 64"
QUEUE=()
q () { QUEUE+=("$1|$2"); }
for s in 1234 2 3; do q real-s$s "--seed $s"; done
for s in 1234 2 3; do q rew1-s$s "--seed $s --wiring rewired --rewire-seed 1 --f5-match-links 1"; done
for s in 1234 2 3; do q nograph-s$s "--seed $s --f5-partition equal --f5-part-seed $s --f5-mask dense --f5-prior zero"; done
for s in 1234 2 3; do q randpart-s$s "--seed $s --f5-partition random --f5-part-seed $s --f5-match-links 1"; done
for k in 2 3 4 5; do q rew$k-s1234 "--seed 1234 --wiring rewired --rewire-seed $k --f5-match-links 1"; done
for s in 1234 2 3; do q maskonly-s$s "--seed $s --f5-syn-prior zero --f5-prior zero"; done
for s in 1234 2 3; do q prioronly-s$s "--seed $s --f5-mask prior"; done
for s in 1234 2 3; do q shuf-s$s "--seed $s --wiring shuffled --shuffle-seed $s"; done
one () {  # one <name> <extra>
  local name=$1 C="$BASE --work runs/gate0a_cache_$1 $2"
  [ -f $OUT/$name/eval.json ] && return
  mkdir $OUT/$name.claim 2>/dev/null || return                # another worker has it
  echo "[$(date)] start $name (worker $W)" >> $LOG
  python src/flymind.py pretrain --preset s-flymind5 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  [ $rc -eq 0 ] && python src/flymind.py eval --preset s-flymind5 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
worker () { W=$1; for item in "${QUEUE[@]}"; do one "${item%%|*}" "${item#*|}"; done; }
for w in $(seq 1 $LANES); do worker $w-$$ & sleep 20; done
wait
left=0; for item in "${QUEUE[@]}"; do [ -f $OUT/${item%%|*}/eval.json ] || left=$((left + 1)); done
echo "[$(date)] workers of $$ finished; runs without eval.json: $left" >> $LOG
[ $left -eq 0 ] && echo "[$(date)] GATE0A DONE" >> $LOG
