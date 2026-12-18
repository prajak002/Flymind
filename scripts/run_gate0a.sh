#!/usr/bin/env bash
# Gate 0a (docs/GATE0_SPEC.md): does the fly graph beat other graphs inside FlyMind-5?
# 25 runs, 100M tokens each, Track A data and tokenizer, seeds 1234 / 2 / 3, one lane per seed.
#   real      A   fly graph
#   nograph   B   5 equal random groups, every link inside a group, no routing prior
#   rewK      C   population graph rewired (degrees, weights, signs kept), links inside brains matched to real;
#                 5 graphs on seed 1234, graph 1 on all three seeds
#   randpart  D   random partition with the real brain sizes (a new one per seed), links matched
#   maskonly  E   fly links and signs, no fly starting strengths
#   prioronly F   every link allowed, fly starting strengths
#   shuf      G   old neuron-level shuffle (a new graph per seed), for continuity with the 10M results
# TOKENS=1e7 scripts/run_gate0a.sh gives a short rehearsal of the whole grid.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
TOKENS=${TOKENS:-1e8}
OUT=${OUT:-runs_gate0a}; mkdir -p $OUT; LOG=status_gate0a.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens $TOKENS --milestones 1e7,2.5e7,5e7,1e8 --eval-every 1000 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0 --recall-pairs 64"
one () {  # one <name> <extra>
  local name=$1 C="$BASE --work runs/gate0a_cache_$1 $2"
  [ -f $OUT/$name/eval.json ] && { echo "[$(date)] skip $name (done)" >> $LOG; return; }
  echo "[$(date)] start $name" >> $LOG
  python src/flymind.py pretrain --preset s-flymind5 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  local rc=$?
  python src/flymind.py eval --preset s-flymind5 --out $OUT/$name $C >> $OUT/$name.log 2>&1
  echo "[$(date)] done $name pretrain exit $rc eval exit $?" >> $LOG
}
rew () { one rew$1-s$2 "--seed $2 --wiring rewired --rewire-seed $1 --f5-match-links 1"; }
lane () {  # lane <seed> <extra rewired graphs on seed 1234 ...>: the deciding arms first
  local s=$1; shift
  one real-s$s      "--seed $s"
  rew 1 $s
  one nograph-s$s   "--seed $s --f5-partition equal --f5-part-seed $s --f5-mask dense --f5-prior zero"
  one randpart-s$s  "--seed $s --f5-partition random --f5-part-seed $s --f5-match-links 1"
  for k in "$@"; do rew $k 1234; done
  one maskonly-s$s  "--seed $s --f5-syn-prior zero --f5-prior zero"
  one prioronly-s$s "--seed $s --f5-mask prior"
  one shuf-s$s      "--seed $s --wiring shuffled --shuffle-seed $s"
}
lane 1234 2 & lane 2 3 4 & lane 3 5 &
wait
echo "[$(date)] GATE0A DONE" >> $LOG
