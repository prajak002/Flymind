#!/usr/bin/env bash
# Mushroom-body memory layer, step 2 (option A): recall on MQAR against dense and row-sparse baselines.
# Runs on the laptop GPU (RTX 3050), P jobs at a time. Results: runs_mbmem/grid/<arm>-kv<n>-s<seed>.json
#   gdn16        Gated DeltaNet, d_k 16: the same rows touched per token as the sparse layers (equal update cost)
#   gdn64        Gated DeltaNet, d_k 64: the usual head size
#   gdn256       Gated DeltaNet, d_k 256: the same state size as the sparse layers (16x their update cost)
#   mamba2-64    Mamba-2-style decayed linear attention, d_k 64
#   rows         learned top-k rows of a 256-row state, one gate: the row-sparse update of Sparse State Expansion
#   mb           rows + 16 compartment gates (the dopamine compartments)
#   mbfly        mb with the FlyHash key map (small learned map, then a fixed sparse random expansion)
#   P=3 scripts/run_mbmem_grid.sh            STEPS=4000 scripts/run_mbmem_grid.sh
cd "$(dirname "$0")/.."
P=${P:-3}; STEPS=${STEPS:-2000}; OUT=${OUT:-runs_mbmem/grid}; mkdir -p $OUT
arms () {
  echo "gdn16|--mixer gdn --dk 16"
  echo "gdn64|--mixer gdn --dk 64"
  echo "gdn256|--mixer gdn --dk 256"
  echo "mamba2-64|--mixer mamba2 --dk 64"
  echo "rows|--mixer mb --M 256 --topk 16 --comps 1"
  echo "mb|--mixer mb --M 256 --topk 16 --comps 16"
  echo "mbfly|--mixer mb --M 256 --topk 16 --comps 16 --expansion fixed"
}
jobs () { for kv in 32 64; do for s in 1 2 3; do arms | while IFS='|' read -r n x; do echo "$n|$kv|$s|$x"; done; done; done; }
run () {
  IFS='|' read -r n kv s x <<< "$1"
  local f=$OUT/$n-kv$kv-s$s
  [ -f $f.json ] && return
  python src/mbmem.py $x --kv $kv --seq 256 --steps $STEPS --seed $s --out $f.json > $f.log 2>&1
  echo "$(date +%H:%M) done $n kv$kv s$s: $(grep FINAL $f.log | grep -oE 'accuracy [0-9.]+')"
}
export -f run; export OUT STEPS
jobs | xargs -P $P -I{} bash -c 'run "$@"' _ {}
python scripts/summarise_mbmem.py $OUT
