#!/bin/bash
# Stage A of docs/DISTILL_SPEC.md on box 1: task sets, T0, importance scores, the compressed variants, the table.
#   RAW=/workspace/chat/raw nohup bash scripts/run_distill_a.sh > /workspace/distill/stageA.log 2>&1 &
# Needs HF_TOKEN in the environment (Llama 3.2 is gated). Finished steps are skipped on a rerun.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=${ROOT:-/workspace/distill}; RAW=${RAW:-/workspace/chat/raw}; PY=${PY:-/venv/main/bin/python}
MODEL=${MODEL:-meta-llama/Llama-3.2-3B-Instruct}; S=$(cd "$(dirname "$0")" && pwd); A=$ROOT/A
mkdir -p "$A"
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$ROOT/status_distill.log"; }
$PY "$S/teacher_prune.py" selftest || { say "selftest failed"; exit 1; }
[ -f "$ROOT/sets/sets.json" ] || $PY "$S/distill_sets.py" --raw "$RAW" --out "$ROOT/sets" || { say "sets failed"; exit 1; }
say "sets ready"
$PY "$S/teacher_prune.py" eval --model "$MODEL" --sets "$ROOT/sets" --out "$A/T0" || { say "T0 failed"; exit 1; }
[ -f "$A/scores/scores.pt" ] || $PY "$S/teacher_prune.py" score --model "$MODEL" --sets "$ROOT/sets" --out "$A/scores" --batch 8 || { say "scores failed"; exit 1; }
say "T0 and scores done"
one() {  # variant keep draw save
  local out="$A/$1_$(echo "$2" | tr -d .)$([ "$3" != 0 ] && echo "_d$3")"
  $PY "$S/teacher_prune.py" prune --model "$MODEL" --sets "$ROOT/sets" --scores "$A/scores" --variant "$1" --keep "$2" \
      --draw "$3" --save "$4" --out "$out" > "$out.out" 2>&1 && say "done $out" || say "FAILED $out"
}
for keep in 0.75 0.5 0.25; do                       # one queue per keep ratio, the three queues side by side
  ( one A-task $keep 0 1; one A-hi $keep 0 0; one A-hing $keep 0 0; one A-en $keep 0 0; one A-mag $keep 0 0
    for d in 1 2 3; do one A-rand $keep $d 0; done ) &
done
wait
one T0-ft 1.0 0 0                                   # after the queues: four recovery runs at once do not fit the GPU
$PY "$S/score_distill_a.py" "$A" | tee -a "$ROOT/status_distill.log"
say "stage A finished"
