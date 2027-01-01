#!/bin/bash
# Stage A again, for the teacher that writes D0 (docs/DISTILL_SPEC.md, notes of 2026-12-31), then the corpus Dc.
#   nohup bash scripts/run_distill_a2.sh > a2.log 2>&1 &
# Waits for D0. Calibration (2,000) and evaluation (500) conversations per language are the teacher's own D0
# conversations, scored as the task it really has: writing the chat from its seed prompt. Nothing is saved to disk:
# the chosen Tc writes Dc while it is in memory. Finished steps are skipped on a rerun.
set -u
export HF_HOME=${HF_HOME:-/workspace/.hf_home} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=${ROOT:-/workspace/distill2}; PY=${PY:-/venv/main/bin/python}; MODEL=${MODEL:-sarvamai/sarvam-m}
S=$(cd "$(dirname "$0")" && pwd); A=$ROOT/A2; SETS=$ROOT/sets_d0; D0=$ROOT/B/D0
mkdir -p "$A" "$SETS"; cd "$ROOT"
say() { echo "$(date -u +%m-%dT%H:%M:%S) $*" | tee -a "$ROOT/status_distill2.log"; }
until grep -q "D0 finished" "$ROOT/status_distill2.log" 2>/dev/null; do sleep 120; done
$PY "$S/teacher_prune.py" selftest > /dev/null || { say "A2 selftest failed"; exit 1; }
for L in hing hi en; do
  [ -f "$SETS/${L}_eval.jsonl" ] || { head -n 2000 "$D0/$L.jsonl" > "$SETS/${L}_calib.jsonl"; sed -n '2001,2500p' "$D0/$L.jsonl" > "$SETS/${L}_eval.jsonl"; }
  [ "$(wc -l < "$SETS/${L}_eval.jsonl")" = 500 ] || { say "A2: fewer than 2,500 D0 conversations for $L"; exit 1; }
done
say "A2 sets ready"
$PY "$S/teacher_prune.py" eval --model "$MODEL" --sets "$SETS" --out "$A/T0" --batch 8 || { say "A2 T0 failed"; exit 1; }
[ -f "$A/scores/scores.pt" ] || $PY "$S/teacher_prune.py" score --model "$MODEL" --sets "$SETS" --out "$A/scores" --batch 4 || { say "A2 scores failed"; exit 1; }
say "A2 T0 and scores done"
one() {  # variant keep draw
  local out="$A/$1_$(echo "$2" | tr -d .)$([ "$3" != 0 ] && echo "_d$3")"
  $PY "$S/teacher_prune.py" prune --model "$MODEL" --sets "$SETS" --scores "$A/scores" --variant "$1" --keep "$2" --draw "$3" \
      --batch 8 --train-batch 8 --out "$out" > "$out.out" 2>&1 && say "A2 done $out" || say "A2 FAILED $out"
}
one A-task 0.75 0; one A-task 0.5 0; one A-rand 0.75 1; one A-mag 0.75 0; one T0-ft 1.0 0
$PY "$S/score_distill_a.py" "$A" 2>&1 | tee -a "$ROOT/status_distill2.log"
KEEP=$($PY - "$A" <<'PY'
import json, os, sys
A = sys.argv[1]
r = lambda n: json.load(open(os.path.join(A, n, "result.json")))["mean_reply_bpb"]
t0 = r("T0"); ok = [k for k, n in ((0.5, "A-task_05"), (0.75, "A-task_075")) if os.path.exists(os.path.join(A, n, "result.json")) and r(n) <= 1.05 * t0]
print(ok[0] if ok else 0.75)
PY
)
say "A2 Tc: A-task keep $KEEP (the smallest of 0.5 / 0.75 within 5% of T0, or 0.75 if neither is)"
$PY "$S/teacher_prune.py" prune --model "$MODEL" --sets "$SETS" --scores "$A/scores" --variant A-task --keep "$KEEP" --before 0 \
    --batch 8 --train-batch 8 --out "$A/Tc_gen" --gen-out "$ROOT/B/Dc" > "$A/Tc_gen.out" 2>&1 && say "Dc finished" || say "Dc FAILED"
