#!/bin/bash
# Stage B students of docs/DISTILL_SPEC.md on box 2: FlyFormer-S watch + phone fine-tuned on the teacher's conversations.
#   nohup bash scripts_new/run_distill_b.sh D0 > b_D0.log 2>&1 &      arms E5 (real), E5c, E5-shuf, E5-tf, 3 seeds each
#   nohup bash scripts_new/run_distill_b.sh Dc > b_Dc.log 2>&1 &      arm E4 (real), 3 seeds
# Assembles B/<corpus> once (train.bin, valid_<lang>.bin, read_200.txt), trains, scores the everyday benchmark and has
# the teacher judge the replies. An arm whose starting brains (L-shuf, L-tf) are not on this box is skipped and said so.
# E5c is an arm added on 2026-12-31 after the pilot: like E5 but started from C-real (the chat-tuned brains) instead of
# L-real; it has no shuffled or transformer counterpart. Finished steps are skipped on a rerun. PAR runs at a time
# (default 4); CKPT=1 trades speed for about 5 times less GPU memory when the teacher shares the GPU.
set -u
C=${1:?corpus: D0 or Dc}
ROOT=${ROOT:-/workspace/distill2}; M=${M:-/workspace/multi/runs_duet}; JUDGE=${JUDGE:-sarvamai/sarvam-m}
S=$(cd "$(dirname "$0")" && pwd); DATA=$ROOT/B/$C; RUNS=$ROOT/runs_b; TOK=${TOK:-2.4e8}; PAR=${PAR:-4}
source /venv/main/bin/activate >/dev/null
export HF_HOME=${HF_HOME:-/workspace/.hf_home} FLYMIND_SRC=/workspace/multi/src PYTHONPATH=/workspace/multi/scripts
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 DUET_TF32=1
D="--data-dir /workspace/Flymind/data/male_cns"
HUMAN="it_hiR gf_hiR sv_lat en_daily oa_en it_hiN sv_hi"                 # held-out dialogue no teacher wrote
mkdir -p "$RUNS"; cd "$ROOT"
say() { echo "$(date -u +%m-%dT%H:%M:%S) $*" | tee -a "$ROOT/status_distill2.log"; }
if [ ! -f "$DATA/train.bin" ]; then
  python "$S/teacher_generate.py" assemble --dir "$DATA" --target-bytes 2e8 > "$DATA/assemble.log" 2>&1 || { say "B $C assemble FAILED"; exit 1; }
  for h in $HUMAN; do cp /workspace/chat/data3/valid_$h.bin "$DATA/"; done
  say "B $C assembled: $(tail -1 "$DATA/assemble.log")"
fi
one() {  # name brain wiring init seed
  local out=$RUNS/$1
  [ -f "$4/watch.pt" ] || { say "B $1 skipped: no starting brains in $4"; return; }
  local sw sp                                                           # model options of the starting brains
  sw=$(python -c "import json,sys;print(';'.join(f'{k}={v}' for k,v in (json.load(open(sys.argv[1]))['extra_watch'] or {}).items()))" "$4/result.json")
  sp=$(python -c "import json,sys;print(';'.join(f'{k}={v}' for k,v in (json.load(open(sys.argv[1]))['extra_phone'] or {}).items()))" "$4/result.json")
  if [ ! -f "$out/result.json" ]; then
    python "$S/duet.py" --brain "$2" --wiring "$3" --alpha 1 --seed "$5" --tokens "$TOK" --batch 256 --seq 512 --ckpt "${CKPT:-0}" \
      --lr 5e-4 --lr-tf 5e-4 --save-every 200 --reply-only 1 --init "$4" --out "$out" --data "$DATA" $D \
      --sets hing,hi,en,$(echo $HUMAN | tr ' ' ',') \
      --set-watch "$sw" --set-phone "$sp" \
      > "$out.out" 2>&1 || { say "B $1 train FAILED"; return; }
  fi
  [ -f "$out/everyday.json" ] || python "$S/score_everyday.py" "$out" $D > "$out.everyday.log" 2>&1
  say "B $1: $(grep -E '^(watch|phone) all' "$out.everyday.log" | tr '\n' ' ')"
}
[ -n "${ARMS:-}" ] || if [ "$C" = D0 ]; then ARMS="E5:fly:real:$M/L-real E5c:fly:real:$M/C-real E5-shuf:fly:shuffled:$M/L-shuf E5-tf:tf:real:$M/L-tf"; else ARMS="E4:fly:real:$M/L-real"; fi
n=0
for s in 1 2 3; do for arm in $ARMS; do
  IFS=: read -r name brain wiring init <<< "$arm"
  one "$name-s$s" "$brain" "$wiring" "$init" "$s" &
  n=$((n + 1)); [ $((n % PAR)) = 0 ] && wait
done; done
wait
for r in "$RUNS"/E*; do                                                 # the judge is a model, not a person
  [ -f "$r/replies.jsonl" ] && [ ! -f "$r/replies_judged.json" ] && python "$S/teacher_generate.py" judge --model "$JUDGE" --replies "$r/replies.jsonl" > "$r.judge.log" 2>&1
done
say "B $C finished"
