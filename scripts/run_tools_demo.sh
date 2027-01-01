#!/bin/bash
# First tool-calling brains: E5c-s1 (chat-tuned on D0) fine-tuned on a mix of D0 and the tool chats made so far (T0a).
cd /workspace/distill2; source /venv/main/bin/activate >/dev/null
export FLYMIND_SRC=/workspace/multi/src PYTHONPATH=/workspace/multi/scripts OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 DUET_TF32=1
S=scripts_new; D="--data-dir /workspace/Flymind/data/male_cns"; I=runs_b/E5c-s1; O=runs_b/${NAME:-G1-s1}
say() { echo "$(date -u +%m-%dT%H:%M:%S) $*" | tee -a status_distill2.log; }
python $S/tool_chats.py assemble --dir B/T0a > B/T0a/assemble.log 2>&1 || { say "G1 assemble FAILED"; exit 1; }
python $S/tool_chats.py mix --parts B/T0a/train.bin=${SHARE:-.3},B/D0/train.bin=$(python -c "print(1-${SHARE:-.3})") --out B/T0mix > B/T0mix/mix.log 2>&1 || { say "G1 mix FAILED"; exit 1; }
cp B/T0a/valid_tools.bin B/D0/valid_hing.bin B/D0/valid_hi.bin B/D0/valid_en.bin B/T0mix/
sw=$(python -c "import json,sys;print(';'.join(f'{k}={v}' for k,v in (json.load(open(sys.argv[1]))['extra_watch'] or {}).items()))" $I/result.json)
sp=$(python -c "import json,sys;print(';'.join(f'{k}={v}' for k,v in (json.load(open(sys.argv[1]))['extra_phone'] or {}).items()))" $I/result.json)
say "G1 start: $(cat B/T0mix/mix.log | cut -c1-200)"
python $S/duet.py --brain fly --wiring real --alpha 1 --seed 1 --tokens ${TOK:-4e7} --batch 256 --seq 512 --ckpt ${CKPT:-0} \
  --lr 5e-4 --save-every 100 --reply-only 2 --init $I --out $O --data B/T0mix $D --sets tools,hing,hi,en \
  --set-watch "$sw" --set-phone "$sp" > $O.out 2>&1 || { say "G1 train FAILED"; exit 1; }
python $S/tool_demo.py $O --eval B/T0a/eval_tools.jsonl --n 600 $D > $O.demo.log 2>&1 || { say "G1 demo FAILED"; exit 1; }
say "G1 done: $(grep -E '^score' $O.demo.log | tr '\n' ' ' | cut -c1-400)"
