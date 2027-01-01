#!/bin/bash
# Corpus M0 (scripts/teacher_agents.py): multi-agent Hinglish and Hindi chats written by the teacher, on box 2.
#   nohup bash scripts_new/run_agents_m0.sh > m0.log 2>&1 &
# The GPU is shared. It waits until the stage B students on D0 are done and the A2 job has chosen Tc (its scoring and
# its five pruning variants, which need the memory, are over), and until NEED MiB of GPU memory are free; the
# generator is capped at SHARE of the GPU so that it fails itself instead of the job beside it. Resumable.
set -u
export HF_HOME=${HF_HOME:-/workspace/.hf_home} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
ROOT=${ROOT:-/workspace/distill2}; PY=${PY:-/venv/main/bin/python}; MODEL=${MODEL:-sarvamai/sarvam-m}
S=$(cd "$(dirname "$0")" && pwd); OUT=$ROOT/B/M0; NEED=${NEED:-64000}; SHARE=${SHARE:-0.44}
HING=${HING:-4e7}; HI=${HI:-2.5e7}; BATCH=${BATCH:-256}; ENGINE=${ENGINE:-hf}; CHUNKS=${CHUNKS:-10}
cd "$ROOT"
say() { echo "$(date -u +%m-%dT%H:%M:%S) $*" | tee -a "$ROOT/status_distill2.log"; }
free() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' '{print $1 - $2}'; }
if [ "${WAIT:-1}" = 1 ]; then
  until grep -q "B D0 finished" status_distill2.log && grep -q -E "A2 Tc:|Dc finished|Dc FAILED|A2 .*failed" status_distill2.log; do sleep 120; done
  until [ "$(free)" -ge "$NEED" ]; do sleep 120; done
fi
$PY "$S/teacher_agents.py" selftest > /dev/null || { say "M0 selftest failed"; exit 1; }
say "M0 start"
for k in $(seq 1 "$CHUNKS"); do                                    # both languages grow together: stop any time
  for L in hing hi; do
    B=$HING; [ $L = hi ] && B=$HI
    T=$($PY -c "print(float('$B') * $k / $CHUNKS)")
    $PY "$S/teacher_agents.py" generate --model "$MODEL" --lang $L --bytes "$T" --out "$OUT" --gpu-share "$SHARE" --batch "$BATCH" --hf-batch "$BATCH" --engine "$ENGINE" || { say "M0 $L FAILED"; exit 1; }
    say "M0 $L $k/$CHUNKS: $($PY -c "import json,sys;s=json.load(open(sys.argv[1]));print(s['kept'],'chats,',round(s['bytes']/1e6,1),'MB, kept',round(100*s['kept']/s['seeds'],1),'% of seeds,',round(s['bytes']/s['seconds']*3600/1e6,2),'MB/h')" "$OUT/$L.json")"
  done
done
$PY "$S/teacher_generate.py" assemble --dir "$OUT" --mix hing=.6,hi=.4 --target-bytes 1e9 > "$OUT/assemble.log" 2>&1 || { say "M0 assemble FAILED"; exit 1; }
say "M0 finished: $(tail -1 "$OUT/assemble.log")"
