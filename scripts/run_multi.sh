#!/usr/bin/env bash
# Multi-brain / multi-attention screen at watch size (docs/MULTI_SPEC.md), from /workspace/multi on the box.
# Each line of the queue: name arm seed lr "overrides". All runs start together (watch runs need ~5 GB of GPU each).
#   nohup bash scripts/run_multi.sh queue.txt > runs_multi/launcher.log 2>&1 &
cd /workspace/multi || exit 1
source /venv/main/bin/activate >/dev/null
export PYTHONUNBUFFERED=1 FLYMIND_SRC=/workspace/multi/src OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
SIZE=${SIZE:-watch}; TOK=${TOK:-2e7}; BATCH=${BATCH:-32}; R=runs_multi; ST=$R/status.log
mkdir -p $R
echo "[$(date -u)] start $1, size $SIZE, $TOK bytes per run" >> $ST
while IFS='|' read -r name arm seed lr sets; do
  [ -z "$name" ] && continue
  out=$R/$name
  [ -f $out/result.json ] && continue
  ( python scripts/tiny_sweep.py --arm $arm --size $SIZE --seed $seed --lr $lr --tokens $TOK --batch $BATCH --set "$sets" \
      --save ${SAVE:-0} --data ${DATA:-/workspace/tiny/runs_tiny/data} --out $out --data-dir /workspace/Flymind/data/male_cns > $out.log 2>&1
    echo "[$(date -u)] $name exit $?" >> $ST ) &
  sleep 5
done < "$1"
wait
echo "[$(date -u)] done $1" >> $ST
