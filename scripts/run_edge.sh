#!/usr/bin/env bash
# Gate 2, FlyMind Edge (docs/EDGE_SPEC.md): gru, ssm, fly, fly-dense, fly-nomem at watch (1M) and phone (5M) size.
#   phase 1  lr {1e-3, 3e-3, 1e-2} per arm and size, seed 0, 1e8 bytes
#   phase 2  seeds 1-5 at each arm's best lr
#   phase 3  MQAR, 3 seeds per arm and size, at the tuned lr
# Run on the box from /workspace/edge (own src copy, runs_tiny -> the tiny sweep's byte corpus):
#   nohup bash scripts/run_edge.sh > runs_edge/launcher.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate >/dev/null
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=runs_edge; ST=$R/status.log; mkdir -p $R
LANES=${LANES:-10}; NEED=${NEED:-6}; HEADROOM=${HEADROOM:-12}
ARMS="gru ssm fly fly-dense fly-nomem"; SIZES_="watch phone"

free_gib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }

one() {   # one <task> <arm> <size> <seed> <lr>
  local task=$1 arm=$2 size=$3 seed=$4 lr=$5
  local out=$R/$arm-$size-s$seed-lr$lr
  [ "$task" = mqar ] && out=$R/mqar/$arm-$size-s$seed-lr$lr
  [ -f $out/result.json ] && return 0
  mkdir -p "$(dirname $out)"
  mkdir $out.claim 2>/dev/null || return 0
  while true; do
    exec 9>$R/.memlock; flock 9
    [ "$(free_gib)" -ge $((NEED + HEADROOM)) ] && break
    flock -u 9; sleep 60
  done
  echo "[$(date)] start $task $arm $size s$seed lr$lr ($(free_gib) GiB free)" >> $ST
  python src/flyedge.py --task $task --arm $arm --size $size --seed $seed --lr $lr --out $out > $out.log 2>&1 &
  local pid=$!; sleep 60; flock -u 9
  wait $pid; local rc=$?
  echo "[$(date)] done $task $arm $size s$seed lr$lr exit $rc" >> $ST
  [ $rc -ne 0 ] && rmdir $out.claim
}

run_jobs() {   # lines "task arm size seed lr" on stdin; LANES at a time; pass 2 reruns failures
  local list; list=$(cat)
  for pass in 1 2; do
    while read -r j; do
      [ -z "$j" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge $LANES ]; do sleep 20; done
      one $j &
      sleep 5
    done <<< "$list"
    wait
  done
}

best() {   # best <arm> <size>: lr with the lowest held-out bits/byte on seed 0
  python - "$1" "$2" <<'EOF'
import glob, json, sys
arm, size = sys.argv[1], sys.argv[2]
rs = [json.load(open(f)) for f in glob.glob(f"runs_edge/{arm}-{size}-s0-lr*/result.json")]
print(min(rs, key=lambda r: r["valid_bpb"])["lr"] if rs else "")
EOF
}

echo "[$(date)] edge start: arms $ARMS, sizes $SIZES_, LANES $LANES" >> $ST
for size in $SIZES_; do for arm in $ARMS; do for lr in 1e-3 3e-3 1e-2; do echo "lm $arm $size 0 $lr"; done; done; done | run_jobs
: > $R/best_lr.txt
for size in $SIZES_; do for arm in $ARMS; do echo "$arm $size $(best $arm $size)" >> $R/best_lr.txt; done; done
echo "[$(date)] phase 1 done: $(tr '\n' ';' < $R/best_lr.txt)" >> $ST
while read -r arm size lr; do [ -n "$lr" ] && for s in 1 2 3 4 5; do echo "lm $arm $size $s $lr"; done; done < $R/best_lr.txt | run_jobs
echo "[$(date)] phase 2 done" >> $ST
while read -r arm size lr; do [ -n "$lr" ] && for s in 1 2 3; do echo "mqar $arm $size $s $lr"; done; done < $R/best_lr.txt | run_jobs
echo "[$(date)] EDGE TRAINING DONE (phase 3 MQAR finished)" >> $ST
