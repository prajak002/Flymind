#!/usr/bin/env bash
# Tiny-model sweep (docs/TINY_SPEC.md), one size after the other (watch, then phone).
# Per size: phase 1, lr tuning on seed 0; phase 2, seeds 1-5 at each arm's best lr.
# Workers share a queue (claim dirs). A run starts only when the GPU has its memory need + HEADROOM GiB free, so the
# sweep cannot push the other batches on the box into CUDA out-of-memory.
#   nohup bash scripts/run_tiny.sh > runs_tiny/launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate >/dev/null
export FLYMIND_SRC="$PWD/src" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TOKENS=${TOKENS:-2e7}; R=runs_tiny; ST=$R/status.log; HEADROOM=${HEADROOM:-15}
declare -A LANES=([watch]=${LANES_WATCH:-3} [phone]=${LANES_PHONE:-2})
declare -A NEED=([watch]=6 [phone]=21)          # GiB per run (measured 4.4 and 18.6 at batch 32, + margin)
mkdir -p $R

free_gib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }

wait_memory() {   # $1 GiB; a lock so two workers do not both see the same free memory
  while true; do
    exec 9>$R/.memlock; flock 9
    if [ "$(free_gib)" -ge $(( $1 + HEADROOM )) ]; then return 0; fi
    flock -u 9; sleep 60
  done
}

run_queue() {   # queue file: lines "arm size seed lr"
  local q=$1 w=$2
  while read -r arm size seed lr; do
    local out=$R/$arm-$size-s$seed-lr$lr
    [ -f "$out/result.json" ] && continue
    mkdir "$out.claim" 2>/dev/null || continue
    wait_memory "${NEED[$size]}"
    echo "[$(date)] start $arm $size s$seed lr$lr (worker $w, $(free_gib) GiB free)" >> $ST
    python scripts/tiny_sweep.py --arm "$arm" --size "$size" --seed "$seed" --lr "$lr" --tokens "$TOKENS" \
      --data $R/data --out "$out" --data-dir data/male_cns > "$out.log" 2>&1 &
    local pid=$!
    sleep 90; flock -u 9                       # hold the lock until the run has taken its memory
    wait $pid; local rc=$?
    echo "[$(date)] done $arm $size s$seed lr$lr exit $rc" >> $ST
    [ $rc -ne 0 ] && rmdir "$out.claim"         # failed (e.g. OOM): free the claim so a rerun can take it
  done < "$q"
}

lanes() { for w in $(seq 1 "$2"); do run_queue "$1" "$w" & sleep 5; done; wait; }

for size in watch phone; do
  : > $R/queue_tune_$size
  for arm in real shuffled rewired tf; do for lr in 1e-3 3e-3 1e-2; do echo "$arm $size 0 $lr" >> $R/queue_tune_$size; done; done
  for pass in 1 2; do                          # pass 2 reruns anything that failed in pass 1
    echo "[$(date)] $size phase 1 (tuning) pass $pass" >> $ST
    lanes $R/queue_tune_$size "${LANES[$size]}"
  done
  SIZE=$size python - <<'EOF' > $R/queue_test_$size
import glob, json, os
size = os.environ["SIZE"]
p = "runs_tiny/best_lr.json"
best = json.load(open(p)) if os.path.exists(p) else {}
for arm in ("real", "shuffled", "rewired", "tf"):
    rs = [json.load(open(f)) for f in glob.glob(f"runs_tiny/{arm}-{size}-s0-lr*/result.json")]
    if len(rs) == 3:
        r = min(rs, key=lambda r: r["valid_bpb"])
        best[f"{arm}-{size}"] = [r["lr"], r["valid_bpb"], {f'{x["lr"]:g}': x["valid_bpb"] for x in rs}]
json.dump(best, open(p, "w"), indent=1)
for seed in range(1, 6):
    for arm in ("real", "shuffled", "rewired", "tf"):
        if f"{arm}-{size}" in best:
            print(arm, size, seed, f'{best[f"{arm}-{size}"][0]:g}')
EOF
  echo "[$(date)] $size phase 2 (test), $(wc -l < $R/queue_test_$size) runs" >> $ST
  for pass in 1 2; do lanes $R/queue_test_$size "${LANES[$size]}"; done
  echo "[$(date)] $size done" >> $ST
done
echo "[$(date)] ALL DONE" >> $ST
