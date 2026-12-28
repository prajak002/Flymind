#!/usr/bin/env bash
# Head-wiring fine-tunes (docs/HEADS_SPEC.md) on the healthcare FlyFormer-S backbones, started as each backbone
# finishes pretraining (its eval.json appears). Real backbones: desc, bio, rand, learned; shuffled: bio, rand.
# Task seeds 0, 1, 2. PAR fine-tunes at a time.
#   nohup bash scripts/run_heads.sh > runs_heads/launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate >/dev/null
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H=${H:-/workspace/health/runs_health}; OUT=runs_heads; ST=$OUT/status.log; PAR=${PAR:-3}
mkdir -p $OUT

jobs=()
for s in 1234 2 3; do
  for w in bio rand desc learned; do for t in 0 1 2; do jobs+=("fsr-s$s $w $t"); done; done
  for w in bio rand; do for t in 0 1 2; do jobs+=("fss-s$s $w $t"); done; done
done
echo "[$(date)] head wiring: ${#jobs[@]} fine-tunes, waiting for backbones in $H" >> $ST

one() {   # one <backbone> <wiring> <task seed>
  local bb=$1 w=$2 t=$3 out=$OUT/$1-$2-t$3
  [ -f $out/metrics.json ] && return 0
  mkdir $out.claim 2>/dev/null || return 0
  echo "[$(date)] start $bb $w t$t" >> $ST
  python src/flytasks.py train --ckpt $H/$bb/pretrain/final.pt --out $out --head-wiring $w --seed $t \
    --data-dir data/male_cns > $out.log 2>&1
  local rc=$?
  echo "[$(date)] done $bb $w t$t exit $rc" >> $ST
  [ $rc -ne 0 ] && rmdir $out.claim
}

worker() {
  while true; do
    local left=0
    for j in "${jobs[@]}"; do
      set -- $j
      [ -f $OUT/$1-$2-t$3/metrics.json ] && continue
      left=$((left + 1))
      [ -f $H/$1/eval.json ] && [ -f $H/$1/pretrain/final.pt ] && one $1 $2 $3
    done
    [ $left -eq 0 ] && break
    if [ -f $H/../runs_health_gaveup ]; then break; fi
    sleep 300
  done
}
for p in $(seq 1 $PAR); do worker & sleep 30; done
wait
echo "[$(date)] HEADS DONE" >> $ST
