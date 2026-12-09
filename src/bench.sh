#!/usr/bin/env bash
# bench.sh - FlyMind four-week plan runner (see FlyMind_Plan.docx). Six fly-brain architectures, all on the
# 166,700-neuron male fly brain: state, attn, spiking, ff, moe (ff expert brains), attnff (attention + ff neurons).
#
#   bash bench.sh smoke                  # week 1: 50k-token speed test of every short preset
#   bash bench.sh baselines              # non-fly controls: s-transformer, s-gru
#   bash bench.sh k1                     # 1 brain:   ff, attnff, spiking, state, attn   (50M tokens each)
#   bash bench.sh k10 [neurons...]       # 10 brains: default ff attnff spiking state attn (10M tokens each)
#   bash bench.sh k50 [neurons...]       # 50 brains: default ff attnff spiking state attn (1M tokens each)
#   bash bench.sh moe [1 10 50]          # fly-brain MoE (ff experts): 1 / 10 / 50 expert brains per layer, 50M tokens
#   bash bench.sh controls state ff      # shuffled wiring + second seed, 1 brain, for the named neuron types
#   bash bench.sh moe-controls 10        # shuffled wiring + second seed for s-moe-10
#   bash bench.sh xl-check [neurons...]  # one H100: memory + speed test of the XL colonies (20k tokens each)
#   bash bench.sh run s-attn-10 [flags]  # any single short preset
#   GPUS=8 bash bench.sh long-baselines  # week 4: l-transformer, l-gru
#   GPUS=8 bash bench.sh long l-ff-50    # week 4: the winner's full pipeline (also xl-state-50 = the 1.5B model)
#   python bench_report.py runs_bench/*/
#
# MIMIC (clinical notes + ICD-10 codes) is used only with MIMIC=1, which confirms PhysioNet data-use rights.
set -euo pipefail
PHASE=${1:-k1}; shift || true
OUT=${OUT:-runs_bench}; GPUS=${GPUS:-8}
if [[ "${MIMIC:-0}" == "1" ]]; then DATA="--mimic-dua-ack"
else DATA="--mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264"; fi
COMMON="--data-dir data/male_cns --work runs/bench_cache $DATA"
mkdir -p "$OUT"
short () {   # short <run name> <preset> [flags]: pretrain with probes, then held-out evaluation, on one GPU
  local name=$1 preset=$2; shift 2
  echo "===== $name ($preset) $*"
  python flymind.py pretrain --preset "$preset" --out "$OUT/$name" $COMMON "$@" 2>&1 | tee -a "$OUT/$name.log"
  python flymind.py eval     --preset "$preset" --out "$OUT/$name" $COMMON "$@" 2>&1 | tee -a "$OUT/$name.log"
}
long () {    # long <preset> [flags]: full pipeline on $GPUS GPUs
  local preset=$1; shift
  torchrun --nproc_per_node "$GPUS" flymind.py all --preset "$preset" --out "runs_long/$preset" $COMMON "$@" \
    2>&1 | tee -a "runs_long_$preset.log"
}
NEURONS_DEFAULT="ff attnff spiking state attn"
case "$PHASE" in
  smoke)
    for p in s-transformer s-gru; do short "smoke_$p" "$p" --pretrain-tokens 5e4 --milestones 5e4 --probe off --log-every 2; done
    for K in 1 10 50; do for n in $NEURONS_DEFAULT moe; do
      short "smoke_s-$n-$K" "s-$n-$K" --pretrain-tokens 5e4 --milestones 5e4 --probe off --log-every 2; done; done ;;
  baselines) short transformer s-transformer; short gru s-gru ;;
  k1|k10|k50)
    K=${PHASE#k}; for n in ${@:-$NEURONS_DEFAULT}; do short "$n-$K" "s-$n-$K"; done ;;
  moe)
    for E in ${@:-1 10 50}; do short "moe-$E" "s-moe-$E"; done ;;
  moe-controls)
    for E in ${@:-10}; do short "moe-${E}_shuffled" "s-moe-$E" --wiring shuffled; short "moe-${E}_seed2" "s-moe-$E" --seed 2; done ;;
  controls)
    for n in "$@"; do short "$n-1_shuffled" "s-$n-1" --wiring shuffled; short "$n-1_seed2" "s-$n-1" --seed 2; done ;;
  xl-check)
    for n in ${@:-$NEURONS_DEFAULT moe}; do for K in 10 50; do
      echo "===== xl check: xl-$n-$K (pretraining only: memory + speed)"
      python flymind.py pretrain --preset "xl-$n-$K" --out "$OUT/xlcheck_$n-$K" $COMMON --pretrain-tokens 2e4 \
        --milestones 2e4 --probe off --log-every 1 2>&1 | tee -a "$OUT/xlcheck_$n-$K.log" \
        || echo "!! xl-$n-$K failed (likely GPU memory): retry with --batch 2 or --batch 1"
    done; done ;;
  run) short "${1:?preset}" "$@" ;;
  long-baselines) long l-transformer; long l-gru ;;
  long) long "${1:?give the winning long preset, e.g. l-ff-50}" "${@:2}" ;;
  *) echo "usage: see the header of bench.sh"; exit 1 ;;
esac
[[ "$PHASE" == long* ]] || python bench_report.py "$OUT"/*/ || true
