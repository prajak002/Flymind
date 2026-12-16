#!/usr/bin/env bash
# Rerun, from scratch, the 12 Track A runs the full disk stopped on 2026-12-15 22:23 UTC, with the code they used:
#   FlyFormer-S (src/flymind_slice.py): strict (--fs-io strict), lean (--mlp-mult 2.65)      seeds 1234, 2, 3
#   FlyMind-5   (src/flymind.py on the box): fixed (--f5-gates fixed), nopred (--f5-pred 0)  seeds 1234, 2, 3
# Same flags as scripts/run_flyslice_10m.sh and scripts/run_f5_ablations.sh. Six lanes in parallel on one GPU.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
LOG=status_rerun.log
BASE="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250 --amp bf16 --tokenizer smol49k --save-every 1000 --snapshot-every 0"
one () {  # one <code> <preset> <out> <name> <cache> <extra>
  local code=$1 preset=$2 out=$3 name=$4 C="$BASE --work runs/$5 $6"
  rm -rf "$out/$name" "$out/$name.log"
  echo "[$(date)] start $out/$name" >> $LOG
  python $code pretrain --preset $preset --out $out/$name $C >> $out/$name.log 2>&1
  local rc=$?
  python $code eval --preset $preset --out $out/$name $C >> $out/$name.log 2>&1
  echo "[$(date)] done $out/$name pretrain exit $rc eval exit $?" >> $LOG
}
fs () { one src/flymind_slice.py s-flyslice runs_fs "$1" "fs_cache_$1" "$2"; }
f5 () { one src/flymind.py s-flymind5 runs_f5 "$1" "f5_cache_$1" "$2"; }
for s in 1234 2 3; do
  ( fs strict-s$s "--seed $s --fs-io strict"; fs lean-s$s "--seed $s --mlp-mult 2.65" ) &
  ( f5 fixed-s$s "--seed $s --f5-gates fixed"; f5 nopred-s$s "--seed $s --f5-pred 0" ) &
done
wait
echo "[$(date)] RERUN DONE" >> $LOG
