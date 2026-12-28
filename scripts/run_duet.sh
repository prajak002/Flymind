#!/usr/bin/env bash
# FlyBrain Duet batch (docs/DUET_SPEC.md): 9 runs in parallel on one GPU, from /workspace/duet.
cd /workspace/duet || exit 1
source /venv/main/bin/activate >/dev/null
export PYTHONUNBUFFERED=1 FLYMIND_SRC=/workspace/devbrain/src OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
TOK=${TOK:-2e8}
ST=runs_duet/status.log
go() {   # name brain wiring alpha seed
  local out=runs_duet/$1
  [ -f $out/result.json ] && { echo "[$(date -u)] $1 already done" >> $ST; return; }
  python scripts/duet.py --brain $2 --wiring $3 --alpha $4 --seed $5 --tokens $TOK --batch 48 --out $out \
    --data runs_duet/data --data-dir /workspace/Flymind/data/male_cns > $out.log 2>&1
  echo "[$(date -u)] $1 exit $?" >> $ST
}
echo "[$(date -u)] duet batch start, $TOK bytes per run" >> $ST
for s in 1 2; do
  go fly-duet-s$s fly real 1 $s &
  go fly-solo-s$s fly real 0 $s &
  go tf-duet-s$s tf real 1 $s &
  go tf-solo-s$s tf real 0 $s &
done
go shuf-duet-s1 fly shuffled 1 1 &
wait
echo "[$(date -u)] duet batch done" >> $ST
