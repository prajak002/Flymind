#!/usr/bin/env bash
# Put the exported programs and the byte corpus where the Android apps pick them up (gitignored).
# Run in the repo root next to runs_phone/device (box) or after copying that folder here.
set -e
D=${1:-runs_phone/device}
mkdir -p android/assets/watch android/assets/phone android/assets/common
cp $D/watch.pte $D/watch.json android/assets/watch/
cp $D/phone.pte $D/phone.json android/assets/phone/
cp $D/train.bin $D/valid.bin $D/corpus.json android/assets/common/
python3 - "$D" <<'PY'
import json, sys
for s in ("watch", "phone"):
    m = json.load(open(f"{sys.argv[1]}/{s}.json"))
    assert m.get("check", {}).get("passed"), f"{s}.json: the program has not passed device_export.py --check"
    print(s, "ok:", m["params"], "params,", m["exported_with"])
PY
ls -la android/assets/*
