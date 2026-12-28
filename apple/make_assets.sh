#!/usr/bin/env bash
# Put the exported brains and the byte corpus where the Apple apps bundle them (apple/App/Resources, gitignored),
# and the test fixtures where `swift test` finds them.
#
#   apple/make_assets.sh <apple_dir> <device_dir>
#     <apple_dir>   output of scripts/apple_export.py for watch and phone (on the box: runs_phone/apple)
#     <device_dir>  output of scripts/device_corpus.py: train.bin, valid.bin (on the box: runs_phone/device)
#
# Copy those two folders from the box first, e.g. from the laptop that has the box's ssh key:
#   scp -P <port> -r root@<box>:/workspace/Flymind/runs_phone/apple root@<box>:/workspace/Flymind/runs_phone/device .
# The watch gets the first 4 MB of train.bin (smaller app; 4 MB is ~32k steps of 128 bytes).
set -euo pipefail
A=${1:?apple export dir}; C=${2:?corpus dir}
cd "$(dirname "$0")"
for s in watch phone; do
  out=App/Resources/$s/brain
  mkdir -p "$out"
  for f in json init.bin graph.bin st.bin grads.bin; do cp "$A/$s.$f" "$out/"; done
  cp "$C/valid.bin" "$out/"
  if [ "$s" = watch ]; then head -c 4194304 "$C/train.bin" > "$out/train.bin"; else cp "$C/train.bin" "$out/"; fi
  echo "$s: $(du -sh "$out" | cut -f1) in $out"
done
mkdir -p Tests/FlyBrainCoreTests/Fixtures
for s in tiny watch phone; do
  [ -f "$A/$s.json" ] && cp "$A/$s".{json,init.bin,graph.bin,st.bin,grads.bin} Tests/FlyBrainCoreTests/Fixtures/ && echo "fixtures: $s"
done
