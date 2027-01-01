#!/bin/bash
# Corpus T0 (tool-calling chats, scripts/tool_chats.py) first, then M0 carries on where it stopped.
cd /workspace/distill2; export HF_HOME=/dev/shm/hf TMPDIR=/dev/shm/tmp PYTHONUNBUFFERED=1
PY=/workspace/venv-vllm/bin/python; S=scripts_new
say() { echo "$(date -u +%m-%dT%H:%M:%S) $*" | tee -a status_distill2.log; }
say "T0 start"
$PY $S/tool_chats.py generate --engine vllm --gpu-share 0.6 --chats 150000 --out B/T0 > t0.log 2>&1 || say "T0 train FAILED"
$PY $S/tool_chats.py generate --engine vllm --gpu-share 0.6 --chats 3000 --holdout 1 --out B/T0 >> t0.log 2>&1 || say "T0 holdout FAILED"
$PY $S/tool_chats.py assemble --dir B/T0 > B/T0/assemble.log 2>&1 && say "T0 finished: $(tail -1 B/T0/assemble.log)" || say "T0 assemble FAILED"
WAIT=0 SHARE=0.6 BATCH=2048 ENGINE=vllm PY=$PY HING=1e8 HI=6e7 CHUNKS=10 bash $S/run_agents_m0.sh > m0.log 2>&1
