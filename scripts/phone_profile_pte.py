#!/usr/bin/env python3
"""Per-operator time of one training step of an ExecuTorch .pte (ETDump + Inspector), sorted by total time.

    python scripts/phone_profile_pte.py runs_phone/x.pte VOCAB [SEQ]
"""
import os
import sys
import tempfile
import time
from collections import defaultdict

import torch
from executorch.extension.pybindings.portable_lib import _load_for_executorch

pte, V = sys.argv[1], int(sys.argv[2])
T = int(sys.argv[3]) if len(sys.argv) > 3 else 128
m = _load_for_executorch(pte, enable_etdump=True)
ids, tgt = torch.randint(0, V, (1, T)), torch.randint(0, V, (1, T))
m.run_method("forward", (ids, tgt))                      # warm-up
t = time.time()
m.run_method("forward", (ids, tgt))
print(f"one forward+backward: {time.time() - t:.3f} s")
d = tempfile.mkdtemp()
m.write_etdump_result_to_file(os.path.join(d, "et.etdp"))
from executorch.devtools import Inspector
ins = Inspector(etdump_path=os.path.join(d, "et.etdp"))
tot, cnt = defaultdict(float), defaultdict(int)
for blk in ins.event_blocks:
    for ev in blk.events:
        if ev.perf_data is None or not ev.name or ev.name.startswith("Method") or ev.name == "Execute":
            continue
        tot[ev.name] += ev.perf_data.raw[-1] if ev.perf_data.raw else 0.0
        cnt[ev.name] += 1
allt = sum(tot.values())
print(f"{'op':48s} {'calls':>6s} {'ms':>9s}  share")
for k, v in sorted(tot.items(), key=lambda x: -x[1])[:25]:
    print(f"{k[:48]:48s} {cnt[k]:6d} {v:9.1f}  {100 * v / allt:5.1f}%")
if os.environ.get("PHONE_OP"):
    want = os.environ["PHONE_OP"]
    per = sorted((ev.perf_data.raw[-1] for blk in ins.event_blocks for ev in blk.events
                  if ev.name == want and ev.perf_data is not None and ev.perf_data.raw), reverse=True)
    print(f"{want}: {len(per)} calls; largest (ms): " + ", ".join(f"{x:.1f}" for x in per[:12])
          + f"; top 12 = {100 * sum(per[:12]) / max(sum(per), 1e-9):.0f}% of its time")
