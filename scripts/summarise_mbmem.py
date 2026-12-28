#!/usr/bin/env python3
"""Table of MQAR recall for the mushroom-body grid: mean and range over seeds, per arm and number of pairs.

    python scripts/summarise_mbmem.py runs_mbmem/grid

Pass rule for step 2 (fixed before results): mb or mbfly beats gdn16 (equal update cost), gdn64, mamba2-64 AND rows
(the row-sparse baseline of Sparse State Expansion) on every seed at 64 pairs, by more than the larger seed range.
"""
import glob
import json
import os
import statistics as st
import sys

ARMS = ["gdn16", "gdn64", "gdn256", "mamba2-64", "rows", "mb", "mbfly"]
d = sys.argv[1] if len(sys.argv) > 1 else "runs_mbmem/grid"
res = {}
for f in glob.glob(os.path.join(d, "*.json")):
    r = json.load(open(f))
    arm = os.path.basename(f).rsplit("-kv", 1)[0]
    res.setdefault((arm, r["kv"]), {})[r["seed"]] = r
kvs = sorted({kv for _, kv in res})
print("| arm | rows touched / state rows | params | " + " | ".join(f"{kv} pairs: mean (range), seeds" for kv in kvs) + " |")
print("|---|---|---|" + "---|" * len(kvs))
for arm in ARMS:
    cells, meta = [], None
    for kv in kvs:
        rs = res.get((arm, kv), {})
        if not rs:
            cells.append("-")
            continue
        meta = next(iter(rs.values()))
        acc = [r["final_acc"] for r in rs.values()]
        cells.append(f"{100 * st.mean(acc):.1f}% ({100 * (max(acc) - min(acc)):.1f}), {len(acc)}")
    if meta:
        print(f"| {arm} | {meta['rows_touched']} / {meta['state_rows']} | {meta['params']:,} | " + " | ".join(cells) + " |")
if 64 in kvs:
    base = ["gdn16", "gdn64", "mamba2-64", "rows"]
    for cand in ("mb", "mbfly"):
        c = res.get((cand, 64), {})
        if len(c) < 3 or any(len(res.get((b, 64), {})) < 3 for b in base):
            continue
        ok, worst = True, None
        for b in base:
            bb = res[(b, 64)]
            wins = all(c[s]["final_acc"] > bb[s]["final_acc"] for s in c if s in bb)
            gap = st.mean(r["final_acc"] for r in c.values()) - st.mean(r["final_acc"] for r in bb.values())
            rng = max(max(r["final_acc"] for r in x.values()) - min(r["final_acc"] for r in x.values()) for x in (c, bb))
            ok &= wins and gap > rng
            worst = (b, gap, rng) if worst is None or gap - rng < worst[1] - worst[2] else worst
        print(f"\n{cand} at 64 pairs: {'PASS' if ok else 'FAIL'} (tightest: vs {worst[0]}, gap {100 * worst[1]:+.1f} points, "
              f"seed range {100 * worst[2]:.1f})")
