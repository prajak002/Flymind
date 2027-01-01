#!/usr/bin/env python3
"""Stage A table (docs/DISTILL_SPEC.md): reply bits/byte of every compressed teacher, and the rule that picks Tc.

Rule, fixed in the spec: Tc is the A-task model with the smallest keep ratio whose mean reply bits/byte is within 5% of
the uncompressed teacher T0; if none is, stage B uses the 75% model, labelled as outside the rule.
    python scripts/score_distill_a.py /workspace/distill/A
"""
import glob
import json
import os
import sys

A = sys.argv[1]
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(A, "*", "result.json")))]
t0 = next((r for r in rows if r["variant"] == "T0"), None)
if t0 is None:
    sys.exit("no T0 result in " + A)
base = t0["mean_reply_bpb"]
print("| variant | keep | draw | parameters | hi | hing | en | mean | vs T0 | generated tokens/s |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: (-r["keep"], r["variant"], r.get("draw", 0))):
    print(f"| {r['variant']} | {r['keep']} | {r.get('draw', 0) or ''} | {r['params']:,} | {r['hi']['reply_bpb']:.4f} | "
          f"{r['hing']['reply_bpb']:.4f} | {r['en']['reply_bpb']:.4f} | {r['mean_reply_bpb']:.4f} | "
          f"{100 * (r['mean_reply_bpb'] / base - 1):+.1f}% | {r['generate_tokens_per_s']:.0f} |")
print("\nOne run per variant except A-rand (3 draws). Reply bits/byte on 500 held-out conversations per task.")
for keep in sorted({r["keep"] for r in rows if r["keep"] < 1}, reverse=True):
    at = {r["variant"]: r for r in rows if r["keep"] == keep and r["variant"] != "A-rand"}
    rand = [r["mean_reply_bpb"] for r in rows if r["keep"] == keep and r["variant"] == "A-rand"]
    if "A-task" in at and rand:
        print(f"keep {keep}: A-task {at['A-task']['mean_reply_bpb']:.4f}; random {min(rand):.4f} to {max(rand):.4f} "
              f"({len(rand)} draws); magnitude {at.get('A-mag', {}).get('mean_reply_bpb', float('nan')):.4f}")
ok = sorted((r for r in rows if r["variant"] == "A-task" and r["mean_reply_bpb"] <= 1.05 * base), key=lambda r: r["keep"])
if ok:
    print(f"\nTc by the rule: A-task at keep {ok[0]['keep']} ({100 * (ok[0]['mean_reply_bpb'] / base - 1):+.1f}% against T0).")
else:
    print("\nNo A-task model is within 5% of T0. By the spec, stage B uses the 75% model, labelled as outside the rule.")
