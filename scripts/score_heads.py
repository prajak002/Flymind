#!/usr/bin/env python3
"""Score the head-wiring fine-tunes against docs/HEADS_SPEC.md.
    python scripts/score_heads.py [runs_heads] [runs_health/tasks]
runs_health/tasks holds the full-wiring fine-tunes of the healthcare batch (<arm>-s<seed>-t<task seed>).
"""
import glob
import json
import os
import re
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "runs_heads"
FULL = sys.argv[2] if len(sys.argv) > 2 else "/workspace/health/runs_health/tasks"
SEEDS, TSEEDS = ("1234", "2", "3"), ("0", "1", "2")
METRIC = {"icd": ("icd", "micro_f1"), "specialty": ("specialty", "accuracy"), "sentiment": ("sentiment", "accuracy")}

res = {}   # (arm, wiring, seed, tseed) -> metrics
for f in glob.glob(os.path.join(R, "*-t*", "metrics.json")):
    m = re.match(r"(fs[rs])-s(\d+)-(\w+)-t(\d)$", os.path.basename(os.path.dirname(f)))
    if m:
        res[(m[1], m[3], m[2], m[4])] = json.load(open(f))
for f in glob.glob(os.path.join(FULL, "*-t*", "metrics.json")):
    m = re.match(r"(fs[rs]|tf)-s(\d+)-t(\d)$", os.path.basename(os.path.dirname(f)))
    if m:
        res[(m[1], "full", m[2], m[3])] = json.load(open(f))

mean = lambda v: sum(v) / len(v)


def per_seed(arm, w, task):
    """Mean over task seeds for each backbone seed (only complete seeds)."""
    out = {}
    for s in SEEDS:
        v = [res[(arm, w, s, t)][METRIC[task][0]][METRIC[task][1]] for t in TSEEDS if (arm, w, s, t) in res]
        if len(v) == len(TSEEDS):
            out[s] = mean(v)
    return out


for task in METRIC:
    print(f"\n## {task} ({METRIC[task][1]}; mean over 3 task seeds per backbone seed)\n")
    print("| backbone | wiring | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean | range |")
    print("|---|---|" + "---|" * (len(SEEDS) + 2))
    for arm in ("fsr", "fss", "tf"):
        for w in ("full", "desc", "bio", "rand", "learned"):
            p = per_seed(arm, w, task)
            if p:
                v = list(p.values())
                print(f"| {arm} | {w} | " + " | ".join(f"{p[s]:.4f}" if s in p else "-" for s in SEEDS)
                      + f" | {mean(v):.4f} | {max(v) - min(v):.4f} |")
    for arm in ("fsr", "fss"):
        b, r = per_seed(arm, "bio", task), per_seed(arm, "rand", task)
        common = [s for s in SEEDS if s in b and s in r]
        if not common:
            continue
        wins = sum(b[s] > r[s] for s in common)
        gap = mean([b[s] for s in common]) - mean([r[s] for s in common])
        rngs = [max(x[s] for s in common) - min(x[s] for s in common) for x in (b, r)] if len(common) > 1 else [float("nan")]
        full = len(common) == len(SEEDS)
        ok = full and wins == len(SEEDS) and gap > max(rngs)
        print(f"{arm}: bio vs rand, bio higher on {wins} of {len(common)} backbone seeds, mean gap {gap:+.4f}, "
              f"larger range {max(rngs):.4f} -> " + ("PASS" if ok else "FAIL" if full else "interim"))

print("\n## learned gates (final weight per subcircuit, mean over fine-tunes; 1 = uniform)\n")
for task in METRIC:
    gs = [m["head_wiring"][task]["gate"] for k, m in res.items() if k[1] == "learned" and "head_wiring" in m]
    if gs:
        top = [max(g, key=g.get) for g in gs]
        avg = {c: mean([g[c] for g in gs]) for c in gs[0]}
        print(f"{task} ({len(gs)} fine-tunes): " + ", ".join(f"{c} {v:.2f}" for c, v in sorted(avg.items(), key=lambda x: -x[1]))
              + f"; top subcircuit: " + (f"{top[0]} in all" if len(set(top)) == 1 else f"varies {sorted(set(top))}"))
