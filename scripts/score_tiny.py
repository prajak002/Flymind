#!/usr/bin/env python3
"""Score the tiny-model sweep against the pass rule in docs/TINY_SPEC.md (seeds 1-5 at each arm's tuned lr).
    python scripts/score_tiny.py [runs_tiny]
"""
import glob
import json
import os
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "runs_tiny"
ARMS = ("real", "shuffled", "rewired", "tf")
SEEDS = (1, 2, 3, 4, 5)
best = json.load(open(os.path.join(R, "best_lr.json"))) if os.path.exists(os.path.join(R, "best_lr.json")) else {}
res = {}
for f in glob.glob(os.path.join(R, "*-s*-lr*", "result.json")):
    r = json.load(open(f))
    if r["seed"] in SEEDS and f"{r['arm']}-{r['size']}" in best and abs(r["lr"] - best[f"{r['arm']}-{r['size']}"][0]) < 1e-12:
        res[(r["arm"], r["size"], r["seed"])] = r["valid_bpb"]

rng = lambda v: max(v) - min(v)
mean = lambda v: sum(v) / len(v)
for size in ("watch", "phone"):
    print(f"\n## {size}  (held-out bits/byte, lower is better; tuned lr: "
          + ", ".join(f"{a} {best.get(f'{a}-{size}', ['?'])[0]}" for a in ARMS) + ")\n")
    print("| arm | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean | range |")
    print("|---|" + "---|" * (len(SEEDS) + 2))
    for a in ARMS:
        v = [res.get((a, size, s)) for s in SEEDS]
        have = [x for x in v if x is not None]
        print(f"| {a} | " + " | ".join("-" if x is None else f"{x:.4f}" for x in v)
              + (f" | {mean(have):.4f} | {rng(have):.4f} |" if have else " | - | - |"))
    full = all((a, size, s) in res for a in ARMS for s in SEEDS)
    if not full:
        n = sum((a, size, s) in res for a in ARMS for s in SEEDS)
        print(f"\nINTERIM: {n} of {len(ARMS) * len(SEEDS)} runs; no verdict until all are in.")
    paired = [s for s in SEEDS if all((a, size, s) in res for a in ("real", "shuffled", "rewired"))]
    if not paired:
        continue
    R_ = [res[("real", size, s)] for s in paired]
    gaps = {}
    for c in ("shuffled", "rewired"):
        C = [res[(c, size, s)] for s in paired]
        wins = sum(r < x for r, x in zip(R_, C))
        gaps[c] = (mean(C) - mean(R_), wins, max(rng(R_), rng(C)) if len(paired) > 1 else float("nan"))
        print(f"real vs {c}: real lower on {wins} of {len(paired)} seeds; mean gap {gaps[c][0]:+.4f} "
              f"({100 * gaps[c][0] / mean(C):+.2f}%); larger seed range {gaps[c][2]:.4f}")
    closer = min(gaps, key=lambda c: gaps[c][0])
    ok_all = all(g[1] == len(paired) for g in gaps.values())
    ok_gap = gaps[closer][0] > gaps[closer][2]
    verdict = "PASS" if (ok_all and ok_gap and full) else ("FAIL" if full else "interim: " + ("on track" if ok_all and ok_gap else "not on track"))
    print(f"wiring effect at {size}: {verdict}  (all paired seeds: {ok_all}; gap to closer control ({closer}) "
          f"> larger seed range: {ok_gap})")
    tp = [s for s in paired if ("tf", size, s) in res]
    if tp:
        T = [res[("tf", size, s)] for s in tp]
        Rt = [res[("real", size, s)] for s in tp]
        d = mean(Rt) - mean(T)
        wins = sum(r < t for r, t in zip(Rt, T))
        word = ("beats" if wins == len(tp) and -d > max(rng(Rt), rng(T)) else
                "matches" if len(tp) > 1 and abs(d) < rng(T) else "is behind" if d > 0 else "is ahead of (not significant)")
        print(f"real vs size-matched transformer ({len(tp)} seeds): mean {d:+.4f} ({100 * d / mean(T):+.2f}%), "
              f"real lower on {wins}; FlyFormer {word} the transformer")
