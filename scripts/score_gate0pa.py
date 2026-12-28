#!/usr/bin/env python3
"""Score Gate 0-A (real vs shuffled wiring inside ff and moe), interim or final.

    python scripts/score_gate0pa.py runs_gate0pa            # at the last step every started run has reached
    python scripts/score_gate0pa.py runs_gate0pa --final    # finished runs, final eval (bpb.json): the headline

Rule per architecture (fixed before results, as Gate 0a): PASS only if real has lower FineWeb bits/byte than shuffled
on every paired seed AND the mean gap is larger than real's range between seeds. Two architectures are tested, so a
pass is a candidate until it replicates on 3 fresh seeds with 3 fresh shuffled graphs.
"""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_gate0a import curve, TOK_PER_STEP  # noqa: E402

SEEDS = ("1234", "2", "3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="runs_gate0pa")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    runs = {}
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".log") and "-s" in f:
            name, seed = f[:-4].rsplit("-s", 1)
            runs[(name, seed)] = curve(os.path.join(a.out, f))
    runs = {k: c for k, c in runs.items() if c}
    if a.final:
        val = {}
        for name, s in runs:
            p = os.path.join(a.out, f"{name}-s{s}", "bpb.json")
            if os.path.exists(p):
                val[(name, s)] = json.load(open(p))["fineweb"]
        where = "the end of training (bpb.json)"
    else:
        if not runs:
            return print("no evaluated steps yet")
        step = min(max(c) for c in runs.values())
        val = {k: c[step] for k, c in runs.items() if step in c}
        where = f"step {step} = {step * TOK_PER_STEP / 1e6:.0f}M tokens (training-log eval)"
    print(f"Gate 0-A at {where}: {len(val)} of 15 runs\n")
    print("| run | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean |")
    print("|---|" + "---|" * (len(SEEDS) + 1))
    for name in ("ff-real", "ff-shuf", "moe-real", "moe-shuf", "tf5"):
        xs = [val.get((name, s)) for s in SEEDS]
        have = [x for x in xs if x is not None]
        if have:
            print(f"| {name} | " + " | ".join(f"{x:.4f}" if x is not None else "-" for x in xs) + f" | {st.mean(have):.4f} |")
    print()
    for arch in ("ff", "moe"):
        seeds = [s for s in SEEDS if (f"{arch}-real", s) in val and (f"{arch}-shuf", s) in val]
        if not seeds:
            continue
        r = {s: val[(f"{arch}-real", s)] for s in seeds}
        d = {s: val[(f"{arch}-shuf", s)] - r[s] for s in seeds}
        gap, spread = st.mean(d.values()), (max(r.values()) - min(r.values()) if len(r) > 1 else float("nan"))
        wins = sum(v > 0 for v in d.values())
        verdict = "PASS (candidate)" if len(seeds) == 3 and wins == 3 and gap > spread else \
            ("FAIL" if wins < len(seeds) else ("not yet decided" if len(seeds) < 3 else "FAIL"))
        print(f"{arch}: real beats shuffled on {wins} of {len(seeds)} seeds; mean gap {gap:+.4f} "
              f"({100 * gap / st.mean(r.values()):+.2f}%) vs real's seed range {spread:.4f} -> {verdict}")
        tf = [val[("tf5", s)] for s in seeds if ("tf5", s) in val]
        if tf:
            print(f"     real vs transformer-5L on the same seeds: "
                  f"{100 * (st.mean(r[s] for s in seeds if ('tf5', s) in val) / st.mean(tf) - 1):+.2f}%")
    rec = {}
    for name, s in runs:
        p = os.path.join(a.out, f"{name}-s{s}", "eval.json")
        if os.path.exists(p):
            rec.setdefault(name, []).append(json.load(open(p)).get("recall", {}).get("accuracy", float("nan")))
    if rec:
        print("recall accuracy (finished runs): " + ", ".join(f"{k} {100 * st.mean(v):.1f}%" for k, v in rec.items()))


if __name__ == "__main__":
    main()
