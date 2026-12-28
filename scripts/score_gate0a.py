#!/usr/bin/env python3
"""Score Gate 0a (docs/GATE0_SPEC.md section 4) from the run logs, final or interim.

    python scripts/score_gate0a.py runs_gate0a                # at the last step every started arm has reached
    python scripts/score_gate0a.py runs_gate0a --step 12000   # at a given optimizer step (2,048 tokens per step)
    python scripts/score_gate0a.py runs_gate0a --final        # finished runs, final eval: the headline

Reads the FineWeb held-out bits/byte that pretrain logs every --eval-every steps, so every arm is compared at the
same step (same tokens). The rule is applied only to the runs that exist; missing runs are listed, and an interim
verdict is marked as such. Recall comes from eval.json when the run has finished.
"""
import argparse
import json
import os
import re
import statistics as st

STEP = re.compile(r"pretrain step (\d+)/(\d+)")
BPB = re.compile(r"held-out bits/byte: fineweb ([\d.]+)")
SEEDS = ("1234", "2", "3")
ARMS = {"real": "A fly graph", "nograph": "B no graph", "rew1": "C1 rewired", "rew2": "C2 rewired",
        "rew3": "C3 rewired", "rew4": "C4 rewired", "rew5": "C5 rewired", "randpart": "D random partition",
        "maskonly": "E mask only", "prioronly": "F prior only", "shuf": "G old shuffle"}
TOK_PER_STEP = 2048


def curve(path):
    out, step = {}, 0
    for line in open(path, encoding="utf-8", errors="replace"):
        m = STEP.search(line)
        if m:
            step = int(m.group(1))
        m = BPB.search(line)
        if m and step:
            out[step] = float(m.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="runs_gate0a")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--final", action="store_true", help="score the finished runs' final eval (bpb.json)")
    a = ap.parse_args()
    runs = {}
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".log") and "-s" in f:
            arm, seed = f[:-4].rsplit("-s", 1)
            c = curve(os.path.join(a.out, f))
            if c:
                runs[(arm, seed)] = c
    if not runs:
        return print("no evaluated steps yet")
    step = a.step or min(max(c) for c in runs.values())
    final = all(os.path.exists(os.path.join(a.out, f"{arm}-s{s}", "eval.json")) for arm, s in runs) and \
        len(runs) == 25 and not a.step
    val = {k: c[step] for k, c in runs.items() if step in c}
    where = f"step {step} = {step * TOK_PER_STEP / 1e6:.0f}M tokens (training-log eval)"
    if a.final:                                     # the headline: the eval command on the finished checkpoint
        val = {}
        for arm, s in runs:
            p = os.path.join(a.out, f"{arm}-s{s}", "bpb.json")
            if os.path.exists(p):
                val[(arm, s)] = json.load(open(p))["fineweb"]
        where = "the end of training (eval command, bpb.json)"
    print(f"Gate 0a at {where}  ({'FINAL' if final else 'INTERIM: not a verdict'}; {len(val)} of 25 runs)\n")
    print("| arm | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean | vs A on the same seeds |")
    print("|---|" + "---|" * (len(SEEDS) + 2))
    means = {}
    for arm in ARMS:
        xs = [val.get((arm, s)) for s in SEEDS]
        have = [x for x in xs if x is not None]
        if not have:
            continue
        means[arm] = st.mean(have)
    a_mean = means.get("real")
    for arm, name in ARMS.items():
        if arm not in means:
            continue
        xs = [val.get((arm, s)) for s in SEEDS]
        pairs = [(val[(arm, s)], val[("real", s)]) for s in SEEDS if (arm, s) in val and ("real", s) in val]
        gap = (f"{100 * (st.mean(x for x, _ in pairs) / st.mean(y for _, y in pairs) - 1):+.2f}% ({len(pairs)} seeds)"
               if pairs and arm != "real" else "")
        print(f"| {name} | " + " | ".join(f"{x:.4f}" if x is not None else "-" for x in xs) +
              f" | {means[arm]:.4f} | {gap} |")
    missing = [f"{arm}-s{s}" for arm in ARMS for s in (SEEDS if arm not in ("rew2", "rew3", "rew4", "rew5") else ("1234",))
               if (arm, s) not in val]
    if missing:
        print(f"\nnot yet at this step: {', '.join(missing)}")
    if "real" not in means:
        return
    A = {s: val[("real", s)] for s in SEEDS if ("real", s) in val}
    ctrl = {}                                       # control arm -> (its mean - A's mean) on the seeds both have
    for arm in means:
        common = [s for s in SEEDS if (arm, s) in val and s in A]
        if arm != "real" and common:
            ctrl[arm] = st.mean(val[(arm, s)] for s in common) - st.mean(A[s] for s in common)
    print("\nRule (section 4), on the runs present, every arm compared with A on the seeds both have:")
    r1 = all(v > 0 for v in ctrl.values())
    print(f"  1. A lowest of all arms: {r1}")
    paired = [(arm, s) for arm in ("nograph", "rew1", "randpart", "maskonly", "prioronly", "shuf") for s in A
              if (arm, s) in val]
    lose = [f"{arm}-s{s}" for arm, s in paired if not A[s] < val[(arm, s)]]
    print(f"  2. A lower on every paired seed ({len(paired)} pairs): {not lose}" + (f"  (fails: {', '.join(lose)})" if lose else ""))
    rew = [ctrl[k] for k in ("rew1", "rew2", "rew3", "rew4", "rew5") if k in ctrl]
    rank = 1 + sum(v < 0 for v in rew)
    print(f"  3. A below all rewired graphs: {all(v > 0 for v in rew)}  (A ranks {rank} of {len(rew) + 1})")
    if len(A) > 1 and ctrl:
        spread = max(A.values()) - min(A.values())
        best = min(ctrl, key=ctrl.get)
        print(f"  4. gap to the closest control ({ARMS[best]}) {ctrl[best]:+.4f} > A's seed range {spread:.4f}: "
              f"{ctrl[best] > spread}")
    rec = {}
    for (arm, s) in runs:
        p = os.path.join(a.out, f"{arm}-s{s}", "eval.json")
        if os.path.exists(p):
            rec.setdefault(arm, []).append(json.load(open(p)).get("recall", {}).get("accuracy", float("nan")))
    if rec:
        print("  5. recall accuracy (finished runs): " +
              ", ".join(f"{ARMS[k].split()[0]} {100 * st.mean(v):.1f}%" for k, v in rec.items()))


if __name__ == "__main__":
    main()
