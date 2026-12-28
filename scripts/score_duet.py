#!/usr/bin/env python3
"""Score the FlyBrain Duet batch against the pass rules in docs/DUET_SPEC.md.
    python scripts/score_duet.py runs_duet        -> prints tables and verdicts, writes runs_duet/summary.json
"""
import glob
import json
import os
import sys

REAL = ("en", "hi", "bn", "hiL", "bnL")
SPREAD = 0.015


def load(root):
    runs = {}
    for f in glob.glob(os.path.join(root, "*", "result.json")):
        r = json.load(open(f))
        if "sets" in r:
            runs[os.path.basename(os.path.dirname(f))] = r
    return runs


def real5(r, brain):
    return sum(r["sets"][s][f"{brain}_bpb"] for s in REAL if s in r["sets"]) / len([s for s in REAL if s in r["sets"]])


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs_duet"
    runs = load(root)
    if not runs:
        print("no finished runs"); return
    sets = ("en", "hi", "bn", "hiL", "bnL", "bnR")
    print(f"{'run':14s} " + " ".join(f"{s:>11s}" for s in sets) + "   real5 (watch / phone)")
    for name in sorted(runs):
        r = runs[name]
        cells = [f"{r['sets'][s]['watch_bpb']:.3f}/{r['sets'][s]['phone_bpb']:.3f}" if s in r["sets"] else "-" for s in sets]
        print(f"{name:14s} " + " ".join(f"{c:>11s}" for c in cells) + f"   {real5(r, 'watch'):.4f} / {real5(r, 'phone'):.4f}")
    out = {"runs": {n: {"watch_real5": real5(r, "watch"), "phone_real5": real5(r, "phone")} for n, r in runs.items()}, "verdicts": {}}
    V = out["verdicts"]
    # H1 teaching
    for b in ("fly", "tf"):
        gaps = []
        for s in (1, 2):
            d, o = runs.get(f"{b}-duet-s{s}"), runs.get(f"{b}-solo-s{s}")
            if d and o:
                gaps.append((real5(o, "watch") - real5(d, "watch")) / real5(o, "watch"))
        V[f"H1_{b}"] = {"rel_gain_per_seed": gaps, "seeds": len(gaps),
                        "pass": len(gaps) == 2 and all(g >= SPREAD for g in gaps)}
    # H2 gate, H3 drafting (duet runs)
    for b in ("fly", "tf"):
        gc, bpp, agr = [], [], []
        for s in (1, 2):
            d, o = runs.get(f"{b}-duet-s{s}"), runs.get(f"{b}-solo-s{s}")
            if not d:
                continue
            gc.append(sum(d["sets"][x]["cascade"]["gap_closed_at_0.2"] for x in REAL if x in d["sets"]) / len(REAL))
            bpp.append(min(d["sets"][x]["speculative"]["bytes_per_phone_pass_g4"] for x in ("hiL", "bnL") if x in d["sets"]))
            if o:
                agr.append(sum(d["sets"][x]["speculative"]["agree_rate"] - o["sets"][x]["speculative"]["agree_rate"]
                               for x in REAL if x in d["sets"]) / len(REAL))
        V[f"H2_{b}"] = {"gap_closed_mean_real": gc, "seeds": len(gc), "pass": len(gc) == 2 and all(g >= 0.3 for g in gc)}
        V[f"H3_{b}"] = {"min_bytes_per_pass_codemixed": bpp, "agree_gain_vs_solo": agr, "seeds": len(bpp),
                        "pass": len(bpp) == 2 and all(x >= 2.5 for x in bpp) and len(agr) == 2 and all(x > 0 for x in agr)}
    # wiring and brain type, report only
    if "fly-duet-s1" in runs and "shuf-duet-s1" in runs:
        V["wiring_report_1seed"] = {k: [real5(runs["fly-duet-s1"], k), real5(runs["shuf-duet-s1"], k)] for k in ("watch", "phone")}
    for k in ("watch", "phone"):
        f = [real5(runs[n], k) for n in ("fly-duet-s1", "fly-duet-s2") if n in runs]
        t = [real5(runs[n], k) for n in ("tf-duet-s1", "tf-duet-s2") if n in runs]
        if f and t:
            V[f"fly_vs_tf_{k}"] = {"fly": f, "tf": t}
    print(json.dumps(V, indent=1))
    json.dump(out, open(os.path.join(root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
