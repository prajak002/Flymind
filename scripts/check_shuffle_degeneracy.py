#!/usr/bin/env python3
"""Gate 0 spec 2.2: is the neuron-level shuffled control degenerate once collapsed to 64 populations?

    python scripts/check_shuffle_degeneracy.py --preset s-flymind5 --data-dir data/male_cns

Compares the real population graph, the old neuron-level shuffles (seeds 0, 1, 2) and population-level rewirings.
A degenerate graph has a near rank-1 synapse matrix and every population taking the same hub inputs.
CPU only; uses the flymind.py argument parser so the graph settings match the preset exactly.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import flymind as fm  # noqa: E402


def stats(name, pg, a):
    P = int(pg["P"])
    eye = np.eye(P, dtype=bool)
    m = np.asarray(pg["mask"], bool) & ~eye
    S = np.where(eye, 0.0, np.asarray(pg["S"], np.float64))
    sv = np.linalg.svd(S / max(S.sum(), 1e-9), compute_uv=False)
    rank1 = sv[0] ** 2 / (sv ** 2).sum()                          # share of energy in the top component
    indeg = m.sum(0)                                              # outputs used per source population
    hub5 = np.sort(indeg)[::-1][:5].sum() / max(m.sum(), 1)       # links whose source is one of the 5 biggest hubs
    rows = [set(np.where(r)[0]) for r in m]
    jac = [len(x & y) / len(x | y) for i, x in enumerate(rows) for y in rows[i + 1:] if x | y]
    lab, q = fm.brain_communities(fm.brain_synapses(None, pg), pg, a)
    inside = int((m & (lab[:, None] == lab[None, :])).sum())
    print(f"{name:12s} links {int(m.sum()):4d}  rank1 {rank1:.2f}  hub5 {hub5:.2f}  "
          f"input-overlap {np.mean(jac):.2f}  sources used {int((indeg > 0).sum()):2d}/{P}  "
          f"inside-brain {inside:3d}  Q {q:.2f}  hops {int(pg['hops_to_output'])}")


def run(a):
    a.f5_brains = getattr(a, "f5_brains", 5)
    g_real = fm.load_graph(argparse.Namespace(**{**vars(a), "wiring": "real"}))
    real = dict(fm.population_graph(g_real, argparse.Namespace(**{**vars(a), "wiring": "real"})))
    real["S"] = fm.brain_synapses(g_real, real)
    stats("real", real, a)
    for s in (0, 1, 2):
        b = argparse.Namespace(**{**vars(a), "wiring": "shuffled", "shuffle_seed": s})
        g = fm.load_graph(b)
        pg = dict(fm.population_graph(g, b, g_real))
        pg["S"] = fm.brain_synapses(g, pg)
        stats(f"shuffle-s{s}", pg, a)
    for k in (1, 2, 3, 4, 5):
        stats(f"rewired-{k}", fm.rewire_population_graph(real, k), a)


if __name__ == "__main__":
    fm.cmd_params = run          # main() returns cmd_params(a) after applying the preset: reuse its parser
    if "params" not in sys.argv:
        sys.argv.insert(1, "params")
    fm.main()
