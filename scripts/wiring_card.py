#!/usr/bin/env python3
"""Wiring card of a duet run: what exactly of the fly connectome is inside its watch and phone brains.

Prints, from the built models and the connectome caches (nothing is trained or scored):
  * the connectome as loaded (neurons, connections, synapses);
  * the populations: how many, neurons in each job (sensory, descending, central complex, mushroom body, dopamine,
    interneurons), projections kept between them and the share of all synapses those projections carry;
  * per brain: stream width, dims per job, layers, parameters, entries the wiring holds at zero.
    python scripts/wiring_card.py runs_b/E5c-s1 --data-dir data/male_cns [--json card.json]
"""
import json
import os
import sys

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import flymind as fm
import tiny_sweep as ts

JOBS = ("sensory", "descending", "cx", "mb", "dan", "inter")
NAMES = {"sensory": "sensory (input)", "descending": "descending (output)", "cx": "central complex (position)",
         "mb": "mushroom body (Kenyon cells, MBONs)", "dan": "dopamine / modulatory (attention gain)",
         "inter": "other interneurons"}


def run(a):
    E = json.loads(os.environ["WC_ARGS"])
    res = json.load(open(os.path.join(E["run"], "result.json")))
    ts.set_extra({"set_watch": ";".join(f"{k}={v}" for k, v in (res.get("extra_watch") or {}).items()),
                  "set_phone": ";".join(f"{k}={v}" for k, v in (res.get("extra_phone") or {}).items())})
    arm = "tf" if res.get("brain") == "tf" else res.get("wiring", "real")
    card = {"run": E["run"], "wiring": arm, "brains": {}}
    for size in ("watch", "phone"):
        m, _ = ts.build(a, arm, size, int(res.get("wiring_seed", res.get("seed", 1))))
        b = {"parameters": ts.n_params(m), "d_emb": int(a.d_emb), "layers": int(a.layers)}
        if arm != "tf":
            g = fm.load_graph(a)
            pg = fm.population_graph(g, a)
            P = int(pg["P"])
            tag = f"P{a.pops}_k{a.syn_k}_min{a.min_syn}_sub{a.subsample_neurons}_v{fm.POP_CACHE_VERSION}"
            pop = np.load(os.path.join(a.data_dir, f"popassign_{tag}.npz"), allow_pickle=True)["pop"]
            sub = fm.subcircuits(np.asarray(pg["roles"]), fm.pop_classes(a))
            syn = g["syn"].astype(np.float64)
            S = np.bincount(pop[g["post"]] * P + pop[g["pre"]], weights=syn, minlength=P * P).reshape(P, P)
            mask = np.asarray(pg["mask"], bool) | np.eye(P, dtype=bool)
            off = ~np.eye(P, dtype=bool)
            size_of = np.bincount(pop, minlength=P)
            card["connectome"] = {"neurons": int(len(pop)), "connections": int(len(syn)), "synapses": int(syn.sum()),
                                  "min_synapses_per_connection": int(a.min_syn)}
            card["populations"] = {
                "P": P, "neurons_per_population": [int(size_of.min()), int(np.median(size_of)), int(size_of.max())],
                "by_job": {j: {"populations": int((sub == j).sum()), "neurons": int(size_of[sub == j].sum())} for j in JOBS},
                "projections_possible": int(off.sum()), "projections_with_synapses": int(((S > 0) & off).sum()),
                "projections_kept": int((mask & off).sum()),
                "synapse_share_kept": float(S[mask].sum() / S.sum()),
                "synapse_share_inside_populations": float(np.trace(S) / S.sum())}
            b.update(m.pg_info)
            b["dims_per_population"] = [int(x) for x in (np.bincount(m.pop_of_dim, minlength=P).min(),
                                                          np.bincount(m.pop_of_dim, minlength=P).max())]
        card["brains"][size] = b
    if "connectome" in card:
        c, p = card["connectome"], card["populations"]
        print(f"connectome ({arm}): {c['neurons']:,} neurons, {c['connections']:,} connections of at least "
              f"{c['min_synapses_per_connection']} synapses, {c['synapses']:,} synapses")
        lo, med, hi = p["neurons_per_population"]
        print(f"populations: {p['P']} (neurons per population: {lo:,} smallest, {med:,} median, {hi:,} largest)")
        for j in JOBS:
            print(f"  {NAMES[j]:<40} {p['by_job'][j]['populations']:>3} populations {p['by_job'][j]['neurons']:>8,} neurons")
        print(f"projections between populations: {p['projections_kept']:,} kept of {p['projections_with_synapses']:,} with "
              f"synapses ({p['projections_possible']:,} possible); kept projections and the populations' own synapses carry "
              f"{100 * p['synapse_share_kept']:.1f}% of all synapses ({100 * p['synapse_share_inside_populations']:.1f}% "
              f"are inside a population)")
    for size, b in card["brains"].items():
        line = f"{size}: {b['parameters']:,} parameters, stream {b['d_emb']} wide, {b['layers']} layers"
        if "slice_dims" in b:
            lo, hi = b["dims_per_population"]
            line += (f"; {lo} to {hi} stream dims per population; dims by job " +
                     ", ".join(f"{j} {b['slice_dims'][j]}" for j in JOBS) +
                     f"; {100 * b['stream_density']:.1f}% of dim pairs wired; "
                     f"{b.get('masked_out_params', 0):,} state entries held at zero by the wiring")
        print(line)
    if E.get("json"):
        json.dump(card, open(E["json"], "w"), indent=1)


if __name__ == "__main__":
    argv = sys.argv[1:]
    E = {"run": argv[0], "json": None}
    rest = argv[1:]
    if "--json" in rest:
        i = rest.index("--json"); E["json"] = rest[i + 1]; del rest[i:i + 2]
    os.environ["WC_ARGS"] = json.dumps(E)
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
