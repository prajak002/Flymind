#!/usr/bin/env python3
"""bench_report.py - one comparison table for all preliminary runs.

  python bench_report.py runs_bench/*      (each argument = one run's --out folder)

Reads <out>/probe/curve.json, <out>/eval.json and <out>/pretrain/train_stats.json and writes bench_report.md.
"""
import json
import os
import sys


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


rows = []
for d in sys.argv[1:]:
    curve = load(os.path.join(d, "probe", "curve.json")) or []
    ev = load(os.path.join(d, "eval.json")) or {}
    st = load(os.path.join(d, "pretrain", "train_stats.json")) or {}
    p0 = next((r for r in curve if r["tokens"] == 0), None)
    last = max(curve, key=lambda r: r["tokens"]) if curve else None
    ppl = ev.get("perplexity", {})
    rows.append({
        "run": os.path.basename(d.rstrip("/")),
        "arch": (f"fly {st.get('neuron')} x{st.get('brains')}" if st.get("arch") == "colony" else
                 f"fly MoE {st.get('layers')}L x{st.get('brains')}" if st.get("arch") == "moe" else st.get("arch", "?")),
        "params_M": st.get("params", 0) / 1e6,
        "tok_s": st.get("tokens_per_s", 0), "hours": st.get("seconds", 0) / 3600, "gpu_gb": st.get("peak_gpu_gb", 0),
        "probe0_f1": p0["f1"] if p0 else None, "probe_f1": last["f1"] if last else None,
        "probe0_nll": p0["answer_nll"] if p0 else None, "probe_nll": last["answer_nll"] if last else None,
        "probe_at": last["tag"] if last else "-", **{f"ppl_{k}": v for k, v in ppl.items()}})

srcs = sorted({k for r in rows for k in r if k.startswith("ppl_")})
f = lambda v, fmt: "-" if v is None else format(v, fmt)
head = ["run", "model", "params (M)", "tok/s", "GPU-h", "peak GB", "probe F1 @0", "probe F1 @end", "probe NLL @0",
        "probe NLL @end", "teachability gain (NLL)"] + [s.replace("ppl_", "PPL ") for s in srcs]
lines = ["# Preliminary architecture comparison", "",
         "Teachability gain = probe answer-NLL at random init minus at the last milestone (higher = pretraining "
         "made the model easier to teach). Same probe recipe for every run.", "",
         "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
for r in sorted(rows, key=lambda r: -(r["probe0_nll"] - r["probe_nll"]) if r["probe_nll"] is not None else 0):
    gain = (r["probe0_nll"] - r["probe_nll"]) if r["probe_nll"] is not None and r["probe0_nll"] is not None else None
    lines.append("| " + " | ".join([r["run"], r["arch"], f(r["params_M"], ".1f"), f(r["tok_s"], ",.0f"),
                                     f(r["hours"], ".1f"), f(r["gpu_gb"], ".1f"), f(r["probe0_f1"], ".1f"),
                                     f(r["probe_f1"], ".1f"), f(r["probe0_nll"], ".3f"), f(r["probe_nll"], ".3f"),
                                     f(gain, "+.3f")] + [f(r.get(s), ".1f") for s in srcs]) + " |")
open("bench_report.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
