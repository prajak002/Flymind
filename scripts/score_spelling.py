#!/usr/bin/env python3
"""Spelling-variation benchmark (evalsets/spelling_variants.json) for a duet run's watch and phone brains.

For each group the brain reads  0x01 <variant> 0x02 <reply>  and is scored on the reply bytes only (bits/byte).
  own      mean bits/byte of the group's reply after each spelling
  spread   (worst - best spelling) / mean: 0 means every spelling is understood the same
  other    the same reply after a message from another group of the same language (control)
  margin   (other - own) / other: how much the right message helps; near 0 means the message is ignored
    python scripts/score_spelling.py runs_duet/<run> [--data-dir ...]
"""
import json
import math
import os
import sys

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn

import flymind as fm
import tiny_sweep as ts


def reply_bits(m, msg, reply, dev):
    ctx = b"\x01" + msg.encode() + b"\x02"
    ids = torch.tensor([list(ctx + reply.encode() + b"\x03")], device=dev)
    reset = torch.zeros_like(ids[:, :-1]); reset[:, 0] = 1
    with torch.no_grad():
        feats, _, _ = m.run(ids[:, :-1], reset)
        nll = nn.functional.cross_entropy(m.logits(feats[:, 0]).float(), ids[0, 1:], reduction="none")
    return float(nll[len(ctx) - 1:].mean()) / math.log(2)


def run(a):
    E = json.loads(os.environ["SP_ARGS"])
    res = json.load(open(os.path.join(E["run"], "result.json")))
    ts.set_extra({"set_watch": ";".join(f"{k}={v}" for k, v in (res.get("extra_watch") or {}).items()),
                  "set_phone": ";".join(f"{k}={v}" for k, v in (res.get("extra_phone") or {}).items())})
    groups = json.load(open(E["bench"], encoding="utf-8"))["groups"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for size in ("watch", "phone"):
        m, _ = ts.build(a, "tf" if res.get("brain") == "tf" else res.get("wiring", "real"), size, int(res.get("wiring_seed", res.get("seed", 1))))
        m.load_state_dict(torch.load(os.path.join(E["run"], size + ".pt"), map_location="cpu"))
        m.to(dev).eval()
        for lang in ("hinglish", "banglish"):
            G = [g for g in groups if g["lang"] == lang]
            own, spread, other = [], [], []
            for i, g in enumerate(G):
                b = [reply_bits(m, v, g["reply"], dev) for v in g["variants"]]
                own.append(sum(b) / len(b)); spread.append((max(b) - min(b)) / (sum(b) / len(b)))
                o = G[(i + 7) % len(G)]
                other.append(sum(reply_bits(m, v, g["reply"], dev) for v in o["variants"]) / len(o["variants"]))
            n = len(G)
            out[f"{size}_{lang}"] = dict(groups=n, own=sum(own) / n, spread=sum(spread) / n, other=sum(other) / n,
                                         margin=(sum(other) - sum(own)) / sum(other))
            print(f"{size} {lang}: {n} groups; reply bits/byte {out[f'{size}_{lang}']['own']:.3f}; spread across spellings "
                  f"{100 * out[f'{size}_{lang}']['spread']:.1f}%; after a wrong message {out[f'{size}_{lang}']['other']:.3f} "
                  f"(margin {100 * out[f'{size}_{lang}']['margin']:.1f}%)", flush=True)
    json.dump(out, open(os.path.join(E["run"], "spelling.json"), "w"), indent=1)


if __name__ == "__main__":
    argv = sys.argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    E = {"run": argv[0], "bench": os.path.join(here, "..", "evalsets", "spelling_variants.json")}
    rest = argv[1:]
    if "--bench" in rest:
        i = rest.index("--bench"); E["bench"] = rest[i + 1]; del rest[i:i + 2]
    os.environ["SP_ARGS"] = json.dumps(E)
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
