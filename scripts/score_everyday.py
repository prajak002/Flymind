#!/usr/bin/env python3
"""Everyday benchmark (evalsets/everyday_150.json) for a duet run's watch and phone brains: docs/DISTILL_SPEC.md stage B.

For each of the 150 messages (50 per language) the brain reads  0x01 <message> 0x02 <reply> 0x03.
  own      bits/byte of the written reply after its own message
  other    bits/byte of the same reply after another message of the same language (control)
  margin   (other - own) / other: how much the right message helps; near 0 means the message is ignored
It also writes the brain's own reply to every message (sampled, temperature 0.7, top-k 40, fixed seed, at most 160
bytes) to <run>/replies.jsonl for the model judge (scripts/teacher_generate.py judge) and for people to read.
    python scripts/score_everyday.py runs/<run> [--bench evalsets/everyday_150.json] [--no-replies]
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

LANGS = ("hing", "hi", "en")


def logits_of(m, ids):
    reset = torch.zeros_like(ids); reset[:, 0] = 1
    feats, _, _ = m.run(ids, reset)                                     # [T, B, D]
    return m.logits(feats[:, 0]).float()                               # [T, V]


@torch.no_grad()
def reply_bits(m, msg, reply, dev):
    ctx = b"\x01" + msg.encode() + b"\x02"
    ids = torch.tensor([list(ctx + reply.encode() + b"\x03")], device=dev)
    nll = nn.functional.cross_entropy(logits_of(m, ids[:, :-1]), ids[0, 1:], reduction="none")
    return float(nll[len(ctx) - 1:].mean()) / math.log(2)


@torch.no_grad()
def generate(m, msg, dev, seed, max_bytes=160, temperature=0.7, top_k=40):
    ids = list(b"\x01" + msg.encode() + b"\x02")
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for _ in range(max_bytes):
        lg = logits_of(m, torch.tensor([ids + out], device=dev))[-1].cpu() / temperature
        v, i = torch.topk(lg, top_k)
        b = int(i[torch.multinomial(torch.softmax(v, -1), 1, generator=g)])
        if b in (1, 3):
            break
        out.append(b)
    return bytes(out).decode("utf-8", "ignore").strip()


def run(a):
    E = json.loads(os.environ["EV_ARGS"])
    res = json.load(open(os.path.join(E["run"], "result.json")))
    ts.set_extra({"set_watch": ";".join(f"{k}={v}" for k, v in (res.get("extra_watch") or {}).items()),
                  "set_phone": ";".join(f"{k}={v}" for k, v in (res.get("extra_phone") or {}).items())})
    items = json.load(open(E["bench"], encoding="utf-8"))["items"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out, replies = {}, []
    for size in ("watch", "phone"):
        m, _ = ts.build(a, "tf" if res.get("brain") == "tf" else res.get("wiring", "real"), size, int(res.get("wiring_seed", res.get("seed", 1))))
        m.load_state_dict(torch.load(os.path.join(E["run"], size + ".pt"), map_location="cpu"))
        m.to(dev).eval()
        tot_own = tot_other = 0.0
        for lang in LANGS:
            G = [g for g in items if g["lang"] == lang]
            own = [reply_bits(m, g["message"], g["reply"], dev) for g in G]
            other = [reply_bits(m, G[(i + 7) % len(G)]["message"], g["reply"], dev) for i, g in enumerate(G)]
            wins = sum(o > w for o, w in zip(other, own)) / len(G)
            out[f"{size}_{lang}"] = dict(n=len(G), own=sum(own) / len(G), other=sum(other) / len(G),
                                         margin=(sum(other) - sum(own)) / sum(other), right_message_better=wins)
            tot_own += sum(own); tot_other += sum(other)
            r = out[f"{size}_{lang}"]
            print(f"{size} {lang}: {r['n']} messages; reply bits/byte {r['own']:.3f}; after a wrong message {r['other']:.3f} "
                  f"(margin {100 * r['margin']:.1f}%; right message better for {100 * wins:.0f}%)", flush=True)
            if not E["no_replies"]:
                for i, g in enumerate(G):
                    replies.append(dict(size=size, lang=lang, message=g["message"], reply=generate(m, g["message"], dev, i)))
        out[f"{size}_all"] = dict(n=len(items), margin=(tot_other - tot_own) / tot_other)
        print(f"{size} all: margin {100 * out[f'{size}_all']['margin']:.1f}%", flush=True)
    json.dump(out, open(os.path.join(E["run"], "everyday.json"), "w"), indent=1)
    if replies:
        with open(os.path.join(E["run"], "replies.jsonl"), "w", encoding="utf-8") as f:
            for r in replies:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    argv = sys.argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    E = {"run": argv[0], "bench": os.path.join(here, "..", "evalsets", "everyday_150.json"), "no_replies": "--no-replies" in argv}
    rest = [x for x in argv[1:] if x != "--no-replies"]
    if "--bench" in rest:
        i = rest.index("--bench"); E["bench"] = rest[i + 1]; del rest[i:i + 2]
    os.environ["EV_ARGS"] = json.dumps(E)
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
