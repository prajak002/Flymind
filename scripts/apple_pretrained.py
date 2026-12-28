#!/usr/bin/env python3
"""Turn a pretrained byte FlyFormer or FlyFormer-S (scripts/tiny_sweep.py --save 1 -> <run>/model.pt, or scripts/duet.py ->
<run>/watch.pt / phone.pt; pass the run's options with --set and its window with --seq) into the Apple apps'
starting brain: <out>.init.bin, same layout as scripts/apple_export.py (float32 little-endian, named_parameters order).

Checks: every name and shape matches the app manifest (<manifest>, from apple_export.py), the weights load into the
FLYMIND_EXPORT_SAFE=1 model (the code path the Swift port matches), held-out bits/byte on valid.bin under that path,
and a generated sample.
    CUDA_VISIBLE_DEVICES= python scripts/apple_pretrained.py --size phone --model runs/phone/model.pt \
        --manifest /workspace/Flymind/runs_phone/apple/phone.json --valid runs/data/valid.bin --out runs/apple/phone
"""
import json
import math
import os
import sys

os.environ["FLYMIND_EXPORT_SAFE"] = "1"
sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import flymind as fm
from apple_export import SIZES, VOCAB, parse_set, write

KEYS = ("--size", "--model", "--manifest", "--valid", "--out", "--windows", "--prompt", "--set", "--seq")


@torch.no_grad()
def bits_per_byte(m, va, T, n_win):
    starts = np.linspace(0, len(va) - T - 2, n_win).astype(np.int64)
    tot = 0.0
    for i in range(0, n_win, 32):
        w = torch.from_numpy(np.stack([va[s:s + T + 1] for s in starts[i:i + 32]]).astype(np.int64))
        reset = torch.zeros_like(w[:, :-1]); reset[:, 0] = 1
        feats, _, _ = m.run(w[:, :-1], reset)
        tot += nn.functional.cross_entropy(m.logits(feats).float().reshape(-1, VOCAB), w[:, 1:].t().reshape(-1),
                                           reduction="sum").item()
    return tot / (n_win * T) / math.log(2)


@torch.no_grad()
def generate(m, prompt, n, T, temp=0.7):
    g = torch.Generator().manual_seed(0)
    ids = list(prompt.encode("utf-8"))
    for _ in range(n):
        x = torch.tensor([ids[-T:]])
        reset = torch.zeros_like(x); reset[:, 0] = 1
        feats, _, _ = m.run(x, reset)
        p = torch.softmax(m.logits(feats)[-1, 0].float() / temp, -1)
        ids.append(int(torch.multinomial(p, 1, generator=g)))
    return bytes(ids).decode("utf-8", "replace")


def convert(a):
    E = json.loads(os.environ["AP_ARGS"])
    size, cfg = E["size"], SIZES[E["size"]]
    for k in ("pop_dim", "layers", "d_emb"):
        setattr(a, k, cfg[k])
    for k, v in parse_set(E.get("set", "")).items():                   # the same --set the run and apple_export.py used
        assert hasattr(a, k), f"--set: unknown model option {k}"
        setattr(a, k, v)
    a.wiring, a.shuffle_seed, a.rewire_seed = "real", 0, 0
    torch.manual_seed(0)
    m = (fm.FlySlice if a.arch == "flyslice" else fm.FlyFormer)(fm.load_graph(a), a, VOCAB)
    m.ckpt = False
    m.eval()
    T = int(E.get("seq") or cfg["seq"])
    va = np.frombuffer(open(E["valid"], "rb").read(), np.uint8)
    before = bits_per_byte(m, va, T, int(E.get("windows", 128)))
    sd = torch.load(E["model"], map_location="cpu")
    pnames = [n for n, _ in m.named_parameters()]
    missing = [n for n in pnames if n not in sd]
    assert not missing, f"model.pt lacks parameters {missing}"
    for n, p in m.named_parameters():
        assert tuple(sd[n].shape) == tuple(p.shape), f"{n}: {tuple(sd[n].shape)} vs {tuple(p.shape)}"
    m.load_state_dict(sd, strict=False)
    man = json.load(open(E["manifest"]))
    assert [x["name"] for x in man["params"]] == pnames, "parameter order differs from the app manifest"
    for x, (n, p) in zip(man["params"], m.named_parameters()):
        assert x["shape"] == list(p.shape), f"{n}: manifest {x['shape']} vs {list(p.shape)}"
    params = [p for _, p in m.named_parameters()]
    assert all(torch.isfinite(p).all() for p in params), "non-finite weight"
    os.makedirs(os.path.dirname(E["out"]) or ".", exist_ok=True)
    write(E["out"] + ".init.bin", params)
    nbytes = os.path.getsize(E["out"] + ".init.bin")
    assert nbytes == 4 * man["params_total"], f"{nbytes} bytes, manifest expects {4 * man['params_total']}"
    after = bits_per_byte(m, va, T, int(E.get("windows", 128)))
    sample = generate(m, E.get("prompt", "The history of"), 200, T)
    rep = dict(size=size, params=man["params_total"], init_bin_bytes=nbytes, valid_bpb_random_init=before,
               valid_bpb_pretrained_export_safe=after, sample=sample)
    json.dump(rep, open(E["out"] + ".pretrained.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    argv, E, rest, i = sys.argv[1:], {}, [], 0
    while i < len(argv):
        if argv[i] in KEYS:
            E[argv[i][2:]] = argv[i + 1]; i += 2
        else:
            rest.append(argv[i]); i += 1
    os.environ["AP_ARGS"] = json.dumps(E)
    fm.cmd_params = convert
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
