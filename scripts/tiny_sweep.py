#!/usr/bin/env python3
"""Tiny-model sweep (docs/TINY_SPEC.md): byte-level FlyFormer at the watch and phone sizes, real wiring against the
shuffled-connectome and rewired-population-graph controls and a size-matched transformer.

One run = one (arm, size, seed, lr). Same byte corpus, model builders and loss as the device apps
(scripts/device_export.py), but batched on the GPU. Data order depends only on the seed, so arms with the same
seed see the same windows in the same order.
    python scripts/tiny_sweep.py --arm real --size watch --seed 1 --lr 3e-3 --tokens 2e7 --out runs_tiny/x
    python scripts/tiny_sweep.py --params            # print parameter counts and the matched transformer shapes
arms: real | shuffled (neuron-level shuffle, shuffle_seed = seed) | rewired (population graph, rewire_seed = seed)
      | tf (decoder-only transformer, same d_emb, layers chosen to match FlyFormer's parameter count)
Writes <out>/log.txt and, on success only, <out>/result.json (held-out bits/byte on valid.bin).
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import flymind as fm
from device_export import SIZES, VOCAB

OPTS = ("--arm", "--size", "--seed", "--lr", "--tokens", "--batch", "--out", "--data", "--eval-windows", "--save",
        "--set", "--set-watch", "--set-phone")
EXTRA = {}   # model overrides on top of SIZES: {"*": {...}, "watch": {...}, "phone": {...}}, from --set / --set-<size>


def parse_set(text):
    """'cx_at=0,1,2;cx_dim=128;brains=2' -> dict (';' between items, since hop lists contain commas)."""
    out = {}
    for item in filter(None, (t.strip() for t in (text or "").split(";"))):
        k, v = item.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def set_extra(E):
    EXTRA.update({"*": parse_set(E.get("set")), "watch": parse_set(E.get("set_watch")), "phone": parse_set(E.get("set_phone"))})


def extras(size):
    return {**EXTRA.get("*", {}), **EXTRA.get(size, {})}


def build(a, arm, size, seed):
    cfg = SIZES[size]
    for k in ("pop_dim", "layers", "d_emb"):
        setattr(a, k, cfg[k])
    for k, v in extras(size).items():
        assert hasattr(a, k), f"--set: unknown model option {k}"
        setattr(a, k, v)
    a.wiring = {"real": "real", "shuffled": "shuffled", "rewired": "rewired", "tf": "real"}[arm]
    a.shuffle_seed = seed if arm == "shuffled" else 0
    a.rewire_seed = seed if arm == "rewired" else 0
    g = fm.load_graph(a)
    g_real = fm.load_graph(type(a)(**{**vars(a), "wiring": "real"})) if arm == "shuffled" else None
    torch.manual_seed(1000 + seed)
    cls = fm.FlySlice if a.arch == "flyslice" else fm.FlyFormer          # --set arch=flyslice: FlyFormer-S
    if a.arch == "moe" and arm != "tf":                                  # --set arch=moe: full-resolution expert brains
        return fm.FlyMoE(g, a, VOCAB), cfg                               # (every neuron and connection, no populations)
    ff = cls(g, a, VOCAB, g_real) if arm != "tf" else None
    if ff is not None:
        ff.ckpt = False
        return ff, cfg
    target = matched_target(a, size, g)
    a.layers, a.mlp_mult = tf_shape(a.d_emb, target)
    torch.manual_seed(1000 + seed)
    return fm.SeqLM(g, a, VOCAB), cfg


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def matched_target(a, size, g):
    """Parameter count of the real-wiring FlyFormer at this size (the transformer is matched to it)."""
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs_tiny", f"params_{size}.json")
    b = type(a)(**{**vars(a), "wiring": "real", "shuffle_seed": 0, "rewire_seed": 0})
    if extras(size):                                     # a variant: match the transformer to this variant, no cache
        return n_params((fm.FlySlice if b.arch == "flyslice" else fm.FlyFormer)(fm.load_graph(b), b, VOCAB))
    if os.path.exists(cache):
        return json.load(open(cache))["flyformer"]
    n = n_params(fm.FlyFormer(fm.load_graph(b), b, VOCAB))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump({"flyformer": n}, open(cache, "w"))
    return n


def tf_shape(D, target):
    """Layers and SwiGLU width of a transformer at width D whose parameter count is closest to target."""
    g = None
    best = None
    for L in range(1, 41):
        for mult in (2.0, 2.5, 3.0, 3.5, 4.0):
            a = type("A", (), {"layers": L, "d_emb": D, "mlp_mult": mult})
            n = n_params(fm.SeqLM(g, a, VOCAB))
            if best is None or abs(n - target) < abs(best[2] - target):
                best = (L, mult, n)
    return best[0], best[1]


def step_loss(m, x, y):
    B, T = x.shape
    reset = torch.zeros_like(x)
    reset[:, 0] = 1
    feats, _, lb = m.run(x, reset)                       # [T, B, D]
    logits = m.logits(feats)                             # [T, B, V]
    return nn.functional.cross_entropy(logits.float().reshape(-1, VOCAB), y.t().reshape(-1)) + lb


@torch.no_grad()
def evaluate(m, va, T, n_win, dev):
    m.eval()
    starts = np.linspace(0, len(va) - T - 2, n_win).astype(np.int64)
    tot = 0.0
    for i in range(0, n_win, 64):
        idx = starts[i:i + 64]
        w = torch.from_numpy(np.stack([va[s:s + T + 1] for s in idx]).astype(np.int64)).to(dev)
        reset = torch.zeros_like(w[:, :-1]); reset[:, 0] = 1
        feats, _, _ = m.run(w[:, :-1], reset)
        logits = m.logits(feats).float()
        tot += nn.functional.cross_entropy(logits.reshape(-1, VOCAB), w[:, 1:].t().reshape(-1), reduction="sum").item()
    m.train()
    return tot / (n_win * T) / math.log(2)


def run(a):
    E = json.loads(os.environ["TS_ARGS"])
    set_extra(E)
    if E.get("params"):
        for size in SIZES:
            ff, cfg = build(a, "real", size, 0)
            tf, _ = build(a, "tf", size, 0)
            print(f"{size}: FlyFormer {n_params(ff):,}  transformer {n_params(tf):,} (layers {a.layers}, mlp {a.mlp_mult}, "
                  f"d_emb {cfg['d_emb']}), seq {cfg['seq']}")
        return
    arm, size, seed, lr = E["arm"], E["size"], int(E["seed"]), float(E["lr"])
    out, data = E["out"], E.get("data", "runs_tiny/data")
    tokens, B, n_win = float(E.get("tokens", 2e7)), int(E.get("batch", 32)), int(E.get("eval_windows", 1024))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, cfg = build(a, arm, size, seed)
    m.to(dev)
    T = cfg["seq"]
    tr = np.frombuffer(open(os.path.join(data, "train.bin"), "rb").read(), np.uint8)
    va = np.frombuffer(open(os.path.join(data, "valid.bin"), "rb").read(), np.uint8)
    steps = int(tokens // (B * T))
    warm = max(1, steps // 50)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    rng = np.random.default_rng(seed)
    log(f"{arm} {size} seed {seed} lr {lr} {extras(size) or ''}: {n_params(m):,} parameters, {steps} steps x {B} x {T} bytes, {dev}")
    curve, s0, spent = [], 0, 0.0
    state_f, save_every = os.path.join(out, "state.pt"), int(os.environ.get("TS_SAVE_EVERY", "0"))   # 0: no mid-run state
    if save_every and os.path.exists(state_f):             # resume a run that was stopped part-way
        st = torch.load(state_f, map_location=dev, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        s0, curve, spent = st["step"], st["curve"], st["seconds"]
        log(f"resumed from step {s0}")
    t0 = time.time() - spent
    for s in range(s0, steps):
        idx = rng.integers(0, len(tr) - T - 1, B)
        w = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in idx]).astype(np.int64)).to(dev, non_blocking=True)
        loss = step_loss(m, w[:, :-1], w[:, 1:])
        if not math.isfinite(loss.item()):
            log(f"step {s}: loss not finite, stopping (recorded as bits/byte = inf)")
            json.dump(dict(arm=arm, size=size, seed=seed, lr=lr, valid_bpb=float("inf"), diverged_at=s),
                      open(os.path.join(out, "result.json"), "w"))
            return
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (s + 1) % max(1, steps // 10) == 0 or s + 1 == steps:
            bpb = evaluate(m, va, T, 256, dev)
            curve.append([s + 1, (s + 1) * B * T, bpb])
            log(f"step {s + 1}/{steps} train {loss.item() / math.log(2):.3f} valid(256 win) {bpb:.4f} bits/byte "
                f"{(s + 1) * B * T / (time.time() - t0):,.0f} bytes/s")
        if save_every and (s + 1) % save_every == 0 and s + 1 < steps:
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=rng.bit_generator.state, step=s + 1, curve=curve, seconds=time.time() - t0), state_f + ".tmp")
            os.replace(state_f + ".tmp", state_f)
    final = evaluate(m, va, T, n_win, dev)
    res = dict(arm=arm, size=size, seed=seed, lr=lr, tokens=steps * B * T, batch=B, seq=T, params=n_params(m),
               extra=extras(size), tf_shape=[a.layers, a.mlp_mult] if arm == "tf" else None, valid_bpb=final, eval_windows=n_win, curve=curve, seconds=time.time() - t0)
    if E.get("save") == "1":                               # weights for the device apps (scripts/apple_pretrained.py)
        torch.save(m.state_dict(), os.path.join(out, "model.pt"))
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    if os.path.exists(state_f):
        os.remove(state_f)
    log(f"FINAL {arm} {size} seed {seed} lr {lr}: valid bits/byte {final:.4f} ({n_win} windows)")


if __name__ == "__main__":
    argv = sys.argv[1:]
    E = {"params": "--params" in argv}
    rest = []
    i = 0
    while i < len(argv):
        if argv[i] in OPTS:
            E[argv[i][2:].replace("-", "_")] = argv[i + 1]
            i += 2
        elif argv[i] == "--params":
            i += 1
        else:
            rest.append(argv[i]); i += 1
    os.environ["TS_ARGS"] = json.dumps(E)
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
