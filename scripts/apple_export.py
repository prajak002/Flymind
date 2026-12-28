#!/usr/bin/env python3
"""Export a byte-level FlyFormer for the Apple apps (apple/): weights, graph and a PyTorch self-test.

The Apple apps do not use ExecuTorch: FlyBrainCore (apple/Sources/FlyBrainCore) is a plain Swift + Accelerate port of
the same model that scripts/device_export.py exports for Android (FLYMIND_EXPORT_SAFE=1 code path, one brain, byte
vocabulary, loss = cross-entropy + lb where lb = 0 for one brain). Its forward and backward passes are written by
hand, so this script also writes what `swift test` checks them against.

Writes, for --size tiny | watch | phone (raw float32 little-endian, tensors concatenated in the manifest's order):
  <out>.json        manifest: config, sensory / descending / modulatory populations, parameter names and shapes,
                    self-test batch, its loss, and the loss after each of 5 AdamW steps on that batch
  <out>.init.bin    fresh initial weights (what the app trains from)
  <out>.graph.bin   population graph: mask (0/1), log prior, Dale sign, each [P, P]
  <out>.st.bin      self-test weights: the initial weights with every zero-initialised tensor filled with noise,
                    so that every gradient is non-zero (at init Wo_t, Wo_s and W2 are 0 and block most gradients)
  <out>.grads.bin   PyTorch's gradient of the self-test loss for every parameter, at the self-test weights

The AdamW here is the app's (and android/core's FlyBrain.kt's): PyTorch defaults (betas 0.9 / 0.999, eps 1e-8),
decoupled weight decay on every tensor, global-norm clipping to `clip`.

CPU only. Needs the connectome (--data-dir, default data/male_cns):
    CUDA_VISIBLE_DEVICES= python scripts/apple_export.py --size watch --out runs_phone/apple/watch
"""
import json
import math
import os
import sys

os.environ.setdefault("FLYMIND_EXPORT_SAFE", "1")
sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch
import torch.nn as nn
import flymind as fm

SIZES = {   # watch / phone: identical to scripts/device_export.py. tiny: for the unit test (2 temporal heads per population)
    "tiny": dict(pop_dim=8, layers=2, d_emb=32, seq=24, pop_head_dim=4),
    "watch": dict(pop_dim=16, layers=4, d_emb=128, seq=128),
    "phone": dict(pop_dim=32, layers=6, d_emb=256, seq=256),
}
# --set "k=v;k=v": model options on top of the size, e.g. the multi-brain, multi-attention brains (docs/MULTI_SPEC.md):
#   brains=2;cx_at=0,1,2;cx_dim=128;cx_heads=4;mb_at=0,2;mb_keys=512;mb_heads=4;mb_vdim=32
TINY_MULTI = "brains=2;cx_at=0;cx_dim=16;cx_heads=2;mb_at=0;mb_keys=32;mb_heads=2;mb_frac=0.25;mb_vdim=4"


def parse_set(text):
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
VOCAB = 256
ADAMW = dict(lr=3e-3, clip=1.0, wd=0.01, b1=0.9, b2=0.999, eps=1e-8)


def step_loss(m, ids, tgt):
    """DeviceStep of scripts/device_export.py: loss = cross-entropy (nats per byte) + lb."""
    reset = torch.zeros_like(ids)
    reset[:, 0] = 1
    feats, _, lb = m.run(ids, reset)
    logits = m.logits(feats[:, 0])
    return nn.functional.cross_entropy(logits.float(), tgt[0]) + lb, logits


def adamw_step(params, state, a, t):
    """android/core FlyBrain.kt AdamW, in float32."""
    with torch.no_grad():
        norm = math.sqrt(sum(float((p.grad.double() ** 2).sum()) for p in params))
        scale = a["clip"] / norm if a["clip"] > 0 and norm > a["clip"] else 1.0
        bc1, bc2 = 1 - a["b1"] ** t, 1 - a["b2"] ** t
        for p, (mm, vv) in zip(params, state):
            g = p.grad * scale
            mm.mul_(a["b1"]).add_(g, alpha=1 - a["b1"])
            vv.mul_(a["b2"]).add_(g * g, alpha=1 - a["b2"])
            p.mul_(1 - a["lr"] * a["wd"])
            p.sub_(a["lr"] * (mm / bc1) / ((vv / bc2).sqrt() + a["eps"]))


def write(path, tensors):
    with open(path, "wb") as f:
        for t in tensors:
            f.write(t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())


def exact_grads(m, ids, tgt):
    """FlyFormer-S gradients in float64 with the state recurrence h_t = a_t h_{t-1} + b_t done directly.
    PyTorch's float32 path sums the recurrence in log space (f5_scan); at window 128 / 256 its gradients are off by
    1e-3 / 4e-3 of a tensor's largest gradient, while the direct recurrence (what the device runs) is within 1e-4 of
    float64. So float64 is the reference the device is tested against."""
    import copy

    def direct_scan(la, b):
        a, h, outs = la.exp(), torch.zeros_like(b[:, :, 0]), []
        for t in range(b.shape[2]):
            h = a[:, :, t] * h + b[:, :, t]
            outs.append(h)
        return torch.stack(outs, 2)
    md = copy.deepcopy(m).double()
    keep_scan, keep_float = fm.f5_scan, torch.Tensor.float
    fm.f5_scan, torch.Tensor.float = direct_scan, (lambda self: self)   # the model's .float() casts would drop precision
    try:
        reset = torch.zeros_like(ids)
        reset[:, 0] = 1
        feats, _, _ = md.run(ids, reset)
        nn.functional.cross_entropy(md.logits(feats[:, 0]), tgt[0]).backward()
    finally:
        fm.f5_scan, torch.Tensor.float = keep_scan, keep_float
    return [p.grad for p in md.parameters()]


def selftest_files(m, params, out, T, exact=False):
    """Writes <out>.st.bin and <out>.grads.bin; returns the losses (before and after 5 AdamW steps) and the batch."""
    # ---- self-test weights: every tensor perturbed, zero-initialised ones filled, so every gradient is exercised
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.numel() == 1:
                p.fill_(0.5)
            elif float(p.abs().max()) == 0:
                fan = p.shape[-2] if p.dim() >= 2 and p.shape[-2] > 1 else 1
                p.copy_(torch.randn(p.shape, generator=gen) * (0.3 / math.sqrt(fan) if fan > 1 else 0.1))
            else:
                p.add_(torch.randn(p.shape, generator=gen) * 0.05 * float(p.std() if p.std() > 0 else 1.0))
    write(out + ".st.bin", params)
    rg = torch.Generator().manual_seed(1)
    ids, tgt = torch.randint(0, VOCAB, (1, T), generator=rg), torch.randint(0, VOCAB, (1, T), generator=rg)
    loss, logits = step_loss(m, ids, tgt)
    loss.backward()
    missing = [nm for nm, p in m.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for {missing}"
    write(out + ".grads.bin", exact_grads(m, ids, tgt) if exact else [p.grad for p in params])
    zero = [nm for nm, p in m.named_parameters() if float(p.grad.abs().max()) == 0]
    losses = [float(loss)]
    state = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    for t in range(1, 6):
        adamw_step(params, state, ADAMW, t)
        for p in params:
            p.grad = None
        l, _ = step_loss(m, ids, tgt)
        l.backward()
        losses.append(float(l))

    return losses, ids, tgt, logits, zero


def export_slice(m, size, out, T):
    """FlyFormer-S (src/flymind.py FlySlice) for apple/Sources/FlyBrainCore/FlySliceModel.swift."""
    b0 = m.blocks[0]
    assert not m.strict and b0.use_state and b0.use_cx and b0.use_dan, "the Swift port covers --fs-io full with state, cx and dan on"
    for b in m.blocks:
        assert torch.equal(b.M, b0.M) and torch.equal(b.own, b0.own) and torch.equal(b.sign, b0.sign)
        assert b.rho.requires_grad, "the Swift port covers learned synapse strengths only"
    names = [n for n, _ in m.named_parameters()]
    params = [p for _, p in m.named_parameters()]
    n = sum(p.numel() for p in params)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    base = os.path.basename(out)
    write(out + ".init.bin", params)
    write(out + ".graph.bin", [b0.M, b0.own, b0.sign])                 # each [D, D]: wiring, same population, Dale sign
    losses, ids, tgt, logits, zero = selftest_files(m, params, out, T, exact=True)
    D = int(m.D)
    c = {"K": 1, "P": int(m.pg_info["P"]), "d": 0, "D": D, "layers": len(m.blocks), "seq": T, "vocab": VOCAB,
         "th": 0, "sh": 0, "f": 0, "membrane": 0, "n_in": 0, "n_out": 0}
    sl = {"heads": int(b0.attn.h), "head_dim": int(b0.attn.hd), "hidden": int(b0.mlp.down.in_features),
          "cx": b0.cx.tolist(), "dan": b0.dan.tolist()}
    man = {"format": "flybrain-apple-2", "arch": "flyslice", "size": size, "params_total": n, "config": c, "slice": sl,
           "inp": [], "outp": [], "mod": [], "lb": 0.0,
           "params": [{"name": nm, "shape": list(p.shape), "count": p.numel()} for nm, p in zip(names, params)],
           "init_weights": base + ".init.bin", "graph": base + ".graph.bin",
           "selftest": {"weights": base + ".st.bin", "grads": base + ".grads.bin",
                        "ids": ids[0].tolist(), "targets": tgt[0].tolist(), "loss": losses[0],
                        "losses_after_steps": losses, "adamw": ADAMW,
                        "logits_row0": [float(x) for x in logits[0, :8]], "zero_grads": zero,
                        "grads_from": "float64, direct state recurrence"},
           "flyformer_config": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                                for k, v in m.cfg.items()},
           "pg_info": m.pg_info, "torch": torch.__version__}
    json.dump(man, open(out + ".json", "w"), indent=1)
    print(f"{size} (FlyFormer-S): {n:,} parameters, D {D} layers {c['layers']} seq {T}, {sl['heads']} heads of {sl['head_dim']}, "
          f"{len(sl['cx'])} central-complex dims, {len(sl['dan'])} dopamine dims; self-test loss {losses[0]:.5f}, after 5 AdamW "
          f"steps {losses[-1]:.5f}; tensors with an all-zero gradient: {zero or 'none'}; wrote {out}.*")


def export(a, size, out):
    cfg = SIZES[size]
    for k in ("pop_dim", "layers", "d_emb"):
        setattr(a, k, cfg[k])
    if "pop_head_dim" in cfg:
        a.pop_head_dim = cfg["pop_head_dim"]
    for k, v in parse_set(os.environ.get("APPLE_SET", "")).items():
        assert hasattr(a, k), f"--set: unknown model option {k}"
        setattr(a, k, v)
    T = int(os.environ.get("APPLE_SEQ") or cfg["seq"])                 # --seq: window of the brain (512 for the large brains)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    g = fm.load_graph(a)
    torch.manual_seed(0)
    sliced = a.arch == "flyslice"                                     # FlyFormer-S: see apple/tools/reference_slice.py
    m = (fm.FlySlice if sliced else fm.FlyFormer)(g, a, VOCAB)
    m.ckpt = False
    if sliced:
        return export_slice(m, size, out, T)
    assert m.topk == m.K, "the Swift port covers top_k = brains only (every brain hears every byte)"
    for cxm in m.cx.values():
        assert not cxm.wall and cxm.mlp is None, "the Swift port covers cx_write=cx without the MLP only"
    b0 = m.blocks[0]
    assert b0.E == 0 and b0.act == "relu2", "the Swift port covers the dense relu2 population MLP only"
    for b in m.blocks:
        assert torch.equal(b.neg, b0.neg) and torch.equal(b.prior, b0.prior) and torch.equal(b.dale, b0.dale)
    names = [n for n, _ in m.named_parameters()]
    params = [p for _, p in m.named_parameters()]
    n = sum(p.numel() for p in params)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    base = os.path.basename(out)

    write(out + ".init.bin", params)
    mask = torch.isfinite(b0.neg).float()
    write(out + ".graph.bin", [mask, b0.prior, b0.dale])

    losses, ids, tgt, logits, zero = selftest_files(m, params, out, T)
    L = len(m.blocks)
    assert all(i < L for i in m.cx_at + m.mb_at), "cx_at / mb_at beyond the last hop"
    cx = mb = None
    if m.cx_at:
        c0 = m.cx[str(m.cx_at[0])]
        cx = {"at": m.cx_at, "idx": c0.idx.tolist(), "dim": int(c0.up.out_features), "heads": int(c0.H)}
        assert (cx["dim"] // cx["heads"]) % 2 == 0
    if m.mb_at:
        m0 = m.mb[str(m.mb_at[0])]
        mb = {"at": m.mb_at, "kc": m0.kc.tolist(), "mbon": m0.mbon.tolist(), "dan": m0.dan.tolist(),
              "heads": int(m0.H), "keys": int(m0.K), "keep": int(m0.keep), "vdim": int(m0.vd)}
    c = {"K": int(m.K), "P": int(m.Pn), "d": int(m.d), "D": int(m.D), "layers": len(m.blocks), "seq": T, "vocab": VOCAB,
         "th": int(b0.th), "sh": int(b0.sh), "f": int(b0.W1.shape[-1]),
         "membrane": int(b0.membrane.shape[0]) if b0.membrane is not None else 0,
         "n_in": int(m.n_in) * int(m.K), "n_out": int(len(m.outp))}
    man = {"format": "flybrain-apple-2", "size": size, "params_total": n, "config": c, "cx": cx, "mb": mb,
           "lb": 1.0 if m.K > 1 else 0.0,   # load-balance term of the loss: exactly 1 when every brain hears every byte
           "inp": m.inp.tolist(), "outp": m.outp.tolist(), "mod": b0.mod_idx.tolist(),
           "params": [{"name": nm, "shape": list(p.shape), "count": p.numel()} for nm, p in zip(names, params)],
           "init_weights": base + ".init.bin", "graph": base + ".graph.bin",
           "selftest": {"weights": base + ".st.bin", "grads": base + ".grads.bin",
                        "ids": ids[0].tolist(), "targets": tgt[0].tolist(), "loss": losses[0],
                        "losses_after_steps": losses, "adamw": ADAMW,
                        "logits_row0": [float(x) for x in logits[0, :8]], "zero_grads": zero},
           "flyformer_config": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                                for k, v in m.cfg.items()},
           "torch": torch.__version__}
    json.dump(man, open(out + ".json", "w"), indent=1)
    print(f"{size}: {n:,} parameters, P {c['P']} d {c['d']} D {c['D']} layers {c['layers']} seq {T}, "
          f"{len(man['mod'])} modulatory populations; self-test loss {losses[0]:.5f}, after 5 AdamW steps "
          f"{losses[-1]:.5f}; tensors with an all-zero gradient: {zero or 'none'}; wrote {out}.*")


def main_hook(a):
    export(a, os.environ["APPLE_SIZE"], os.environ["APPLE_OUT"])


if __name__ == "__main__":
    argv = sys.argv[1:]
    size = argv[argv.index("--size") + 1] if "--size" in argv else "watch"
    out = argv[argv.index("--out") + 1] if "--out" in argv else f"runs_phone/apple/{size}"
    sets = argv[argv.index("--set") + 1] if "--set" in argv else ""
    os.environ["APPLE_SEQ"] = argv[argv.index("--seq") + 1] if "--seq" in argv else ""
    KEYS = ("--size", "--out", "--set", "--seq")
    rest = [x for i, x in enumerate(argv) if x not in KEYS and (i == 0 or argv[i - 1] not in KEYS)]
    os.environ["APPLE_SIZE"], os.environ["APPLE_OUT"], os.environ["APPLE_SET"] = size, out, sets
    fm.cmd_params = main_hook
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
