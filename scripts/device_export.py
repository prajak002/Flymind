#!/usr/bin/env python3
"""Export a byte-level FlyFormer as an ExecuTorch training program for the watch / phone app, and verify it.

The program has one method, forward(ids [1, T] int64, targets [1, T] int64) -> (loss, logits [T, 256]):
  * training: run it, then SGD.step(namedGradients) on the device;
  * generation: run it with dummy targets and skip the optimizer step, reading the logits at the last prompt
    position (causal, so padding after the prompt changes nothing). Training and generation use the same weights.
Vocabulary = 256 raw bytes, so the device needs no tokenizer and loss / ln 2 is bits per byte.

Export (in an environment with the app's ExecuTorch, 1.5.1) writes:
  <out>.pte     the training program (XNNPACK-delegated matmuls, weights kept outside the delegate)
  <out>.json    manifest: config, T, vocab, parameter count, optimizer defaults, a self-test batch with its loss
  <out>.ref.pt  the exported weights and the self-test batch
--check (in any environment whose ExecuTorch Python runtime works; 1.5.1's training bindings fail even on one
linear layer) runs the program against eager PyTorch on those weights: loss, every gradient, logits, and 20 steps
of SGD with momentum (the optimizer the Android API provides), and records the result in the manifest.

Needs FLYMIND_EXPORT_SAFE=1, executorch matching the app's runtime (1.5.1), and the connectome (--data-dir).
    FLYMIND_EXPORT_SAFE=1 python scripts/device_export.py --size watch --out runs_phone/device/watch
    FLYMIND_EXPORT_SAFE=1 python scripts/device_export.py --check --out runs_phone/device/watch
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
import torch.nn as nn
import flymind as fm

SIZES = {   # FlyFormer: 1 male brain, 64 populations (the connectome's population graph), byte vocabulary
    "watch": dict(pop_dim=16, layers=4, d_emb=128, seq=128),
    "phone": dict(pop_dim=32, layers=6, d_emb=256, seq=256),
}
VOCAB = 256


def apply_set(a):
    """--set "k=v;k=v": model options on top of the size (several brains, central complex, mushroom body)."""
    for item in filter(None, (t.strip() for t in os.environ.get("DEVICE_SET", "").split(";"))):
        k, v = item.split("=", 1)
        assert hasattr(a, k), f"--set: unknown model option {k}"
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        setattr(a, k, v)


class DeviceStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, targets):
        reset = torch.zeros_like(ids)
        reset[:, 0] = 1
        feats, _, lb = self.m.run(ids, reset)                     # [T, 1, D]
        logits = self.m.logits(feats[:, 0])                      # [T, V]
        loss = nn.functional.cross_entropy(logits.float(), targets[0]) + lb
        return loss, logits.detach()


def export(a, size, out, steps=20, lr=0.3, momentum=0.9):
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from torch.export.experimental import _export_forward_backward
    assert fm.EXPORT_SAFE, "set FLYMIND_EXPORT_SAFE=1"
    cfg = SIZES[size]
    for k in ("pop_dim", "layers", "d_emb"):
        setattr(a, k, cfg[k])
    apply_set(a)
    T = cfg["seq"]
    g = fm.load_graph(a)
    torch.manual_seed(0)
    m = fm.FlyFormer(g, a, VOCAB)
    m.ckpt = False
    n = sum(p.numel() for p in m.parameters())
    step = DeviceStep(m)
    gen = torch.Generator().manual_seed(1)
    ids, tgt = torch.randint(0, VOCAB, (1, T), generator=gen), torch.randint(0, VOCAB, (1, T), generator=gen)
    t0 = time.time()
    joint = _export_forward_backward(torch.export.export(step, (ids, tgt), strict=True))
    part = XnnpackPartitioner(force_non_static_weights_for_f32_linear=True)
    prog = to_edge_transform_and_lower(joint, partitioner=[part]).to_executorch()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".pte", "wb") as f:
        prog.write_to_file(f)
    print(f"{size}: FlyFormer {n:,} parameters, seq {T}, vocab {VOCAB}; exported in {time.time() - t0:.0f}s, "
          f"{os.path.getsize(out + '.pte') / 2**20:.1f} MiB")
    with torch.no_grad():
        ref_loss, ref_logits = step(ids, tgt)
    torch.save({"state": m.state_dict(), "ids": ids, "tgt": tgt}, out + ".ref.pt")
    man = {"arch": "flyformer", "size": size, "set": os.environ.get("DEVICE_SET", ""), "params": n, "seq": T, "vocab": VOCAB, "pte": os.path.basename(out) + ".pte",
           "config": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in m.cfg.items()},
           "optimizer": {"name": "sgd", "lr": lr, "momentum": momentum},
           "outputs": ["loss (nats per byte)", "logits [seq, vocab], detached"],
           # the app runs this batch at start-up and compares: proves the device runtime computes the same loss
           "selftest": {"ids": ids[0].tolist(), "targets": tgt[0].tolist(), "loss": float(ref_loss),
                        "logit0_argmax": int(ref_logits[0].argmax())},
           "exported_with": {"executorch": __import__("importlib.metadata").metadata.version("executorch"),
                             "torch": torch.__version__}}
    json.dump(man, open(out + ".json", "w"), indent=1)
    print(f"  wrote {out}.pte, {out}.json, {out}.ref.pt; self-test loss {float(ref_loss):.5f}")


def check(a, out, steps=20):
    """Run the program in this environment's ExecuTorch runtime against eager PyTorch on the exported weights."""
    from executorch.extension.training import _load_for_executorch_for_training, get_sgd_optimizer
    man = json.load(open(out + ".json"))
    cfg = SIZES[man["size"]]
    for k in ("pop_dim", "layers", "d_emb"):
        setattr(a, k, cfg[k])
    os.environ["DEVICE_SET"] = man.get("set", "")
    apply_set(a)
    g = fm.load_graph(a)
    m = fm.FlyFormer(g, a, VOCAB)
    ref = torch.load(out + ".ref.pt")
    m.load_state_dict(ref["state"])
    m.ckpt = False
    step = DeviceStep(m)
    ids, tgt = ref["ids"], ref["tgt"]
    lr, momentum = man["optimizer"]["lr"], man["optimizer"]["momentum"]
    et = _load_for_executorch_for_training(out + ".pte")
    o = et.forward_backward("forward", (ids, tgt))
    loss_e, logits_e = step(ids, tgt)
    loss_e.backward()
    ge = et.named_gradients()
    worst, matched = 0.0, 0
    for name, p in m.named_parameters():
        x = ge.get("m." + name, ge.get(name))
        if x is None or p.grad is None:
            continue
        matched += 1
        # relative to the tensor's largest gradient, with a floor of 1e-6: a gradient that is zero up to rounding
        # (the router's at initialisation, about 5e-9) has no meaningful relative error
        err = float((x - p.grad).abs().max() / max(float(p.grad.abs().max()), 1e-6))
        if err > 1e-2:
            print(f"  gradient differs: {name} relative error {err:.1e}, largest eager gradient {float(p.grad.abs().max()):.1e}")
        worst = max(worst, err)
    logit_err = float((o[1] - logits_e).abs().max())
    m.zero_grad(set_to_none=True)
    opt_et = get_sgd_optimizer(et.named_parameters(), lr, momentum, 0, 0, False)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=momentum)
    ce, cg, t_et = [], [], 0.0
    for _ in range(steps):
        t = time.time()
        ce.append(float(et.forward_backward("forward", (ids, tgt))[0]))
        opt_et.step(et.named_gradients())
        t_et += time.time() - t
        l, _ = step(ids, tgt)
        l.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        cg.append(l.item())
    drift = max(abs(x - y) / abs(y) for x, y in zip(ce, cg))      # relative: momentum amplifies float rounding
    ok = (matched == len(ge) and worst < 1e-2 and logit_err < 1e-3 and drift < 1e-2 and ce[-1] < ce[0]
          and abs(float(o[0]) - man["selftest"]["loss"]) < 1e-4)
    print(f"{man['size']}: {matched}/{len(ge)} gradients, worst relative error {worst:.1e}; logits max error {logit_err:.1e}; "
          f"self-test loss {float(o[0]):.5f} vs {man['selftest']['loss']:.5f}; {steps} SGD steps (lr {lr}, momentum "
          f"{momentum}) {ce[0]:.3f} -> {ce[-1]:.3f}, eager {cg[0]:.3f} -> {cg[-1]:.3f}, max relative drift {drift:.1e}; "
          f"{t_et / steps * 1000:.0f} ms/step here -> {'PASS' if ok else 'FAIL'}")
    man["check"] = {"gradients": f"{matched}/{len(ge)}", "worst_rel_grad_err": worst, "logit_err": logit_err,
                    "sgd_drift": drift, "passed": ok, "ms_per_step_check_host": round(t_et / steps * 1000),
                    "runtime": __import__("importlib.metadata").metadata.version("executorch")}
    json.dump(man, open(out + ".json", "w"), indent=1)
    if not ok:
        raise SystemExit("check failed: do not ship this program")


def main_hook(a):
    out = os.environ["DEVICE_OUT"]
    check(a, out) if os.environ.get("DEVICE_CHECK") == "1" else export(a, os.environ["DEVICE_SIZE"], out)


if __name__ == "__main__":
    argv = sys.argv[1:]
    size = argv[argv.index("--size") + 1] if "--size" in argv else "watch"
    out = argv[argv.index("--out") + 1] if "--out" in argv else f"runs_phone/{size}"
    if "--check" in argv:
        os.environ["DEVICE_CHECK"] = "1"
        argv.remove("--check")
    KEYS = ("--size", "--out", "--set")
    rest = [x for i, x in enumerate(argv) if x not in KEYS and (i == 0 or argv[i - 1] not in KEYS)]
    os.environ["DEVICE_SIZE"], os.environ["DEVICE_OUT"] = size, out
    if "--set" in argv:
        os.environ["DEVICE_SET"] = argv[argv.index("--set") + 1]
    fm.cmd_params = main_hook
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
