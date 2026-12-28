#!/usr/bin/env python3
"""Check an exported FlyFormer training program (.pte) against eager PyTorch, then train with it.

Same flags as phone_export_check.py (which wrote the .pte with the same seed, so the weights are identical).
  1. one batch: loss and every gradient, ExecuTorch vs eager (max relative error);
  2. STEPS steps of plain SGD on one fixed batch with ExecuTorch, and the same with eager: both losses must fall
     and agree; seconds per step on this CPU.

    FLYMIND_EXPORT_SAFE=1 PHONE_PTE=runs_phone/x.pte python scripts/phone_verify_pte.py <flymind flags>
"""
import os
import sys
import time

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import flymind as fm
from phone_export_check import SEQ, VOCAB, TrainStep

STEPS, LR = int(os.environ.get("PHONE_STEPS", 30)), float(os.environ.get("PHONE_LR", 0.5))


def verify(a):
    from executorch.extension.training import _load_for_executorch_for_training, get_sgd_optimizer
    tok = fm.load_tokenizer()
    g = fm.load_graph(a)
    torch.manual_seed(0)
    m = fm.FlyFormer(g, a, VOCAB or len(tok))
    m.ckpt = False
    step = TrainStep(m)
    V = VOCAB or len(tok)
    ids, tgt = torch.randint(0, V, (1, SEQ)), torch.randint(0, V, (1, SEQ))
    # the export script drew its own random batch after seeding: values differ, which does not matter here
    et = _load_for_executorch_for_training(os.environ["PHONE_PTE"])
    out = et.forward_backward("forward", (ids, tgt))
    loss_et = float(out[0])
    grads_et = et.named_gradients()
    loss = step(ids, tgt)
    loss.backward()
    worst, wname, matched = 0.0, "", 0
    for name, p in m.named_parameters():
        ge = grads_et.get(name, grads_et.get("m." + name))
        if ge is None or p.grad is None:
            continue
        matched += 1
        err = float((ge - p.grad).abs().max() / (p.grad.abs().max() + 1e-12))
        if err > worst:
            worst, wname = err, name
    print(f"1. loss: ExecuTorch {loss_et:.5f}, eager {loss.item():.5f}; "
          f"{matched} of {len(grads_et)} gradient tensors compared, worst relative error {worst:.2e} ({wname})")
    m.zero_grad(set_to_none=True)
    opt_et = get_sgd_optimizer(et.named_parameters(), LR, 0, 0, 0, False)
    opt = torch.optim.SGD(m.parameters(), lr=LR)
    t_et = t_eg = 0.0
    curve = []
    for s in range(STEPS):
        t = time.time()
        le = float(et.forward_backward("forward", (ids, tgt))[0])
        opt_et.step(et.named_gradients())
        t_et += time.time() - t
        t = time.time()
        l = step(ids, tgt)
        l.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        t_eg += time.time() - t
        curve.append((le, l.item()))
    print(f"2. {STEPS} SGD steps (lr {LR}) on one batch: ExecuTorch loss {curve[0][0]:.3f} -> {curve[-1][0]:.3f}, "
          f"eager {curve[0][1]:.3f} -> {curve[-1][1]:.3f}; "
          f"{t_et / STEPS:.3f} s/step ExecuTorch, {t_eg / STEPS:.3f} s/step eager ({torch.get_num_threads()} threads)")


if __name__ == "__main__":
    fm.cmd_params = verify
    sys.argv = [sys.argv[0], "params"] + sys.argv[1:]
    fm.main()
