#!/usr/bin/env python3
"""Learning-rate sweep for on-device SGD (the only optimizer the ExecuTorch Android API has), in eager PyTorch.

Same model, batch (1 x seq random windows of train.bin) and optimizer as the app, on the box CPU.
Reports held-out bits/byte on valid.bin after STEPS steps for each (lr, momentum, clip).
    python scripts/device_lr_sweep.py --size watch --steps 600 --data runs_phone/device
"""
import itertools
import math
import os
import sys
import time

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import flymind as fm
from device_export import SIZES, VOCAB, DeviceStep


def run(a):
    size, steps, data = os.environ["SW_SIZE"], int(os.environ["SW_STEPS"]), os.environ["SW_DATA"]
    cfg = SIZES[size]
    for k in ("pop_dim", "layers", "d_emb"):
        setattr(a, k, cfg[k])
    T = cfg["seq"]
    tr = np.frombuffer(open(os.path.join(data, "train.bin"), "rb").read(), np.uint8)
    va = np.frombuffer(open(os.path.join(data, "valid.bin"), "rb").read(), np.uint8)
    g = fm.load_graph(a)
    grid = [(lr, mom, clip) for lr, mom, clip in itertools.product([0.03, 0.1, 0.3, 1.0], [0.9], [0.0, 1.0])]
    for lr, mom, clip in grid:
        torch.manual_seed(0)
        m = fm.FlyFormer(g, a, VOCAB)
        m.ckpt = False
        st = DeviceStep(m)
        opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=mom)
        rng = np.random.default_rng(0)
        t0, bad = time.time(), False
        for s in range(steps):
            i = rng.integers(0, len(tr) - T - 1)
            x = torch.from_numpy(tr[i:i + T + 1].astype(np.int64))
            loss, _ = st(x[None, :-1], x[None, 1:])
            if not math.isfinite(loss.item()):
                bad = True
                break
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            tot, n = 0.0, 0
            for i in range(0, min(len(va) - T - 1, 64 * T), T):
                x = torch.from_numpy(va[i:i + T + 1].astype(np.int64))
                tot += st(x[None, :-1], x[None, 1:])[0].item()
                n += 1
        bpb = float("nan") if bad else tot / n / math.log(2)
        print(f"{size} lr {lr:<5} momentum {mom} clip {clip}: valid bits/byte {bpb:.3f} after {steps} steps "
              f"({steps * T / 1e3:.0f}k bytes, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    get = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    os.environ.update(SW_SIZE=get("--size", "watch"), SW_STEPS=get("--steps", "600"), SW_DATA=get("--data", "runs_phone/device"))
    rest = [x for i, x in enumerate(argv) if x not in ("--size", "--steps", "--data") and (i == 0 or argv[i - 1] not in ("--size", "--steps", "--data"))]
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
