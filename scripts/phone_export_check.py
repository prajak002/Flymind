#!/usr/bin/env python3
"""Can a phone-sized FlyFormer be exported for on-device training?

Builds FlyFormer with the given flymind.py flags (CPU, real connectome), then tries:
  1. eager forward + backward, as the reference;
  2. torch.export of the training step (tokens, targets -> loss), the input both ExecuTorch and ONNX Runtime start from;
  3. ExecuTorch's joint forward-backward graph (_export_forward_backward), if executorch is installed;
     PHONE_XNNPACK=1 delegates what it can to XNNPACK (weights kept outside, so optimizer updates reach them).
Prints parameters, the fp32 training memory of weights + grads + AdamW state, and the first op that fails.

    python scripts/phone_export_check.py --preset s-flyformer-1 --pop-dim 16 --layers 4 --d-emb 128 --tokenizer smol49k
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
import torch.nn as nn
import flymind as fm

SEQ = int(os.environ.get("PHONE_SEQ", 128))
VOCAB = int(os.environ.get("PHONE_VOCAB", 0))   # speed tests only: override the tokenizer's vocabulary size


class TrainStep(nn.Module):
    """tokens [B, T], targets [B, T] -> mean next-token loss; one document per row, no carried state."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, targets):
        reset = torch.zeros_like(ids)
        reset[:, 0] = 1
        feats, _, lb = self.m.run(ids, reset)                     # feats [T, B, D]
        logits = self.m.logits(feats.transpose(0, 1))            # [B, T, V]
        return nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1)) + lb


def check(a):
    tok = fm.load_tokenizer()
    g = fm.load_graph(a)
    torch.manual_seed(0)
    m = fm.FlyFormer(g, a, VOCAB or len(tok))
    m.ckpt = False
    n = sum(p.numel() for p in m.parameters())
    emb = m.emb.weight.numel()
    print(f"FlyFormer: {n:,} parameters ({emb:,} in the tied embedding, vocab {VOCAB or len(tok):,}); "
          f"fp32 weights + grads + AdamW = {16 * n / 2**20:.0f} MiB before activations; seq {SEQ}")
    step = TrainStep(m)
    V = VOCAB or len(tok)
    ids = torch.randint(0, V, (1, SEQ))
    tgt = torch.randint(0, V, (1, SEQ))
    t = time.time()
    loss = step(ids, tgt)
    loss.backward()
    print(f"1. eager forward+backward ok: loss {loss.item():.3f}, {time.time() - t:.1f}s on CPU")
    m.zero_grad(set_to_none=True)
    try:
        t = time.time()
        ep = torch.export.export(step, (ids, tgt), strict=False)
        ops = sorted({str(nd.target) for nd in ep.graph.nodes if nd.op == "call_function"})
        print(f"2. torch.export ok ({time.time() - t:.1f}s): {len(ops)} distinct ops")
        print("   ops:", ", ".join(o.replace("aten.", "") for o in ops))
    except Exception:
        print("2. torch.export FAILED:")
        traceback.print_exc(limit=6)
        return
    try:
        from executorch.exir import to_edge
        from torch.export.experimental import _export_forward_backward
    except Exception as e:
        print(f"3. skipped: executorch not importable ({e.__class__.__name__}: {e})")
        return
    try:
        joint = _export_forward_backward(torch.export.export(step, (ids, tgt), strict=True))
        if os.environ.get("PHONE_XNNPACK") == "1":
            # XNNPACK packs static weights once at load: training needs them kept outside the delegate
            from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
            from executorch.exir import to_edge_transform_and_lower
            part = XnnpackPartitioner(force_non_static_weights_for_f32_linear=True)
            prog = to_edge_transform_and_lower(joint, partitioner=[part]).to_executorch()
        else:
            prog = to_edge(joint).to_executorch()
        out = os.environ.get("PHONE_PTE", "")
        if out:
            with open(out, "wb") as f:
                prog.write_to_file(f)
        print(f"3. ExecuTorch joint graph ok{': wrote ' + out if out else ''}")
    except Exception:
        print("3. ExecuTorch joint graph FAILED:")
        traceback.print_exc(limit=8)


if __name__ == "__main__":
    fm.cmd_params = check                      # reuse flymind.py's own flag parsing and presets
    sys.argv = [sys.argv[0], "params"] + sys.argv[1:]
    fm.main()
