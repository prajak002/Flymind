#!/usr/bin/env python3
"""Export a duet run's chat brains (scripts/duet.py -> <run>/watch.pt, phone.pt) as ExecuTorch inference programs
for the Android chat app (android/chat), and check them against eager PyTorch.

One .pte per brain with one method per window length, t<T>(ids [1, T] int64) -> logits [T, 256]. The model is
causal, so the app pads the conversation to the smallest T that holds it and reads the row of the last real byte;
short conversations then cost a short forward pass. No cache between bytes: every byte is a full pass.
Conversation format (scripts/dialogue_corpus.py): 0x01 person 0x02 brain 0x01 ... 0x03.

Export (ExecuTorch matching the app, 1.5.1) writes <out>/<size>.pte and <out>/<size>.json (manifest: parameters,
lengths, a self-test conversation with the eager logits of its last byte for every length).
--check (any environment whose ExecuTorch Python runtime works) runs every method against eager PyTorch, times it,
generates replies through the exported program and records all of it in the manifest.
    python scripts/chat_export.py runs_duet/C-real --out runs_chat [--lens 64,128,256,512] [--check] --data-dir ...
"""
import json
import math
import os
import sys
import time

os.environ["FLYMIND_EXPORT_SAFE"] = "1"
sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn

import flymind as fm
import tiny_sweep as ts

VOCAB = 256
SELFTEST = "kya kar rahe ho aaj?"
PROMPTS = ["hi, kaise ho?", "aaj kya khaya tumne?", "kemon acho?", "ami aaj khub tired", "what are you doing today?",
           "mujhe neend nahi aa rahi"]


def scan_blocks(la, b, K=16):
    """fm.f5_scan (h_t = a_t * h_{t-1} + b_t along dim 2, la = log a_t <= 0) without logcumsumexp, which ExecuTorch
    has no kernel for. Exact: inside blocks of K steps every term is weighted by exp(sum of la) <= 1 directly, and one
    carried state links the blocks. T must be a multiple of K."""
    shape = la.shape
    T, D = shape[2], shape[3]
    la, b = la.float().reshape(-1, T // K, K, D), b.float().reshape(-1, T // K, K, D)
    A = la.cumsum(2)                                                     # [N, blocks, K, D], within the block
    tri = torch.tril(torch.ones(K, K, dtype=torch.bool))[:, :, None]
    w = torch.exp(torch.where(tri, A[:, :, :, None, :] - A[:, :, None, :, :], torch.full((), -1e4)))
    local = (w * b[:, :, None, :, :]).sum(3)                             # state from this block's own inputs
    decay = torch.exp(A)
    carry, out = torch.zeros_like(local[:, 0, 0]), []
    for j in range(T // K):
        out.append(local[:, j] + decay[:, j] * carry[:, None, :])
        carry = out[-1][:, K - 1]
    return torch.stack(out, 1).reshape(shape)


class ChatStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        reset = torch.zeros_like(ids)
        reset[:, 0] = 1
        feats, _, _ = self.m.run(ids, reset)                     # [T, 1, D]
        return self.m.logits(feats[:, 0]).float()                # [T, V]


def load(a, run, size):
    res = json.load(open(os.path.join(run, "result.json")))
    ts.set_extra({"set_watch": ";".join(f"{k}={v}" for k, v in (res.get("extra_watch") or {}).items()),
                  "set_phone": ";".join(f"{k}={v}" for k, v in (res.get("extra_phone") or {}).items())})
    m, _ = ts.build(a, "tf" if res.get("brain") == "tf" else res.get("wiring", "real"), size, int(res.get("wiring_seed", res.get("seed", 1))))
    m.load_state_dict(torch.load(os.path.join(run, size + ".pt"), map_location="cpu"))
    m.ckpt = False
    return m.eval(), res


def padded(ctx, T):
    return torch.tensor([list(ctx) + [0] * (T - len(ctx))], dtype=torch.long)


def export(a, E):
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    lens = [int(x) for x in E["lens"].split(",")]
    os.makedirs(E["out"], exist_ok=True)
    ctx = b"\x01" + SELFTEST.encode() + b"\x02"
    for size in E["sizes"].split(","):
        m, res = load(a, E["run"], size)
        step = ChatStep(m)
        n = sum(p.numel() for p in m.parameters())
        t0 = time.time()
        with torch.no_grad():
            rows = {str(T): step(padded(ctx, T))[len(ctx) - 1].tolist() for T in lens}       # the model as trained
            scan, fm.f5_scan = fm.f5_scan, scan_blocks
            err = max(float((step(padded(ctx, T))[len(ctx) - 1] - torch.tensor(rows[str(T)])).abs().max()) for T in lens)
            assert err < 1e-3, f"block scan differs from f5_scan by {err}"
            eps = {f"t{T}": torch.export.export(step, (padded(ctx, T),), strict=True) for T in lens}
            prog = to_edge_transform_and_lower(eps, partitioner=[XnnpackPartitioner()]).to_executorch()
            fm.f5_scan = scan
        path = os.path.join(E["out"], size + ".pte")
        with open(path, "wb") as f:
            prog.write_to_file(f)
        man = {"name": size, "arch": "flyslice", "run": os.path.basename(os.path.normpath(E["run"])), "params": n,
               "vocab": VOCAB, "lens": lens, "pte": size + ".pte", "wiring": res.get("wiring", "real"),
               "config": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in m.cfg.items()},
               "format": "0x01 person, 0x02 brain, 0x03 end of conversation",
               # the app runs this conversation at start-up through every method and compares the last byte's logits
               "selftest": {"ids": list(ctx), "logits": rows},
               "exported_with": {"executorch": __import__("importlib.metadata").metadata.version("executorch"),
                                 "torch": torch.__version__}}
        json.dump(man, open(os.path.join(E["out"], size + ".json"), "w"), indent=1)
        print(f"{size}: {n:,} parameters, methods {sorted(eps)}; exported in {time.time() - t0:.0f}s, "
              f"{os.path.getsize(path) / 2**20:.1f} MiB", flush=True)


def check(a, E):
    from executorch.runtime import Runtime
    torch.set_num_threads(int(E.get("threads", 4)))
    for size in E["sizes"].split(","):
        man = json.load(open(os.path.join(E["out"], size + ".json")))
        m, _ = load(a, E["run"], size)
        step = ChatStep(m)
        program = Runtime.get().load_program(os.path.join(E["out"], man["pte"]))
        methods = {T: program.load_method(f"t{T}") for T in man["lens"]}
        gen = torch.Generator().manual_seed(1)
        worst, ms = 0.0, {}
        for T, meth in methods.items():
            ids = torch.randint(4, VOCAB, (1, T), generator=gen)
            with torch.no_grad():
                want = step(ids)
            got = meth.execute([ids])[0]
            worst = max(worst, float((got - want).abs().max()))
            t = time.time()
            for _ in range(3):
                meth.execute([ids])
            ms[str(T)] = round((time.time() - t) / 3 * 1000, 1)
            st = man["selftest"]
            row = meth.execute([padded(st["ids"], T)])[0][len(st["ids"]) - 1]
            worst = max(worst, float((row - torch.tensor(st["logits"][str(T)])).abs().max()))

        def reply(msg, history=b"", n=96, temp=0.7, top=40):
            ctx = list(history + b"\x01" + msg.encode() + b"\x02")
            made = []
            g = torch.Generator().manual_seed(0)
            for _ in range(n):
                w = ctx[-max(man["lens"]):]
                T = min(t for t in man["lens"] if t >= len(w))
                row = methods[T].execute([padded(w, T)])[0][len(w) - 1].clone()
                row[0] = -1e9                                             # the padding byte is never text
                v, i = torch.topk(row / temp, top)
                b = int(i[torch.multinomial(torch.softmax(v, -1), 1, generator=g)])
                if b in (1, 2, 3):
                    break
                ctx.append(b); made.append(b)
            return bytes(made).decode("utf-8", "replace")

        samples = [{"person": p, "brain": reply(p)} for p in PROMPTS]
        ok = worst < 2e-3
        print(f"{size}: logits max error {worst:.1e}; ms per byte on this host ({torch.get_num_threads()} threads) {ms} "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
        for s in samples:
            print(f"   {s['person']!r} -> {s['brain']!r}", flush=True)
        man["check"] = {"logit_err": worst, "passed": ok, "ms_per_byte_check_host": ms, "samples": samples,
                        "runtime": __import__("importlib.metadata").metadata.version("executorch")}
        json.dump(man, open(os.path.join(E["out"], size + ".json"), "w"), indent=1, ensure_ascii=False)
        if not ok:
            raise SystemExit("check failed: do not ship this program")


def main_hook(a):
    E = json.loads(os.environ["CHAT_ARGS"])
    check(a, E) if E.get("check") else export(a, E)


if __name__ == "__main__":
    argv = sys.argv[1:]
    E = {"run": argv[0], "out": "runs_chat", "lens": "64,128,256,512", "sizes": "watch,phone"}
    rest, i = [], 1
    while i < len(argv):
        if argv[i] == "--check":
            E["check"] = True; i += 1
        elif argv[i] in ("--out", "--lens", "--sizes", "--threads"):
            E[argv[i][2:]] = argv[i + 1]; i += 2
        else:
            rest.append(argv[i]); i += 1
    os.environ["CHAT_ARGS"] = json.dumps(E)
    fm.cmd_params = main_hook
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
