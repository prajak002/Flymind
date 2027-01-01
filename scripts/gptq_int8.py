#!/usr/bin/env python3
"""GPTQ int8 weights for a duet run's watch and phone brains (scripts/duet.py -> <run>/watch.pt, phone.pt).

GPTQ (Frantar et al. 2022) quantises one weight matrix at a time, column by column, and after each column moves the
rounding error onto the columns not yet quantised, using the second moment H = sum x x^T of the matrix's inputs on
calibration text. Blocks are done in order, so each block is calibrated on the output of the already quantised ones.
Grid: symmetric, one scale per output row (max |w| / 127 for 8 bits), levels -127..127.

What is quantised: in every block qkv, attention out, MLP up and down, and for FlyFormer-S the three wiring-masked
state matrices in the form the forward pass uses them (M * gain * Ws, M * Wa, own * Wo). Entries the wiring masks
hold at zero stay exactly zero: rows with the same allowed inputs are solved together on the Hessian of those inputs
only. With --fs-io strict also enc and dec. Left in float32: the byte embedding (tied to the output), layer norms,
biases and the small gain / position / dopamine vectors.

Three versions of each brain are scored on the same held-out windows: float32, int8 by rounding (RTN) and int8 by
GPTQ. Calibration windows come from train.bin, never from a valid set.

    python scripts/gptq_int8.py runs_b/E5-s1 --data B/D0 --out runs_q/E5-s1-int8 [--bits 8] [--calib 256] [--sizes watch,phone]
Writes <out>/<size>.pt (float32 state dict holding the GPTQ weights: loads wherever the original does, e.g.
chat_export.py and score_everyday.py), <out>/<size>.int8.npz (int8 codes + row scales + the float remainder),
<out>/gptq.json, and copies result.json and gate.pt. The .pt and .pte files do not get smaller from this step alone:
the on-device runtime still has to be given the int8 codes.
"""
import copy
import json
import math
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from duet import fwd, reply_mask          # first: tiny_sweep puts its own folder in front of this one
import flymind as fm
import tiny_sweep as ts

VOCAB = 256
LN2 = math.log(2)
# state-dict entries that the int8 file replaces (rho is folded into the quantised M * gain * Ws)
QUANTISED = re.compile(r"^blocks\.\d+\.(attn\.(qkv|out)\.weight|mlp\.(up|down)\.weight|Ws|Wa|Wo|rho)$|^(enc|dec)\.weight$")


# ----------------------------------------------------------------------------- the quantiser (no model code below)
def row_scale(W, bits):
    return W.abs().amax(1).clamp_min(1e-12) / (2 ** (bits - 1) - 1)


def rtn(W, bits, mask=None):
    """Round to nearest on the row grid. Returns (codes [out, in] integer-valued, scale [out])."""
    maxq = 2 ** (bits - 1) - 1
    s = row_scale(W, bits)
    q = torch.clamp(torch.round(W / s[:, None]), -maxq, maxq)
    return (q if mask is None else q * mask), s


def gptq(W, H, bits, mask=None, damp=0.01, block=128):
    """W [out, in] (zero where mask is False), H [in, in] = sum of x x^T over the calibration inputs, float64.
    Returns (codes, scale) on the same grid as rtn(). Rows are grouped by their mask row; each group is the plain
    GPTQ problem on its allowed inputs, so masked entries are never touched."""
    maxq = 2 ** (bits - 1) - 1
    s = row_scale(W, bits)
    Q = torch.zeros_like(W)
    if mask is None:
        groups = [(torch.arange(W.shape[0], device=W.device), torch.arange(W.shape[1], device=W.device))]
    else:
        pats, inv = torch.unique(mask.to(torch.uint8), dim=0, return_inverse=True)
        groups = [(torch.nonzero(inv == g)[:, 0], torch.nonzero(pats[g])[:, 0]) for g in range(len(pats))]
    for rows, cols in groups:
        n = len(cols)
        if n == 0:
            continue
        w, sr = W[rows][:, cols].clone(), s[rows]
        h = H[cols][:, cols].clone()
        dead = torch.diagonal(h) == 0                      # an input that was never active: no coupling, plain rounding
        h[dead, dead] = 1.0
        h += damp * torch.diagonal(h).mean() * torch.eye(n, dtype=h.dtype, device=h.device)
        U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
        q = torch.zeros_like(w)
        for i1 in range(0, n, block):
            i2 = min(i1 + block, n)
            W1, E = w[:, i1:i2].clone(), torch.zeros_like(w[:, i1:i2])
            for j in range(i2 - i1):
                c = W1[:, j]
                qc = torch.clamp(torch.round(c / sr), -maxq, maxq)
                q[:, i1 + j] = qc
                e = (c - qc * sr) / U[i1 + j, i1 + j]
                W1[:, j:] -= e[:, None] * U[i1 + j, i1 + j:i2][None]
                E[:, j] = e
            w[:, i2:] -= E @ U[i1:i2, i2:]
        Q[rows[:, None], cols[None]] = q
    return Q, s


def out_err(W, Wq, H):
    """Squared error of the matrix's outputs on the calibration inputs, relative to the size of those outputs."""
    d = W - Wq
    return float(((d @ H) * d).sum() / ((W @ H) * W).sum().clamp_min(1e-30))


def selftest():
    torch.manual_seed(0)
    out, inp, n = 24, 48, 4000
    X = torch.randn(n, inp, dtype=torch.float64) @ torch.randn(inp, inp, dtype=torch.float64)   # correlated inputs
    H = X.t() @ X
    W = torch.randn(out, inp, dtype=torch.float64)
    for bits in (8, 4):
        qr, s = rtn(W, bits); qg, s2 = gptq(W, H, bits)
        er, eg = out_err(W, qr * s[:, None], H), out_err(W, qg * s2[:, None], H)
        assert torch.equal(s, s2) and qg.abs().max() <= 2 ** (bits - 1) - 1 and torch.equal(qg, qg.round())
        assert eg < er, (bits, eg, er)
        print(f"dense {bits} bits: output error rtn {er:.2e} gptq {eg:.2e}")
    mask = torch.zeros(out, inp, dtype=torch.bool)                       # block wiring: 3 row groups, different inputs
    mask[:8, :16] = True; mask[8:16, 8:40] = True; mask[16:, 30:] = True; mask[20:, :] = False
    Wm = W * mask
    qr, s = rtn(Wm, 4, mask); qg, _ = gptq(Wm, H, 4, mask)
    assert not qg[~mask].any(), "a masked weight became non-zero"
    er, eg = out_err(Wm, qr * s[:, None], H), out_err(Wm, qg * s[:, None], H)
    assert eg < er, (eg, er)
    print(f"masked 4 bits: output error rtn {er:.2e} gptq {eg:.2e}; masked entries stay zero\nselftest ok")


# ----------------------------------------------------------------------------- the matrices of a brain
class Target:
    """One weight matrix as the forward pass uses it: W_eff [out, in] = get(); put(Wq) stores a replacement."""

    def __init__(self, name, get, put, mask=None):
        self.name, self.get, self.put, self.mask, self.H = name, get, put, mask, None

    def add(self, x):
        x = x.detach().reshape(-1, x.shape[-1]).double()
        h = x.t() @ x
        self.H = h if self.H is None else self.H + h


def linear_target(name, lin):
    def put(Wq):
        lin.weight.data.copy_(Wq.to(lin.weight.dtype))
    return Target(name, lambda: lin.weight.data.double(), put)


def stages(m):
    """[(stage name, [Target], attach)] in forward order; attach(targets) -> list of hook handles / undo functions."""
    out = []
    if getattr(m, "strict", False):
        t = linear_target("enc", m.enc)
        out.append(("enc", [t], lambda T, t=t: [m.enc.register_forward_pre_hook(lambda mod, inp: t.add(inp[0]))]))
    for k, blk in enumerate(m.blocks):
        lins = [("qkv", blk.attn.qkv), ("attn_out", blk.attn.out)]
        if getattr(blk, "mlp", None) is not None:
            lins += [("mlp_up", blk.mlp.up), ("mlp_down", blk.mlp.down)]
        T = [linear_target(f"b{k}.{n}", l) for n, l in lins]
        state = []
        if getattr(blk, "use_state", False):
            M, own = blk.M > 0, blk.own > 0

            def gain(blk=blk):
                return (blk.sign * (0.1 + 4.9 * torch.sigmoid(blk.rho.data))).double()

            def put_ws(Wq, blk=blk, M=M, gain=gain):
                g = gain()
                ok = M & (g.abs() > 1e-6)
                blk.Ws.data.copy_(torch.where(ok, Wq / torch.where(ok, g, torch.ones_like(g)), blk.Ws.data.double()).to(blk.Ws.dtype))

            state = [Target(f"b{k}.Ws", lambda blk=blk, gain=gain: blk.M.double() * gain() * blk.Ws.data.double(), put_ws, M),
                     Target(f"b{k}.Wa", lambda blk=blk: blk.M.double() * blk.Wa.data.double(),
                            lambda Wq, blk=blk: blk.Wa.data.copy_(Wq.to(blk.Wa.dtype)), M),
                     Target(f"b{k}.Wo", lambda blk=blk: blk.own.double() * blk.Wo.data.double(),
                            lambda Wq, blk=blk: blk.Wo.data.copy_(Wq.to(blk.Wo.dtype)), own)]

        def attach(_, blk=blk, T=T, lins=lins, state=state):
            hs = [l.register_forward_pre_hook(lambda mod, inp, t=t: t.add(inp[0])) for (_, l), t in zip(lins, T)]
            if state:
                def seen(mod, inp, o, state=state):                      # Ws and Wa read the same input
                    state[0].add(o); state[1].H = state[0].H
                hs.append(blk.n1.register_forward_hook(seen))
                live = {"on": False}                                     # Wo reads the scan's output inside this block
                hs.append(blk.register_forward_pre_hook(lambda mod, inp: live.update(on=True)))
                hs.append(blk.register_forward_hook(lambda mod, inp, o: live.update(on=False)))
                scan = fm.f5_scan

                def spy(la, b):
                    h = scan(la, b)
                    if live["on"]:
                        state[2].add(h[0])
                    return h
                fm.f5_scan = spy

                class Undo:
                    def remove(self):
                        fm.f5_scan = scan
                hs.append(Undo())
            return hs
        out.append((f"b{k}", T + state, attach))
    if getattr(m, "strict", False):
        t = linear_target("dec", m.dec)
        out.append(("dec", [t], lambda T, t=t: [m.dec.register_forward_pre_hook(lambda mod, inp: t.add(inp[0]))]))
    return out


@torch.no_grad()
def quantise(m, method, bits, calib, dev, batch=32):
    """In place. Returns ({name: (codes int8 [out, in], scale float32 [out])}, {name: relative output error})."""
    codes, errs = {}, {}
    for name, targets, attach in stages(m):
        hs = attach(targets)                                            # Hessians on the model as quantised so far
        for i in range(0, len(calib), batch):
            fwd(m, calib[i:i + batch].to(dev))
        for h in hs:
            h.remove()
        for t in targets:
            W = t.get()
            q, s = gptq(W, t.H, bits, t.mask) if method == "gptq" else rtn(W, bits, t.mask)
            Wq = q * s[:, None]
            errs[t.name] = out_err(W, Wq, t.H)
            t.put(Wq)
            codes[t.name] = (q.to(torch.int8).cpu().numpy(), s.float().cpu().numpy())
            t.H = None
    return codes, errs


@torch.no_grad()
def bits_per_byte(m, va, T, n_win, dev):
    """(all bytes, reply bytes or None) in bits/byte on n_win evenly spaced windows of va."""
    starts = np.linspace(0, len(va) - T - 2, n_win).astype(np.int64)
    tot = rep = 0.0; n = nr = 0
    for i in range(0, n_win, 64):
        win = torch.from_numpy(np.stack([va[s:s + T + 1] for s in starts[i:i + 64]]).astype(np.int64)).to(dev)
        x, y = win[:, :-1], win[:, 1:]
        nll = F.cross_entropy(fwd(m, x)[1].transpose(0, 1).reshape(-1, VOCAB), y.reshape(-1), reduction="none").view_as(y) / LN2
        r = reply_mask(x)
        tot += float(nll.sum()); n += nll.numel(); rep += float(nll[r].sum()); nr += int(r.sum())
    return tot / n, (rep / nr if nr else None)


def run(a):
    E = json.loads(os.environ["GPTQ_ARGS"])
    res = json.load(open(os.path.join(E["run"], "result.json")))
    ts.set_extra({"set_watch": ";".join(f"{k}={v}" for k, v in (res.get("extra_watch") or {}).items()),
                  "set_phone": ";".join(f"{k}={v}" for k, v in (res.get("extra_phone") or {}).items())})
    bits, T, n_cal, n_win = int(E["bits"]), int(res.get("seq", 512)), int(E["calib"]), int(E["eval_windows"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = np.frombuffer(open(os.path.join(E["data"], "train.bin"), "rb").read(), np.uint8)
    idx = np.random.default_rng(0).integers(0, len(tr) - T - 1, n_cal)
    calib = torch.from_numpy(np.stack([tr[i:i + T] for i in idx]).astype(np.int64))
    vals = {}
    for f in sorted(os.listdir(E["data"])):
        if f.startswith("valid_") and f.endswith(".bin") and (not E["sets"] or f[6:-4] in E["sets"].split(",")):
            v = np.frombuffer(open(os.path.join(E["data"], f), "rb").read(), np.uint8)
            if len(v) > T + 2:
                vals[f[6:-4]] = v
    assert vals, f"no valid_<set>.bin in {E['data']}"
    os.makedirs(E["out"], exist_ok=True)
    report = dict(run=E["run"], data=E["data"], bits=bits, calibration_windows=n_cal, seq=T, eval_windows=n_win,
                  grid="symmetric, one scale per output row", seed=res.get("seed"), wiring=res.get("wiring"), sizes={})
    for size in E["sizes"].split(","):
        m0, _ = ts.build(a, "tf" if res.get("brain") == "tf" else res.get("wiring", "real"), size, int(res.get("wiring_seed", res.get("seed", 1))))
        m0.load_state_dict(torch.load(os.path.join(E["run"], size + ".pt"), map_location="cpu"))
        m0.ckpt = False
        m0.to(dev).eval()
        score = lambda m: {s: bits_per_byte(m, v, T, min(n_win, max(8, (len(v) - T - 2) // T)), dev) for s, v in vals.items()}
        rows = {"float32": score(m0)}
        out = {}
        for method in ("rtn", "gptq"):
            m = copy.deepcopy(m0)
            t0 = time.time()
            codes, errs = quantise(m, method, bits, calib, dev)
            rows[method] = score(m)
            out[method] = dict(seconds=round(time.time() - t0, 1), mean_output_error=float(np.mean(list(errs.values()))),
                               worst_output_error=max(errs.items(), key=lambda kv: kv[1]))
            if method == "gptq":
                sd = m.state_dict()
                torch.save(sd, os.path.join(E["out"], size + ".pt"))
                rest = {k: v.float().cpu().numpy() for k, v in sd.items() if not QUANTISED.match(k)}
                arrays = {"float/" + k: v for k, v in rest.items()}
                for n, (q, s) in codes.items():
                    arrays["int8/" + n] = q; arrays["scale/" + n] = s
                np.savez(os.path.join(E["out"], size + ".int8.npz"), **arrays)
                n_q, n_all = sum(q.size for q, _ in codes.values()), sum(p.numel() for p in m.parameters())
                out["stored"] = dict(parameters=n_all, int8_entries=n_q, float_entries=int(sum(v.size for v in rest.values())),
                                     float32_MB=round(n_all * 4 / 2 ** 20, 2),
                                     int8_file_MB=round(os.path.getsize(os.path.join(E["out"], size + ".int8.npz")) / 2 ** 20, 2))
            del m
        out["bits_per_byte"] = {meth: {s: dict(all=r[0], reply=r[1]) for s, r in sc.items()} for meth, sc in rows.items()}
        report["sizes"][size] = out
        print(f"{size}: {out['stored']['parameters']:,} parameters, {out['stored']['int8_entries']:,} as int{bits}; float32 "
              f"{out['stored']['float32_MB']} MB -> int8 file {out['stored']['int8_file_MB']} MB; output error rtn "
              f"{out['rtn']['mean_output_error']:.2e} gptq {out['gptq']['mean_output_error']:.2e}; gptq took {out['gptq']['seconds']}s", flush=True)
        for s in vals:
            f32, r, g = rows["float32"][s], rows["rtn"][s], rows["gptq"][s]
            pick = 1 if f32[1] is not None else 0
            print(f"   {s:9s} {'reply ' if pick else ''}bits/byte: float32 {f32[pick]:.4f}  rtn {r[pick]:.4f} ({100 * (r[pick] / f32[pick] - 1):+.2f}%)  "
                  f"gptq {g[pick]:.4f} ({100 * (g[pick] / f32[pick] - 1):+.2f}%)", flush=True)
        json.dump(report, open(os.path.join(E["out"], "gptq.json"), "w"), indent=1)
    for f in ("result.json", "gate.pt"):
        if os.path.exists(os.path.join(E["run"], f)):
            shutil.copy(os.path.join(E["run"], f), os.path.join(E["out"], f))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["selftest"]:
        selftest(); sys.exit(0)
    E = {"run": argv[0], "out": "", "data": "", "bits": "8", "calib": "256", "eval_windows": "256", "sizes": "watch,phone", "sets": ""}
    rest, i = [], 1
    while i < len(argv):
        if argv[i][2:].replace("-", "_") in E and argv[i].startswith("--"):
            E[argv[i][2:].replace("-", "_")] = argv[i + 1]; i += 2
        else:
            rest.append(argv[i]); i += 1
    assert E["data"], "--data <folder with train.bin and valid_<set>.bin>"
    E["out"] = E["out"] or os.path.normpath(E["run"]) + f"-int{E['bits']}"
    os.environ["GPTQ_ARGS"] = json.dumps(E)
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
