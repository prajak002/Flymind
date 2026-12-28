#!/usr/bin/env python3
"""NumPy twin of FlySliceModel (apple/Sources/FlyBrainCore/FlySliceModel.swift): FlyFormer-S (src/flymind.py FlySlice,
--fs-io full, state path, central-complex positions and dopamine head gains all on), forward and hand-written backward.

Per block, on the stream x [T, D] (every stream dim belongs to one fly population):
  state      u = LN(x); cand = u (M * gain * Ws)^T; z = u (M * Wa)^T + ba; a = sigmoid(z) (0 at the first byte);
             h_t = a_t h_{t-1} + (1 - sigmoid(z_t)) cand_t; x += h (own * Wo)^T
             M: the wiring between populations, gain: Dale sign x learned synapse strength, own: same population
  attention  u = LN(x); positions p_t = sum_{s=1..t} (1 + 0.5 tanh(u_s[cx] . wc))  (central complex path integration);
             causal attention with RoPE at those positions; head h is scaled by 1 + tanh(u[dan] . Wd[:, h]) (dopamine)
  MLP        SwiGLU
Checks itself against the files of scripts/apple_export.py --set arch=flyslice;... exactly like reference.py.
    python apple/tools/reference_slice.py runs_apple/tinys.json
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import adamw, f32, layernorm, layernorm_back, load, split


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class SliceModel:
    def __init__(self, man, W, graph):
        c, s = man["config"], man["slice"]
        self.W, self.D, self.L = W, c["D"], c["layers"]
        self.h, self.hd, self.Hm = s["heads"], s["head_dim"], s["hidden"]
        self.cx, self.dan = np.array(s["cx"]), np.array(s["dan"])
        g = graph.reshape(3, self.D, self.D)
        self.M, self.own, self.sign = g[0].astype(f32), g[1].astype(f32), g[2].astype(f32)
        half = self.hd // 2
        self.freq = (f32(10000.0) ** (-np.arange(half, dtype=f32) / f32(half))).astype(f32)

    def rope(self, x, p):              # x [h, T, hd], p [T] (real-valued positions)
        half = self.hd // 2
        ang = p[:, None] * self.freq[None]
        cs, sn = np.cos(ang), np.sin(ang)
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * cs - b * sn, a * sn + b * cs], -1).astype(f32)

    def rope_back(self, do, out, p):
        """Gradient to the unrotated vector and to the positions (do: gradient of the rotated vector `out`)."""
        half = self.hd // 2
        ang = p[:, None] * self.freq[None]
        cs, sn = np.cos(ang), np.sin(ang)
        d1, d2 = do[..., :half], do[..., half:]
        dx = np.concatenate([d1 * cs + d2 * sn, -d1 * sn + d2 * cs], -1)
        dang = -d1 * out[..., half:] + d2 * out[..., :half]                # d out / d angle = (-out2, out1)
        return dx, (dang.sum(0) * self.freq[None]).sum(-1)                  # [T]

    def forward(self, ids, tgt):
        W, D, h, hd = self.W, self.D, self.h, self.hd
        T = len(ids)
        self.ids, self.tgt, self.cache = ids, tgt, []
        x = W["emb.weight"][ids]
        causal = np.tril(np.ones((T, T), bool))
        for l in range(self.L):
            p = f"blocks.{l}."
            C = {"x0": x}
            # ---- synaptic state
            u, C["u1hat"], C["u1r"] = layernorm(x, W[p + "n1.weight"], W[p + "n1.bias"])
            C["u1"] = u
            sg = sigmoid(W[p + "rho"])
            gain = self.sign * (f32(0.1) + f32(4.9) * sg)
            A = self.M * gain * W[p + "Ws"]
            cand = u @ A.T
            z = u @ (self.M * W[p + "Wa"]).T + W[p + "ba"]
            sz = sigmoid(z)
            a = sz.copy(); a[0] = 0                                         # a new document forgets the state
            b = (1 - sz) * cand
            hs = np.zeros((T, D), f32)
            prev = np.zeros(D, f32)
            for t in range(T):
                prev = a[t] * prev + b[t]
                hs[t] = prev
            C.update(sg=sg, A=A, cand=cand, sz=sz, a=a, hs=hs)
            x = x + hs @ (self.own * W[p + "Wo"]).T
            C["x1"] = x
            # ---- attention at central-complex positions, with dopamine head gains
            u, C["u2hat"], C["u2r"] = layernorm(x, W[p + "ln.weight"], W[p + "ln.bias"])
            C["u2"] = u
            th = np.tanh(u[:, self.cx] @ W[p + "wc"])
            v = 1 + f32(0.5) * th
            pos = np.cumsum(v) - v[0]                                       # p_0 = 0
            tg = np.tanh(u[:, self.dan] @ W[p + "Wd"])                      # [T, h]
            C.update(th=th, pos=pos, tg=tg)
            qkv = (u @ W[p + "attn.qkv.weight"].T).reshape(T, 3, h, hd).transpose(1, 2, 0, 3)   # [3, h, T, hd]
            qr, kr, vv = self.rope(qkv[0], pos), self.rope(qkv[1], pos), qkv[2]
            sc = qr @ kr.transpose(0, 2, 1) / f32(math.sqrt(hd))
            sc = np.where(causal, sc, -np.inf)
            sc = sc - sc.max(-1, keepdims=True)
            att = np.exp(sc); att /= att.sum(-1, keepdims=True)
            y = att @ vv                                                    # [h, T, hd]
            yg = (y * (1 + tg).T[:, :, None]).transpose(1, 0, 2).reshape(T, h * hd)
            C.update(qr=qr, kr=kr, vv=vv, att=att.astype(f32), y=y, yg=yg)
            x = x + yg @ W[p + "attn.out.weight"].T
            C["x2"] = x
            # ---- SwiGLU
            n, C["u3hat"], C["u3r"] = layernorm(x, W[p + "mlp.norm.weight"], W[p + "mlp.norm.bias"])
            ab = n @ W[p + "mlp.up.weight"].T
            ga, gb = ab[:, :self.Hm], ab[:, self.Hm:]
            sa = sigmoid(ga)
            C.update(n=n, ga=ga, gb=gb, sa=sa)
            x = x + (ga * sa * gb) @ W[p + "mlp.down.weight"].T
            self.cache.append(C)
        self.xL = x
        self.ln, self.xhat, self.rstd = layernorm(x, W["norm.weight"], W["norm.bias"])
        self.G = self.ln @ W["emb.weight"].T
        s = W["logit_scale"].reshape(())
        logits = s * self.G / f32(math.sqrt(D)) + W["out_bias"]
        mx = logits.max(-1, keepdims=True)
        pr = np.exp(logits - mx); Z = pr.sum(-1, keepdims=True); pr /= Z
        self.probs = pr
        return float(np.mean(np.log(Z[:, 0]) + mx[:, 0] - logits[np.arange(T), tgt])), logits

    def backward(self):
        W, D, h, hd = self.W, self.D, self.h, self.hd
        T = len(self.ids)
        g = {k: np.zeros_like(v) for k, v in W.items()}
        dl = self.probs.copy(); dl[np.arange(T), self.tgt] -= 1; dl /= T
        s = W["logit_scale"].reshape(())
        g["out_bias"] += dl.sum(0)
        g["logit_scale"] += np.float32((dl * self.G).sum() / math.sqrt(D)).reshape(g["logit_scale"].shape)
        dG = dl * s / f32(math.sqrt(D))
        g["emb.weight"] += dG.T @ self.ln
        dX, dw, db = layernorm_back(dG @ W["emb.weight"], self.xhat, self.rstd, W["norm.weight"])
        g["norm.weight"] += dw; g["norm.bias"] += db
        for l in reversed(range(self.L)):
            p = f"blocks.{l}."
            C = self.cache[l]
            # ---- SwiGLU
            ga, gb, sa = C["ga"], C["gb"], C["sa"]
            act = ga * sa * gb
            g[p + "mlp.down.weight"] += dX.T @ act
            dact = dX @ W[p + "mlp.down.weight"]
            dga = dact * gb * (sa + ga * sa * (1 - sa))
            dgb = dact * ga * sa
            dab = np.concatenate([dga, dgb], -1)
            g[p + "mlp.up.weight"] += dab.T @ C["n"]
            dx_, dw, db = layernorm_back(dab @ W[p + "mlp.up.weight"], C["u3hat"], C["u3r"], W[p + "mlp.norm.weight"])
            g[p + "mlp.norm.weight"] += dw; g[p + "mlp.norm.bias"] += db
            dX = dX + dx_
            # ---- attention
            g[p + "attn.out.weight"] += dX.T @ C["yg"]
            dyg = (dX @ W[p + "attn.out.weight"]).reshape(T, h, hd).transpose(1, 0, 2)   # [h, T, hd]
            tg = C["tg"]
            dy = dyg * (1 + tg).T[:, :, None]
            dtg = (dyg * C["y"]).sum(-1).T                                               # [T, h]
            dm = dtg * (1 - tg ** 2)
            u = C["u2"]
            du = np.zeros_like(u)
            g[p + "Wd"] += u[:, self.dan].T @ dm
            du[:, self.dan] += dm @ W[p + "Wd"].T
            att, qr, kr, vv = C["att"], C["qr"], C["kr"], C["vv"]
            dP = dy @ vv.transpose(0, 2, 1)
            dv = att.transpose(0, 2, 1) @ dy
            dS = att * (dP - (att * dP).sum(-1, keepdims=True))
            dqr = dS @ kr / f32(math.sqrt(hd))
            dkr = dS.transpose(0, 2, 1) @ qr / f32(math.sqrt(hd))
            dq, dp1 = self.rope_back(dqr, qr, C["pos"])
            dk, dp2 = self.rope_back(dkr, kr, C["pos"])
            dqkv = np.stack([dq, dk, dv]).transpose(2, 0, 1, 3).reshape(T, 3 * h * hd)
            g[p + "attn.qkv.weight"] += dqkv.T @ u
            du += dqkv @ W[p + "attn.qkv.weight"]
            dpos = dp1 + dp2                                                # p_t = sum_{s=1..t} v_s
            dvv = np.cumsum(dpos[::-1])[::-1].copy(); dvv[0] = 0
            dth = dvv * f32(0.5) * (1 - C["th"] ** 2)
            g[p + "wc"] += u[:, self.cx].T @ dth
            du[:, self.cx] += dth[:, None] * W[p + "wc"][None]
            dx_, dw, db = layernorm_back(du, C["u2hat"], C["u2r"], W[p + "ln.weight"])
            g[p + "ln.weight"] += dw; g[p + "ln.bias"] += db
            dX = dX + dx_
            # ---- synaptic state
            hs, a, sz, cand = C["hs"], C["a"], C["sz"], C["cand"]
            g[p + "Wo"] += self.own * (dX.T @ hs)
            dh = dX @ (self.own * W[p + "Wo"])
            da, dbb = np.zeros((T, D), f32), np.zeros((T, D), f32)
            carry = np.zeros(D, f32)
            for t in reversed(range(T)):
                gt = dh[t] + carry
                dbb[t] = gt
                if t > 0:
                    da[t] = gt * hs[t - 1]
                carry = a[t] * gt
            dcand = dbb * (1 - sz)
            dz = (da - dbb * cand) * sz * (1 - sz)
            u = C["u1"]
            dA = dcand.T @ u
            g[p + "Ws"] += dA * self.M * self.sign * (f32(0.1) + f32(4.9) * C["sg"])
            g[p + "rho"] += dA * self.M * W[p + "Ws"] * self.sign * f32(4.9) * C["sg"] * (1 - C["sg"])
            g[p + "Wa"] += self.M * (dz.T @ u)
            g[p + "ba"] += dz.sum(0)
            du = dcand @ C["A"] + dz @ (self.M * W[p + "Wa"])
            dx_, dw, db = layernorm_back(du, C["u1hat"], C["u1r"], W[p + "n1.weight"])
            g[p + "n1.weight"] += dw; g[p + "n1.bias"] += db
            dX = dX + dx_
        np.add.at(g["emb.weight"], self.ids, dX)
        return g


def main(path):
    man, rd = load(path)
    st = man["selftest"]
    W = split(man, rd(st["weights"]))
    model = SliceModel(man, W, rd(man["graph"]))
    ids, tgt = np.array(st["ids"]), np.array(st["targets"])
    loss, _ = model.forward(ids, tgt)
    g = model.backward()
    ref = split(man, rd(st["grads"]))
    worst, wn = 0.0, ""
    for n in ref:
        err = float(np.abs(g[n].reshape(ref[n].shape) - ref[n]).max() / (np.abs(ref[n]).max() + 1e-12))
        if err > worst:
            worst, wn = err, n
    names = [p["name"] for p in man["params"]]
    state = {n: (np.zeros_like(W[n]), np.zeros_like(W[n])) for n in names}
    losses = [loss]
    for t in range(1, 6):
        adamw(W, g, state, t, st["adamw"], names)
        l, _ = model.forward(ids, tgt)
        g = model.backward()
        losses.append(l)
    drift = max(abs(x - y) / abs(y) for x, y in zip(losses, st["losses_after_steps"]))
    ok = abs(loss - st["loss"]) < 1e-4 and worst < 1e-3 and drift < 1e-4
    print(f"{man['size']} (FlyFormer-S): loss {loss:.6f} vs torch {st['loss']:.6f}; worst gradient relative error {worst:.2e} "
          f"({wn}); AdamW losses {['%.5f' % x for x in losses]} vs torch {['%.5f' % x for x in st['losses_after_steps']]}, "
          f"max relative drift {drift:.1e} -> {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if all(main(p) for p in sys.argv[1:]) else 1)
