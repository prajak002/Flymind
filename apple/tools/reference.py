#!/usr/bin/env python3
"""NumPy twin of FlyBrainCore (apple/Sources/FlyBrainCore/FlyBrainModel.swift): the same forward pass, the same
hand-written backward pass and the same AdamW, op for op, with no autograd.

It exists to check the backward derivation against PyTorch on a machine that has no Swift toolchain: run it on the
files from scripts/apple_export.py and it compares the loss, every gradient and the 5 AdamW losses, exactly like
apple/Tests/FlyBrainCoreTests. If this passes and `swift test` fails, the bug is in the Swift translation.
    python apple/tools/reference.py runs_phone/apple/tiny.json
"""
import json
import math
import os
import sys

import numpy as np

f32 = np.float32


def load(man_path):
    man = json.load(open(man_path))
    d = os.path.dirname(man_path)
    rd = lambda f: np.fromfile(os.path.join(d, f), "<f4")
    return man, rd


def split(man, flat):
    out, o = {}, 0
    for p in man["params"]:
        out[p["name"]] = flat[o:o + p["count"]].reshape(p["shape"]).astype(f32)
        o += p["count"]
    assert o == len(flat)
    return out


def popnorm(x, w):                 # x [..., d], w broadcast
    r = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + f32(1e-6))
    return (x * r * w).astype(f32), r.astype(f32)


def layernorm(z, w, b):            # nn.LayerNorm over the last axis, eps 1e-5
    mu = z.mean(-1, keepdims=True)
    rstd = 1 / np.sqrt(((z - mu) ** 2).mean(-1, keepdims=True) + f32(1e-5))
    xhat = (z - mu) * rstd
    return (xhat * w + b).astype(f32), xhat.astype(f32), rstd.astype(f32)


def layernorm_back(dout, xhat, rstd, w):
    dxh = dout * w
    dz = rstd * (dxh - dxh.mean(-1, keepdims=True) - xhat * (dxh * xhat).mean(-1, keepdims=True))
    return dz.astype(f32), (dout * xhat).sum(0), dout.sum(0)


def causal_attention(qr, kr, v, scale):
    """qr, kr [H, T, dh] (already rotated), v [H, T, dv] -> att [H, T, T], y [H, T, dv]."""
    T = qr.shape[1]
    sc = qr @ kr.transpose(0, 2, 1) * scale
    sc = np.where(np.tril(np.ones((T, T), bool)), sc, -np.inf)
    sc = sc - sc.max(-1, keepdims=True)
    att = np.exp(sc); att /= att.sum(-1, keepdims=True)
    return att.astype(f32), att @ v


def causal_attention_back(dy, att, qr, kr, v, scale):
    dP = dy @ v.transpose(0, 2, 1)
    dv = att.transpose(0, 2, 1) @ dy
    dS = att * (dP - (att * dP).sum(-1, keepdims=True))
    return dS @ kr * scale, dS.transpose(0, 2, 1) @ qr * scale, dv


def popnorm_back(dout, x, r, w):
    dxh = dout * w
    dw = (dout * x * r)
    s = (dxh * x).mean(-1, keepdims=True)
    dx = r * dxh - x * r ** 3 * s
    return dx.astype(f32), dw


class Model:
    def __init__(self, man, W, graph):
        c = man["config"]
        self.c, self.W = c, W
        P = c["P"]
        self.P, self.d, self.D, self.L, self.th, self.sh = P, c["d"], c["D"], c["layers"], c["th"], c["sh"]
        self.inp, self.outp, self.mod = np.array(man["inp"]), np.array(man["outp"]), np.array(man["mod"], dtype=np.int64)
        g = graph.reshape(3, P, P)
        self.mask, self.prior, self.dale = g[0] > 0.5, g[1].astype(f32), g[2].astype(f32)
        # P counts the populations of all K brains (the graph already holds the links between brains)
        self.K = c.get("K", 1)
        self.cx, self.mb = man.get("cx"), man.get("mb")       # central-complex attention / mushroom-body memory
        self.lb = f32(man.get("lb", 0.0))                     # load-balance term: a constant when every brain hears every byte

    # ---- central complex: one full-width causal attention over the bytes, read from and written to the CX populations
    def cx_forward(self, l, x):
        W, cx, d = self.W, self.cx, self.d
        p = f"cx.{l}."
        idx = np.array(cx["idx"]); n, Dc, H = len(idx), cx["dim"], cx["heads"]
        T = x.shape[1]
        dh = Dc // H
        C = {}
        z = x[idx].transpose(1, 0, 2).reshape(T, n * d)
        C["zn"], C["zhat"], C["zr"] = layernorm(z, W[p + "norm.weight"], W[p + "norm.bias"])
        h = C["zn"] @ W[p + "up.weight"].T                                  # [T, Dc]
        C["h"] = h
        qkv = (h @ W[p + "qkv.weight"].T).reshape(T, 3, H, dh).transpose(1, 2, 0, 3)   # [3, H, T, dh]
        cs, sn = self.rope_tables(T, dh)
        C["cs"], C["sn"] = cs, sn
        C["qr"], C["kr"], C["v"] = self.rope(qkv[0], cs, sn), self.rope(qkv[1], cs, sn), qkv[2]
        C["att"], y = causal_attention(C["qr"], C["kr"], C["v"], f32(1 / math.sqrt(dh)))
        C["y"] = y.transpose(1, 0, 2).reshape(T, Dc)
        C["h2"] = h + C["y"] @ W[p + "o.weight"].T
        out = (C["h2"] @ W[p + "down.weight"].T).reshape(T, n, d).transpose(1, 0, 2)
        x = x.copy()
        np.add.at(x, idx, out)
        return x.astype(f32), C

    def cx_backward(self, l, C, dX, g):
        W, cx, d = self.W, self.cx, self.d
        p = f"cx.{l}."
        idx = np.array(cx["idx"]); n, Dc, H = len(idx), cx["dim"], cx["heads"]
        T = dX.shape[1]
        dh = Dc // H
        dout = dX[idx].transpose(1, 0, 2).reshape(T, n * d)
        g[p + "down.weight"] += dout.T @ C["h2"]
        dh2 = dout @ W[p + "down.weight"]
        g[p + "o.weight"] += dh2.T @ C["y"]
        dy = (dh2 @ W[p + "o.weight"]).reshape(T, H, dh).transpose(1, 0, 2)
        dqr, dkr, dv = causal_attention_back(dy, C["att"], C["qr"], C["kr"], C["v"], f32(1 / math.sqrt(dh)))
        dq, dk = self.rope_back(dqr, C["cs"], C["sn"]), self.rope_back(dkr, C["cs"], C["sn"])
        dqkv = np.stack([dq, dk, dv]).transpose(2, 0, 1, 3).reshape(T, 3 * Dc)
        g[p + "qkv.weight"] += dqkv.T @ C["h"]
        dhh = dh2 + dqkv @ W[p + "qkv.weight"]
        g[p + "up.weight"] += dhh.T @ C["zn"]
        dz, dw, db = layernorm_back(dhh @ W[p + "up.weight"], C["zhat"], C["zr"], W[p + "norm.weight"])
        g[p + "norm.weight"] += dw; g[p + "norm.bias"] += db
        np.add.at(dX, idx, dz.reshape(T, n, d).transpose(1, 0, 2))

    # ---- mushroom body: Kenyon-cell sparse keys, dopamine-gated writes, decayed Hebbian recall into the MBONs
    def mb_forward(self, l, x):
        W, mb, d = self.W, self.mb, self.d
        p = f"mb.{l}."
        kc, mbon, dan = np.array(mb["kc"]), np.array(mb["mbon"]), np.array(mb["dan"])
        H, Kh, keep, vd = mb["heads"], mb["keys"], mb["keep"], mb["vdim"]
        T = x.shape[1]
        flat = lambda idx: x[idx].transpose(1, 0, 2).reshape(T, len(idx) * d)
        C = {"gd": flat(dan)}
        C["zn"], C["zhat"], C["zr"] = layernorm(np.concatenate([flat(kc), flat(mbon)], -1), W[p + "norm.weight"], W[p + "norm.bias"])
        kin = C["zn"][:, :len(kc) * d]
        kraw = np.maximum(kin @ W[p + "key.weight"].T, 0).reshape(T, H, Kh)
        thr = np.sort(kraw, -1)[..., Kh - keep][..., None]                  # APL: the keep-th largest stays
        C["sel"] = (kraw >= thr) & (kraw > 0)
        km = np.where(C["sel"], kraw, 0)
        C["nrm"] = np.sqrt((km * km).sum(-1, keepdims=True))
        kn = (km / (C["nrm"] + f32(1e-6))).transpose(1, 0, 2)               # [H, T, Kh]
        C["kn"] = kn.astype(f32)
        C["v"] = (C["zn"] @ W[p + "val.weight"].T).reshape(T, H, vd).transpose(1, 0, 2)   # [H, T, vd]
        C["beta"] = 1 / (1 + np.exp(-(C["gd"] @ W[p + "beta.weight"].T + W[p + "beta.bias"])))   # [T, H]
        S = C["kn"] @ C["kn"].transpose(0, 2, 1)                            # [H, T(query), T(key)]
        t = np.arange(T, dtype=f32)
        dt = t[:, None] - t[None, :]
        C["dt"] = np.maximum(dt, 0)
        dec = W[p + "decay"]
        logsig = -np.log1p(np.exp(-dec))                                    # log gamma per head
        C["G"] = np.where(dt > 0, np.exp(logsig[:, None, None] * C["dt"]), 0).astype(f32)
        C["S"] = S
        C["Wm"] = (C["G"] * S * C["beta"].T[:, None, :]).astype(f32)
        C["y"] = (C["Wm"] @ C["v"]).transpose(1, 0, 2).reshape(T, H * vd)
        out = (C["y"] @ W[p + "out.weight"].T).reshape(T, len(mbon), d).transpose(1, 0, 2)
        x = x.copy()
        np.add.at(x, mbon, out)
        return x.astype(f32), C

    def mb_backward(self, l, C, dX, g):
        W, mb, d = self.W, self.mb, self.d
        p = f"mb.{l}."
        kc, mbon, dan = np.array(mb["kc"]), np.array(mb["mbon"]), np.array(mb["dan"])
        H, Kh, vd = mb["heads"], mb["keys"], mb["vdim"]
        T = dX.shape[1]
        dout = dX[mbon].transpose(1, 0, 2).reshape(T, len(mbon) * d)
        g[p + "out.weight"] += dout.T @ C["y"]
        dy = (dout @ W[p + "out.weight"]).reshape(T, H, vd).transpose(1, 0, 2)          # [H, T, vd]
        dWm = dy @ C["v"].transpose(0, 2, 1)                                             # [H, T, T]
        dv = C["Wm"].transpose(0, 2, 1) @ dy
        beta = C["beta"]
        dS = dWm * C["G"] * beta.T[:, None, :]
        dbeta = (dWm * C["G"] * C["S"]).sum(1).T                                         # [T(key), H]
        dec = W[p + "decay"]
        g[p + "decay"] += (dWm * C["Wm"] * C["dt"]).sum((1, 2)) / (1 + np.exp(dec))      # d logsigmoid = sigmoid(-decay)
        dkn = ((dS + dS.transpose(0, 2, 1)) @ C["kn"]).transpose(1, 0, 2)                # [T, H, Kh]
        kn, nrm = C["kn"].transpose(1, 0, 2), C["nrm"]
        den = nrm + f32(1e-6)
        dkm = dkn / den - kn * (dkn * kn).sum(-1, keepdims=True) / den                   # kn = km / (|km| + eps)
        dkraw = np.where(C["sel"], dkm, 0).reshape(T, H * Kh)
        nk = len(kc) * d
        kin = C["zn"][:, :nk]
        g[p + "key.weight"] += dkraw.T @ kin
        dvf = dv.transpose(1, 0, 2).reshape(T, H * vd)
        g[p + "val.weight"] += dvf.T @ C["zn"]
        dzn = dvf @ W[p + "val.weight"]
        dzn[:, :nk] += dkraw @ W[p + "key.weight"]
        dpre = dbeta * beta * (1 - beta)
        g[p + "beta.weight"] += dpre.T @ C["gd"]
        g[p + "beta.bias"] += dpre.sum(0)
        np.add.at(dX, dan, (dpre @ W[p + "beta.weight"]).reshape(T, len(dan), d).transpose(1, 0, 2))
        dz, dw, db = layernorm_back(dzn, C["zhat"], C["zr"], W[p + "norm.weight"])
        g[p + "norm.weight"] += dw; g[p + "norm.bias"] += db
        dz = dz.reshape(T, len(kc) + len(mbon), d).transpose(1, 0, 2)
        np.add.at(dX, kc, dz[:len(kc)])
        np.add.at(dX, mbon, dz[len(kc):])

    def rope_tables(self, T, dh):
        half = dh // 2
        freq = (f32(10000.0) ** (-np.arange(half, dtype=f32) / f32(half))).astype(f32)
        ang = np.arange(T, dtype=f32)[:, None] * freq[None]
        return np.cos(ang).astype(f32), np.sin(ang).astype(f32)

    @staticmethod
    def rope(x, cs, sn):           # x [..., T, dh]
        h = x.shape[-1] // 2
        a, b = x[..., :h], x[..., h:]
        return np.concatenate([a * cs - b * sn, a * sn + b * cs], -1)

    @staticmethod
    def rope_back(do, cs, sn):
        h = do.shape[-1] // 2
        d1, d2 = do[..., :h], do[..., h:]
        return np.concatenate([d1 * cs + d2 * sn, -d1 * sn + d2 * cs], -1)

    def forward(self, ids, tgt):
        W, P, d, D, th, sh = self.W, self.P, self.d, self.D, self.th, self.sh
        T = len(ids)
        self.cache = []
        e = W["emb.weight"][ids]                                         # [T, D]
        K = self.K
        nin = len(self.inp) // K                                         # sensory populations per brain
        raw = np.stack([e @ W["inject"][k] for k in range(K)])           # [K, T, n_in * d]
        if K > 1:                                                        # router: how strongly each brain hears a byte
            rl = e @ W["router.weight"].T
            rl = rl - rl.max(-1, keepdims=True)
            gate = np.exp(rl); gate /= gate.sum(-1, keepdims=True)       # [T, K] (every brain listens: top_k = K)
            self.gate, self.raw = gate.astype(f32), raw
            raw = raw * gate.T[:, :, None]
        inj = raw.reshape(K, T, nin, d).transpose(0, 2, 1, 3).reshape(K * nin, T, d)
        x = np.broadcast_to(W["rest"].reshape(P, 1, d), (P, T, d)).copy()
        np.add.at(x, self.inp, inj)
        self.e, self.ids, self.tgt = e, ids, tgt
        dh = d // th
        cs, sn = self.rope_tables(T, dh)
        self.cs, self.sn = cs, sn
        causal = np.tril(np.ones((T, T), bool))
        for l in range(self.L):
            p = f"blocks.{l}."
            C = {"x0": x}
            h1, C["r1"] = popnorm(x, W[p + "n1.w"].reshape(P, 1, d))
            hm = h1.copy()
            mem = W[p + "membrane"].reshape(-1, P, 1, d)
            for s in range(1, mem.shape[0] + 1):
                hm[:, s:] += mem[s - 1] * h1[:, :-s]
            C["hm"] = hm
            qkv = np.einsum("ptd,pde->pte", hm, W[p + "Wqkv"])
            C["qkv"] = qkv
            q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
            hd = lambda t: t.reshape(P, T, th, dh).transpose(0, 2, 1, 3)  # [P, th, T, dh]
            qr, kr, vh = self.rope(hd(q), cs, sn), self.rope(hd(k), cs, sn), hd(v)
            C["qr"], C["kr"] = qr, kr
            sc = qr @ kr.transpose(0, 1, 3, 2) / f32(math.sqrt(dh))
            sc = np.where(causal, sc, -np.inf)
            sc = sc - sc.max(-1, keepdims=True)
            att = np.exp(sc); att /= att.sum(-1, keepdims=True)
            C["att"] = att.astype(f32)
            yt = (att @ vh).transpose(0, 2, 1, 3).reshape(P, T, d)
            C["yt"] = yt
            x1 = x + np.einsum("ptd,pde->pte", yt, W[p + "Wo_t"])
            C["x1"] = x1
            # synaptic
            h2, C["r2"] = popnorm(x1, W[p + "n2.w"].reshape(P, 1, d))
            qkvs = np.einsum("ptd,pde->pte", h2, W[p + "Wqkv_s"])
            C["qkvs"] = qkvs
            dhs = d // sh
            tr = lambda t: t.reshape(P, T, sh, dhs).transpose(1, 2, 0, 3)  # [T, sh, P, dhs]
            qs, ks, vs = tr(qkvs[..., :d]), tr(qkvs[..., d:2 * d]), tr(qkvs[..., 2 * d:])
            lg = qs @ ks.transpose(0, 1, 3, 2) / f32(math.sqrt(dhs))
            lg = lg + W[p + "edge_bias"][None] + W[p + "prior_gain"][None, :, None, None] * self.prior
            if len(self.mod):
                mvec = h2[self.mod].mean(0)                               # [T, d]
                mt = np.tanh(mvec @ W[p + "mod_gain"])                    # [T, sh]
                C["mvec"], C["mt"] = mvec, mt
                lg = lg + mt[:, :, None, None] * self.prior
            lg = np.where(self.mask, lg, -np.inf)
            lg = lg - lg.max(-1, keepdims=True)
            al = np.exp(lg); al /= al.sum(-1, keepdims=True)
            sig = 1 / (1 + np.exp(-W[p + "rho"]))
            S = self.dale * (f32(0.1) + f32(4.9) * sig)
            C["alpha"], C["S"], C["sig"] = al.astype(f32), S.astype(f32), sig.astype(f32)
            ys = ((al * S) @ vs).transpose(2, 0, 1, 3).reshape(P, T, d)
            C["ys"] = ys
            x2 = x1 + np.einsum("ptd,pde->pte", ys, W[p + "Wo_s"])
            C["x2"] = x2
            h3, C["r3"] = popnorm(x2, W[p + "n3.w"].reshape(P, 1, d))
            u = np.einsum("ptd,pdf->ptf", h3, W[p + "W1"])
            C["u"] = u
            a = np.maximum(u, 0) ** 2
            x = x2 + np.einsum("ptf,pfd->ptd", a, W[p + "W2"])
            if self.cx and l in self.cx["at"]:
                x, C["cx"] = self.cx_forward(l, x)
            if self.mb and l in self.mb["at"]:
                x, C["mb"] = self.mb_forward(l, x)
            self.cache.append(C)
        self.xL = x
        no = len(self.outp)
        z, self.ro = popnorm(x[self.outp], W["n_out.w"].reshape(no, 1, d))
        F = z.transpose(1, 0, 2).reshape(T, no * d)
        self.F = F
        y = F @ W["readout.weight"].T
        mu = y.mean(-1, keepdims=True)
        var = ((y - mu) ** 2).mean(-1, keepdims=True)
        self.rstd = 1 / np.sqrt(var + f32(1e-5))
        self.xhat = (y - mu) * self.rstd
        ln = self.xhat * W["norm.weight"] + W["norm.bias"]
        self.ln = ln
        G = ln @ W["emb.weight"].T
        self.G = G
        s = W["logit_scale"].reshape(())
        logits = s * G / f32(math.sqrt(D)) + W["out_bias"]
        mx = logits.max(-1, keepdims=True)
        pr = np.exp(logits - mx); Z = pr.sum(-1, keepdims=True); pr /= Z
        self.probs = pr
        loss = float(np.mean(np.log(Z[:, 0]) + mx[:, 0] - logits[np.arange(T), tgt])) + float(self.lb)
        return loss, logits

    def backward(self):
        W, P, d, D, th, sh = self.W, self.P, self.d, self.D, self.th, self.sh
        T = len(self.ids)
        g = {k: np.zeros_like(v) for k, v in W.items()}
        dl = self.probs.copy(); dl[np.arange(T), self.tgt] -= 1; dl /= T
        s = W["logit_scale"].reshape(())
        g["out_bias"] += dl.sum(0)
        g["logit_scale"] += np.float32((dl * self.G).sum() / math.sqrt(D)).reshape(g["logit_scale"].shape)
        dG = dl * s / f32(math.sqrt(D))
        dln = dG @ W["emb.weight"]
        g["emb.weight"] += dG.T @ self.ln
        g["norm.weight"] += (dln * self.xhat).sum(0)
        g["norm.bias"] += dln.sum(0)
        dxh = dln * W["norm.weight"]
        dy = self.rstd * (dxh - dxh.mean(-1, keepdims=True) - self.xhat * (dxh * self.xhat).mean(-1, keepdims=True))
        g["readout.weight"] += dy.T @ self.F
        dF = dy @ W["readout.weight"]
        no = len(self.outp)
        dz = dF.reshape(T, no, d).transpose(1, 0, 2)
        dxo, dw = popnorm_back(dz, self.xL[self.outp], self.ro, W["n_out.w"].reshape(no, 1, d))
        g["n_out.w"] += dw.sum(1).reshape(g["n_out.w"].shape)
        dX = np.zeros((P, T, d), f32)
        np.add.at(dX, self.outp, dxo)
        dh = d // th
        dhs = d // sh
        for l in reversed(range(self.L)):
            p = f"blocks.{l}."
            C = self.cache[l]
            if "mb" in C:
                self.mb_backward(l, C["mb"], dX, g)
            if "cx" in C:
                self.cx_backward(l, C["cx"], dX, g)
            # MLP
            u = C["u"]; a = np.maximum(u, 0) ** 2
            g[p + "W2"] += np.einsum("ptf,ptd->pfd", a, dX)
            da = np.einsum("ptd,pfd->ptf", dX, W[p + "W2"])
            du = da * 2 * np.maximum(u, 0)
            n3 = W[p + "n3.w"].reshape(P, 1, d)
            h3 = C["x2"] * C["r3"] * n3
            g[p + "W1"] += np.einsum("ptd,ptf->pdf", h3, du)
            dh3 = np.einsum("ptf,pdf->ptd", du, W[p + "W1"])
            dx_, dw = popnorm_back(dh3, C["x2"], C["r3"], n3)
            dX = dX + dx_; g[p + "n3.w"] += dw.sum(1).reshape(P, 1, 1, d)
            # synaptic
            g[p + "Wo_s"] += np.einsum("ptd,pte->pde", C["ys"], dX)
            dys = np.einsum("pte,pde->ptd", dX, W[p + "Wo_s"])
            n2 = W[p + "n2.w"].reshape(P, 1, d)
            h2 = C["x1"] * C["r2"] * n2
            qkvs = C["qkvs"]
            tr = lambda t: t.reshape(P, T, sh, dhs).transpose(1, 2, 0, 3)
            qs, ks, vs = tr(qkvs[..., :d]), tr(qkvs[..., d:2 * d]), tr(qkvs[..., 2 * d:])
            al, S = C["alpha"], C["S"]
            A2 = al * S
            dYs = tr(dys)
            dA2 = dYs @ vs.transpose(0, 1, 3, 2)
            dV = A2.transpose(0, 1, 3, 2) @ dYs
            dSacc = (dA2 * al).sum((0, 1))
            dAl = dA2 * S
            dL = al * (dAl - (al * dAl).sum(-1, keepdims=True))
            g[p + "edge_bias"] += dL.sum(0)
            acc = (dL * self.prior).sum((2, 3))                          # [T, sh]
            g[p + "prior_gain"] += acc.sum(0)
            dQ = dL @ ks / f32(math.sqrt(dhs))
            dK = dL.transpose(0, 1, 3, 2) @ qs / f32(math.sqrt(dhs))
            g[p + "rho"] += dSacc * self.dale * f32(4.9) * C["sig"] * (1 - C["sig"])
            un = lambda t: t.transpose(2, 0, 1, 3).reshape(P, T, d)
            dqkvs = np.concatenate([un(dQ), un(dK), un(dV)], -1)
            g[p + "Wqkv_s"] += np.einsum("ptd,pte->pde", h2, dqkvs)
            dh2 = np.einsum("pte,pde->ptd", dqkvs, W[p + "Wqkv_s"])
            if len(self.mod):
                dm = acc * (1 - C["mt"] ** 2)
                g[p + "mod_gain"] += C["mvec"].T @ dm
                dmvec = dm @ W[p + "mod_gain"].T
                np.add.at(dh2, self.mod, np.broadcast_to(dmvec / len(self.mod), (len(self.mod), T, d)))
            dx_, dw = popnorm_back(dh2, C["x1"], C["r2"], n2)
            dX = dX + dx_; g[p + "n2.w"] += dw.sum(1).reshape(P, 1, 1, d)
            # temporal
            g[p + "Wo_t"] += np.einsum("ptd,pte->pde", C["yt"], dX)
            dyt = np.einsum("pte,pde->ptd", dX, W[p + "Wo_t"])
            hd = lambda t: t.reshape(P, T, th, dh).transpose(0, 2, 1, 3)
            att, qr, kr = C["att"], C["qr"], C["kr"]
            vh = hd(C["qkv"][..., 2 * d:])
            dyh = hd(dyt)
            dP = dyh @ vh.transpose(0, 1, 3, 2)
            dv = att.transpose(0, 1, 3, 2) @ dyh
            dS = att * (dP - (att * dP).sum(-1, keepdims=True))
            dqr = dS @ kr / f32(math.sqrt(dh))
            dkr = dS.transpose(0, 1, 3, 2) @ qr / f32(math.sqrt(dh))
            dq, dk = self.rope_back(dqr, self.cs, self.sn), self.rope_back(dkr, self.cs, self.sn)
            uh = lambda t: t.transpose(0, 2, 1, 3).reshape(P, T, d)
            dqkv = np.concatenate([uh(dq), uh(dk), uh(dv)], -1)
            g[p + "Wqkv"] += np.einsum("ptd,pte->pde", C["hm"], dqkv)
            dhm = np.einsum("pte,pde->ptd", dqkv, W[p + "Wqkv"])
            n1 = W[p + "n1.w"].reshape(P, 1, d)
            h1 = C["x0"] * C["r1"] * n1
            mem = W[p + "membrane"].reshape(-1, P, 1, d)
            dh1 = dhm.copy()
            gm = g[p + "membrane"].reshape(-1, P, 1, d)
            for s_ in range(1, mem.shape[0] + 1):
                dh1[:, :-s_] += mem[s_ - 1] * dhm[:, s_:]
                gm[s_ - 1] += (dhm[:, s_:] * h1[:, :-s_]).sum(1, keepdims=True)
            dx_, dw = popnorm_back(dh1, C["x0"], C["r1"], n1)
            dX = dX + dx_; g[p + "n1.w"] += dw.sum(1).reshape(P, 1, 1, d)
        g["rest"] += dX.sum(1).reshape(g["rest"].shape)
        K = self.K
        nin = len(self.inp) // K
        dinj = dX[self.inp].reshape(K, nin, T, d).transpose(0, 2, 1, 3).reshape(K, T, nin * d)
        de = np.zeros_like(self.e)
        if K > 1:
            dgate = (dinj * self.raw).sum(-1).T                          # [T, K]
            drl = self.gate * (dgate - (self.gate * dgate).sum(-1, keepdims=True))
            g["router.weight"] += drl.T @ self.e
            de += drl @ W["router.weight"]
            dinj = dinj * self.gate.T[:, :, None]
        for k in range(K):
            g["inject"][k] += self.e.T @ dinj[k]
            de += dinj[k] @ W["inject"][k].T
        np.add.at(g["emb.weight"], self.ids, de)
        return g


def adamw(W, g, state, t, a, names):
    norm = math.sqrt(sum(float((g[n].astype(np.float64) ** 2).sum()) for n in names))
    scale = a["clip"] / norm if a["clip"] > 0 and norm > a["clip"] else 1.0
    bc1, bc2 = f32(1 - a["b1"] ** t), f32(1 - a["b2"] ** t)
    lr, wd, b1, b2, eps = f32(a["lr"]), f32(a["wd"]), f32(a["b1"]), f32(a["b2"]), f32(a["eps"])
    for n in names:
        m, v = state[n]
        gi = g[n] * f32(scale)
        m[...] = b1 * m + (1 - b1) * gi
        v[...] = b2 * v + (1 - b2) * gi * gi
        W[n][...] = W[n] * (1 - lr * wd) - lr * (m / bc1) / (np.sqrt(v / bc2) + eps)


def main(path):
    man, rd = load(path)
    st = man["selftest"]
    W = split(man, rd(st["weights"]))
    model = Model(man, W, rd(man["graph"]))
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
    print(f"{man['size']}: loss {loss:.6f} vs torch {st['loss']:.6f}; worst gradient relative error {worst:.2e} ({wn}); "
          f"AdamW losses {['%.5f' % x for x in losses]} vs torch {['%.5f' % x for x in st['losses_after_steps']]}, "
          f"max relative drift {drift:.1e} -> {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if all(main(p) for p in sys.argv[1:]) else 1)
