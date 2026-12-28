#!/usr/bin/env python3
"""flyedge.py: FlyMind Edge (docs/EDGE_SPEC.md). Byte-level recurrent language models of 1-5M parameters for a watch and
a phone: fixed-size state, no attention, no KV cache. Every arm has a parallel form for training on the GPU and a
recurrent form (init_state / step) that runs one byte at a time on the device, with the same outputs (--selftest).

ARMS
  gru        residual GRU layers + SwiGLU MLP                                 (compact recurrent baseline)
  ssm        Mamba-2-style mixer (short conv, multi-head scalar-decay state, gate) + SwiGLU MLP   (state-space baseline)
  fly        FlyMind Edge: a wide stream cut into 64 fly-population slices; gated linear recurrence whose input and gate
             maps link only the slices of real presynaptic populations (initialised with Dale sign x synapse-count
             strength), written back to the own slice; SwiGLU MLP; one mushroom-body memory layer in the middle block
             (FlyHash fixed sparse expansion to 512 keys, top-16 k-WTA, 16 dopamine compartments, gated delta rule)
  fly-dense  fly without the population mask (narrower, to stay matched)     (ablation: population-sliced sparsity)
  fly-nomem  fly without the mushroom-body layer                             (ablation: associative memory)
All arms are matched on NON-ZERO parameters (weights a mask holds at zero are not counted) within 3% per size.

    python src/flyedge.py --params                       # shapes and parameter counts of every arm and size
    python src/flyedge.py --selftest                     # parallel form == recurrent form, for every arm
    python src/flyedge.py --arm fly --size watch --seed 1 --lr 3e-3 --out runs_edge/fly-watch-s1-lr3e-3
    python src/flyedge.py --task mqar --arm ssm --size watch --seed 1 --lr 1e-3 --out runs_edge/mqar/ssm-watch-s1
Writes <out>/log.txt and, on success only, <out>/result.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
ARMS = ("gru", "ssm", "fly", "fly-dense", "fly-nomem")
SIZES = {   # target = non-zero parameters; layers and the fly stream width are fixed, one width knob per arm is matched
    "watch": dict(target=1.0e6, seq=128, layers=4, fly_d=256),
    "phone": dict(target=5.0e6, seq=256, layers=6, fly_d=512),
}
SRC = os.environ.get("FLYMIND_SRC") or os.path.dirname(os.path.abspath(__file__))


# ============================================================================ shared parts
class SwiGLU(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.n = nn.RMSNorm(D)
        self.w1 = nn.Linear(D, 2 * H, bias=False)
        self.w2 = nn.Linear(H, D, bias=False)

    def forward(self, x):
        g, u = self.w1(self.n(x)).chunk(2, -1)
        return x + self.w2(F.silu(g) * u)


class CausalConv(nn.Module):
    """Depthwise causal convolution, kernel k. Recurrent form keeps the last k-1 inputs."""

    def __init__(self, C, k=4):
        super().__init__()
        self.k = k
        self.w = nn.Parameter(torch.randn(C, 1, k) / math.sqrt(k))

    def forward(self, x):                                                # [B, T, C]
        return F.conv1d(F.pad(x.transpose(1, 2), (self.k - 1, 0)), self.w, groups=x.shape[-1]).transpose(1, 2)

    def step(self, x, buf):                                              # x [B, C], buf [B, k-1, C]
        win = torch.cat([buf, x[:, None]], 1)                            # [B, k, C]
        y = torch.einsum("bkc,ck->bc", win, self.w[:, 0])
        return y, win[:, 1:]


def kwta(x, k):
    """k-winners-take-all on the last dim (positive part) with a straight-through relu gradient."""
    top = x.topk(k, -1)
    hard = torch.zeros_like(x).scatter(-1, top.indices, F.relu(top.values))
    soft = F.relu(x)
    return hard + (soft - soft.detach())


def scan(la, b):
    """h_t = exp(la_t) h_{t-1} + b_t over dim 1 ([B, T, C]), h_{-1} = 0: stable parallel form (as flymind.f5_scan)."""
    if la.dtype in (torch.float16, torch.bfloat16):
        la, b = la.float(), b.float()
    A = la.cumsum(1)
    pos = torch.logcumsumexp(torch.log(F.relu(b) + 1e-30) - A, 1)
    neg = torch.logcumsumexp(torch.log(F.relu(-b) + 1e-30) - A, 1)
    return torch.exp(A + pos) - torch.exp(A + neg)


# ============================================================================ GRU arm
class GRUBlock(nn.Module):
    def __init__(self, D, mlp):
        super().__init__()
        self.n = nn.RMSNorm(D)
        self.gru = nn.GRU(D, D, 1, batch_first=True)
        self.mlp = SwiGLU(D, mlp)

    def forward(self, x):
        y, _ = self.gru(self.n(x))
        return self.mlp(x + y)

    def init_state(self, B, dev):
        return torch.zeros(1, B, self.gru.hidden_size, device=dev)

    def step(self, x, h):                                                # x [B, D]
        y, h = self.gru(self.n(x)[:, None], h)
        return self.mlp(x + y[:, 0]), h


# ============================================================================ SSM arm (Mamba-2 style)
class SSD(nn.Module):
    """Mamba-2 mixer: in_proj -> (z, x, B, C, dt); causal conv + SiLU on (x, B, C); per head a scalar decay
    a_t = exp(-exp(A_log) softplus(dt)); state S_t = a_t S_{t-1} + (dt x_t) B_t^T, y_t = S_t C_t + D x_t;
    gate y * silu(z), RMSNorm, out_proj. Training uses the quadratic (attention-like) form over the window."""

    def __init__(self, D, expand=2, N=16, P=32):
        super().__init__()
        self.E, self.N, self.P = expand * D, N, P
        self.H = self.E // P
        self.n = nn.RMSNorm(D)
        self.inp = nn.Linear(D, 2 * self.E + 2 * N + self.H, bias=False)
        self.conv = CausalConv(self.E + 2 * N)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, self.H)))
        dt = torch.exp(torch.linspace(math.log(1e-3), math.log(0.1), self.H))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))      # inverse softplus
        self.Dskip = nn.Parameter(torch.ones(self.H))
        self.ny = nn.RMSNorm(self.E)
        self.out = nn.Linear(self.E, D, bias=False)

    def _split(self, zxbcdt):
        E, N = self.E, self.N
        return zxbcdt[..., :E], zxbcdt[..., E:2 * E + 2 * N], zxbcdt[..., 2 * E + 2 * N:]

    def forward(self, x):
        Bsz, T, _ = x.shape
        z, xbc, dt = self._split(self.inp(self.n(x)))
        xbc = F.silu(self.conv(xbc))
        xs, Bm, Cm = xbc[..., :self.E], xbc[..., self.E:self.E + self.N], xbc[..., self.E + self.N:]
        dt = F.softplus(dt + self.dt_bias)                               # [B, T, H]
        la = -torch.exp(self.A_log) * dt                                 # log decay
        cum = la.cumsum(1).transpose(1, 2)                               # [B, H, T]
        diff = cum[..., :, None] - cum[..., None, :]                     # [B, H, t, s]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        L = torch.exp(diff.masked_fill(~causal, float("-inf")))
        W = L * (Cm @ Bm.transpose(1, 2))[:, None]                      # [B, H, t, s]
        xh = xs.view(Bsz, T, self.H, self.P)
        y = torch.einsum("bhts,bshp->bthp", W, xh * dt[..., None]) + xh * self.Dskip[:, None]
        y = self.ny(y.reshape(Bsz, T, self.E).to(x.dtype) * F.silu(z))
        return x + self.out(y)

    def init_state(self, B, dev):
        return (torch.zeros(B, self.H, self.P, self.N, device=dev), torch.zeros(B, self.conv.k - 1, self.E + 2 * self.N, device=dev))

    def step(self, x, st):
        S, buf = st
        z, xbc, dt = self._split(self.inp(self.n(x)))
        xbc, buf = self.conv.step(xbc, buf)
        xbc = F.silu(xbc)
        xs, Bm, Cm = xbc[..., :self.E], xbc[..., self.E:self.E + self.N], xbc[..., self.E + self.N:]
        dt = F.softplus(dt + self.dt_bias)                               # [B, H]
        a = torch.exp(-torch.exp(self.A_log) * dt)
        xh = xs.view(-1, self.H, self.P)
        S = a[..., None, None] * S + (xh * dt[..., None])[..., None] * Bm[:, None, None, :]
        y = torch.einsum("bhpn,bn->bhp", S, Cm) + xh * self.Dskip[:, None]
        y = self.ny(y.reshape(-1, self.E) * F.silu(z))
        return x + self.out(y), (S, buf)


class SSMBlock(nn.Module):
    def __init__(self, D, mlp):
        super().__init__()
        self.mix = SSD(D)
        self.mlp = SwiGLU(D, mlp)

    def forward(self, x):
        return self.mlp(self.mix(x))

    def init_state(self, B, dev):
        return self.mix.init_state(B, dev)

    def step(self, x, st):
        y, st = self.mix.step(x, st)
        return self.mlp(y), st


# ============================================================================ fly arm
class FlyRec(nn.Module):
    """Population-sliced gated linear recurrence. Input map Ws and gate map Wa are masked by the population graph
    (slice i may read slice j only if population j projects to population i); the output map Wo writes each slice back
    to itself (block diagonal). h_t = a_t h_{t-1} + (1 - a_t) (Ws u_t), a_t = sigmoid(Wa u_t + b)."""
    masked = {"Ws": "M", "Wa": "M", "Wo": "own"}

    def __init__(self, D, M, own, init_scale):
        super().__init__()
        self.n = nn.RMSNorm(D)
        self.register_buffer("M", torch.as_tensor(M, dtype=torch.float32))
        self.register_buffer("own", torch.as_tensor(own, dtype=torch.float32))
        fan = self.M.sum(1, keepdim=True).clamp_min(1.0)
        self.Ws = nn.Parameter(torch.as_tensor(init_scale, dtype=torch.float32) * torch.randn(D, D).abs() / fan.sqrt())
        self.Wa = nn.Parameter(torch.zeros(D, D))
        self.ba = nn.Parameter(torch.linspace(-1.0, 4.0, D)[torch.randperm(D)])          # mixed time scales
        self.Wo = nn.Parameter(torch.randn(D, D) * 0.02)

    def _maps(self, u):
        cand = u @ (self.M * self.Ws).t()
        z = u @ (self.M * self.Wa).t() + self.ba
        return cand, z

    def forward(self, x):
        cand, z = self._maps(self.n(x))
        h = scan(F.logsigmoid(z), torch.sigmoid(-z) * cand).to(x.dtype)
        return x + h @ (self.own * self.Wo).t()

    def init_state(self, B, dev):
        return torch.zeros(B, self.M.shape[0], device=dev)

    def step(self, x, h):
        cand, z = self._maps(self.n(x))
        a = torch.sigmoid(z)
        h = a * h + (1 - a) * cand
        return x + h @ (self.own * self.Wo).t(), h


class MBMemory(nn.Module):
    """Mushroom-body memory: small learned query/key maps, then ONE fixed sparse random expansion to M Kenyon cells
    (FlyHash), top-k winners; a gated delta-rule key-value state with write strength and decay per compartment
    (dopamine). S <- a (S - (b k)(k^T S)) + (b k) v^T, read y = S^T q."""

    def __init__(self, D, dq=64, M=512, topk=16, C=16, dv=64):
        super().__init__()
        self.M, self.topk, self.C, self.dv = M, topk, C, dv
        self.n = nn.RMSNorm(D)
        self.conv = CausalConv(D)
        self.q, self.k = nn.Linear(D, dq, bias=False), nn.Linear(D, dq, bias=False)
        self.v = nn.Linear(D, dv, bias=False)
        self.gate = nn.Linear(D, 2 * C)
        nn.init.constant_(self.gate.bias[C:], 3.0)                       # decay starts near 1 (keep)
        self.o = nn.Linear(dv, D, bias=False)
        g = torch.Generator().manual_seed(12345)
        self.register_buffer("R", torch.randn(dq, M, generator=g) * (torch.rand(dq, M, generator=g) < 0.1) / math.sqrt(0.1 * dq))

    def _prep(self, h):
        q = F.normalize(kwta(self.q(h) @ self.R, self.topk), dim=-1)
        k = F.normalize(kwta(self.k(h) @ self.R, self.topk), dim=-1)
        g = self.gate(h)
        rep = self.M // self.C
        beta = torch.sigmoid(g[..., :self.C]).repeat_interleave(rep, -1)
        alpha = torch.sigmoid(g[..., self.C:]).repeat_interleave(rep, -1)
        return q, k, self.v(h), beta, alpha

    @staticmethod
    def _write(S, k, v, beta, alpha):
        bk = beta * k
        return alpha[..., None] * (S - bk[..., None] * torch.einsum("bm,bmd->bd", k, S)[:, None, :]) + bk[..., None] * v[:, None, :]

    def forward(self, x):
        B, T, _ = x.shape
        h = F.silu(self.conv(self.n(x)))
        q, k, v, beta, alpha = self._prep(h)
        S = x.new_zeros(B, self.M, self.dv)
        out = []
        for t in range(T):
            S = self._write(S, k[:, t], v[:, t], beta[:, t], alpha[:, t])
            out.append(torch.einsum("bm,bmd->bd", q[:, t], S))
        return x + self.o(torch.stack(out, 1))

    def init_state(self, B, dev):
        return (torch.zeros(B, self.M, self.dv, device=dev), torch.zeros(B, self.conv.k - 1, self.n.normalized_shape[0], device=dev))

    def step(self, x, st):
        S, buf = st
        h, buf = self.conv.step(self.n(x), buf)
        q, k, v, beta, alpha = self._prep(F.silu(h))
        S = self._write(S, k, v, beta, alpha)
        return x + self.o(torch.einsum("bm,bmd->bd", q, S)), (S, buf)


class FlyBlock(nn.Module):
    def __init__(self, D, mlp, M, own, init_scale, memory):
        super().__init__()
        self.rec = FlyRec(D, M, own, init_scale)
        self.mem = MBMemory(D) if memory else None
        self.mlp = SwiGLU(D, mlp)

    def forward(self, x):
        x = self.rec(x)
        if self.mem is not None:
            x = self.mem(x)
        return self.mlp(x)

    def init_state(self, B, dev):
        return (self.rec.init_state(B, dev), self.mem.init_state(B, dev) if self.mem is not None else None)

    def step(self, x, st):
        x, h = self.rec.step(x, st[0])
        m = None
        if self.mem is not None:
            x, m = self.mem.step(x, st[1])
        return self.mlp(x), (h, m)


# ============================================================================ the language model
class EdgeLM(nn.Module):
    def __init__(self, blocks, D, vocab=VOCAB):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.RMSNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)

    def forward(self, ids):                                              # [B, T] -> logits [B, T, V]
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

    def init_state(self, B, dev):
        dt = self.emb.weight.dtype
        cast = lambda s: None if s is None else s.to(dt) if isinstance(s, torch.Tensor) else tuple(cast(x) for x in s)
        return [cast(b.init_state(B, dev)) for b in self.blocks]

    def step(self, ids, state):                                          # ids [B] -> logits [B, V]
        x = self.emb(ids)
        new = []
        for b, s in zip(self.blocks, state):
            x, s = b.step(x, s)
            new.append(s)
        return self.head(self.norm(x)), new


def nonzero_params(m):
    """Parameters that can be non-zero: masked weights count only where their mask is 1."""
    n = 0
    for mod in m.modules():
        masks = getattr(mod, "masked", {})
        for name, p in mod.named_parameters(recurse=False):
            n += int(getattr(mod, masks[name]).sum().item()) if name in masks else p.numel()
    return n


def state_floats(m):
    def count(s):
        if s is None:
            return 0
        if isinstance(s, torch.Tensor):
            return s.numel()
        return sum(count(x) for x in s)
    return count(m.init_state(1, "cpu"))


# ============================================================================ population graph (fly arms)
_GRAPH = {}


def fly_maps(D, data_dir, dense=False):
    """Stream-level masks of the fly recurrence at width D: M [D, D] (who may read whom), own [D, D] (block diagonal),
    and the initial scale (Dale sign x relative synapse-count strength), as in flymind.FlySlice."""
    key = (D, dense)
    if key in _GRAPH:
        return _GRAPH[key]
    sys.path.insert(0, SRC)
    import flymind as fm
    if "a" not in _GRAPH:
        got = []
        fm.cmd_params = lambda a: got.append(a)
        argv = sys.argv
        sys.argv = [argv[0], "params", "--preset", "s-flyslice", "--tokenizer", "smol49k", "--data-dir", data_dir]
        try:
            fm.main()
        finally:
            sys.argv = argv
        a = got[0]
        a.wiring = "real"
        _GRAPH["a"] = a
        _GRAPH["pg"] = fm.population_graph(fm.load_graph(a), a)
    a, pg = _GRAPH["a"], _GRAPH["pg"]
    P = int(pg["P"])
    roles = np.asarray(pg["roles"])
    sub = fm.subcircuits(roles, fm.pop_classes(a))
    wide = np.isin(sub, ("sensory", "descending"))
    widths = fm.slice_widths(D, np.where(wide, float(a.fs_wide), 1.0))
    pidx = np.repeat(np.arange(P), widths)
    pm = np.asarray(pg["mask"], bool) | np.eye(P, dtype=bool)
    share = np.where(pm, np.exp(np.asarray(pg["prior"], np.float64)), 0.0)
    share = share / np.maximum(share.sum(1, keepdims=True), 1e-12)
    rel = np.sqrt(share * pm.sum(1, keepdims=True))
    dale = np.where(np.eye(P, dtype=bool), 1.0, np.asarray(pg["dale"], np.float64))
    ex = lambda mat: mat[np.ix_(pidx, pidx)]
    own = ex(np.eye(P, dtype=bool)).astype(np.float32)
    if dense:
        M, own, scale = np.ones((D, D), np.float32), np.ones((D, D), np.float32), np.ones((D, D), np.float32)
    else:
        M, scale = ex(pm).astype(np.float32), ex(np.clip(rel, 0.11, 4.9) * dale).astype(np.float32)
    _GRAPH[key] = (M, own, scale)
    return _GRAPH[key]


# ============================================================================ builders and matching
def make(arm, size, knob, data_dir, vocab=VOCAB):
    """Model of an arm at a size. knob = (D, H): stream width and SwiGLU width (fly / fly-nomem: D is fixed per size)."""
    L = SIZES[size]["layers"]
    D, H = knob
    if arm == "gru":
        return EdgeLM([GRUBlock(D, H) for _ in range(L)], D, vocab)
    if arm == "ssm":
        return EdgeLM([SSMBlock(D, H) for _ in range(L)], D, vocab)
    if arm in ("fly", "fly-nomem", "fly-dense"):
        M, own, scale = fly_maps(D, data_dir, dense=arm == "fly-dense")
        mem = -1 if arm == "fly-nomem" else L // 2
        return EdgeLM([FlyBlock(D, H, M, own, scale, i == mem) for i in range(L)], D, vocab)
    raise SystemExit(f"unknown arm {arm}")


def _closest(grid, count, target):
    """Index of grid whose count is closest to target (count increases along grid)."""
    lo, hi = 0, len(grid) - 1
    if count(grid[hi]) < target:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(grid[mid]) < target:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda i: abs(count(grid[i]) - target))


def matched_knob(arm, size, data_dir, cache_dir):
    """(D, H) whose non-zero parameter count is closest to the size target. D: fixed for fly / fly-nomem, else the
    largest width (step 16) whose model with the default MLP (gru/ssm 2D, fly-dense D) stays under the target; then H
    (step 8) is matched. Cached."""
    path = os.path.join(cache_dir, f"shape_{arm}_{size}.json")
    if os.path.exists(path):
        return json.load(open(path))
    target = SIZES[size]["target"]
    count = lambda D, H: nonzero_params(make(arm, size, (D, H), data_dir))
    if arm in ("fly", "fly-nomem"):
        D = SIZES[size]["fly_d"]
    else:
        ratio = 1 if arm == "fly-dense" else 2
        widths = list(range(64, 2049, 16))
        i = _closest(widths, lambda d: count(d, ratio * d), target)
        D = widths[i] if count(widths[i], ratio * widths[i]) <= target else widths[max(0, i - 1)]
    hs = list(range(8, 16 * 1024, 8))
    H = hs[_closest(hs, lambda h: count(D, h), target)]
    m = make(arm, size, (D, H), data_dir)
    res = dict(arm=arm, size=size, knob=[D, H], nonzero=nonzero_params(m),
               stored=sum(p.numel() for p in m.parameters()), state_floats=state_floats(m))
    os.makedirs(cache_dir, exist_ok=True)
    json.dump(res, open(path, "w"))
    return res


# ============================================================================ training
def lr_lambda(steps, warm):
    return lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))


@torch.no_grad()
def evaluate(m, va, T, n_win, dev):
    m.eval()
    starts = np.linspace(0, len(va) - T - 2, n_win).astype(np.int64)
    tot = 0.0
    for i in range(0, n_win, 64):
        w = torch.from_numpy(np.stack([va[s:s + T + 1] for s in starts[i:i + 64]]).astype(np.int64)).to(dev)
        logits = m(w[:, :-1]).float()
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), w[:, 1:].reshape(-1), reduction="sum").item()
    m.train()
    return tot / (n_win * T) / math.log(2)


def shape_info(shape):
    return {k: v for k, v in shape.items() if k not in ("arm", "size")}


def train_lm(a, log, out, dev):
    S = SIZES[a.size]
    shape = matched_knob(a.arm, a.size, a.data_dir, a.cache)
    torch.manual_seed(1000 + a.seed)
    m = make(a.arm, a.size, tuple(shape["knob"]), a.data_dir).to(dev)
    T, B = S["seq"], a.batch
    tr = np.frombuffer(open(os.path.join(a.data, "train.bin"), "rb").read(), np.uint8)
    va = np.frombuffer(open(os.path.join(a.data, "valid.bin"), "rb").read(), np.uint8)
    steps = int(a.tokens // (B * T))
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps, max(1, steps // 50)))
    rng = np.random.default_rng(a.seed)
    log(f"{a.arm} {a.size} seed {a.seed} lr {a.lr}: D {shape['knob'][0]} H {shape['knob'][1]}, {shape['nonzero']:,} non-zero parameters "
        f"({shape['stored']:,} stored), state {shape['state_floats']:,} floats, {steps} steps x {B} x {T} bytes, {dev}")
    t0, curve = time.time(), []
    for s in range(steps):
        idx = rng.integers(0, len(tr) - T - 1, B)
        w = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in idx]).astype(np.int64)).to(dev, non_blocking=True)
        loss = F.cross_entropy(m(w[:, :-1]).float().reshape(-1, VOCAB), w[:, 1:].reshape(-1))
        if not math.isfinite(loss.item()):
            log(f"step {s}: loss not finite, stopping (recorded as bits/byte = inf)")
            json.dump(dict(task="lm", arm=a.arm, size=a.size, seed=a.seed, lr=a.lr, valid_bpb=float("inf"), diverged_at=s),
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
    final = evaluate(m, va, T, a.eval_windows, dev)
    torch.save({"arm": a.arm, "size": a.size, "knob": shape["knob"], "state_dict": m.state_dict()}, os.path.join(out, "model.pt"))
    res = dict(task="lm", arm=a.arm, size=a.size, seed=a.seed, lr=a.lr, tokens=steps * B * T, batch=B, seq=T, **shape_info(shape),
               valid_bpb=final, eval_windows=a.eval_windows, curve=curve, seconds=time.time() - t0,
               peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    log(f"FINAL {a.arm} {a.size} seed {a.seed} lr {a.lr}: valid bits/byte {final:.4f} ({a.eval_windows} windows)")


def mqar_batch(B, T, n_kv, gen, dev):
    """Multi-query associative recall in bytes: n_kv pairs (key from 128-191, value from 192-255), then each key again
    at a random later position; the target at a query is its value, every other target is ignored (-100)."""
    x = torch.randint(0, 128, (B, T), generator=gen)                    # filler bytes
    y = torch.full((B, T), -100)
    for b in range(B):
        keys = torch.randperm(64, generator=gen)[:n_kv] + 128
        vals = torch.randint(192, 256, (n_kv,), generator=gen)
        x[b, 0:2 * n_kv:2], x[b, 1:2 * n_kv:2] = keys, vals
        slots = torch.randperm(T - 2 * n_kv - 1, generator=gen)[:n_kv].sort().values + 2 * n_kv
        order = torch.randperm(n_kv, generator=gen)
        x[b, slots] = keys[order]
        y[b, slots] = vals[order]
    return x.to(dev), y.to(dev)


def train_mqar(a, log, out, dev):
    shape = matched_knob(a.arm, a.size, a.data_dir, a.cache)
    torch.manual_seed(2000 + a.seed)
    m = make(a.arm, a.size, tuple(shape["knob"]), a.data_dir).to(dev)
    T, B, steps = 256, 32, a.mqar_steps
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps, max(1, steps // 50)))
    gen = torch.Generator().manual_seed(a.seed)
    log(f"mqar {a.arm} {a.size} seed {a.seed} lr {a.lr}: {shape['nonzero']:,} non-zero parameters, {steps} steps, pairs 8-64")
    t0 = time.time()
    for s in range(steps):
        x, y = mqar_batch(B, T, int(2 ** torch.randint(3, 7, (1,), generator=gen).item()), gen, dev)
        loss = F.cross_entropy(m(x).float().reshape(-1, VOCAB), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (s + 1) % max(1, steps // 10) == 0:
            log(f"step {s + 1}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s")
    m.eval()
    acc = {}
    test_gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for n in (8, 16, 32, 64):
            hit = tot = 0
            for _ in range(8):
                x, y = mqar_batch(64, T, n, test_gen, dev)
                pred = m(x).argmax(-1)
                sel = y != -100
                hit += (pred[sel] == y[sel]).sum().item(); tot += sel.sum().item()
            acc[str(n)] = hit / tot
    res = dict(task="mqar", arm=a.arm, size=a.size, seed=a.seed, lr=a.lr, steps=steps, accuracy=acc, **shape_info(shape), seconds=time.time() - t0)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    log(f"FINAL mqar {a.arm} {a.size} seed {a.seed}: " + "  ".join(f"{k} pairs {v:.3f}" for k, v in acc.items()))


# ============================================================================ checks
def selftest(a):
    """Parallel form == recurrent form for every arm (small widths), on random bytes."""
    torch.manual_seed(0)
    ok = True
    for arm in ARMS:
        knob = {"gru": (64, 96), "ssm": (64, 96), "fly": (256, 64), "fly-nomem": (256, 64), "fly-dense": (128, 128)}[arm]
        m = make(arm, "watch", knob, a.data_dir).double().eval()
        ids = torch.randint(0, VOCAB, (2, 40))
        with torch.no_grad():
            par = m(ids)
            st = m.init_state(2, "cpu")
            rec = []
            for t in range(ids.shape[1]):
                lo, st = m.step(ids[:, t], st)
                rec.append(lo)
            rec = torch.stack(rec, 1)
        err = (par - rec).abs().max().item()
        print(f"{arm:10s} max |parallel - recurrent| = {err:.2e}  non-zero {nonzero_params(m):,}")
        ok &= err < 1e-6
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["lm", "mqar"], default="lm")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--size", choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--tokens", type=float, default=1e8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-windows", type=int, default=1024)
    ap.add_argument("--mqar-steps", type=int, default=5000)
    ap.add_argument("--out")
    ap.add_argument("--data", default="runs_tiny/data", help="byte corpus with train.bin and valid.bin")
    ap.add_argument("--data-dir", default="data/male_cns", help="connectome (fly arms)")
    ap.add_argument("--cache", default="runs_edge", help="where matched shapes are cached")
    ap.add_argument("--params", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a) else 1)
    if a.params:
        for size in SIZES:
            for arm in ARMS:
                r = matched_knob(arm, size, a.data_dir, a.cache)
                print(f"{size:5s} {arm:10s} D {r['knob'][0]:4d} H {r['knob'][1]:5d}  non-zero {r['nonzero']:>10,}  stored {r['stored']:>10,}  "
                      f"state {r['state_floats']:>8,} floats ({4 * r['state_floats'] / 1024:.0f} KiB fp32)")
        return
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (train_lm if a.task == "lm" else train_mqar)(a, log, a.out, dev)


if __name__ == "__main__":
    main()
