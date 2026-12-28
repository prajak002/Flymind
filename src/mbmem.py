#!/usr/bin/env python3
"""mbmem.py - the mushroom-body memory layer (prototype) and a multi-query associative recall benchmark.

IDEA
  The fly mushroom body is a key-value memory: ~50 projection neurons fan out to ~2,000 Kenyon cells of which only
  ~5% fire (a sparse, high-dimensional address), dopamine neurons gate plasticity separately in ~15 compartments,
  and ~34 output neurons read the stored associations. As a sequence-model layer:
    keys / queries   k = normalise(kWTA_k(W_k x)),  q = normalise(kWTA_k(W_q x))   sparse codes in M dims, k active
    state            S [M x d_v], gated delta rule with a write strength beta and a decay alpha PER COMPARTMENT
                     (the M slots split into C groups, each with its own learned gate: the dopamine signal)
                     S <- a (S - (b k)(k^T S)) + (b k) v^T        read  y = S^T q
  A dense fast-weight state's recall capacity grows with its key dimension d_k, and so does its cost per token
  (d_k x d_v). Sparse keys touch only k of M rows per token, so the layer should get the capacity of an M-dim state
  at the per-token cost of a k-dim one. This file tests the capacity half of that claim; the cost half needs a sparse
  kernel (the prototype computes densely).

MIXERS (same block, short convolution, MLP and training for all; only the memory rule changes)
  mamba2   linear attention with a per-head scalar decay (the Mamba-2 / SSD state update), dense keys of dim d_k
  gdn      gated delta rule (Gated DeltaNet), dense keys of dim d_k
  mb       mushroom-body layer: sparse expanded keys (M, top-k), compartment gates (C)
  mb with --topk M is the dense-expansion ablation; mb with --comps 1 the one-gate ablation.

BENCHMARK  multi-query associative recall (MQAR, Zoology, Arora et al. 2023): n key-value pairs, then the keys again
  in random order at random later positions; the model must output each key's value. Accuracy on the queries.

    python src/mbmem.py --mixer gdn --dk 16 --kv 32 --seed 1
    python src/mbmem.py --mixer mb --M 512 --topk 16 --comps 16 --kv 32 --seed 1
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================ task
def mqar(B, T, n_kv, vocab, gen):
    """-> tokens [B, T], targets [B, T] (-100 except at query positions). Keys from the lower half of the vocabulary,
    values from the upper half, token 0 is filler. Queries sit at random positions after the pairs."""
    half = vocab // 2
    if 2 * n_kv * 2 > T:
        raise SystemExit(f"--seq {T} too short for {n_kv} pairs and their queries")
    x = torch.zeros(B, T, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    for b in range(B):
        keys = torch.randperm(half - 1, generator=gen)[:n_kv] + 1
        vals = torch.randint(half, vocab, (n_kv,), generator=gen)
        x[b, 0:2 * n_kv:2], x[b, 1:2 * n_kv:2] = keys, vals
        slots = torch.randperm(T - 2 * n_kv, generator=gen)[:n_kv] + 2 * n_kv
        order = torch.randperm(n_kv, generator=gen)
        x[b, slots], y[b, slots] = keys[order], vals[order]
    return x, y


# ============================================================================ model
class ShortConv(nn.Module):
    """Depthwise causal convolution (kernel 4) + SiLU, as in Mamba / Gated DeltaNet: lets a value token see its key."""

    def __init__(self, D, k=4):
        super().__init__()
        self.k = k
        self.w = nn.Parameter(torch.randn(D, 1, k) / math.sqrt(k))

    def forward(self, x):                                                # [B, T, D]
        return F.silu(F.conv1d(F.pad(x.transpose(1, 2), (self.k - 1, 0)), self.w, groups=x.shape[-1]).transpose(1, 2))


def kwta(x, k, st=False):
    """k-winners-take-all: keep the k largest entries of the last dim (positive part), zero the rest.
    st: straight-through, so every unit gets the gradient of relu(x) (the forward pass stays exactly k-sparse)."""
    if k >= x.shape[-1]:
        return F.relu(x)
    top = x.topk(k, -1)
    hard = torch.zeros_like(x).scatter(-1, top.indices, F.relu(top.values))
    if not st:
        return hard
    soft = F.relu(x)
    return hard + (soft - soft.detach())


class Memory(nn.Module):
    """One fast-weight memory head. kind: mamba2 | gdn | mb."""

    def __init__(self, D, a):
        super().__init__()
        self.kind, dv = a.mixer, D
        self.dk = a.M if self.kind == "mb" else a.dk
        self.topk = a.topk if self.kind == "mb" else self.dk
        self.C = a.comps if self.kind == "mb" else 1
        if self.dk % self.C:
            raise SystemExit(f"{self.dk} key slots do not split into {self.C} compartments")
        self.conv = ShortConv(D)
        self.fixed = self.kind == "mb" and a.expansion == "fixed"
        self.st = a.kwta_grad == "st"
        if self.fixed:                     # FlyHash: small learned maps, then ONE fixed random expansion to M (not trained)
            self.q, self.k = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
            self.register_buffer("R", torch.randn(D, self.dk) * (torch.rand(D, self.dk) < 0.1) / math.sqrt(0.1 * D))
        else:
            self.q, self.k = nn.Linear(D, self.dk, bias=False), nn.Linear(D, self.dk, bias=False)
        self.v = nn.Linear(D, dv, bias=False)
        self.gate = nn.Linear(D, 2 * self.C)                              # beta and alpha per compartment (dopamine)
        nn.init.constant_(self.gate.bias[self.C:], 3.0)                   # decay starts near 1 (keep)
        self.o = nn.Linear(dv, D, bias=False)

    def codes(self, h):
        q, k = self.q(h), self.k(h)
        if self.fixed:
            q, k = q @ self.R, k @ self.R
        if self.kind == "mb":
            q, k = kwta(q, self.topk, self.st), kwta(k, self.topk, self.st)
        else:
            q, k = F.silu(q), F.silu(k)
        return F.normalize(q, dim=-1), F.normalize(k, dim=-1)

    def forward(self, x):                                                # [B, T, D] -> [B, T, D]
        B, T, _ = x.shape
        h = self.conv(x)
        q, k = self.codes(h)
        v = self.v(h)
        g = self.gate(h)
        beta = torch.sigmoid(g[..., :self.C]).repeat_interleave(self.dk // self.C, -1)          # [B, T, dk]
        alpha = torch.sigmoid(g[..., self.C:]).repeat_interleave(self.dk // self.C, -1)
        S = x.new_zeros(B, self.dk, v.shape[-1])
        out = []
        for t in range(T):
            kt, at = k[:, t], alpha[:, t, :, None]
            if self.kind == "mamba2":                                    # S <- a S + k v^T (one decay per head)
                S = at[:, :1] * S + kt[..., None] * v[:, t, None, :]
            else:                                                        # S <- a (S - (b k)(k^T S)) + (b k) v^T
                bk = beta[:, t] * kt
                if self.kind == "gdn":
                    at = at[:, :1]
                S = at * (S - bk[..., None] * torch.einsum("bm,bmd->bd", kt, S)[:, None, :]) + bk[..., None] * v[:, t, None, :]
            out.append(torch.einsum("bm,bmd->bd", q[:, t], S))
        return self.o(torch.stack(out, 1))


class Block(nn.Module):
    def __init__(self, D, a):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        self.mix = Memory(D, a)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


class Net(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.emb = nn.Embedding(a.vocab, a.d)
        self.blocks = nn.ModuleList(Block(a.d, a) for _ in range(a.layers))
        self.norm = nn.RMSNorm(a.d)
        self.head = nn.Linear(a.d, a.vocab, bias=False)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


# ============================================================================ train / eval
@torch.no_grad()
def accuracy(model, a, gen, n=512):
    model.eval()
    hit = tot = 0
    for _ in range(n // a.batch):
        x, y = (t.to(next(model.parameters()).device) for t in mqar(a.batch, a.seq, a.kv, a.vocab, gen))
        p = model(x).argmax(-1)
        m = y != -100
        hit += (p[m] == y[m]).sum().item()
        tot += m.sum().item()
    model.train()
    return hit / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixer", choices=["mamba2", "gdn", "mb"], required=True)
    ap.add_argument("--dk", type=int, default=64, help="dense key dimension (mamba2, gdn)")
    ap.add_argument("--M", type=int, default=512, help="mb: expanded key dimension (Kenyon cells)")
    ap.add_argument("--topk", type=int, default=16, help="mb: active key slots per token")
    ap.add_argument("--comps", type=int, default=16, help="mb: gated compartments")
    ap.add_argument("--expansion", choices=["learned", "fixed"], default="learned",
                    help="mb: learned D->M key maps, or FlyHash (learned D->D, then a fixed sparse random D->M)")
    ap.add_argument("--kwta-grad", choices=["hard", "st"], default="hard",
                    help="mb: gradient only through the k winners, or straight-through to every key unit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    gen, egen = torch.Generator().manual_seed(a.seed), torch.Generator().manual_seed(10_000 + a.seed)
    dev = torch.device(a.device)
    model = Net(a).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    name = a.mixer + (f"-M{a.M}-k{a.topk}-c{a.comps}-{a.expansion}-{a.kwta_grad}" if a.mixer == "mb" else f"-dk{a.dk}")
    state_rows = a.M if a.mixer == "mb" else a.dk
    touched = a.topk if a.mixer == "mb" else a.dk
    print(f"{name}: {nparam:,} parameters, state {state_rows} x {a.d} per layer, {touched} rows touched per token, "
          f"MQAR {a.kv} pairs / {a.seq} tokens / vocab {a.vocab}, seed {a.seed}", flush=True)
    t0, curve = time.time(), []
    for step in range(1, a.steps + 1):
        x, y = (t.to(dev) for t in mqar(a.batch, a.seq, a.kv, a.vocab, gen))
        loss = F.cross_entropy(model(x).reshape(-1, a.vocab), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps:
            acc = accuracy(model, a, egen, n=256)
            curve.append((step, round(loss.item(), 4), round(acc, 4)))
            print(f"  step {step} loss {loss.item():.3f} acc {acc:.3f}  {time.time() - t0:.0f}s", flush=True)
    acc = accuracy(model, a, torch.Generator().manual_seed(99_999), n=1024)
    res = {"name": name, "mixer": a.mixer, "seed": a.seed, "kv": a.kv, "seq": a.seq, "params": nparam,
           "state_rows": state_rows, "rows_touched": touched, "final_acc": acc, "curve": curve,
           "seconds": round(time.time() - t0), "args": vars(a)}
    print(f"FINAL {name} seed {a.seed}: recall accuracy {acc:.4f}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
