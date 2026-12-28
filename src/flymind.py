#!/usr/bin/env python3
"""
flymind.py - FlyMind: language models built on the MALE fruit-fly connectome (MaleCNS v1.0, 166,700 neurons,
6,242,085 connections with >= 5 synapses), pretrained from scratch with checkpoints and a teachability probe.

ONE FILE, EVERY VARIANT
  --neuron  state | attn | spiking | ff | attnff   the neuron architecture inside the fly brain
  --brains  1 | 10 | 50                     how many connected copies of the male brain
  presets   s-<neuron>-<brains>  short run, one H100 (50M / 10M / 1M tokens for 1 / 10 / 50 brains)
            l-<neuron>-<brains>  long run, multi-GPU full pipeline (3B pretrain -> 100M mid-train -> 100M SFT)
            xl-<neuron>-10 / -50 the original large colonies: 2,048-wide stream, all-to-all links, full GNCA,
                                 1 / 5 SwiGLU blocks (xl-state-50 = the 1.5B-parameter 50-brain model)
            s-/l-moe-<1|10|50>, xl-moe-<10|50>   mixture of fly-brain experts (ff neurons), <E> expert brains per layer
            s-transformer, s-gru, l-transformer, l-gru   non-fly control baselines

  python prepare_male_flybrain.py data/male_cns
  python flymind.py params --preset l-attn-10          # exact parameter table
  python flymind.py pretrain --preset s-state-1        # short run (probes at every milestone)
  torchrun --nproc_per_node 8 flymind.py all --preset l-ff-50   # long run on 8 GPUs
  bash bench.sh k1                                      # the plan's phases (FlyMind_Plan.docx)

NEURON ARCHITECTURES (all on the same male wiring, Dale's law, trained multiplier per connection)
  state    recurrent rate neuron with an S-dim state; synaptic input = sum over real synapses gated per edge by
           GNCA: sigmoid(biological prior + neuromodulation + content q_post.k_pre); selective retention gamma
  attn     attention neuron: softmax over its OWN presynaptic partners with the GNCA score (connectome-masked
           attention), plus the same recurrent state and retention
  spiking  leaky integrate-and-fire: v <- 4 tanh((beta v + input - spike*thr)/4), spike = 1[v > thr] (surrogate grad)
  ff       normal feed-forward neuron: no state; each token's signal makes 3 synaptic hops through the wiring;
           brains act as mixture-of-experts (each token visits its top-2 brains only)
  attnff   feed-forward ATTENTION neuron: no state; at each of the 3 hops every neuron attends (softmax) over its own
           presynaptic partners, scored by the synapse's code + the token's context + both neurons' activities

MOE (--arch moe): layers of [causal self-attention -> mixture of E expert male brains with ff neurons, top-2
  routing, load-balancing loss]; the output reads only the last layer's brain messages (via self-attention).

ATTENTION IN EVERY VARIANT
  * causal self-attention over the tokens before the brains read them
  * causal self-attention over the brains' messages before the output
  * state / attn / spiking: GNCA edge attention + a linear-attention memory written from brain messages
  Predictions are read ONLY from the brains' descending neurons (strict bottleneck; bypass test).

TRAINING (Ai2 / OLMo recipe): pretrain (FineWeb-Edu, Dolma 3, PMC OA, Sangraha Hindi, optional MIMIC ICD coding)
  -> mid-train (Dolmino) -> SFT (Dolci-Instruct). Backpropagation only. Checkpoints: latest.pt every 200 steps,
  step_*.pt every 2,000, milestone_*.pt at token milestones (with the fixed Hindi-QA teachability probe), final.pt.
"""
import argparse
import collections
import gzip
import io
import json
import math
import os
import queue
import random
import re
import string
import sys
import threading
import time
import unicodedata
from datetime import timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = {"ACH": 0, "GABA": 1, "GLUT": 2, "HIS": 3, "DA": 4, "SER": 4, "OCT": 4, "UNK": 5}
SIGN = {"ACH": 1.0, "GABA": -1.0, "GLUT": -1.0, "HIS": -1.0, "DA": 1.0, "SER": 1.0, "OCT": 1.0, "UNK": 1.0}
N_CH = 6
TOKENIZER = "Qwen/Qwen2.5-32B-Instruct"     # 151,665 tokens, strong Indic + code coverage
TOKENIZERS = {"qwen": "Qwen/Qwen2.5-32B-Instruct",       # 151,665 tokens (v0.1.0 protocol)
              "smol49k": "HuggingFaceTB/SmolLM2-135M"}   # 49,152 tokens, same <|endoftext|>/<|im_*|> specials


def set_tokenizer(name):
    global TOKENIZER
    TOKENIZER = TOKENIZERS.get(name or "qwen", name)

# ============================================================================ small utils
RANK, WORLD, LOCAL = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
EXPORT_SAFE = os.environ.get("FLYMIND_EXPORT_SAFE", "") == "1"   # core-ATen-only ops, for on-device (ExecuTorch) export


def log(*a):
    if RANK == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def device():
    return torch.device(f"cuda:{LOCAL}" if torch.cuda.is_available() else "cpu")


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER)


# ============================================================================ connectome -> colony graph
def load_graph(a):
    """Male CNS graph with transmitter channels, Dale signs, roles, cell types and modulatory neurons."""
    import pandas as pd
    neu = pd.read_csv(os.path.join(a.data_dir, "neurons.csv.gz"), keep_default_na=False)
    E = np.load(os.path.join(a.data_dir, "edges.npz"))
    keep = E["syn"] >= a.min_syn
    pre, post, syn = E["pre"][keep].astype(np.int64), E["post"][keep].astype(np.int64), E["syn"][keep].astype(np.float32)
    if a.subsample_neurons:                                  # smoke tests only: a random sub-brain
        rng = np.random.default_rng(0)
        must = np.where(neu.role.isin(["output"]) | neu.nt.isin(["DA", "SER", "OCT"]))[0]
        must = rng.choice(must, min(len(must), a.subsample_neurons // 3), replace=False)
        rest = rng.choice(np.setdiff1d(np.arange(len(neu)), must), a.subsample_neurons - len(must), replace=False)
        sel = np.sort(np.concatenate([must, rest]))
        remap = -np.ones(len(neu), np.int64); remap[sel] = np.arange(len(sel))
        m = (remap[pre] >= 0) & (remap[post] >= 0)
        pre, post, syn = remap[pre[m]], remap[post[m]], syn[m]
        neu = neu.iloc[sel].reset_index(drop=True)
    n = len(neu)
    if a.wiring == "rewired" and getattr(a, "arch", "") not in ("flyformer", "flymind5", "flyslice", "hybrid"):
        raise SystemExit("--wiring rewired rewires the population graph: only for flyformer, flymind5, flyslice and hybrid")
    if a.wiring == "shuffled":                               # control: same degrees and weights, random targets
        post = np.random.default_rng(int(getattr(a, "shuffle_seed", 0))).permutation(post)
        key = pre * n + post
        ok = pre != post
        key, syn = key[ok], syn[ok]
        uk, inv = np.unique(key, return_inverse=True)
        syn = np.bincount(inv, weights=syn).astype(np.float32)
        pre, post = uk // n, uk % n
    nt = neu.nt.values
    chan = np.array([CHANNELS.get(x, 5) for x in nt], np.int64)
    sign = np.array([SIGN.get(x, 1.0) for x in nt], np.float32)
    norm = np.bincount(post, weights=syn, minlength=n) + 1e-6
    base = sign[pre] * syn / norm[post]
    outdeg = np.bincount(pre, minlength=n)
    inp = np.where((neu.role.values == "input") & (outdeg > 0))[0]
    outp = np.where(neu.role.values == "output")[0]
    mod = np.where(np.isin(nt, ["DA", "SER", "OCT"]))[0]
    tlab = neu["type"].where(neu["type"] != "", neu["class"].where(neu["class"] != "", neu.superclass))
    type_id, tnames = pd.factorize(tlab)
    nt_code = np.array([["ACH", "GABA", "GLUT", "HIS", "DA", "SER", "OCT", "UNK"].index(x)
                        if x in ("ACH", "GABA", "GLUT", "HIS", "DA", "SER", "OCT") else 7 for x in nt], np.int64)
    g = dict(n=n, pre=pre, post=post, chan_e=chan[pre], base=base.astype(np.float32), sign=sign,
             syn=syn.astype(np.float32), nt_code=nt_code,
             type_id=type_id.astype(np.int64), n_types=len(tnames),
             inp=inp, outp=outp, mod=mod)
    log(f"connectome: {n:,} neurons, {len(pre):,} connections (>= {a.min_syn} syn), {len(inp):,} live inputs, "
        f"{len(outp):,} descending outputs, {len(mod):,} modulatory, {len(tnames):,} cell types, "
        f"wiring={a.wiring}")
    return g


# ============================================================================ shared building blocks
class TiedLMMixin:
    """Shared output head: next-token logits against the tied input embedding, chunked loss."""

    def logits(self, feats):
        return self.logit_scale * (self.norm(feats) @ self.emb.weight.t()) / math.sqrt(self.D) + self.out_bias

    def token_nll(self, feats, targets, mask, chunk=2048):
        from torch.utils.checkpoint import checkpoint
        f = feats.reshape(-1, feats.shape[-1])
        y, m = targets.reshape(-1), mask.reshape(-1).to(f.dtype)
        tot = f.new_zeros(())

        def part(ff, yy, mm):
            return (F.cross_entropy(self.logits(ff), yy, reduction="none") * mm).sum()
        for i in range(0, f.shape[0], chunk):
            args = (f[i:i + chunk], y[i:i + chunk], m[i:i + chunk])
            tot = tot + (checkpoint(part, *args, use_reentrant=False) if torch.is_grad_enabled() else part(*args))
        return tot

    def token_kd(self, feats, t_logits, mask, temp=1.0, chunk=2048):
        """Pretraining distillation: summed temp^2 * KL(teacher || student) over the masked tokens (Hinton et al. 2015)."""
        from torch.utils.checkpoint import checkpoint
        f = feats.reshape(-1, feats.shape[-1])
        tl, m = t_logits.reshape(-1, t_logits.shape[-1]), mask.reshape(-1).float()
        tot = f.new_zeros((), dtype=torch.float32)

        def part(ff, tt, mm):
            s = F.log_softmax(self.logits(ff).float() / temp, -1)
            t = F.log_softmax(tt.float() / temp, -1)
            return ((t.exp() * (t - s)).sum(-1) * mm).sum() * temp ** 2
        for i in range(0, f.shape[0], chunk):
            args = (f[i:i + chunk], tl[i:i + chunk], m[i:i + chunk])
            tot = tot + (checkpoint(part, *args, use_reentrant=False) if torch.is_grad_enabled() else part(*args))
        return tot

    def _init_head(self, vocab, D):
        self.D = D
        self.emb = nn.Embedding(vocab, D)
        nn.init.normal_(self.emb.weight, std=1.0)
        self.norm = nn.LayerNorm(D)
        self.out_bias = nn.Parameter(torch.zeros(vocab))
        self.logit_scale = nn.Parameter(torch.tensor(0.1))


def sdpa(q, k, v, attn_mask=None):
    """F.scaled_dot_product_attention, or with EXPORT_SAFE its plain matmul-softmax form (core ATen ops only, so the
    backward pass exports to ExecuTorch). attn_mask is boolean (True = may attend) or additive."""
    if not EXPORT_SAFE:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if attn_mask is not None:
        att = torch.where(attn_mask, att, torch.finfo(att.dtype).min) if attn_mask.dtype == torch.bool else att + attn_mask
    return torch.softmax(att, -1) @ v


def segment_info(reset):
    """Positions inside each document and a causal, document-blocked attention mask from reset flags."""
    B, T = reset.shape
    idx = torch.arange(T, device=reset.device)
    if EXPORT_SAFE:      # on-device export: cummax is not a core ATen op; same values from a masked max, O(T^2)
        tri = idx[:, None] >= idx[None, :]
        start = (tri[None] * (idx[None] * reset)[:, None, :]).amax(-1)
    else:
        start = torch.cummax(idx[None] * reset, dim=1).values
    pos = idx[None] - start
    seg = reset.cumsum(1)
    mask = (seg[:, :, None] == seg[:, None, :]) & (idx[None, :, None] >= idx[None, None, :])
    return pos, mask[:, None]


class Teacher:
    """Frozen pretrained causal LM that shares the student's tokenizer, for pretraining distillation.
    It sees exactly the student's packed batch: document-blocked causal attention, positions restarting per document."""

    def __init__(self, name, tok, dev):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        probe = "The male fly CNS has 166,691 neurons. Patient denies chest pain. नमस्ते दुनिया <|endoftext|>"
        ttok = AutoTokenizer.from_pretrained(name)
        if ttok.encode(probe, add_special_tokens=False) != tok.encode(probe, add_special_tokens=False):
            raise SystemExit(f"distillation teacher {name} does not share the student tokenizer {TOKENIZER}")
        self.V = len(tok)
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        if self.m.config.vocab_size < self.V:
            raise SystemExit(f"teacher vocab {self.m.config.vocab_size} < student vocab {self.V}")
        log(f"distillation teacher {name}: {sum(p.numel() for p in self.m.parameters()):,} parameters (frozen, bf16)")

    @torch.no_grad()
    def logits(self, ids, reset):
        pos, mask = segment_info(reset)
        return self.m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[..., :self.V]


class Attention(nn.Module):
    def __init__(self, D, head_dim=64):
        super().__init__()
        self.h, self.hd = max(1, D // head_dim), head_dim
        self.qkv = nn.Linear(D, 3 * self.h * self.hd, bias=False)
        self.out = nn.Linear(self.h * self.hd, D, bias=False)
        nn.init.zeros_(self.out.weight)

    def rope(self, x, pos):
        half = self.hd // 2
        freq = 10000 ** (-torch.arange(half, device=x.device, dtype=x.dtype) / half)
        ang = pos[:, None, :, None].to(x.dtype) * freq                   # [B,1,T,half]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * ang.cos() - x2 * ang.sin(), x1 * ang.sin() + x2 * ang.cos()], -1)

    def forward(self, x, pos, mask, head_gain=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        y = sdpa(self.rope(q, pos), self.rope(k, pos), v, attn_mask=mask).transpose(1, 2)
        if head_gain is not None:                                        # [B, T, heads] neuromodulatory gain
            y = y * head_gain[..., None]
        return self.out(y.reshape(B, T, -1))


class AttnBlock(nn.Module):
    """Pre-norm causal self-attention (+ optional SwiGLU) with residuals."""

    def __init__(self, D, mlp_mult=0.0):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.attn = Attention(D)
        self.mlp = SwiGLU(D, mlp_mult) if mlp_mult > 0 else None

    def forward(self, x, pos, mask):
        x = x + self.attn(self.ln(x), pos, mask)
        return self.mlp(x) if self.mlp is not None else x


class SwiGLU(nn.Module):
    """Pre-norm gated MLP (zero-initialised output: starts as identity). Input side only: it prepares what
    the brains read, it can never reach the output without passing through neurons."""

    def __init__(self, D, mult):
        super().__init__()
        H = int(mult * D)
        self.norm = nn.LayerNorm(D)
        self.up = nn.Linear(D, 2 * H, bias=False)
        self.down = nn.Linear(H, D, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class CSRGraph:
    """One brain's synapses as CSR (rows = target neuron) plus its transpose, built once."""

    def __init__(self, g, dev):
        rows, cols, n = g["post"], g["pre"], g["n"]
        order = np.lexsort((cols, rows))
        self.order = order
        r, c = rows[order], cols[order]
        self.shape = (n, n)
        self.row = torch.from_numpy(r).to(dev)
        self.col = torch.from_numpy(c).to(dev)
        self.crow = torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(r, minlength=n))])).to(dev)
        permT = np.lexsort((r, c))
        self.permT = torch.from_numpy(permT).to(dev)
        self.colT = torch.from_numpy(r[permT]).to(dev)
        self.crowT = torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(c, minlength=n))])).to(dev)


class EdgeSpMM(torch.autograd.Function):
    """out = W a for sparse W with per-edge values v; dL/dv computed only on real edges (no dense N x N)."""

    @staticmethod
    def forward(ctx, v, a, S):
        ctx.save_for_backward(v, a)
        ctx.S = S
        return torch.sparse.mm(torch.sparse_csr_tensor(S.crow, S.col, v.detach(), size=S.shape), a)

    @staticmethod
    def backward(ctx, g):
        v, a = ctx.saved_tensors
        S = ctx.S
        gv = ga = None
        if ctx.needs_input_grad[1]:
            ga = torch.sparse.mm(torch.sparse_csr_tensor(S.crowT, S.colT, v.detach()[S.permT], size=S.shape), g)
        if ctx.needs_input_grad[0]:
            gv = torch.empty_like(v)
            step = max(1, (1 << 26) // max(1, g.shape[1]))
            for i in range(0, v.numel(), step):
                gv[i:i + step] = (g[S.row[i:i + step]] * a[S.col[i:i + step]]).sum(1)
        return gv, ga, None



# ============================================================================ connectome edge kernels (GNCA)
class EdgeGraph:
    """The male connectome's edges, shared by every brain: sorted by target neuron, stored once
    (brain k's neuron ids are the same ids offset by k*N, so no K-times-larger index arrays exist)."""

    def __init__(self, g, dev):
        order = np.argsort(g["post"], kind="stable")
        self.order = order
        self.pre = torch.from_numpy(g["pre"][order]).to(dev)
        self.post = torch.from_numpy(g["post"][order]).to(dev)
        self.E, self.n = len(order), g["n"]


class GatedEdgeAgg(torch.autograd.Function):
    """GNCA message passing on the real graph (paper sec. 8.1-8.2, 9.1-9.2), for K brains at once:

        logit_e,b = s_e + z_e . mu_k,b + q_k,post(e),b . k_k,pre(e),b          (prior + modulation + content)
        M_k,i,b   = sum_{e: post(e)=i} sigmoid(logit_e,b) * w_k,e * rate_k,pre(e),b

    Gates are never stored: forward and backward run over edge chunks and the backward recomputes them,
    so memory is O(N) per step instead of O(edges x batch)."""

    @staticmethod
    def forward(ctx, rate, q, kk, w, s, z, mu, G, chunk):
        K, n, B = rate.shape
        out = rate.new_zeros(K, n, B)
        content = q.numel() > 0
        for k in range(K):
            for a in range(0, G.E, chunk):
                pre, post = G.pre[a:a + chunk], G.post[a:a + chunk]
                l = s[a:a + chunk, None] + z[a:a + chunk] @ mu[k]
                if content:
                    l = l + (q[k][post] * kk[k][pre]).sum(1)
                out[k].index_add_(0, post, torch.sigmoid(l) * w[k, a:a + chunk, None] * rate[k][pre])
        ctx.save_for_backward(rate, q, kk, w, s, z, mu)
        ctx.G, ctx.chunk = G, chunk
        return out

    @staticmethod
    def backward(ctx, go):
        rate, q, kk, w, s, z, mu = ctx.saved_tensors
        G, chunk = ctx.G, ctx.chunk
        K = rate.shape[0]
        content = q.numel() > 0
        g_rate, g_w = torch.zeros_like(rate), torch.zeros_like(w)
        g_s, g_z, g_mu = torch.zeros_like(s), torch.zeros_like(z), torch.zeros_like(mu)
        g_q, g_k = (torch.zeros_like(q), torch.zeros_like(kk)) if content else (None, None)
        for k in range(K):
            for a in range(0, G.E, chunk):
                b = a + chunk
                pre, post = G.pre[a:b], G.post[a:b]
                l = s[a:b, None] + z[a:b] @ mu[k]
                if content:
                    qp, kp = q[k][post], kk[k][pre]
                    l = l + (qp * kp).sum(1)
                gt = torch.sigmoid(l)
                Go, rp, we = go[k][post], rate[k][pre], w[k, a:b, None]
                g_w[k, a:b] = (Go * gt * rp).sum(1)
                g_rate[k].index_add_(0, pre, Go * gt * we)
                dl = Go * we * rp * gt * (1 - gt)                        # d loss / d gate logit
                g_s[a:b] += dl.sum(1)
                g_z[a:b] += dl @ mu[k].t()
                g_mu[k] += z[a:b].t() @ dl
                if content:
                    g_q[k].index_add_(0, post, dl[:, None, :] * kp)
                    g_k[k].index_add_(0, pre, dl[:, None, :] * qp)
        return g_rate, g_q, g_k, g_w, g_s, g_z, g_mu, None, None


class SoftmaxEdgeAgg(torch.autograd.Function):
    """Connectome-masked attention (paper Hypothesis III) for K brains: every neuron attends over its OWN
    presynaptic partners only, with the GNCA score (biological prior + modulation + content):

        logit_e,b = s_e + z_e . mu_k,b + q_post(e),b . k_pre(e),b
        alpha_e,b = softmax of logit over the incoming synapses of post(e)
        M_i,b     = sum_{e -> i} alpha_e,b * w_e * rate_pre(e),b

    Forward = two chunked passes (per-neuron max, then normaliser + numerator); backward recomputes alpha:
        dL/dlogit_e = alpha_e * g_i * (w_e r_j - M_i)."""

    @staticmethod
    def _logits(k, a, b, s, z, mu, q, kk, G, content):
        pre, post = G.pre[a:b], G.post[a:b]
        l = s[a:b, None] + z[a:b] @ mu[k]
        if content:
            l = l + (q[k][post] * kk[k][pre]).sum(1)
        return pre, post, l

    @staticmethod
    def forward(ctx, rate, q, kk, w, s, z, mu, G, chunk):
        K, n, B = rate.shape
        content = q.numel() > 0
        mx = rate.new_full((K, n, B), float("-inf"))
        Z, num = rate.new_zeros(K, n, B), rate.new_zeros(K, n, B)
        for k in range(K):
            for a in range(0, G.E, chunk):
                pre, post, l = SoftmaxEdgeAgg._logits(k, a, a + chunk, s, z, mu, q, kk, G, content)
                mx[k].scatter_reduce_(0, post[:, None].expand(-1, B), l, "amax", include_self=True)
            for a in range(0, G.E, chunk):
                pre, post, l = SoftmaxEdgeAgg._logits(k, a, a + chunk, s, z, mu, q, kk, G, content)
                ex = torch.exp(l - mx[k][post])
                Z[k].index_add_(0, post, ex)
                num[k].index_add_(0, post, ex * w[k, a:a + chunk, None] * rate[k][pre])
        out = num / Z.clamp_min(1e-30)
        ctx.save_for_backward(rate, q, kk, w, s, z, mu, mx, Z, out)
        ctx.G, ctx.chunk = G, chunk
        return out

    @staticmethod
    def backward(ctx, go):
        rate, q, kk, w, s, z, mu, mx, Z, out = ctx.saved_tensors
        G, chunk = ctx.G, ctx.chunk
        K = rate.shape[0]
        content = q.numel() > 0
        g_rate, g_w = torch.zeros_like(rate), torch.zeros_like(w)
        g_s, g_z, g_mu = torch.zeros_like(s), torch.zeros_like(z), torch.zeros_like(mu)
        g_q, g_k = (torch.zeros_like(q), torch.zeros_like(kk)) if content else (None, None)
        for k in range(K):
            for a in range(0, G.E, chunk):
                b = a + chunk
                pre, post, l = SoftmaxEdgeAgg._logits(k, a, b, s, z, mu, q, kk, G, content)
                al = torch.exp(l - mx[k][post]) / Z[k][post]
                Go, rp, we = go[k][post], rate[k][pre], w[k, a:b, None]
                g_w[k, a:b] = (Go * al * rp).sum(1)
                g_rate[k].index_add_(0, pre, Go * al * we)
                dl = al * Go * (we * rp - out[k][post])
                g_s[a:b] += dl.sum(1)
                g_z[a:b] += dl @ mu[k].t()
                g_mu[k] += z[a:b].t() @ dl
                if content:
                    g_q[k].index_add_(0, post, dl[:, None, :] * kk[k][pre])
                    g_k[k].index_add_(0, pre, dl[:, None, :] * q[k][post])
        return g_rate, g_q, g_k, g_w, g_s, g_z, g_mu, None, None


def spike_fn(x, sharpness=4.0, dampening=0.3):
    """Heaviside spike in the forward pass; dampened sigmoid surrogate gradient in the backward pass
    (pseudo-derivative scaled by 0.3, as in Bellec et al.'s recurrent spiking networks, so gradients do not
    explode through hundreds of recurrent time steps)."""
    sg = dampening * torch.sigmoid(sharpness * x)
    return (x > 0).to(x.dtype) + (sg - sg.detach())                     # exactly 0/1 forward, surrogate backward


# ============================================================================ the fly-brain colony (4 neuron types)
NEURONS = ("state", "attn", "spiking", "ff", "attnff")
FF_LIKE = ("ff", "attnff")                      # stateless neuron types (parallel over tokens, brains as experts)
BRAIN_PARAM_PREFIXES = ("w_raw", "theta", "a", "s", "thr_raw", "code_", "gate_", "Wm", "Wq", "Wk", "eta", "U", "w_in",
                        "b_in", "v_out", "ret_", "Mproj", "Xproj", "cross_raw", "write", "read_gain", "Qv", "Kv")


class FlyColony(TiedLMMixin, nn.Module):
    """K copies of the 166,700-neuron MALE fruit-fly CNS (MaleCNS v1.0) with a choice of neuron architecture.

    neuron = state    recurrent rate neuron; synapses gated per edge by GNCA (prior + modulation + content)
             attn     recurrent attention neuron: softmax over its own presynaptic partners (connectome-masked attention)
             spiking  leaky integrate-and-fire neuron, 0/1 spikes, surrogate gradients
             ff       normal feed-forward neuron: no state; each token's signal makes `conn_steps` synaptic hops
             attnff   feed-forward attention neuron: no state; at every hop each neuron attends (softmax) over its own
                      presynaptic partners, scored by the synapse's code, the token's context and both activities

    Every variant has token-level attention: causal self-attention over the tokens before the brains read them,
    and causal self-attention over the brains' messages before the output. Predictions are read ONLY from the
    brains' descending neurons (strict bottleneck; see the bypass test)."""

    def __init__(self, g, a, vocab):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        nt = self.neuron = a.neuron
        K, n, D = a.brains, g["n"], a.d_emb
        self.K, self.n = K, n
        self.S = 2 if nt == "spiking" else a.neuron_dim
        self.M, self.H, self.dk, self.rb, self.rq = a.mod_dim, a.mem_heads, a.mem_dim, a.edge_rank, a.qk_rank
        self.micro, self.floor, self.steps = a.micro_steps, a.gamma_floor, a.conn_steps
        self.topk, self.ckpt_tokens, self.tbptt = min(a.top_k, K), a.ckpt_tokens, a.tbptt
        self.cross_mode = "none" if (K == 1 or nt in FF_LIKE) else (a.cross_links if not (K == 2 and a.cross_links == "ring") else "all")
        self.cfg = {k: getattr(a, k) for k in ("arch", "neuron", "brains", "d_emb", "mod_dim", "micro_steps", "gamma_floor",
                                               "stream_blocks", "mlp_mult", "top_k", "min_syn", "wiring", "subsample_neurons",
                                               "tau_min", "tau_max", "neuron_dim", "cross_links", "mem_heads", "mem_dim",
                                               "edge_rank", "qk_rank", "gate_init", "conn_steps", "input_attn", "colony_attn", "tbptt")}
        self.cfg["vocab"] = vocab
        self._g, self.G_, self.C_ = g, None, None
        T, S, E = g["n_types"], self.S, len(g["pre"])
        for name, arr in (("inp", g["inp"]), ("outp", g["outp"]), ("mod", g["mod"]), ("type_id", g["type_id"])):
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(np.asarray(arr, np.int64))), persistent=False)
        self.register_buffer("sign_n", torch.from_numpy(g["sign"]), persistent=False)
        # ---- token-level attention (every variant)
        self.in_attn = nn.ModuleList(AttnBlock(D) for _ in range(a.input_attn))
        self.msg_attn = nn.ModuleList(AttnBlock(D) for _ in range(a.colony_attn))
        # ---- interface between tokens and brains
        self.read = nn.Linear(D, len(g["inp"]), bias=False)
        nn.init.normal_(self.read.weight, std=1 / math.sqrt(D))
        self.read_gain = nn.Parameter(torch.ones(K, D))
        self.write = nn.Parameter(torch.randn(K, D, len(g["outp"])) * (0.02 / math.sqrt(len(g["outp"]))))
        self.router = nn.Linear(D, K, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        # ---- synapses: Dale-signed anatomy x trained multiplier in [0.1, 5] (starts at 1)
        self.w_raw = nn.Parameter(torch.full((K, E), math.log(0.9 / 4.0)))
        self.theta = nn.Parameter(torch.zeros(K, n))
        if nt == "ff":
            o = np.lexsort((g["pre"], g["post"]))                          # CSR order
            self.register_buffer("base", torch.from_numpy(g["base"][o]), persistent=False)
            return
        if nt == "attnff":                                                 # EdgeGraph order (softmax kernel)
            o = np.argsort(g["post"], kind="stable")
            self.register_buffer("base", torch.from_numpy(np.ascontiguousarray(g["sign"][g["pre"][o]].astype(np.float32))),
                                 persistent=False)
            self.register_buffer("logsyn", torch.from_numpy(np.log1p(g["syn"][o]).astype(np.float32)), persistent=False)
            for name, arr in (("e_nt", g["nt_code"][g["pre"][o]]), ("e_tpre", g["type_id"][g["pre"][o]]),
                              ("e_tpost", g["type_id"][g["post"][o]])):
                self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(arr.astype(np.int64))), persistent=False)
            rb = self.rb
            self.code_nt = nn.Parameter(torch.randn(8, rb) * 0.1)
            self.code_pre = nn.Parameter(torch.randn(T, rb) * 0.1)
            self.code_post = nn.Parameter(torch.randn(T, rb) * 0.1)
            self.code_syn = nn.Parameter(torch.randn(rb) * 0.1)
            self.gate_beta = nn.Parameter(torch.randn(rb) * 0.01)          # biological prior of each synapse
            self.gate_bias = nn.Parameter(torch.zeros(()))
            self.Wm = nn.Parameter(torch.randn(K, rb, D) * 0.01)           # token context -> modulation of the scores
            self.Qv = nn.Parameter(torch.randn(T) * 0.1)                  # content: query / key gain per cell type
            self.Kv = nn.Parameter(torch.randn(T) * 0.1)
            return
        # ---- recurrent neuron types: GNCA edge code / gates, neuromodulation, memory, links
        o = np.argsort(g["post"], kind="stable")                           # EdgeGraph order
        msign = g["sign"][g["pre"][o]].astype(np.float32)
        base = msign if nt == "attn" else g["base"][o]                     # softmax already normalises per neuron
        self.register_buffer("base", torch.from_numpy(np.ascontiguousarray(base)), persistent=False)
        self.register_buffer("logsyn", torch.from_numpy(np.log1p(g["syn"][o]).astype(np.float32)), persistent=False)
        for name, arr in (("e_nt", g["nt_code"][g["pre"][o]]), ("e_tpre", g["type_id"][g["pre"][o]]),
                          ("e_tpost", g["type_id"][g["post"][o]])):
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(arr.astype(np.int64))), persistent=False)
        self.code_nt = nn.Parameter(torch.randn(8, self.rb) * 0.1)
        self.code_pre = nn.Parameter(torch.randn(T, self.rb) * 0.1)
        self.code_post = nn.Parameter(torch.randn(T, self.rb) * 0.1)
        self.code_syn = nn.Parameter(torch.randn(self.rb) * 0.1)
        self.gate_beta = nn.Parameter(torch.randn(self.rb) * 0.01)
        g0 = a.gate_init
        self.gate_bias = nn.Parameter(torch.tensor(math.log(g0 / (1 - g0))))
        self.Wm = nn.Parameter(torch.randn(K, self.rb, self.M) * 0.01)
        if self.rq > 0:
            self.Wq = nn.Parameter(torch.randn(K, self.rq, S) / math.sqrt(S))
            self.Wk = nn.Parameter(torch.randn(K, self.rq, S) / math.sqrt(S))
            self.eta = nn.Parameter(torch.tensor(0.1))
        rng = np.random.default_rng(1)
        tau = np.exp(rng.uniform(np.log(a.tau_min), np.log(a.tau_max), (K, n)))
        u = (np.clip(1 - 1 / tau, self.floor + 1e-4, 1 - 1e-5) - self.floor) / (1 - self.floor)
        self.a = nn.Parameter(torch.tensor(np.log(u / (1 - u)), dtype=torch.float32))   # retention (or membrane leak)
        if nt == "spiking":
            self.thr_raw = nn.Parameter(torch.full((K, n), math.log(math.expm1(0.5))))  # firing threshold 0.5
        else:
            self.s = nn.Parameter(torch.zeros(K, n))
            self.U = nn.Parameter(torch.randn(T, S, S) * (0.1 / math.sqrt(S)))
            w_in = torch.zeros(T, S); w_in[:, 0] = 1.0
            if S > 1:
                w_in[:, 1:] = torch.randn(T, S - 1) * 0.5
            self.w_in = nn.Parameter(w_in)
            self.b_in = nn.Parameter(torch.zeros(T, S))
            v_out = torch.zeros(T, S); v_out[:, 0] = 1.0
            self.v_out = nn.Parameter(v_out)
            self.ret_h = nn.Parameter(torch.zeros(T, S))
            self.ret_m = nn.Parameter(torch.zeros(T, self.M))
        self.Mproj = nn.Parameter(torch.randn(K, self.M, len(g["mod"])) / math.sqrt(max(1, len(g["mod"]))))
        self.Xproj = nn.Parameter(torch.zeros(K, self.M, D))
        if self.cross_mode == "all":
            pairs = [(k, l) for k in range(K) for l in range(K) if k != l]
            self.register_buffer("pair_k", torch.tensor([p[0] for p in pairs]), persistent=False)
            self.register_buffer("pair_l", torch.tensor([p[1] for p in pairs]), persistent=False)
            self.cross_raw = nn.Parameter(torch.full((len(pairs), n), math.log(math.expm1(0.05))))
        elif self.cross_mode == "ring":
            self.cross_raw = nn.Parameter(torch.full((K, 2, n), math.log(math.expm1(0.05))))
        hd = self.H * self.dk
        self.mq, self.mk, self.mv = (nn.Linear(D, hd, bias=False) for _ in range(3))
        self.mo = nn.Linear(hd, D, bias=False)
        nn.init.zeros_(self.mo.weight)
        self.M0 = nn.Parameter(torch.zeros(self.H, self.dk, self.dk))
        self.mem_decay_raw = nn.Parameter(torch.linspace(2.0, 6.0, self.H))
        self.blocks = nn.ModuleList(SwiGLU(D, a.mlp_mult) for _ in range(a.stream_blocks))

    # ------------------------------------------------------------------ graph structures (built once per device)
    def graph(self):
        if self.G_ is None or self.G_.pre.device != self.w_raw.device:
            self.G_ = EdgeGraph(self._g, self.w_raw.device)
        return self.G_

    def csr(self):
        if self.C_ is None or self.C_.row.device != self.w_raw.device:
            self.C_ = CSRGraph(self._g, self.w_raw.device)
        return self.C_

    def consts(self):
        C = None
        if self.cross_mode == "all":
            vals = self.sign_n[None] * F.softplus(self.cross_raw)
            C = vals.new_zeros(self.K, self.K, self.n).index_put((self.pair_k, self.pair_l), vals)
        elif self.cross_mode == "ring":
            C = self.sign_n[None, None] * F.softplus(self.cross_raw)
        z = (self.code_nt[self.e_nt] + self.code_pre[self.e_tpre] + self.code_post[self.e_tpost]
             + self.logsyn[:, None] * self.code_syn)
        z = z * torch.rsqrt(z.pow(2).mean(1, keepdim=True) + 1e-6)
        c = dict(C=C, z=z, prior=z @ self.gate_beta + self.gate_bias,
                 w=self.base[None] * (0.1 + 4.9 * torch.sigmoid(self.w_raw)), decay=torch.sigmoid(self.mem_decay_raw))
        if self.neuron != "spiking":
            t = self.type_id
            c.update(U=self.U[t], Wi=self.w_in[t], Bi=self.b_in[t], Vo=self.v_out[t], Rh=self.ret_h[t])
        return c

    def rate(self, h, c):
        if self.neuron == "spiking":
            return h[:, :, 1]                                              # last spikes (0/1)
        return torch.tanh(F.relu(torch.einsum("ns,knsb->knb", c["Vo"], h)))

    # ------------------------------------------------------------------ one micro-step of the recurrent neuron types
    def _micro(self, h, u, mx, G, c):
        B = h.shape[-1]
        r = self.rate(h, c)
        m = torch.tanh(3.0 * torch.einsum("kmq,kqb->kmb", self.Mproj, r[:, self.mod]) + mx)
        mu = torch.einsum("krm,kmb->krb", self.Wm, m)
        if self.rq > 0:
            q = torch.einsum("krs,knsb->knrb", self.Wq, h) * (self.eta / math.sqrt(self.rq))
            kk = torch.einsum("krs,knsb->knrb", self.Wk, h)
        else:
            q = kk = h.new_zeros(0)
        chunk = max(4096, (1 << 25) // (B * max(1, self.rq + 1)))
        agg = SoftmaxEdgeAgg if self.neuron == "attn" else GatedEdgeAgg
        tot = agg.apply(r, q, kk, c["w"], c["prior"], c["z"], mu, G, chunk)
        if self.cross_mode == "all":
            tot = tot + torch.einsum("kln,lnb->knb", c["C"], r)
        elif self.cross_mode == "ring":
            tot = tot + c["C"][:, 0, :, None] * r.roll(1, 0) + c["C"][:, 1, :, None] * r.roll(-1, 0)
        if self.neuron == "spiking":                                       # leaky integrate-and-fire
            beta = self.floor + (1 - self.floor) * torch.sigmoid(self.a)[..., None]
            thr = F.softplus(self.thr_raw)[..., None]
            v = beta * h[:, :, 0] + tot + u + self.theta[..., None] - h[:, :, 1].detach() * thr   # soft reset
            v = 4.0 * torch.tanh(v / 4.0)              # bounded membrane potential (reversal potentials)
            return torch.stack([v, spike_fn(v - thr)], 2)
        drive = torch.tanh(tot + u + self.theta[..., None])
        ret = (self.a[..., None] + self.s[..., None] * drive + torch.einsum("ns,knsb->knb", c["Rh"], h)
               + torch.einsum("tm,kmb->ktb", self.ret_m, m)[:, self.type_id])
        gam = self.floor + (1 - self.floor) * torch.sigmoid(ret)
        zst = torch.tanh(torch.einsum("nij,knjb->knib", c["U"], h) + c["Wi"][None, :, :, None] * drive[:, :, None, :]
                         + c["Bi"][None, :, :, None])
        return gam[:, :, None] * h + torch.sqrt((1 - gam * gam).clamp_min(1e-12))[:, :, None] * zst

    def _phi(self, x):
        x = F.elu(x) + 1
        return x / x.sum(-1, keepdim=True)

    def _route(self, base):
        p = torch.softmax(self.router(base), -1)
        top = p.topk(self.topk, -1)
        return p, torch.zeros_like(p).scatter(1, top.indices, top.values / top.values.sum(-1, keepdim=True))

    def _chunk(self, h, Mem, x, reset, G, c):
        T, B, D = x.shape
        K, H, dk = self.K, self.H, self.dk
        outs, probs, sel = [], [], []
        for t in range(T):
            keep = 1 - reset[t]
            h = h * keep
            Mem = Mem * keep + self.M0[..., None] * (1 - keep)
            e = x[t]
            q = self._phi(self.mq(e).view(B, H, dk))
            base = e + self.mo(torch.einsum("hijb,bhi->bhj", Mem, q).reshape(B, H * dk))
            for blk in self.blocks:
                base = blk(base)
            p, gate = self._route(base)
            mx = torch.einsum("kmd,bd->kmb", self.Xproj, base)
            s_, msg = base, None
            for _ in range(self.micro):
                u_in = self.read(self.read_gain[:, None, :] * s_[None]) * gate.t()[:, :, None]
                u = torch.zeros(K, self.n, B, device=x.device, dtype=x.dtype)
                u[:, self.inp, :] = u_in.transpose(1, 2)
                h = self._micro(h, u, mx, G, c)
                msg = torch.einsum("kdn,knb->bd", self.write, self.rate(h, c)[:, self.outp])
                s_ = base + msg
            k_ = self._phi(self.mk(msg).view(B, H, dk))
            Mem = c["decay"][:, None, None, None] * Mem + torch.einsum("bhi,bhj->hijb", k_, self.mv(msg).view(B, H, dk))
            outs.append(msg); probs.append(p); sel.append((gate > 0).float())
        return h, Mem, torch.stack(outs), torch.stack(probs), torch.stack(sel)

    # ------------------------------------------------------------------ feed-forward neuron type (no state)
    def _ff_brain(self, k, X, gk, S, z=None, prior=None):
        """Brain k on its routed tokens: write into sensory neurons, `steps` synaptic hops, read descending.
        ff:     input_i = sum_j w_ij a_j                             (fixed wiring, learned strengths)
        attnff: input_i = sum_j alpha_ij sign_j m_ij a_j, alpha = softmax over i's presynaptic partners of
                beta.z_ij + z_ij . W_m x_token + eta (Q_type(i) a_i)(K_type(j) a_j)"""
        M = X.shape[0]
        inj = X.new_zeros(self.n, M).index_copy(0, self.inp, (self.read(self.read_gain[k] * X) * gk[:, None]).t())
        v = self.base * (0.1 + 4.9 * torch.sigmoid(self.w_raw[k]))
        act = torch.tanh(F.relu(inj))
        if self.neuron == "attnff":
            mu = (self.Wm[k] @ X.t())[None]                               # [1, rb, M] token-dependent modulation
            qn, kn = self.Qv[self.type_id], self.Kv[self.type_id]
            chunk = max(4096, (1 << 25) // (2 * M))
        for _ in range(self.steps):
            if self.neuron == "attnff":
                q, kk = (act * qn[:, None])[None, :, None], (act * kn[:, None])[None, :, None]
                syn = SoftmaxEdgeAgg.apply(act[None], q, kk, v[None], prior, z, mu, S, chunk)[0]
            else:
                syn = EdgeSpMM.apply(v, act, S)
            act = torch.tanh(F.relu(syn + self.theta[k][:, None] + inj))
        return (self.write[k] @ act[self.outp]).t()

    def _edge_code(self):
        z = (self.code_nt[self.e_nt] + self.code_pre[self.e_tpre] + self.code_post[self.e_tpost]
             + self.logsyn[:, None] * self.code_syn)
        z = z * torch.rsqrt(z.pow(2).mean(1, keepdim=True) + 1e-6)
        return z, z @ self.gate_beta + self.gate_bias

    def _ff(self, ctx):
        from torch.utils.checkpoint import checkpoint
        B, T, D = ctx.shape
        X = ctx.reshape(B * T, D)
        p, gate = self._route(X)
        msg = X.new_zeros(B * T, D)
        if self.neuron == "attnff":
            S, (z, prior) = self.graph(), self._edge_code()
        else:
            S, z, prior = self.csr(), None, None
        for k in range(self.K):                                          # mixture of experts: only routed tokens
            idx = (gate[:, k] > 0).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            args = (k, X[idx], gate[idx, k], S, z, prior)
            out = checkpoint(self._ff_brain, *args, use_reentrant=False) if torch.is_grad_enabled() else self._ff_brain(*args)
            msg = msg.index_add(0, idx, out)
        return msg.view(B, T, D), p.view(B, T, -1), (gate > 0).float().view(B, T, -1)

    # ------------------------------------------------------------------ full forward
    def run(self, ids, reset, state=None):
        """ids, reset: [B, T] -> features [T, B, D] read only from the brains, new state, load-balance loss."""
        from torch.utils.checkpoint import checkpoint
        B, T = ids.shape
        st = state or {}
        ids_all = torch.cat([st["ids"], ids], 1) if st else ids
        rs_all = torch.cat([st["reset"], reset], 1) if st else reset
        pos, mask = segment_info(rs_all)
        ctx = self.emb(ids_all)
        for blk in self.in_attn:                                         # attention over tokens (input side)
            ctx = blk(ctx, pos, mask)
        ctx = ctx[:, -T:]
        new = {"ids": ids_all, "reset": rs_all}
        if self.neuron in FF_LIKE:
            msgs, P, Sel = self._ff(ctx)
            P, Sel = P.transpose(0, 1), Sel.transpose(0, 1)
        else:
            G, c = self.graph(), self.consts()
            x, rs = ctx.transpose(0, 1), reset.t().to(ctx.dtype)
            h = st["h"] if st else torch.zeros(self.K, self.n, self.S, B, device=ids.device)
            Mem = st["Mem"] if st else torch.zeros(self.H, self.dk, self.dk, B, device=ids.device)
            feats, probs, sels = [], [], []
            for s0 in range(0, T, self.ckpt_tokens):
                sl = slice(s0, s0 + self.ckpt_tokens)
                if self.tbptt and s0 > 0 and s0 % self.tbptt == 0:   # truncated BPTT through the neuron state
                    h = h.detach()                                   # (attention + memory still span the sequence)
                fn = lambda h, Mem, xx, rr: self._chunk(h, Mem, xx, rr, G, c)
                args = (h, Mem, x[sl], rs[sl])
                out = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
                h, Mem = out[0], out[1]
                feats.append(out[2]); probs.append(out[3]); sels.append(out[4])
            msgs, P, Sel = torch.cat(feats).transpose(0, 1), torch.cat(probs), torch.cat(sels)
            new.update(h=h, Mem=Mem)
        lb = self.K * (Sel.mean((0, 1)) / self.topk * P.mean((0, 1))).sum()
        y = torch.cat([st["msgs"], msgs], 1) if st else msgs
        new["msgs"] = y
        for blk in self.msg_attn:                                        # attention over the brains' messages
            y = blk(y, pos, mask)
        return y[:, -T:].transpose(0, 1), new, lb


# ============================================================================ fly-brain mixture of experts (based on ff)
class BrainExpertLayer(nn.Module):
    """One MoE layer whose E experts are complete male fly brains with feed-forward (ff) neurons.
    A router sends each token to its top-k expert brains; inside an expert the token's vector is written into
    the sensory neurons, makes `steps` synaptic hops through the real wiring (Dale's law, learned strength per
    connection) and is read from the descending neurons. Only routed tokens are computed (sparse MoE)."""

    def __init__(self, g, E, D, steps, top_k):
        super().__init__()
        self.E, self.n, self.steps, self.topk = E, g["n"], steps, min(top_k, E)
        self.w_raw = nn.Parameter(torch.full((E, len(g["pre"])), math.log(0.9 / 4.0)))
        self.theta = nn.Parameter(torch.zeros(E, g["n"]))
        self.read = nn.Linear(D, len(g["inp"]), bias=False)
        nn.init.normal_(self.read.weight, std=1 / math.sqrt(D))
        self.read_gain = nn.Parameter(torch.ones(E, D))
        self.write = nn.Parameter(torch.randn(E, D, len(g["outp"])) * (0.02 / math.sqrt(len(g["outp"]))))
        self.router = nn.Linear(D, E, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)

    def _expert(self, k, X, gk, base, inp, outp, S):
        inj = X.new_zeros(self.n, X.shape[0]).index_copy(0, inp, (self.read(self.read_gain[k] * X) * gk[:, None]).t())
        v = base * (0.1 + 4.9 * torch.sigmoid(self.w_raw[k]))
        act = torch.tanh(F.relu(inj))
        for _ in range(self.steps):
            act = torch.tanh(F.relu(EdgeSpMM.apply(v, act, S) + self.theta[k][:, None] + inj))
        return (self.write[k] @ act[outp]).t()

    def forward(self, X, base, inp, outp, S):
        """X [M, D] -> expert-brain messages [M, D], router probabilities, routing mask."""
        from torch.utils.checkpoint import checkpoint
        p = torch.softmax(self.router(X), -1)
        top = p.topk(self.topk, -1)
        gate = torch.zeros_like(p).scatter(1, top.indices, top.values / top.values.sum(-1, keepdim=True))
        msg = X.new_zeros(X.shape)
        for k in range(self.E):
            idx = (gate[:, k] > 0).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            args = (k, X[idx], gate[idx, k], base, inp, outp, S)
            out = checkpoint(self._expert, *args, use_reentrant=False) if torch.is_grad_enabled() else self._expert(*args)
            msg = msg.index_add(0, idx, out)
        return msg, p, (gate > 0).float()


class FlyMoE(TiedLMMixin, nn.Module):
    """Mixture of experts built from male fly brains (ff neurons), stacked like a transformer:

        x = token embedding
        for each layer:  x <- x + Attn(LN x)                       causal self-attention over tokens
                         m  = MoE of fly brains(LN x)               top-2 expert brains per token
                         x <- x + m                                 (all layers but the last)
        output = Attn over the last layer's brain messages -> next-token logits

    Predictions are read ONLY from the last layer's expert-brain messages (strict bottleneck)."""

    def __init__(self, g, a, vocab):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        D, L = a.d_emb, a.layers
        self.L, self.E = L, a.brains
        self.cfg = {k: getattr(a, k) for k in ("arch", "layers", "brains", "d_emb", "top_k", "conn_steps", "min_syn",
                                               "wiring", "subsample_neurons", "colony_attn")}
        self.cfg["vocab"] = vocab
        self._g, self.C_ = g, None
        o = np.lexsort((g["pre"], g["post"]))                               # CSR order
        self.register_buffer("base", torch.from_numpy(g["base"][o]), persistent=False)
        self.register_buffer("inp", torch.from_numpy(np.asarray(g["inp"], np.int64)), persistent=False)
        self.register_buffer("outp", torch.from_numpy(np.asarray(g["outp"], np.int64)), persistent=False)
        self.ln_a = nn.ModuleList(nn.LayerNorm(D) for _ in range(L))
        self.attn = nn.ModuleList(Attention(D) for _ in range(L))
        self.ln_m = nn.ModuleList(nn.LayerNorm(D) for _ in range(L))
        self.moe = nn.ModuleList(BrainExpertLayer(g, a.brains, D, a.conn_steps, a.top_k) for _ in range(L))
        self.msg_attn = nn.ModuleList(AttnBlock(D) for _ in range(a.colony_attn))

    def csr(self):
        if self.C_ is None or self.C_.row.device != self.base.device:
            self.C_ = CSRGraph(self._g, self.base.device)
        return self.C_

    def run(self, ids, reset, state=None):
        from torch.utils.checkpoint import checkpoint
        n_new = ids.shape[1]
        if state is not None:
            ids, reset = torch.cat([state[0], ids], 1), torch.cat([state[1], reset], 1)
        B, T = ids.shape
        pos, mask = segment_info(reset)
        S, x = self.csr(), self.emb(ids)
        lb, msg = x.new_zeros(()), None
        for i in range(self.L):
            a_ = self.attn[i]
            x = x + (checkpoint(a_, self.ln_a[i](x), pos, mask, use_reentrant=False) if torch.is_grad_enabled()
                     else a_(self.ln_a[i](x), pos, mask))
            m, P, Sel = self.moe[i](self.ln_m[i](x).reshape(B * T, -1), self.base, self.inp, self.outp, S)
            lb = lb + self.moe[i].E * (Sel.mean(0) / self.moe[i].topk * P.mean(0)).sum() / self.L
            msg = m.view(B, T, -1)
            if i < self.L - 1:
                x = x + msg
        y = msg
        for blk in self.msg_attn:                                        # output reads only brain messages
            y = blk(y, pos, mask)
        return y.transpose(0, 1)[-n_new:], [ids, reset], lb


# ============================================================================ non-fly control baselines
class SeqLM(TiedLMMixin, nn.Module):
    """Control baseline: a standard decoder-only transformer (causal attention + SwiGLU)."""

    def __init__(self, g, a, vocab):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        self.L = a.layers
        self.cfg = {"arch": "transformer", "layers": a.layers, "d_emb": a.d_emb, "mlp_mult": a.mlp_mult, "vocab": vocab}
        self.blocks = nn.ModuleList(AttnBlock(self.D, a.mlp_mult) for _ in range(self.L))

    def run(self, ids, reset, state=None):
        from torch.utils.checkpoint import checkpoint
        n_new = ids.shape[1]
        if state is not None:
            ids, reset = torch.cat([state[0], ids], 1), torch.cat([state[1], reset], 1)
        pos, mask = segment_info(reset)
        x = self.emb(ids)
        for blk in self.blocks:
            x = checkpoint(blk, x, pos, mask, use_reentrant=False) if torch.is_grad_enabled() else blk(x, pos, mask)
        return x.transpose(0, 1)[-n_new:], [ids, reset], x.new_zeros(())


class GRULM(TiedLMMixin, nn.Module):
    """Recurrent baseline with attention: a GRU reads the tokens (state reset at each document), then
    causal self-attention + SwiGLU blocks look back over the GRU's outputs."""

    def __init__(self, g, a, vocab):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        self.cfg = {"arch": "gru", "d_emb": a.d_emb, "gru_hidden": a.gru_hidden, "layers": a.layers,
                    "mlp_mult": a.mlp_mult, "vocab": vocab}
        self.cell = nn.GRUCell(self.D, a.gru_hidden)
        self.proj = nn.Linear(a.gru_hidden, self.D)
        self.blocks = nn.ModuleList(AttnBlock(self.D, a.mlp_mult) for _ in range(a.layers))

    def run(self, ids, reset, state=None):
        B, T = ids.shape
        x = self.emb(ids)
        h = state[0] if state is not None else x.new_zeros(B, self.cell.hidden_size)
        rs = reset.to(x.dtype)
        outs = []
        for t in range(T):
            h = self.cell(x[:, t], h * (1 - rs[:, t:t + 1]))
            outs.append(self.proj(h))
        y, rr = torch.stack(outs, 1), reset
        if state is not None:                                            # attention sees the whole history
            y, rr = torch.cat([state[1], y], 1), torch.cat([state[2], reset], 1)
        hist = (y, rr)
        pos, mask = segment_info(rr)
        for blk in self.blocks:
            y = blk(y, pos, mask)
        return y[:, -T:].transpose(0, 1), [h, hist[0], hist[1]], x.new_zeros(())


# ============================================================================ FlyFormer: the brain IS the residual stream
# One model that fuses the six neuron architectures into a deep, GPU-dense stack:
#
#   * populations   the 166,700 neurons are coarse-grained into P populations per brain (role-pure: sensory, descending,
#                   modulatory, intrinsic), each carrying a d-dim VECTOR state per token instead of one scalar
#   * synaptic attention (attnff, generalised)   population i attends, per token and per head, over its OWN presynaptic
#                   populations only (real wiring), score = content q_i.k_j + learned edge prior (anatomy) + dopamine
#                   gain x anatomy; values are Dale-signed and scaled by a learned synaptic strength in [0.1, 5]
#   * temporal attention (attn)                 causal attention over tokens, separately inside every population
#   * membrane integration (state)              leaky causal kernel over the last tokens, per population and channel
#   * spike-sparse population MLP (ff/spiking)  per-population feed-forward with ReLU^2 (sparse, spike-like) activation
#   * multiple brains (moe)                     K brain copies with commissural edges between homologous populations
#                                               and a token router that chooses which brains' sensory populations
#                                               receive each token
#
# Strict bottleneck as in every FlyMind model: tokens enter ONLY sensory populations, predictions are read ONLY from
# descending populations, and synaptic attention is the ONLY operation that moves information between populations
# (temporal attention, membrane, MLP and norms are all per population). Silence synaptic attention and the output no
# longer depends on the input (bypass test). The neuromodulatory gain is read from the modulatory populations, which
# themselves receive input only through synapses, so it does not open a bypass.
POP_CACHE_VERSION = 1


def _orth_embedding(g, dim=24, iters=60, seed=0):
    """Spectral embedding of the (symmetrised, degree-normalised, log-synapse weighted) connectome by orthogonal
    iteration on (I + D^-1/2 A D^-1/2) / 2. Torch only, CPU, a few seconds."""
    with torch.device("cpu"):
        return _orth_embedding_cpu(g, dim, iters, seed)


def _orth_embedding_cpu(g, dim, iters, seed):
    n = g["n"]
    w = torch.from_numpy(np.log1p(g["syn"]).astype(np.float32))
    r = torch.from_numpy(np.concatenate([g["post"], g["pre"]]))
    c = torch.from_numpy(np.concatenate([g["pre"], g["post"]]))
    w2 = torch.cat([w, w])
    deg = torch.zeros(n).index_add_(0, r, w2) + 1e-6
    vals = w2 / torch.sqrt(deg[r] * deg[c])
    A = torch.sparse_coo_tensor(torch.stack([r, c]), vals, (n, n)).coalesce().to_sparse_csr()
    gen = torch.Generator().manual_seed(seed)
    X = torch.linalg.qr(torch.randn(n, dim + 1, generator=gen))[0]
    for _ in range(iters):
        X = torch.linalg.qr(0.5 * (X + A @ X))[0]
    X = X[:, 1:]                                                     # drop the trivial top vector
    return torch.nn.functional.normalize(X, dim=1).numpy()


def _wkmeans(X, w, k, iters=60, seed=0):
    """Weighted k-means with k-means++ seeding. X [m, f], w [m] -> labels [m]."""
    m = len(X)
    if m <= k:
        return np.arange(m)
    rng = np.random.default_rng(seed)
    C = [X[rng.choice(m, p=w / w.sum())]]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None, :] - np.stack(C)[None]) ** 2).sum(-1), 1) * w
        C.append(X[rng.choice(m, p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(m)])
    C = np.stack(C)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            s = lab == j
            C[j] = (X[s] * w[s, None]).sum(0) / w[s].sum() if s.any() else X[rng.integers(m)]
    return np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)


def population_roles(P):
    """How many of the P populations of one brain go to each role."""
    n_in, n_out, n_mod = max(1, round(0.15 * P)), max(1, round(0.125 * P)), max(1, P // 32)
    return {"input": n_in, "output": n_out, "mod": n_mod, "other": P - n_in - n_out - n_mod}


def population_assignment(g, P):
    """neuron -> population id in [0, P), role-pure; neurons of one cell type (and role) stay together."""
    n = g["n"]
    role = np.full(n, "other", dtype=object)
    role[g["mod"]] = "mod"
    role[g["outp"]] = "output"
    role[g["inp"]] = "input"
    X = _orth_embedding(g)
    tid = g["type_id"]
    counts = population_roles(P)
    pop, base, names = np.zeros(n, np.int64), 0, []
    for rname in ("input", "output", "mod", "other"):
        idx = np.where(role == rname)[0]
        k = counts[rname]
        key, inv = np.unique(tid[idx], return_inverse=True)            # cell-type groups inside this role
        w = np.bincount(inv).astype(np.float64)
        feats = np.zeros((len(key), X.shape[1]))
        np.add.at(feats, inv, X[idx])
        feats /= w[:, None]
        lab = _wkmeans(feats, w, k)
        lab = np.unique(lab, return_inverse=True)[1]                  # compact ids
        if lab.max() + 1 < k:                                         # fewer groups than populations: split by neuron
            lab_n = _wkmeans(X[idx], np.ones(len(idx)), k)
        else:
            lab_n = lab[inv]
        pop[idx] = base + lab_n
        names += [rname] * k
        base += k
    return pop, np.array(names)


def sensory_hops(mask, in_p):
    """Hops from the sensory populations to every population along mask[target, source] (99 = unreachable)."""
    P = len(mask)
    dist = np.full(P, 99); dist[in_p] = 0; frontier = set(np.asarray(in_p).tolist()); d = 0
    while frontier:
        d += 1
        nxt = {i for i in range(P) if dist[i] == 99 and mask[i, list(frontier)].any()}
        for i in nxt:
            dist[i] = d
        frontier = nxt
    return dist


def rewire_population_graph(pg, seed, swaps=20):
    """Gate 0 control: a random graph with the links of the population graph. Double-edge swaps exchange the sources
    of two links, so every population keeps its number of inputs and of outputs; a link keeps its target, its synapse
    count and its Dale balance, so the weights and the excitatory share are those of the real graph. Roles,
    population sizes and self-links do not change."""
    P = int(pg["P"])
    mask, eye = np.asarray(pg["mask"], bool), np.eye(P, dtype=bool)
    S, dale = np.asarray(pg["S"], np.float64), np.asarray(pg["dale"], np.float32)
    tgt, src = np.where(mask & ~eye)
    w, dl = S[tgt, src].copy(), dale[tgt, src].copy()
    have = set(zip(tgt.tolist(), src.tolist()))
    rng = np.random.default_rng(int(seed))
    for _ in range(swaps * len(tgt)):
        i, j = (int(v) for v in rng.integers(len(tgt), size=2))
        ti, si, tj, sj = int(tgt[i]), int(src[i]), int(tgt[j]), int(src[j])
        if ti == sj or tj == si or (ti, sj) in have or (tj, si) in have:
            continue
        have -= {(ti, si), (tj, sj)}
        have |= {(ti, sj), (tj, si)}
        src[i], src[j] = sj, si
    m2 = eye.copy(); m2[tgt, src] = True
    S2 = np.where(eye, S, 0.0); S2[tgt, src] = w
    d2 = np.ones((P, P), np.float32); d2[tgt, src] = dl
    Sk = np.where(m2, S2, 0.0) + np.eye(P) * 1e-3
    out = dict(pg)
    out.update(mask=m2, S=S2.astype(np.float32), dale=d2, n_edges=np.int64(m2.sum()),
               prior=np.log(Sk / Sk.sum(1, keepdims=True) + 1e-9).astype(np.float32),
               hops_to_output=np.int64(sensory_hops(m2, pg["inp"])[np.asarray(pg["outp"])].min()))
    return out


def population_graph(g, a, g_real=None):
    """Coarse-grained connectome of one brain: P populations, the strongest real projections between them,
    Dale-sign balance and log-synapse prior per projection. Cached in data_dir."""
    if a.wiring == "rewired":                                         # control built from the real population graph
        real = dict(population_graph(g, argparse.Namespace(**{**vars(a), "wiring": "real"}), g_real))
        real["S"] = brain_synapses(g, real)                           # caches written before FlyMind-5 have no S
        out = rewire_population_graph(real, getattr(a, "rewire_seed", 0))
        if hasattr(a, "f5_brains"):                                   # links the real communities keep inside brains:
            com = brain_communities(real["S"], real, a)[0]            # the target of --f5-match-links
            out["match_links"] = np.int64((real["mask"] & (com[:, None] == com[None, :])).sum() - int(real["P"]))
        return out
    P = a.pops
    tag = f"P{P}_k{a.syn_k}_min{a.min_syn}_sub{a.subsample_neurons}_v{POP_CACHE_VERSION}"
    sseed = int(getattr(a, "shuffle_seed", 0)) if a.wiring == "shuffled" else 0
    cache = os.path.join(a.data_dir, f"popgraph_{tag}_{a.wiring}{f'_s{sseed}' if sseed else ''}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    acache = os.path.join(a.data_dir, f"popassign_{tag}.npz")
    if os.path.exists(acache):
        z = np.load(acache, allow_pickle=True)
        pop, roles = z["pop"], z["roles"]
    else:                                                             # assignment always from the REAL wiring, so the
        if g_real is None and a.wiring != "real":                     # shuffled control differs only in who projects
            g_real = load_graph(argparse.Namespace(**{**vars(a), "wiring": "real"}))   # to whom
        pop, roles = population_assignment(g_real if g_real is not None else g, P)
        np.savez(acache, pop=pop, roles=roles)
    pre, post, syn, sign = g["pre"], g["post"], g["syn"].astype(np.float64), g["sign"]
    key = pop[post] * P + pop[pre]
    S = np.bincount(key, weights=syn, minlength=P * P).reshape(P, P)          # S[target, source]
    Ex = np.bincount(key, weights=syn * (sign[pre] > 0), minlength=P * P).reshape(P, P)
    mask = np.eye(P, dtype=bool)
    off = S.copy(); np.fill_diagonal(off, 0)
    for i in range(P):                                                # strongest inputs of every population
        top = np.argsort(-off[i])[: a.syn_k]
        mask[i, top[off[i, top] > 0]] = True
    for j in range(P):                                                # every population reaches its 2 strongest targets
        top = np.argsort(-off[:, j])[:2]
        mask[top[off[top, j] > 0], j] = True
    Sk = np.where(mask, S, 0.0) + np.eye(P) * 1e-3
    prior = np.log(Sk / Sk.sum(1, keepdims=True) + 1e-9)
    dale = np.where(S > 0, (2 * Ex - S) / np.maximum(S, 1e-9), 1.0)
    np.fill_diagonal(dale, 1.0)
    in_p, out_p = np.where(roles == "input")[0], np.where(roles == "output")[0]
    dist = sensory_hops(mask, in_p)                                    # hops sensory -> each population
    out = dict(P=np.int64(P), mask=mask, prior=prior.astype(np.float32), dale=dale.astype(np.float32),
               roles=roles, pop=pop, inp=in_p, outp=out_p, mod=np.where(roles == "mod")[0],
               hops_to_output=np.int64(dist[out_p].min()), n_edges=np.int64(mask.sum()), S=S.astype(np.float32))
    np.savez(cache, **out)
    return out


def pop_classes(a):
    """Dominant cell class of every population (e.g. 'CX', 'MBON', 'Kenyon_Cell', 'DAN'), from the real assignment."""
    import pandas as pd
    tag = f"P{a.pops}_k{a.syn_k}_min{a.min_syn}_sub{a.subsample_neurons}_v{POP_CACHE_VERSION}"
    cache = os.path.join(a.data_dir, f"popclass_{tag}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    pop = np.load(os.path.join(a.data_dir, f"popassign_{tag}.npz"), allow_pickle=True)["pop"]
    nz = pd.read_csv(os.path.join(a.data_dir, "neurons.csv.gz"), usecols=["class"])
    cls = []
    for p_ in range(a.pops):
        vc = nz["class"].iloc[np.where(pop == p_)[0]].dropna().astype(str).value_counts()
        cls.append(str(vc.index[0]) if len(vc) else "none")
    json.dump(cls, open(cache, "w"))
    return cls


class MBMemory(nn.Module):
    """FlyFormer-2 C3: mushroom-body fast-weight memory. Kenyon-cell populations give a sparse high-dimensional key
    (top-frac of mb_keys units, as APL inhibition keeps ~5% of KCs active); dopamine populations set how strongly each
    token is written; MBON populations read the memory. Parallel causal form of decayed Hebbian fast weights:
        out_t = sum_{s<t} beta_s * gamma^(t-s) * <k_s, k_t> * v_s
    (the online delta-rule correction is a follow-up). Output is added to the MBON populations only."""

    def __init__(self, kc, mbon, dan, d, a):
        super().__init__()
        for n_, v_ in (("kc", kc), ("mbon", mbon), ("dan", dan)):
            self.register_buffer(n_, torch.as_tensor(v_, dtype=torch.long), persistent=False)
        self.H, self.K = a.mb_heads, a.mb_keys // a.mb_heads
        self.keep = max(1, int(round(a.mb_frac * self.K)))
        nin = (len(kc) + len(mbon)) * d
        self.norm = nn.LayerNorm(nin)
        self.key = nn.Linear(len(kc) * d, a.mb_keys, bias=False)        # PN->KC style random-like expansion (learned)
        self.val = nn.Linear(nin, a.mb_heads * a.mb_vdim, bias=False)
        self.beta = nn.Linear(len(dan) * d, a.mb_heads)                  # dopamine -> write strength per head
        nn.init.zeros_(self.beta.weight); nn.init.constant_(self.beta.bias, -2.0)
        self.decay = nn.Parameter(torch.full((a.mb_heads,), 3.0))       # gamma = sigmoid(3) ~ 0.95 per token
        self.out = nn.Linear(a.mb_heads * a.mb_vdim, len(mbon) * d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.vd = a.mb_vdim

    def forward(self, x, pos, mask):
        Pn, B, T, d = x.shape
        g = lambda idx: x[idx].permute(1, 2, 0, 3).reshape(B, T, -1)
        z = self.norm(torch.cat([g(self.kc), g(self.mbon)], -1))
        kc_in = z[..., : len(self.kc) * d]
        k = F.relu(self.key(kc_in)).view(B, T, self.H, self.K)
        th = k.topk(self.keep, -1).values[..., -1:]                     # APL: keep the top few per head
        k = torch.where(k >= th, k, torch.zeros_like(k))
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = self.val(z).view(B, T, self.H, self.vd)
        beta = torch.sigmoid(self.beta(g(self.dan)))                    # [B, T, H]
        kh, vh = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)           # [B, H, T, *]
        S = kh @ kh.transpose(-1, -2)                                   # [B, H, T(query), T(key)]
        t = torch.arange(T, device=x.device)
        dt = (t[:, None] - t[None, :]).float()
        lg = F.logsigmoid(self.decay)[None, :, None, None] * dt.clamp(min=0)   # log gamma^(t-s)
        same = mask[:, :1, :T, :T] if mask.dtype == torch.bool else (mask[:, :1, :T, :T] > -1)  # same document
        ok = (dt > 0)[None, None] & same
        W = torch.where(ok, torch.exp(lg) * S * beta.permute(0, 2, 1)[:, :, None, :], torch.zeros_like(S))
        y = (W @ vh).permute(0, 2, 1, 3).reshape(B, T, -1)
        out = self.out(y).view(B, T, len(self.mbon), d).permute(2, 0, 1, 3)
        return x.index_add(0, self.mbon, out.to(x.dtype))


class CXMixer(nn.Module):
    """FlyFormer-2 C2: the central-complex populations run one full-width causal attention over the sequence and
    write the result back into themselves only. Every other population still talks to them only through real
    synapses, so the connectome stays the only route to the descending read-out."""

    def __init__(self, idx, d, a, Pn=None):
        super().__init__()
        self.register_buffer("idx", torch.as_tensor(idx, dtype=torch.long), persistent=False)
        self.wall = getattr(a, "cx_write", "cx") == "all"              # ablation: broadcast to every population
        self.Pn = Pn
        n, D = len(idx), a.cx_dim
        self.H = a.cx_heads
        self.norm = nn.LayerNorm(n * d)
        self.up = nn.Linear(n * d, D, bias=False)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.down = nn.Linear(D, (Pn if self.wall else n) * d, bias=False)
        nn.init.zeros_(self.down.weight)                                # starts as an exact no-op
        self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D, bias=False), nn.GELU(),
                                 nn.Linear(4 * D, D, bias=False)) if a.cx_mlp else None

    def forward(self, x, pos, mask):
        Pn, B, T, d = x.shape
        z = x[self.idx].permute(1, 2, 0, 3).reshape(B, T, -1)          # [B, T, n*d]
        h = self.up(self.norm(z))
        D = h.shape[-1]
        q, k, v = self.qkv(h).view(B, T, 3, self.H, D // self.H).permute(2, 3, 0, 1, 4)   # [3, H, B, T, dh]
        y = sdpa(_rope(q, pos), _rope(k, pos), v, attn_mask=mask.transpose(0, 1))
        h = h + self.o(y.permute(1, 2, 0, 3).reshape(B, T, D))
        if self.mlp is not None:
            h = h + self.mlp(h)
        if self.wall:
            return x + self.down(h).view(B, T, Pn, d).permute(2, 0, 1, 3).to(x.dtype)
        out = self.down(h).view(B, T, len(self.idx), d).permute(2, 0, 1, 3)
        return x.index_add(0, self.idx, out.to(x.dtype))


def _rope(x, pos):
    half = x.shape[-1] // 2
    freq = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = pos[None, :, :, None].float() * freq                       # [1, B, T, half]
    c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def _pmm(x, W):
    """Per-population linear map. x [P, B, T, d], W [P, d, e] -> [P, B, T, e] (one batched matmul)."""
    Pn, B, T, d = x.shape
    return torch.bmm(x.reshape(Pn, B * T, d), W).view(Pn, B, T, -1)


class PopNorm(nn.Module):
    def __init__(self, Pn, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(Pn, 1, 1, d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class FlyBlock(nn.Module):
    """One synaptic hop of the whole colony: membrane -> temporal attention -> synaptic attention -> population MLP."""

    def __init__(self, Pn, d, mask, prior, dale, mod_idx, a):
        super().__init__()
        self.Pn, self.d = Pn, d
        self.th = max(1, d // a.pop_head_dim)                          # temporal heads per population
        self.sh = a.syn_heads                                          # synaptic heads
        assert d % self.th == 0 and d % self.sh == 0
        s = 1 / math.sqrt(d)
        f = int(a.pop_mlp * d)
        # membrane integration (state neuron, parallel): x_t + sum_s w_s x_{t-s}
        self.membrane = nn.Parameter(torch.zeros(a.membrane, Pn, 1, 1, d)) if a.membrane else None
        self.n1, self.n2, self.n3 = PopNorm(Pn, d), PopNorm(Pn, d), PopNorm(Pn, d)
        self.Wqkv = nn.Parameter(torch.randn(Pn, d, 3 * d) * s)
        self.Wo_t = nn.Parameter(torch.zeros(Pn, d, d))
        self.Wqkv_s = nn.Parameter(torch.randn(Pn, d, 3 * d) * s)
        self.Wo_s = nn.Parameter(torch.zeros(Pn, d, d))
        self.E = int(getattr(a, "pop_experts", 0) or 0)
        if self.E:                       # fine-grained experts: top-k of E, each f/k wide -> same active compute as dense
            self.k = min(int(getattr(a, "pop_topk", 2)), self.E)
            self.cap = float(getattr(a, "pop_capacity", 0.0))
            fe = max(8, f // self.k)
            self.W1 = nn.Parameter(torch.randn(Pn * self.E, d, fe) * s)
            self.W2 = nn.Parameter(torch.zeros(Pn * self.E, fe, d))
            self.Wr = nn.Parameter(torch.randn(Pn, d, self.E) * 0.02)   # router per population
        else:
            self.W1 = nn.Parameter(torch.randn(Pn, d, f) * s)
            self.W2 = nn.Parameter(torch.zeros(Pn, f, d))
        self.aux = None
        self.act = a.pop_act
        # synapses between populations: fixed graph + Dale sign, learned per-head prior and strength in [0.1, 5]
        self.register_buffer("neg", torch.where(torch.from_numpy(mask), 0.0, float("-inf")), persistent=False)
        self.register_buffer("dale", torch.from_numpy(dale), persistent=False)
        self.register_buffer("prior", torch.from_numpy(prior), persistent=False)
        self.register_buffer("mod_idx", torch.from_numpy(np.asarray(mod_idx, np.int64)), persistent=False)
        self.edge_bias = nn.Parameter(torch.zeros(self.sh, Pn, Pn))    # learned anatomy correction per head
        self.prior_gain = nn.Parameter(torch.ones(self.sh))
        self.rho = nn.Parameter(torch.full((Pn, Pn), math.log(0.9 / 4.0)))  # strength 0.1 + 4.9 sigmoid(rho) = 1 at init
        self.mod_gain = nn.Parameter(torch.zeros(d, self.sh)) if len(mod_idx) else None   # dopamine x anatomy
        self.silenced = False                                           # bypass test switch

    def _membrane(self, h, pos):
        if self.membrane is None:
            return h
        out = h
        for s_ in range(1, self.membrane.shape[0] + 1):
            sh = F.pad(h, (0, 0, s_, 0))[:, :, :-s_]                    # x_{t-s}
            out = out + self.membrane[s_ - 1] * sh * (pos >= s_)[None, :, :, None].to(h.dtype)
        return out

    def _heads_t(self, t):                                              # [P, B, T, d] -> [P*th, B, T, dh]
        Pn, B, T, d = t.shape
        return t.view(Pn, B, T, self.th, d // self.th).permute(0, 3, 1, 2, 4).reshape(Pn * self.th, B, T, d // self.th)

    def _attend_t(self, q, k, v, pos_q, pos_k, mask):
        """Temporal attention from queries (positions pos_q) to keys (pos_k); mask [B, 1, Tq, Tk]."""
        Pn, B, Tq, d = q.shape
        q, k, v = _rope(self._heads_t(q), pos_q), _rope(self._heads_t(k), pos_k), self._heads_t(v)
        y = sdpa(q, k, v, attn_mask=mask.transpose(0, 1))
        y = y.view(Pn, self.th, B, Tq, d // self.th).permute(0, 2, 3, 1, 4).reshape(Pn, B, Tq, d)
        return _pmm(y, self.Wo_t)

    def _synaptic(self, x):
        Pn, B, T, d = x.shape
        h = self.n2(x)
        q, k, v = _pmm(h, self.Wqkv_s).split(d, -1)
        sh, dh = self.sh, d // self.sh
        tr = lambda t: t.reshape(Pn, B * T, sh, dh).permute(1, 2, 0, 3)  # [N, sh, P, dh]
        q, k, v = tr(q), tr(k), tr(v)
        logit = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + (self.edge_bias + self.prior_gain[:, None, None] * self.prior)
        if self.mod_gain is not None:                                  # neuromodulation: read modulatory populations
            m = h[self.mod_idx].mean(0).reshape(B * T, d) @ self.mod_gain   # [N, sh]
            logit = logit + torch.tanh(m)[:, :, None, None] * self.prior
        alpha = torch.softmax(logit + self.neg, -1)
        alpha = alpha * (self.dale * (0.1 + 4.9 * torch.sigmoid(self.rho)))   # Dale-signed synaptic strength
        y = (alpha @ v).permute(2, 0, 1, 3).reshape(Pn, B, T, d)
        return x if self.silenced else x + _pmm(y, self.Wo_s)

    def _act(self, u):
        return F.relu(u).square() if self.act == "relu2" else (F.gelu(u) if self.act == "gelu" else
                                                              (u > 0).to(u.dtype) + F.relu(u) - F.relu(u).detach())

    def _mlp(self, x):
        if self.E:
            return self._mlp_moe(x)
        return x + _pmm(self._act(_pmm(self.n3(x), self.W1)), self.W2)

    def _mlp_moe(self, x):
        """Per-population mixture of experts with fixed-capacity dispatch (one bmm over all P*E experts).
        Training drops tokens past capacity; eval uses capacity N (exact, no cross-sequence effect)."""
        Pn, B, T, d = x.shape
        E, k, N = self.E, self.k, B * T
        h = self.n3(x).transpose(1, 2).reshape(Pn, N, d)                       # position-major: capacity never looks ahead
        p = torch.bmm(h, self.Wr.to(h.dtype)).float().softmax(-1)                # [P, N, E]
        g, ei = p.topk(k, -1)
        g = g / g.sum(-1, keepdim=True)
        ei = ei.reshape(Pn, N * k)                                               # order n0k0, n0k1, n1k0, ...
        oh = F.one_hot(ei, E)                                                    # [P, N*k, E]
        if self.cap > 0 and self.training:                                       # fixed capacity (drops overflow)
            C = int(math.ceil(self.cap * N * k / E))
        else:                                                                    # dropless: room for the busiest expert
            C = int(oh.sum(1).max())
        rank = ((oh.cumsum(1) - 1) * oh).sum(-1)
        keep = rank < C
        slot = torch.where(keep, ei * C + rank, torch.full_like(rank, E * C))   # dropped -> dummy slot
        idx = slot[..., None].expand(-1, -1, d)
        buf = h.new_zeros(Pn, E * C + 1, d).scatter(1, idx, h.repeat_interleave(k, dim=1))
        u = self._act(torch.bmm(buf[:, :E * C].reshape(Pn * E, C, d), self.W1))
        o = torch.bmm(u, self.W2).reshape(Pn, E * C, d)
        o = torch.cat([o, o.new_zeros(Pn, 1, d)], 1).gather(1, idx)             # [P, N*k, d]
        w = (g.reshape(Pn, N * k) * keep).to(o.dtype)[..., None]
        y = (o * w).view(Pn, N, k, d).sum(2).view(Pn, T, B, d).transpose(1, 2)
        frac = oh.float().mean(1)                                                # share of assignments per expert
        self.aux = E * (frac * p.mean(1)).sum(-1).mean()                         # Switch load balance, 1 = uniform
        return x + y.to(x.dtype)

    def forward(self, x, pos, mask):
        d = x.shape[-1]
        # ---- temporal attention inside each population (heads = populations x th)
        h = self._membrane(self.n1(x), pos)
        q, k, v = _pmm(h, self.Wqkv).split(d, -1)
        x = x + self._attend_t(q, k, v, pos, pos, mask)
        # ---- synaptic attention across the connectome (per token), then the spike-sparse population MLP
        return self._mlp(self._synaptic(x))


class FlyFormer(TiedLMMixin, nn.Module):
    """FlyFormer: K connected male fly brains, coarse-grained to P vector-valued populations each, stacked as L
    synaptic hops. Tokens -> sensory populations; L x [membrane, temporal attention, synaptic attention, MLP];
    descending populations -> next-token logits. See the section header for the full description."""

    def __init__(self, g, a, vocab, g_real=None):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        D, d, K = a.d_emb, a.pop_dim, a.brains
        pg = population_graph(g, a, g_real)
        P = int(pg["P"])
        self.P, self.K, self.d, self.Pn = P, K, d, K * P
        self.topk = min(a.top_k, K)
        self.cfg = {k: getattr(a, k) for k in ("arch", "brains", "d_emb", "layers", "pops", "pop_dim", "pop_mlp",
                                               "pop_act", "pop_head_dim", "syn_heads", "syn_k", "membrane", "top_k",
                                               "min_syn", "wiring", "subsample_neurons")}
        self.cfg.update(pop_experts=int(getattr(a, "pop_experts", 0) or 0), pop_topk=int(getattr(a, "pop_topk", 2)),
                        tokenizer=getattr(a, "tokenizer", "qwen"))
        self.cfg["vocab"] = vocab
        self.pg_info = {"P": P, "edges_per_brain": int(pg["n_edges"]), "hops_sensory_to_descending": int(pg["hops_to_output"]),
                        "roles": {r: int((pg["roles"] == r).sum()) for r in ("input", "output", "mod", "other")}}
        # ---- K-brain colony graph: block-diagonal copies + commissural links between homologous populations
        Pn = K * P
        mask = np.zeros((Pn, Pn), bool); prior = np.full((Pn, Pn), -1e4, np.float32); dale = np.ones((Pn, Pn), np.float32)
        for b in range(K):
            sl = slice(b * P, (b + 1) * P)
            mask[sl, sl], prior[sl, sl], dale[sl, sl] = pg["mask"], pg["prior"], pg["dale"]
        for b in range(K):
            for c in (range(K) if K <= 4 else [(b - 1) % K, (b + 1) % K]):
                if c != b:
                    idx = np.arange(P)
                    mask[b * P + idx, c * P + idx] = True
                    prior[b * P + idx, c * P + idx] = math.log(0.05)
        prior = np.where(mask, prior, 0.0).astype(np.float32)
        self.register_buffer("inp", torch.from_numpy(np.concatenate([b * P + pg["inp"] for b in range(K)])), persistent=False)
        self.register_buffer("outp", torch.from_numpy(np.concatenate([b * P + pg["outp"] for b in range(K)])), persistent=False)
        mod = np.concatenate([b * P + pg["mod"] for b in range(K)])
        n_in, n_out = len(pg["inp"]), len(pg["outp"])
        self.n_in = n_in
        self.inject = nn.Parameter(torch.randn(K, D, n_in * d) / math.sqrt(D))      # token -> sensory populations
        self.rest = nn.Parameter(torch.randn(Pn, 1, 1, d) * 0.02)                   # resting state of every population
        self.router = nn.Linear(D, K, bias=False) if K > 1 else None
        if self.router is not None:
            nn.init.normal_(self.router.weight, std=0.02)
        self.blocks = nn.ModuleList(FlyBlock(Pn, d, mask, prior, dale, mod, a) for _ in range(a.layers))
        self.cx_at = [int(i) for i in str(getattr(a, "cx_at", "") or "").split(",") if i.strip()]
        self.cx = nn.ModuleDict()
        if self.cx_at:
            cls = pop_classes(a)
            cxp = [b * P + i for b in range(K) for i, c in enumerate(cls) if c == "CX"]
            assert cxp, "no central-complex populations found"
            self.cfg.update(cx_at=getattr(a, "cx_at"), cx_dim=a.cx_dim, cx_heads=a.cx_heads, cx_mlp=a.cx_mlp)
            self.pg_info["cx_pops"] = cxp
            self.cfg.update(cx_write=getattr(a, "cx_write", "cx"))
            self.cx = nn.ModuleDict({str(i): CXMixer(cxp, d, a, Pn) for i in self.cx_at})
        self.mb_at = [int(i) for i in str(getattr(a, "mb_at", "") or "").split(",") if i.strip()]
        self.mb = nn.ModuleDict()
        if self.mb_at:
            cls = pop_classes(a)
            pick = lambda name: [b * P + i for b in range(K) for i, c in enumerate(cls) if c == name]
            kc, mbon, dan = pick("Kenyon_Cell"), pick("MBON"), pick("DAN")
            assert kc and mbon and dan, f"mushroom body not found: KC {kc} MBON {mbon} DAN {dan}"
            self.cfg.update(mb_at=getattr(a, "mb_at"), mb_keys=a.mb_keys, mb_heads=a.mb_heads, mb_frac=a.mb_frac, mb_vdim=a.mb_vdim)
            self.pg_info.update(mb_kc=kc, mb_mbon=mbon, mb_dan=dan)
            self.mb = nn.ModuleDict({str(i): MBMemory(kc, mbon, dan, d, a) for i in self.mb_at})
        self.n_out = PopNorm(len(self.outp), d)
        self.readout = nn.Linear(K * n_out * d, D, bias=False)                     # descending populations -> stream
        self.ckpt = a.pop_ckpt

    def embed(self, ids, reset):
        """Token ids -> initial colony state [Pn, B, T, d] (tokens written only into sensory populations)."""
        B, T = ids.shape
        pos, mask = segment_info(reset)
        e = self.emb(ids)                                                           # [B, T, D]
        lb = e.new_zeros(())
        if self.router is not None:                                                 # which brains hear this token
            p = torch.softmax(self.router(e), -1)
            top = p.topk(self.topk, -1)
            gate = torch.zeros_like(p).scatter(-1, top.indices, top.values / top.values.sum(-1, keepdim=True))
            lb = self.K * ((gate > 0).float().mean((0, 1)) / self.topk * p.mean((0, 1))).sum()
        else:
            gate = e.new_ones(B, T, 1)
        inj = torch.einsum("btd,kde->kbte", e, self.inject) * gate.permute(2, 0, 1)[..., None]   # [K, B, T, n_in*d]
        inj = inj.view(self.K, B, T, self.n_in, self.d).permute(0, 3, 1, 2, 4).reshape(-1, B, T, self.d)
        x = self.rest.expand(self.Pn, B, T, self.d)
        return x.index_add(0, self.inp, inj), pos, mask, lb                         # only sensory populations

    def read_out(self, out_state):
        """Normalised descending-population states [n_out, B, T, d] -> stream features [B, T, D]."""
        n, B, T, d = out_state.shape
        return self.readout(out_state.permute(1, 2, 0, 3).reshape(B, T, -1))

    def run(self, ids, reset, state=None):
        from torch.utils.checkpoint import checkpoint
        n_new = ids.shape[1]
        if state is not None:
            ids, reset = torch.cat([state[0], ids], 1), torch.cat([state[1], reset], 1)
        x, pos, mask, lb = self.embed(ids, reset)
        for li, blk in enumerate(self.blocks):
            x = checkpoint(blk, x, pos, mask, use_reentrant=False) if (self.ckpt and torch.is_grad_enabled()) else blk(x, pos, mask)
            if str(li) in self.cx:
                x = self.cx[str(li)](x, pos, mask)
            if str(li) in self.mb:
                x = self.mb[str(li)](x, pos, mask)
        y = self.read_out(self.n_out(x[self.outp]))                                     # only descending populations
        aux = [b.aux for b in self.blocks if b.aux is not None]
        if aux:
            lb = lb + torch.stack(aux).mean()
            for b in self.blocks:
                b.aux = None
        return y.transpose(0, 1)[-n_new:], [ids, reset], lb


# ============================================================================ FlyMind-5
# Five recurrent state-space brains cut out of the same 64-population male connectome, talking to each other only
# through Hierarchical Population Attention (HPA). Proposal sections 2.3-2.4, gates G1/G2.
#
#   * brains            communities of the population graph (greedy modularity, forced to --f5-brains groups).
#                       --f5-partition random keeps the group sizes but assigns populations at random (G2 control).
#   * stage A, local    per population: a gated linear recurrence over tokens (parallel scan, linear in T) whose input
#                       is the population itself plus its real presynaptic partners INSIDE the brain (Dale sign x
#                       learned strength, optional per-token sender/receiver gates), then causal attention over the
#                       last --f5-window tokens only.
#   * stage B, summary  every brain projects its state to one summary vector per token and pools it over aligned
#                       blocks of 2, 4, 8, ... tokens (document-aware).
#   * stage C, router   every brain reads, per token, at most log2(t) + 1 block summaries of each brain; together they
#                       cover its whole document prefix exactly once. Logits carry the 5 x 5 connectome routing prior
#                       (log share of synapses from brain c to brain b) and a per-level bias. The write-back gate
#                       starts at zero, so a fresh model is exactly the no-routing model.
#
# Strict bottleneck as in FlyFormer: tokens enter only sensory populations, logits are read only from descending
# populations. Populations of different brains exchange information only through stage C.
# Cost per layer: O(T * (w + brains * log2 T)) attention keys per token, against O(T^2) for full attention.
def brain_synapses(g, pg):
    """Synapse counts between populations on the kept projections, S[target, source]."""
    P = int(pg["P"])
    if "S" in pg:
        S = np.asarray(pg["S"], np.float64)
    else:                                                             # population-graph caches written before FlyMind-5
        key = pg["pop"][g["post"]] * P + pg["pop"][g["pre"]]
        S = np.bincount(key, weights=g["syn"].astype(np.float64), minlength=P * P).reshape(P, P)
    return np.where(pg["mask"], S, 0.0)


def greedy_communities(W, n):
    """Clauset-Newman-Moore greedy modularity merging down to exactly n groups. W [P, P] -> labels [P], modularity."""
    W = np.array(W, np.float64)
    W = W + W.T
    np.fill_diagonal(W, 0.0)
    e = W / max(W.sum(), 1e-12)
    a = e.sum(1)
    groups = {i: [i] for i in range(len(W))}
    while len(groups) > n:
        ids = list(groups)
        best = None
        for linked in (True, False):                                  # merge linked groups first, like networkx
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    i, j = ids[x], ids[y]
                    if linked and e[i, j] <= 0:
                        continue
                    dq = 2 * (e[i, j] - a[i] * a[j])
                    if best is None or dq > best[0]:
                        best = (dq, i, j)
            if best is not None:
                break
        _, i, j = best
        e[i, i] += e[j, j] + e[i, j] + e[j, i]
        keep = [k for k in ids if k not in (i, j)]
        e[i, keep] += e[j, keep]
        e[keep, i] += e[keep, j]
        e[j, :] = 0; e[:, j] = 0; e[i, j] = 0
        a[i] += a[j]; a[j] = 0
        groups[i] += groups.pop(j)
    lab = np.zeros(len(W), np.int64)
    for b, members in enumerate(groups.values()):
        lab[members] = b
    Wn = W / max(W.sum(), 1e-12)
    q = sum(Wn[np.ix_(lab == b, lab == b)].sum() - Wn[lab == b].sum() ** 2 for b in range(n))
    return lab, float(q)


def brain_communities(S, pg, a):
    """Population -> community of the graph, communities ordered by neuron count (largest first)."""
    P, n = int(pg["P"]), int(a.f5_brains)
    lab, q = greedy_communities(S, n)
    size = np.bincount(pg["pop"], minlength=P).astype(np.float64) if "pop" in pg else np.ones(P)
    order = np.argsort([-size[lab == b].sum() for b in range(n)], kind="stable")
    return np.argsort(order)[lab], q


def brain_partition(S, pg, a):
    """Population -> brain id. real: graph communities; random: same sizes, random membership; equal: random
    groups of equal size (no community information at all)."""
    P, n = int(pg["P"]), int(a.f5_brains)
    lab, q = brain_communities(S, pg, a)
    rng = np.random.default_rng(int(a.f5_part_seed))
    if a.f5_partition == "random":
        lab = lab[rng.permutation(P)]
    if a.f5_partition == "equal":
        lab = rng.permutation(np.arange(P) % n)
    return lab, q


def brain_links(pg, lab, a, S=None):
    """Links inside the brains of FlyMind-5 -> mask, log-prior and Dale balance [target, source], links added.
      --f5-mask real    the links of the population graph that stay inside a brain
                dense   every pair inside a brain, no prior, the Dale balances of the real links dealt out at random
                prior   every pair inside a brain; real links start at their strength, the rest at the weakest one
      --f5-match-links  (real mask) random links are added inside the brains until there are as many as the
                        communities of the REAL graph keep, so a random partition or a rewired graph (weaker
                        communities, more links cut) is not also a sparser model
      --f5-syn-prior zero   the kept links start equal instead of at their synapse counts"""
    P = int(pg["P"])
    mode, eye = getattr(a, "f5_mask", "real"), np.eye(P, dtype=bool)
    pm = np.asarray(pg["mask"], bool) & ~eye
    same = lab[:, None] == lab[None, :]
    rng = np.random.default_rng(int(a.f5_part_seed) + 7919)
    prior, dale = np.asarray(pg["prior"], np.float32).copy(), np.asarray(pg["dale"], np.float32).copy()
    live_prior, live_dale, added = prior[pm], dale[pm], 0
    if mode == "real":
        mask = (pm & same) | eye
        if getattr(a, "f5_match_links", 0):
            com = brain_communities(brain_synapses(None, pg) if S is None else S, pg, a)[0]
            want = int(pg["match_links"]) if "match_links" in pg else int((pm & (com[:, None] == com[None, :])).sum())
            free = np.argwhere(same & ~mask)
            pick = free[rng.permutation(len(free))[: max(0, want - int((mask & ~eye).sum()))]]
            added = len(pick)
            mask[pick[:, 0], pick[:, 1]] = True
            prior[pick[:, 0], pick[:, 1]] = np.median(live_prior)
            dale[pick[:, 0], pick[:, 1]] = rng.choice(live_dale, added)
    else:
        mask = same | eye
        if mode == "dense":
            prior = np.zeros((P, P), np.float32)
            dale = rng.choice(live_dale, (P, P)).astype(np.float32)
        else:
            prior = np.where(pm | eye, prior, live_prior.min()).astype(np.float32)
            dale = np.where(pm, dale, 1.0).astype(np.float32)
    if getattr(a, "f5_syn_prior", "real") == "zero":
        prior = np.zeros((P, P), np.float32)
    dale[eye] = 1.0
    return mask, np.where(mask, prior, 0.0).astype(np.float32), dale, added


def f5_scan(la, b):
    """h_t = a_t * h_{t-1} + b_t along dim 2 with h_{-1} = 0, given la = log a_t <= 0. Parallel and stable: the
    signed input is split into its positive and negative parts and each is summed in log space."""
    with torch.autocast(la.device.type, enabled=False):
        la, b = la.float(), b.float()
        A = la.cumsum(2)
        pos = torch.logcumsumexp(torch.log(F.relu(b) + 1e-30) - A, 2)
        neg = torch.logcumsumexp(torch.log(F.relu(-b) + 1e-30) - A, 2)
        return torch.exp(A + pos) - torch.exp(A + neg)


def dyadic_index(T, level, start, dev):
    """Block of the given level in the binary split of the prefix [0, t]. -> block index [T], usable [B, T]
    (the block exists for t and ends after the start of t's document)."""
    n = torch.arange(1, T + 1, device=dev)
    k = (n >> level) - 1
    ok = ((n >> level) & 1).bool()[None] & (((k + 1) << level)[None] > start)
    return k.clamp(min=0), ok


class HPA(nn.Module):
    """Stages B and C: dyadic summaries of every brain, and the connectome-biased router between brains."""

    def __init__(self, brains, d, R, a):
        super().__init__()
        nb, Ds, H = len(brains), a.f5_sum_dim, a.f5_route_heads
        assert Ds % H == 0
        self.nb, self.Ds, self.H = nb, Ds, H
        for b, idx in enumerate(brains):
            self.register_buffer(f"idx{b}", torch.as_tensor(idx, dtype=torch.long), persistent=False)
        self.sizes = [len(i) for i in brains]
        self.norm = nn.ModuleList(nn.LayerNorm(n * d) for n in self.sizes)
        self.summ = nn.ModuleList(nn.Linear(n * d, Ds, bias=False) for n in self.sizes)
        eye = torch.eye(Ds).expand(nb, Ds, Ds)
        self.WL = nn.Parameter(0.5 * eye + 0.02 * torch.randn(nb, Ds, Ds))      # starts as mean pooling
        self.WR = nn.Parameter(0.5 * eye + 0.02 * torch.randn(nb, Ds, Ds))
        s = 1 / math.sqrt(Ds)
        self.Wq = nn.Parameter(torch.randn(nb, Ds, Ds) * s)
        self.Wk = nn.Parameter(torch.randn(nb, Ds, Ds) * s)
        self.Wv = nn.Parameter(torch.randn(nb, Ds, Ds) * s)
        self.out = nn.ModuleList(nn.Linear(Ds, n * d, bias=False) for n in self.sizes)
        self.gamma = nn.Parameter(torch.zeros(nb))                              # write-back gate, zero = no routing
        self.register_buffer("R", torch.as_tensor(R, dtype=torch.float32), persistent=False)
        self.delta = nn.Parameter(torch.zeros(nb, nb))                          # learned correction of the prior
        self.lam = nn.Parameter(torch.zeros(32))                                # per-level bias
        self.c_route, self.c_div, self.c_pred, self.c_align = a.f5_route, a.f5_div, a.f5_pred, a.f5_align
        self.Wp = nn.Parameter(torch.randn(nb, Ds, Ds) * s) if self.c_pred > 0 else None
        self.Wa = nn.Parameter(torch.randn(nb, Ds, 64) * s) if self.c_align > 0 else None
        self.aux, self.usage = None, None

    @staticmethod
    def _rms(z):
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6)

    def summaries(self, x, reset):
        """x [P, B, T, d] -> list over levels of [nb, B, T >> level, Ds]."""
        Pn, B, T, d = x.shape
        z = torch.stack([self.summ[b](self.norm[b](x[getattr(self, f"idx{b}")].permute(1, 2, 0, 3).reshape(B, T, -1)))
                         for b in range(self.nb)])
        levels, r = [self._rms(z)], reset
        while levels[-1].shape[2] >= 2:
            z = levels[-1]
            n = z.shape[2] // 2
            zl, zr = z[:, :, 0:2 * n:2], z[:, :, 1:2 * n:2]
            rl, rr = r[:, 0:2 * n:2], r[:, 1:2 * n:2]
            zl = zl * (~rr)[None, :, :, None].to(z.dtype)             # a document that starts in the right half
            levels.append(self._rms(torch.einsum("nbtd,nde->nbte", zl, self.WL)        # hides the left half
                                    + torch.einsum("nbtd,nde->nbte", zr, self.WR)))
            r = rl | rr
        return levels

    def forward(self, x, pos):
        Pn, B, T, d = x.shape
        nb, H, Ds = self.nb, self.H, self.Ds
        dk = Ds // H
        idx = torch.arange(T, device=x.device)
        start, reset = idx[None] - pos, pos == 0
        levels = self.summaries(x, reset)
        z0 = levels[0]
        proj = lambda z, W: torch.bmm(z.reshape(nb, -1, Ds), W.to(z.dtype)).view(nb, B, -1, Ds)
        gidx, oks, off = [], [], 0
        for lv, z in enumerate(levels):                                # one gather over all levels
            k, ok = dyadic_index(T, lv, start, x.device)
            gidx.append(k + off); oks.append(ok); off += z.shape[2]
        gidx, ok, Lv = torch.stack(gidx, 1), torch.stack(oks, -1), len(levels)          # [T, Lv], [B, T, Lv]
        zcat = torch.cat(levels, 2)
        # keys / values [B, T, H, sender * Lv, dk]; queries [B, T, H, receiver, dk]
        kv = lambda W: proj(zcat, W)[:, :, gidx].view(nb, B, T, Lv, H, dk).permute(1, 2, 4, 0, 3, 5).reshape(B, T, H, nb * Lv, dk)
        q = proj(z0, self.Wq).view(nb, B, T, H, dk).permute(1, 2, 3, 0, 4)
        bias = ((self.R + self.delta)[:, :, None] + self.lam[:Lv]).reshape(nb, nb * Lv)  # [receiver, sender * Lv]
        lg = q @ kv(self.Wk).transpose(-1, -2) / math.sqrt(dk) + bias.to(q.dtype)
        lg = lg.masked_fill(~ok[:, :, None, None, None, :].expand(B, T, 1, 1, nb, Lv).reshape(B, T, 1, 1, nb * Lv), float("-inf"))
        att = torch.softmax(lg.float(), -1)
        m = (att.to(x.dtype) @ kv(self.Wv)).permute(3, 0, 1, 2, 4).reshape(nb, B, T, Ds)
        att = att.view(B, T, H, nb, nb, Lv)
        for b in range(nb):
            o = self.out[b](m[b]).view(B, T, self.sizes[b], d).permute(2, 0, 1, 3)
            x = x.index_add(0, getattr(self, f"idx{b}"), (self.gamma[b] * o).to(x.dtype))
        # ---- specialisation losses
        use = att.float().sum(-1).mean((0, 1, 2, 3))                  # share of routing mass per source brain
        self.usage = use.detach()
        aux = self.c_route * (use * torch.log(use * nb + 1e-9)).sum()
        zm = F.normalize(z0.float().mean((1, 2)), dim=-1)
        cos = zm @ zm.t()
        aux = aux + self.c_div * (cos.pow(2).sum() - cos.diagonal().pow(2).sum()) / max(1, nb * (nb - 1))
        if self.Wp is not None and T > 1:                             # each brain predicts its next summary
            pred = torch.einsum("nbtd,nde->nbte", z0[:, :, :-1], self.Wp).float()
            keep = (~reset[:, 1:]).float()[None]
            err = 1 - F.cosine_similarity(pred, z0[:, :, 1:].detach().float(), dim=-1)
            aux = aux + self.c_pred * (err * keep).sum() / (keep.sum() * nb).clamp_min(1)
        if self.Wa is not None:                                       # cross-brain agreement in a shared space
            sh = F.normalize(torch.einsum("nbtd,nde->nbte", z0, self.Wa).float(), dim=-1)
            other = (sh.sum(0, keepdim=True) - sh).detach()
            aux = aux + self.c_align * (1 - F.cosine_similarity(sh, other, dim=-1)).mean()
        self.aux = aux
        return x


class F5Block(nn.Module):
    """One FlyMind-5 layer: state-space step inside each brain -> local window attention -> HPA -> population MLP."""

    def __init__(self, Pn, d, mask, prior, dale, brains, R, a):
        super().__init__()
        self.Pn, self.d, self.w = Pn, d, int(a.f5_window)
        self.th = max(1, d // a.pop_head_dim)
        assert d % self.th == 0
        s, f = 1 / math.sqrt(d), int(a.pop_mlp * d)
        self.n1, self.n2, self.n3 = PopNorm(Pn, d), PopNorm(Pn, d), PopNorm(Pn, d)
        # stage A: gated recurrence with intra-brain synaptic input
        self.Wcv = nn.Parameter(torch.randn(Pn, d, 2 * d) * s)        # own candidate | value sent along synapses
        self.Wa = nn.Parameter(torch.randn(Pn, d, d) * s * 0.1)
        self.ba = nn.Parameter(torch.linspace(0.0, 4.0, d).repeat(Pn, 1, 1, 1))   # retention 0.5 ... 0.98 per channel
        self.Wo_a = nn.Parameter(torch.zeros(Pn, d, d))
        self.register_buffer("neg", torch.where(torch.from_numpy(mask), 0.0, float("-inf")), persistent=False)
        self.register_buffer("dale", torch.from_numpy(dale), persistent=False)
        self.register_buffer("prior", torch.from_numpy(prior), persistent=False)
        learn = a.f5_gates != "fixed"
        self.edge_bias = nn.Parameter(torch.zeros(Pn, Pn), requires_grad=learn)
        self.prior_gain = nn.Parameter(torch.ones(()), requires_grad=learn)
        self.rho = nn.Parameter(torch.full((Pn, Pn), math.log(0.9 / 4.0)), requires_grad=learn)   # strength 1 at init
        self.Wg = nn.Parameter(torch.zeros(Pn, d, 2)) if a.f5_gates == "token" else None   # receiver | sender gate
        # local window attention (per population)
        self.Wqkv = nn.Parameter(torch.randn(Pn, d, 3 * d) * s)
        self.Wo_t = nn.Parameter(torch.zeros(Pn, d, d))
        self.hpa = HPA(brains, d, R, a) if a.f5_hpa else None
        self.W1 = nn.Parameter(torch.randn(Pn, d, f) * s)
        self.W2 = nn.Parameter(torch.zeros(Pn, f, d))
        self.act = a.pop_act
        self.aux = None

    def synapses(self):
        """Static intra-brain mixing matrix [target, source]: softmax over real partners x Dale sign x strength."""
        alpha = torch.softmax(self.edge_bias + self.prior_gain * self.prior + self.neg, -1)
        return alpha * self.dale * (0.1 + 4.9 * torch.sigmoid(self.rho))

    def _state(self, x, pos):
        Pn, B, T, d = x.shape
        u = self.n1(x)
        cand, v = _pmm(u, self.Wcv).split(d, -1)
        if self.Wg is not None:
            gate = 2 * torch.sigmoid(_pmm(u, self.Wg))                # 1 at init
            v = v * gate[..., 1:]
        msg = torch.einsum("ij,jbtd->ibtd", self.synapses().to(v.dtype), v)
        if self.Wg is not None:
            msg = msg * gate[..., :1]
        z = (_pmm(u, self.Wa) + self.ba).float()
        la = F.logsigmoid(z).masked_fill((pos == 0)[None, :, :, None], -30.0)   # a new document forgets the state
        h = f5_scan(la, torch.sigmoid(-z) * (cand + msg).float())
        return x + _pmm(h.to(x.dtype), self.Wo_a)

    def _heads(self, t):                                               # [P, B, T, d] -> [P*th, B, T, dh]
        Pn, B, T, d = t.shape
        return t.view(Pn, B, T, self.th, d // self.th).permute(0, 3, 1, 2, 4).reshape(Pn * self.th, B, T, d // self.th)

    def _window(self, x, pos):
        """Causal attention over the last w tokens of the same document. Chunks of w queries see 2w keys: O(T w)."""
        Pn, B, T, d = x.shape
        w, th, dh = self.w, self.th, d // self.th
        q, k, v = _pmm(self.n2(x), self.Wqkv).split(d, -1)
        q, k, v = _rope(self._heads(q), pos), _rope(self._heads(k), pos), self._heads(v)
        C = -(-T // w)
        pe = C * w - T
        idx = torch.arange(C * w, device=x.device)
        start = torch.cat([idx[None, :T] - pos, idx[None, T:].expand(B, pe)], 1)        # padding: its own document
        qpos = idx.view(C, w, 1)
        kpos = (torch.arange(C, device=x.device) * w)[:, None, None] + torch.arange(-w, w, device=x.device)[None, None]
        same = start[:, kpos.clamp(min=0).view(C, 2 * w)][:, :, None, :] == start.view(B, C, w, 1)
        ok = ((kpos >= 0) & (kpos <= qpos) & (qpos - kpos < w))[None] & same
        ok = ok | (kpos == qpos)[None]
        chunk_q = lambda t: F.pad(t, (0, 0, 0, pe)).view(Pn * th, B, C, w, dh)
        chunk_k = lambda t: F.pad(t, (0, 0, w, pe)).unfold(2, 2 * w, w).transpose(-1, -2)
        y = sdpa(chunk_q(q), chunk_k(k), chunk_k(v), attn_mask=ok[None])
        y = y.reshape(Pn * th, B, C * w, dh)[:, :, :T]
        y = y.view(Pn, th, B, T, dh).permute(0, 2, 3, 1, 4).reshape(Pn, B, T, d)
        return x + _pmm(y, self.Wo_t)

    def _act(self, u):
        return F.relu(u).square() if self.act == "relu2" else (F.gelu(u) if self.act == "gelu" else
                                                              (u > 0).to(u.dtype) + F.relu(u) - F.relu(u).detach())

    def forward(self, x, pos, mask):
        x = self._window(self._state(x, pos), pos)
        if self.hpa is not None:
            x = self.hpa(x, pos)
            self.aux = self.hpa.aux
        return x + _pmm(self._act(_pmm(self.n3(x), self.W1)), self.W2)


class FlyMind5(TiedLMMixin, nn.Module):
    """FlyMind-5: five state-space brains from connectome communities + Hierarchical Population Attention."""

    def __init__(self, g, a, vocab, g_real=None):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        D, d = a.d_emb, a.pop_dim
        pg = population_graph(g, a, g_real)
        P, nb = int(pg["P"]), int(a.f5_brains)
        S = brain_synapses(g, pg)
        lab, q = brain_partition(S, pg, a)
        brains = [np.where(lab == b)[0] for b in range(nb)]
        assert all(len(b) for b in brains), "empty brain"
        same = lab[:, None] == lab[None, :]
        mask, prior, dale, added = brain_links(pg, lab, a, S)
        Sb = np.array([[S[np.ix_(bi, bj)].sum() for bj in brains] for bi in brains]) + 1e-9     # [receiver, sender]
        share = Sb / Sb.sum(1, keepdims=True)
        R = np.log(share + 1e-3) if a.f5_prior == "real" else np.zeros((nb, nb))
        self.P, self.d, self.nb = P, d, nb
        keys = ("arch", "d_emb", "layers", "pops", "pop_dim", "pop_mlp", "pop_act", "pop_head_dim", "syn_k", "min_syn",
                "wiring", "subsample_neurons", "f5_brains", "f5_partition", "f5_part_seed", "f5_hpa", "f5_prior",
                "f5_window", "f5_sum_dim", "f5_route_heads", "f5_gates", "f5_route", "f5_div", "f5_pred", "f5_align")
        self.cfg = {k: getattr(a, k) for k in keys}
        self.cfg.update(tokenizer=getattr(a, "tokenizer", "qwen"), vocab=vocab, f5_mask=getattr(a, "f5_mask", "real"),
                        f5_syn_prior=getattr(a, "f5_syn_prior", "real"), f5_match_links=getattr(a, "f5_match_links", 0),
                        rewire_seed=getattr(a, "rewire_seed", 0), shuffle_seed=getattr(a, "shuffle_seed", 0))
        roles = pg["roles"]
        off = mask & ~np.eye(P, dtype=bool)
        self.pg_info = {"P": P, "wiring": a.wiring, "graph_links": int(np.asarray(pg["mask"], bool).sum()) - P,
                        "links_in_brains": int(off.sum()), "links_added": int(added),
                        "excitatory_share": round(float((dale[off] > 0).mean()), 4) if off.any() else None,
                        "hops_sensory_to_descending": int(pg["hops_to_output"]) if "hops_to_output" in pg else None,
                        "modularity": round(q, 4), "within_brain_share": round(float(S[same].sum() / S.sum()), 4),
                        "brains": [{"pops": int(len(b)), "sensory": int((roles[b] == "input").sum()),
                                    "descending": int((roles[b] == "output").sum())} for b in brains],
                        "routing_prior": np.round(share, 3).tolist(), "labels": lab.tolist()}
        self.register_buffer("inp", torch.from_numpy(np.asarray(pg["inp"], np.int64)), persistent=False)
        self.register_buffer("outp", torch.from_numpy(np.asarray(pg["outp"], np.int64)), persistent=False)
        self.n_in = len(pg["inp"])
        self.inject = nn.Parameter(torch.randn(D, self.n_in * d) / math.sqrt(D))    # token -> sensory populations
        self.rest = nn.Parameter(torch.randn(P, 1, 1, d) * 0.02)
        self.blocks = nn.ModuleList(F5Block(P, d, mask, prior, dale, brains, R, a) for _ in range(a.layers))
        self.n_out = PopNorm(len(self.outp), d)
        self.readout = nn.Linear(len(self.outp) * d, D, bias=False)                 # descending populations -> stream
        self.ckpt = a.pop_ckpt

    def run(self, ids, reset, state=None):
        from torch.utils.checkpoint import checkpoint
        n_new = ids.shape[1]
        if state is not None:
            ids, reset = torch.cat([state[0], ids], 1), torch.cat([state[1], reset], 1)
        B, T = ids.shape
        pos, mask = segment_info(reset)
        inj = (self.emb(ids) @ self.inject).view(B, T, self.n_in, self.d).permute(2, 0, 1, 3)
        x = self.rest.expand(self.P, B, T, self.d).index_add(0, self.inp, inj.to(self.rest.dtype))  # only sensory
        for blk in self.blocks:
            x = checkpoint(blk, x, pos, mask, use_reentrant=False) if (self.ckpt and torch.is_grad_enabled()) else blk(x, pos, mask)
        out = self.n_out(x[self.outp])                                              # only descending populations
        y = self.readout(out.permute(1, 2, 0, 3).reshape(B, T, -1))
        aux = [b.aux for b in self.blocks if b.aux is not None]
        lb = torch.stack(aux).mean() if aux else y.new_zeros(())
        for b in self.blocks:
            b.aux = None
        return y.transpose(0, 1)[-n_new:], [ids, reset], lb


# ============================================================================ FlyFormer-S (sliced stream)
# A transformer-width residual stream cut into one slice per fly population. Every subcircuit of the male connectome
# does one job of a transformer, and the real wiring decides which slices may drive which:
#
#   sensory populations      encoder     tokens are written here (--fs-io strict) or everywhere (full)
#   descending populations   decoder     logits are read from here (strict) or from the whole stream (full)
#   central complex          positions   path integration: each token advances the rotary position by a step the
#                                        central-complex slices choose (1 at init = ordinary RoPE)
#   mushroom body            attention   causal multi-head attention; dopamine slices set a gain per head and token
#                                        (1 at init)
#   real synapses            state       a gated linear recurrence over tokens (parallel scan, linear in T) whose
#                                        input and retention gate of every slice see only the slices of its real
#                                        presynaptic partners (Dale sign x learned strength); written back to the
#                                        own slice, zero at init
#   Kenyon-cell expansion    MLP         SwiGLU
#
# With --fs-state 0 --fs-cx 0 --fs-dan 0 --fs-io full the model is exactly the control transformer, so every part
# is an ablation of the same network. All maps are dense at stream width: the cost is the transformer's plus one scan.
def slice_widths(D, weight):
    """Split D stream dims over the populations in proportion to weight (largest remainder, at least 2 each)."""
    w = np.asarray(weight, np.float64)
    spare = D - 2 * len(w)
    assert spare >= 0, "stream too narrow for 2 dims per population"
    raw = spare * w / w.sum()
    n = np.floor(raw).astype(np.int64)
    for i in np.argsort(-(raw - n), kind="stable")[: spare - int(n.sum())]:
        n[i] += 1
    return n + 2


def subcircuits(roles, classes):
    """Job of every population: sensory | descending | cx | mb | dan | inter."""
    out = []
    for r, c in zip(roles, classes):
        out.append("sensory" if r == "input" else "descending" if r == "output" else "cx" if c == "CX" else
                   "dan" if (c == "DAN" or r == "mod") else "mb" if c in ("Kenyon_Cell", "MBON") else "inter")
    return np.array(out)


class FlySliceBlock(nn.Module):
    def __init__(self, D, M, own, sign, strength, cx, dan, a):
        super().__init__()
        self.use_state, self.use_cx, self.use_dan = bool(a.fs_state), bool(a.fs_cx) and len(cx) > 0, bool(a.fs_dan) and len(dan) > 0
        self.ln = nn.LayerNorm(D)
        self.attn = Attention(D)
        self.mlp = SwiGLU(D, a.mlp_mult)
        if self.use_state:
            self.n1 = nn.LayerNorm(D)
            self.register_buffer("M", torch.as_tensor(M, dtype=torch.float32), persistent=False)        # [to, from]
            self.register_buffer("own", torch.as_tensor(own, dtype=torch.float32), persistent=False)
            self.register_buffer("sign", torch.as_tensor(sign, dtype=torch.float32), persistent=False)
            s0 = torch.as_tensor(strength, dtype=torch.float32).clamp(0.11, 4.9)
            self.rho = nn.Parameter(torch.logit((s0 - 0.1) / 4.9), requires_grad=a.fs_gates != "fixed")  # strength in [0.1, 5]
            fan = torch.as_tensor(M, dtype=torch.float32).sum(1, keepdim=True).clamp_min(1.0)
            self.Ws = nn.Parameter(torch.randn(D, D) / fan.sqrt())
            self.Wa = nn.Parameter(torch.zeros(D, D))
            self.ba = nn.Parameter(torch.linspace(-1.0, 4.0, D)[torch.randperm(D)])                      # mixed time scales
            self.Wo = nn.Parameter(torch.zeros(D, D))
        if self.use_cx:
            self.register_buffer("cx", torch.as_tensor(cx, dtype=torch.long), persistent=False)
            self.wc = nn.Parameter(torch.zeros(len(cx)))
        if self.use_dan:
            self.register_buffer("dan", torch.as_tensor(dan, dtype=torch.long), persistent=False)
            self.Wd = nn.Parameter(torch.zeros(len(dan), self.attn.h))

    def _state(self, x, pos):
        u = self.n1(x)
        gain = self.sign * (0.1 + 4.9 * torch.sigmoid(self.rho))
        cand = u @ (self.M * gain * self.Ws).t().to(u.dtype)
        z = (u @ (self.M * self.Wa).t().to(u.dtype) + self.ba).float()
        la = F.logsigmoid(z).masked_fill((pos == 0)[..., None], -30.0)          # a new document forgets the state
        h = f5_scan(la[None], (torch.sigmoid(-z) * cand.float())[None])[0]
        return x + h.to(x.dtype) @ (self.own * self.Wo).t().to(x.dtype)

    def _position(self, u, pos):
        """Path-integrated position: steps in (0.5, 1.5) chosen by the central-complex slices, summed inside a document."""
        v = 1.0 + 0.5 * torch.tanh(u[..., self.cx].float() @ self.wc)
        c = v.cumsum(1)
        start = (torch.arange(pos.shape[1], device=pos.device)[None] - pos).clamp(min=0)
        return c - c.gather(1, start)

    def forward(self, x, pos, mask):
        if self.use_state:
            x = self._state(x, pos)
        u = self.ln(x)
        p = self._position(u, pos) if self.use_cx else pos
        hg = 1.0 + torch.tanh(u[..., self.dan] @ self.Wd.to(u.dtype)) if self.use_dan else None
        x = x + self.attn(u, p, mask, hg)
        return self.mlp(x)


class FlySlice(TiedLMMixin, nn.Module):
    """FlyFormer-S: a transformer-width stream sliced by fly population; subcircuits do the transformer's jobs."""

    def __init__(self, g, a, vocab, g_real=None):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        D = a.d_emb
        pg = population_graph(g, a, g_real)
        P = int(pg["P"])
        roles = np.asarray(pg["roles"])
        sub = subcircuits(roles, pop_classes(a))
        wide = np.isin(sub, ("sensory", "descending"))
        widths = slice_widths(D, np.where(wide, float(a.fs_wide), 1.0))
        pidx = np.repeat(np.arange(P), widths)                                   # population of every stream dim
        self.pop_of_dim, self.sub_of_dim = pidx, sub[pidx]                       # (plain arrays, not state: task-head wiring)
        pm = np.asarray(pg["mask"], bool) | np.eye(P, dtype=bool)
        if a.fs_mask == "dense":                                                 # control: no wiring at all
            pm = np.ones((P, P), bool)
        share = np.where(pm, np.exp(np.asarray(pg["prior"], np.float64)), 0.0)
        share = share / np.maximum(share.sum(1, keepdims=True), 1e-12)
        rel = np.sqrt(share * pm.sum(1, keepdims=True))                          # 1 = an average partner
        dale = np.where(np.eye(P, dtype=bool), 1.0, np.asarray(pg["dale"], np.float64))
        if a.fs_mask == "dense":
            rel, dale = np.ones((P, P)), np.ones((P, P))
        if a.fs_mask == "random":    # control: generic block sparsity, same number of links, no fly structure
            n_links = int(pm.sum()) - P                                          # off-diagonal links of the real mask
            rng = np.random.default_rng(int(getattr(a, "shuffle_seed", 0)) + 7919)
            off = np.flatnonzero(~np.eye(P, dtype=bool))
            pm = np.eye(P, dtype=bool)
            pm.flat[rng.choice(off, n_links, replace=False)] = True
            rel, dale = np.ones((P, P)), np.ones((P, P))                         # no synapse strengths, no Dale signs
        if a.fs_mask == "prior":     # wiring as a prior: every connection trainable, real synapses start at their strength
            rel = np.where(pm, rel, 0.11)                                        # and Dale sign, the rest at the weakest
            dale = np.where(pm, dale, 1.0)
            pm = np.ones((P, P), bool)
        ex = lambda m: m[np.ix_(pidx, pidx)]
        dims = lambda *names: np.where(np.isin(sub[pidx], names))[0]
        self.cfg = {k: getattr(a, k) for k in ("arch", "d_emb", "layers", "mlp_mult", "pops", "syn_k", "min_syn", "wiring",
                                                 "subsample_neurons", "fs_state", "fs_cx", "fs_dan", "fs_io", "fs_mask",
                                                 "fs_wide", "fs_gates")}
        self.cfg.update(tokenizer=getattr(a, "tokenizer", "qwen"), vocab=vocab)
        self.pg_info = {"P": P, "slice_dims": {n: int(len(dims(n))) for n in ("sensory", "descending", "cx", "mb", "dan", "inter")},
                        "populations": {n: int((sub == n).sum()) for n in ("sensory", "descending", "cx", "mb", "dan", "inter")},
                        "stream_density": round(float(ex(pm).mean()), 4)}
        if a.fs_state:                                                           # entries the masks hold at zero forever
            self.pg_info["masked_out_params"] = int(a.layers * (2 * (~ex(pm)).sum() + (~ex(np.eye(P, dtype=bool))).sum()))
        self.strict = a.fs_io == "strict"
        if self.strict:
            self.register_buffer("sens", torch.from_numpy(dims("sensory")), persistent=False)
            self.register_buffer("desc", torch.from_numpy(dims("descending")), persistent=False)
            self.enc = nn.Linear(D, len(self.sens), bias=False)                  # token -> sensory slices
            self.rest = nn.Parameter(torch.randn(D) * 0.02)
            self.n_out = nn.LayerNorm(len(self.desc))
            self.dec = nn.Linear(len(self.desc), D, bias=False)                  # descending slices -> logits
        self.blocks = nn.ModuleList(FlySliceBlock(D, ex(pm), ex(np.eye(P, dtype=bool)), ex(dale), ex(rel), dims("cx"),
                                                  dims("dan"), a) for _ in range(a.layers))

    def run(self, ids, reset, state=None):
        from torch.utils.checkpoint import checkpoint
        n_new = ids.shape[1]
        if state is not None:
            ids, reset = torch.cat([state[0], ids], 1), torch.cat([state[1], reset], 1)
        B, T = ids.shape
        pos, mask = segment_info(reset)
        x = self.emb(ids)
        if self.strict:
            x = self.rest.expand(B, T, -1).index_add(2, self.sens, self.enc(x).to(self.rest.dtype))
        for blk in self.blocks:
            x = checkpoint(blk, x, pos, mask, use_reentrant=False) if torch.is_grad_enabled() else blk(x, pos, mask)
        if self.strict:
            x = self.dec(self.n_out(x[..., self.desc]))
        return x.transpose(0, 1)[-n_new:], [ids, reset], x.new_zeros(())


# ============================================================================ Gate 0b host: a modern linear-recurrent hybrid
# Gated DeltaNet layers (fla, Triton kernels) with one full-attention layer every --hy-attn-every layers, the layout of
# current hybrids (Qwen3-Next, Nemotron-H). The fly graph is the ONLY thing that changes between Gate 0b arms: it masks
# the MLP channel mixing of the recurrent layers. Both MLP projections are block-sparse over the 64 populations
# (hidden population i reads input population j, output population i reads hidden population j, only where the
# population graph has the link j -> i), so every MLP is two hops through the graph. Attention layers stay dense.
#   --hy-graph plain     dense MLPs (the plain hybrid; every link allowed, no prior)
#              fly       the real population graph; blocks start at their synapse strength (as FlyFormer-S)
#              flymask   the real graph's links, every block starting equal (mask without fly starting weights)
#              rewired   a population-level rewiring (--rewire-seed k), with the weights it carries
#              random    as many links as the real graph, placed uniformly at random (--hy-graph-seed), equal starts
def hybrid_graph(g, a):
    """(mask [P, P] target x source with self-links, block gain [P, P], info) for --hy-graph."""
    P, mode = int(a.pops), a.hy_graph
    if mode == "plain":
        return np.ones((P, P), bool), np.ones((P, P)), {"P": P, "graph": "plain", "links": P * P - P}
    pg = population_graph(g, argparse.Namespace(**{**vars(a), "wiring": "rewired" if mode == "rewired" else "real"}))
    eye = np.eye(P, dtype=bool)
    pm = np.asarray(pg["mask"], bool) | eye
    if mode == "random":
        rng = np.random.default_rng(int(a.hy_graph_seed))
        off = np.argwhere(~eye)
        pick = off[rng.permutation(len(off))[: int((pm & ~eye).sum())]]
        pm = eye.copy()
        pm[pick[:, 0], pick[:, 1]] = True
    share = np.where(pm, np.exp(np.asarray(pg["prior"], np.float64)), 0.0)
    share = share / np.maximum(share.sum(1, keepdims=True), 1e-12)
    gain = np.sqrt(share * pm.sum(1, keepdims=True))                    # 1 = an average partner
    if mode in ("flymask", "random"):
        gain = np.ones((P, P))
    info = {"P": P, "graph": mode, "links": int((pm & ~eye).sum()), "rewire_seed": int(a.rewire_seed) if mode == "rewired" else None,
            "hops_sensory_to_descending": int(sensory_hops(pm, pg["inp"])[np.asarray(pg["outp"])].min()),
            "input_overlap": float(np.mean([len(set(np.where(x)[0]) & set(np.where(y)[0])) /
                                            max(1, len(set(np.where(x)[0]) | set(np.where(y)[0])))
                                            for i, x in enumerate(pm & ~eye) for y in (pm & ~eye)[i + 1:]]))}
    return pm, gain, info


class PopLinear(nn.Module):
    """Linear map whose input and output channels are split evenly over P populations; the block (target i,
    source j) exists only where mask[i, j]. Blocks start at N(0, 1/fan_in) times their gain."""

    def __init__(self, din, dout, mask, gain, out_scale=1.0, repeat_out=1):
        super().__init__()
        P = mask.shape[0]
        if din % P or (dout // repeat_out) % P:
            raise SystemExit(f"PopLinear: {din} -> {dout} channels do not split over {P} populations")
        ro, ri = np.repeat(np.arange(P), dout // repeat_out // P), np.repeat(np.arange(P), din // P)
        m = np.tile(mask[np.ix_(ro, ri)], (repeat_out, 1))
        gn = np.tile(gain[np.ix_(ro, ri)], (repeat_out, 1)) * m
        fan = np.maximum(m.sum(1, keepdims=True), 1)
        self.weight = nn.Parameter(torch.randn(dout, din) * torch.tensor(gn / np.sqrt(fan) * out_scale, dtype=torch.float32))
        self.register_buffer("m", torch.tensor(m, dtype=torch.float32), persistent=False)
        self.dense = bool(m.all())

    def forward(self, x):
        return F.linear(x, self.weight if self.dense else self.weight * self.m.to(self.weight.dtype))


class PopMLP(nn.Module):
    """Pre-norm SwiGLU MLP with both projections block-sparse over the population graph (two hops)."""

    def __init__(self, D, H, mask, gain, out_scale):
        super().__init__()
        self.norm = nn.RMSNorm(D)
        self.up = PopLinear(D, 2 * H, mask, gain, repeat_out=2)
        self.down = PopLinear(H, D, mask, gain, out_scale=out_scale)

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


class CausalMixerCPU(nn.Module):
    """CPU stand-in for Gated DeltaNet, for laptop tests only (--hy-cpu-mixer 1): a gated causal cumulative mean that
    respects document boundaries. Never used for a reported run."""

    def __init__(self, D):
        super().__init__()
        self.v, self.g, self.o = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)

    def forward(self, x, cu_seqlens):
        v, out = self.v(x), torch.zeros_like(x)
        cu = cu_seqlens.tolist()
        for s, e in zip(cu[:-1], cu[1:]):
            seg = v[:, s:e]
            out[:, s:e] = seg.cumsum(1) / torch.arange(1, e - s + 1, device=x.device, dtype=x.dtype)[None, :, None]
        return self.o(out * torch.sigmoid(self.g(x)))


class GDNBlock(nn.Module):
    """Pre-norm Gated DeltaNet (packed documents via cu_seqlens: the state resets at every document) + PopMLP."""

    def __init__(self, D, a, mask, gain, idx, out_scale):
        super().__init__()
        self.norm = nn.RMSNorm(D)
        if getattr(a, "hy_cpu_mixer", 0):
            self.mix, self.fla = CausalMixerCPU(D), False
        else:
            from fla.layers import GatedDeltaNet
            self.mix, self.fla = GatedDeltaNet(hidden_size=D, expand_v=a.hy_expand_v, head_dim=a.hy_head_dim,
                                               num_heads=D // a.hy_head_dim, mode="chunk", use_gate=True,
                                               use_short_conv=True, layer_idx=idx), True
        self.mlp = PopMLP(D, a.hy_mlp, mask, gain, out_scale)

    def forward(self, x, cu):                                            # x [1, N, D] (the batch packed into one row)
        h = self.norm(x)
        y = self.mix(h, cu_seqlens=cu)[0] if self.fla else self.mix(h, cu)
        return self.mlp(x + y)


class HybridLM(TiedLMMixin, nn.Module):
    """Gate 0b host: Gated DeltaNet + full attention every k layers; the fly graph masks the recurrent layers' MLPs."""

    def __init__(self, g, a, vocab):
        super().__init__()
        self._init_head(vocab, a.d_emb)
        D, L, k = a.d_emb, a.layers, a.hy_attn_every
        mask, gain, self.pg_info = hybrid_graph(g, a)
        self.cfg = {"arch": "hybrid", "layers": L, "d_emb": D, "hy_attn_every": k, "hy_mlp": a.hy_mlp,
                    "hy_head_dim": a.hy_head_dim, "hy_expand_v": a.hy_expand_v, "hy_graph": a.hy_graph,
                    "mlp_mult": a.mlp_mult, "vocab": vocab}
        self.is_attn = [(i % k) == k - 1 for i in range(L)]
        out_scale = 1.0 / math.sqrt(2 * L)
        self.blocks = nn.ModuleList(AttnBlock(D, a.mlp_mult) if at else GDNBlock(D, a, mask, gain, i, out_scale)
                                    for i, at in enumerate(self.is_attn))

    def run(self, ids, reset, state=None):
        n_new = ids.shape[1]
        if state is not None:                                            # generation: recompute over the history
            ids, reset = torch.cat([state[0], ids], 1), torch.cat([state[1], reset], 1)
        B, T = ids.shape
        pos, mask = segment_info(reset)
        r = reset.clone()
        r[:, 0] = 1
        cu = torch.cat([torch.nonzero(r.reshape(-1)).squeeze(1), torch.tensor([B * T], device=ids.device)]).long()
        x = self.emb(ids)
        for blk, at in zip(self.blocks, self.is_attn):
            x = blk(x, pos, mask) if at else blk(x.reshape(1, B * T, -1), cu).view(B, T, -1)
        return x.transpose(0, 1)[-n_new:], [ids, reset], x.new_zeros(())


ARCHS = {"colony": "FlyColony", "moe": "FlyMoE", "flyformer": "FlyFormer", "flymind5": "FlyMind5", "flyslice": "FlySlice",
         "transformer": "SeqLM", "gru": "GRULM", "hybrid": "HybridLM"}


# ============================================================================ data
EOS = None


class ShardedJsonlZst:
    """Streams `text` from an Ai2 *.jsonl.zst dataset (dolma3 / dolmino / longmino) without downloading it.
    The first file of the first few source directories is held out for evaluation."""

    def __init__(self, repo, work, seed, n_streams=6, eval_dirs=4, exclude=""):
        from huggingface_hub import HfApi
        self.repo, self.rng = repo, random.Random(seed)
        cache = os.path.join(work, "manifest_" + repo.replace("/", "__") + ".json")
        if os.path.exists(cache):
            self.dirs = json.load(open(cache))
        else:
            self.dirs = sorted(f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="data")
                               if not f.path.endswith((".md", ".json")))
            if RANK == 0:
                json.dump(self.dirs, open(cache, "w"))
        if exclude:                                    # e.g. drop adult content and code-heavy folders
            self.dirs = [d for d in self.dirs if not re.search(exclude, d.split("/")[-1])]
        self.files = {}
        self.eval_dirs = self.dirs[:eval_dirs]
        self.n_streams = n_streams
        self.streams = []

    def _files(self, d):
        if d not in self.files:
            from huggingface_hub import HfApi
            self.files[d] = sorted(f.path for f in HfApi().list_repo_tree(self.repo, repo_type="dataset", path_in_repo=d)
                                   if f.path.endswith(".zst"))
        return self.files[d]

    def _open(self, path):
        import zstandard as zstd
        from huggingface_hub import HfFileSystem
        f = HfFileSystem().open(f"datasets/{self.repo}/{path}", "rb", block_size=8 << 20)
        return io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f), encoding="utf-8")

    def _new_stream(self):
        for _ in range(20):
            d = self.rng.choice(self.dirs)
            fs = self._files(d)
            if d in self.eval_dirs:
                fs = fs[1:]
            if fs:
                return self._open(self.rng.choice(fs))
        raise RuntimeError(f"no shards found in {self.repo}")

    def __iter__(self):
        while True:
            while len(self.streams) < self.n_streams:
                self.streams.append(self._new_stream())
            i = self.rng.randrange(len(self.streams))
            try:
                line = next(self.streams[i])
                text = json.loads(line).get("text", "")
                if text:
                    yield text
            except StopIteration:
                self.streams.pop(i)
            except Exception as e:                                       # network hiccup: drop this stream
                log(f"[{self.repo}] stream error, reopening: {str(e)[:80]}")
                self.streams.pop(i)

    def eval_docs(self, n):
        out, per = [], max(1, n // max(1, len(self.eval_dirs)))
        for d in self.eval_dirs:
            fs = self._files(d)
            if not fs:
                continue
            got = 0
            for line in self._open(fs[0]):
                t = json.loads(line).get("text", "")
                if t:
                    out.append(t); got += 1
                if got >= per:
                    break
        return out[:n]


class ParquetText:
    """Parquet text corpus (FineWeb-Edu, Sangraha): random files and row groups + a shuffle buffer.
    The first file is held out for evaluation; files are split across GPUs."""

    def __init__(self, repo, path, work, seed, buffer=2000):
        from huggingface_hub import HfApi
        cache = os.path.join(work, "manifest_" + (repo + "_" + path).replace("/", "__") + ".json")
        if os.path.exists(cache):
            files = json.load(open(cache))
        else:
            files = sorted(f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo=path,
                                                                  recursive=True) if f.path.endswith(".parquet"))
            if RANK == 0:
                json.dump(files, open(cache, "w"))
        self.repo, self.eval_file = repo, files[0]
        self.files = files[1:] or files
        if WORLD > 1 and len(self.files) >= WORLD:
            self.files = self.files[RANK::WORLD]
        self.rng, self.buffer = random.Random(seed), buffer

    def _pf(self, f):
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        # buffered, non-prebuffered reads: pages are streamed, so a 1 GB row group (Sangraha) never sits in RAM
        return pq.ParquetFile(HfFileSystem().open(f"datasets/{self.repo}/{f}", "rb", block_size=8 << 20),
                              buffer_size=4 << 20, pre_buffer=False)

    def __iter__(self):
        buf = []
        while True:
            f = self.rng.choice(self.files)
            try:
                pf = self._pf(f)
                groups = list(range(pf.num_row_groups))
                self.rng.shuffle(groups)
                for gi in groups[:8]:                                    # a few row groups, then another file
                    n = pf.metadata.row_group(gi).num_rows
                    big = n > 20000                                      # huge row group: random 8k-doc slice
                    skip = self.rng.randrange(max(1, n // 1000 - 8)) if big else 0
                    for bi, rb in enumerate(pf.iter_batches(batch_size=1000, row_groups=[gi], columns=["text"])):
                        if bi < skip:
                            continue
                        if big and bi >= skip + 8:
                            break
                        for t in rb.column(0).to_pylist():
                            if t:
                                buf.append(t)
                            if len(buf) >= self.buffer:
                                yield buf.pop(self.rng.randrange(len(buf)))
            except Exception as e:
                log(f"[{self.repo}] {f}: {str(e)[:80]}")

    def eval_docs(self, n):
        rb = next(self._pf(self.eval_file).iter_batches(batch_size=max(n, 64), row_groups=[0], columns=["text"]))
        return [x for x in rb.column(0).to_pylist() if x][:n]


class PubMedCentral:
    """common-pile/pubmed: openly licensed PubMed Central Open Access articles (per-article license
    metadata). 17 large .jsonl.gz files are streamed; each time a file is opened a random number of
    articles is skipped, so restarts do not replay the same articles. File 0 is held out for eval."""
    REPO = "common-pile/pubmed"

    def __init__(self, seed, n_streams=3, skip_max=5000):
        from huggingface_hub import HfApi
        files = sorted(f.path for f in HfApi().list_repo_tree(self.REPO, repo_type="dataset", path_in_repo="data")
                       if f.path.endswith(".jsonl.gz"))
        self.eval_file, self.files = files[0], files[1:]
        if WORLD > 1 and len(self.files) >= WORLD:
            self.files = self.files[RANK::WORLD]
        self.rng, self.n_streams, self.skip_max, self.streams = random.Random(seed), n_streams, skip_max, []

    def _open(self, f):
        from huggingface_hub import HfFileSystem
        return gzip.open(HfFileSystem().open(f"datasets/{self.REPO}/{f}", "rb", block_size=8 << 20), "rt", encoding="utf-8")

    def _new_stream(self):
        h = self._open(self.rng.choice(self.files))
        for _ in range(self.rng.randrange(self.skip_max)):
            if not h.readline():
                break
        return h

    def __iter__(self):
        while True:
            while len(self.streams) < self.n_streams:
                self.streams.append(self._new_stream())
            i = self.rng.randrange(len(self.streams))
            try:
                line = self.streams[i].readline()
                if not line:
                    self.streams.pop(i); continue
                t = json.loads(line).get("text", "")
                if t:
                    yield t
            except Exception as e:
                log(f"[pmc] stream error, reopening: {str(e)[:80]}")
                self.streams.pop(i)

    def eval_docs(self, n):
        out = []
        with self._open(self.eval_file) as h:
            for line in h:
                t = json.loads(line).get("text", "")
                if t:
                    out.append(t)
                if len(out) >= n:
                    break
        return out


MIMIC_NOTICE = """
The pretraining mix includes 'mimic' (rntc/mimic-icd-visit: MIMIC-IV discharge notes + ICD-10 codes).
MIMIC-IV-Note is licensed by PhysioNet only to credentialed researchers under a Data Use Agreement that
forbids redistribution; this public Hugging Face copy carries no license. Training on it can put your
lab's PhysioNet access at risk, and a model trained on it normally cannot be released publicly.
  * To proceed knowingly (e.g. your team holds PhysioNet credentials for MIMIC-IV-Note), add --mimic-dua-ack
    (better: point --mimic-repo at a copy obtained through PhysioNet, same columns).
  * To train without it, remove 'mimic=...' from --mix.
"""


class MimicICD:
    """Clinical note + its ICD-10 codes as one pretraining document (medical coding). Train files only;
    the validation file is held out for perplexity."""

    def __init__(self, repo, seed, buffer=500):
        from huggingface_hub import HfApi
        files = sorted(f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="data")
                       if f.path.endswith(".parquet"))
        self.repo = repo
        self.files = [f for f in files if "/train-" in f]
        self.eval_file = next(f for f in files if "/validation-" in f)
        if WORLD > 1 and len(self.files) >= WORLD:
            self.files = self.files[RANK::WORLD]
        self.rng, self.buffer = random.Random(seed), buffer

    @staticmethod
    def doc(row):
        codes = row.get("icd_descriptions") or row.get("icd_code") or []
        if isinstance(codes, str):
            codes = [codes]
        return (row.get("cleaned_text") or "").strip() + "\n\nICD-10 codes:\n" + "\n".join(codes)

    def _pf(self, f):
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        return pq.ParquetFile(HfFileSystem().open(f"datasets/{self.repo}/{f}", "rb", block_size=8 << 20),
                              buffer_size=4 << 20, pre_buffer=False)

    def __iter__(self):
        buf, cols = [], ["cleaned_text", "icd_descriptions"]
        while True:
            f = self.rng.choice(self.files)
            try:
                pf = self._pf(f)
                groups = list(range(pf.num_row_groups))
                self.rng.shuffle(groups)
                for gi in groups[:4]:
                    for row in pf.read_row_group(gi, columns=cols).to_pylist():
                        if row.get("cleaned_text"):
                            buf.append(self.doc(row))
                        if len(buf) >= self.buffer:
                            yield buf.pop(self.rng.randrange(len(buf)))
            except Exception as e:
                log(f"[mimic] {f}: {str(e)[:80]}")

    def eval_docs(self, n):
        rows = self._pf(self.eval_file).read_row_group(0, columns=["cleaned_text", "icd_descriptions"]).to_pylist()
        return [self.doc(r) for r in rows if r.get("cleaned_text")][:n]


def make_source(name, a, seed):
    if name == "mimic":
        return MimicICD(a.mimic_repo, seed)
    if name == "fineweb":
        return ParquetText("HuggingFaceFW/fineweb-edu", "sample/10BT", a.work, seed)
    if name == "sangraha":
        return ParquetText("ai4bharat/sangraha", "verified/hin", a.work, seed)
    if name == "pmc":
        return PubMedCentral(seed)
    if name == "dolma":
        return ShardedJsonlZst("allenai/dolma3_mix-6T", a.work, seed, exclude=a.dolma_exclude)
    if name == "dolmino":
        return ShardedJsonlZst("allenai/dolma3_dolmino_mix-100B-1125", a.work, seed)
    if name == "longmino":
        return ShardedJsonlZst("allenai/dolma3_longmino_mix-100B-1125", a.work, seed)
    raise ValueError(f"unknown source {name}")


def parse_mix(text):
    mix = {k.strip(): float(v) for k, v in (x.split("=") for x in text.split(",") if x.strip())}
    tot = sum(mix.values())
    return {k: v / tot for k, v in mix.items()}


# pretraining mix comes from --mix (FlyMind plan section 5.2, four corpora); later stages are fixed here
MIXES = {"midtrain": {"dolmino": 0.80, "fineweb": 0.10, "sangraha": 0.10},
         "longctx": {"longmino": 0.90, "sangraha": 0.10}}


def text_stream(mix, a, seed):
    srcs = {k: iter(make_source(k, a, seed + i)) for i, k in enumerate(mix)}
    names, w = list(mix), np.array(list(mix.values()), np.float64)
    rng = np.random.default_rng(seed)
    while True:
        k = names[rng.choice(len(names), p=w / w.sum())]
        yield next(srcs[k])


def pack_lm(texts, tok, B, L, doc_batch=64):
    """Continuous next-token batches: ids/targets [B, L], reset [B, L] marks each document's first token."""
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    buf, rst = [], []
    while True:
        docs = [next(texts) for _ in range(doc_batch)]
        for ids in tok(docs, add_special_tokens=False)["input_ids"]:
            buf += ids + [eos]
            rst += [1] + [0] * len(ids)
        while len(buf) >= B * (L + 1):
            x = torch.tensor(buf[:B * (L + 1)]).view(B, L + 1)
            r = torch.tensor(rst[:B * (L + 1)]).view(B, L + 1)
            buf, rst = buf[B * (L + 1):], rst[B * (L + 1):]
            r[:, 0] = 1                                                  # every sequence starts from a fresh brain
            yield x[:, :-1], x[:, 1:], r[:, :-1], torch.ones(B, L)


def chat_tokens(tok, messages, max_len):
    """Qwen chat format; loss only on assistant turns (content + <|im_end|>)."""
    ids, mask = [], []
    for m in messages:
        role, content = m.get("role", "user"), m.get("content") or ""
        head = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False) + tok.encode("<|im_end|>\n", add_special_tokens=False)
        ids += head + body
        mask += [0] * len(head) + ([1] * len(body) if role == "assistant" else [0] * len(body))
    return ids[:max_len + 1], mask[:max_len + 1]


def parquet_rows(repo, seed, buffer):
    """Endless shuffled rows of a Hugging Face parquet dataset, streamed one row group (~2 MB) at a time.
    (datasets' streaming .shuffle() needs >2 GB RAM before the first row.) Files are split across GPUs."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(f for f in fs.find(f"datasets/{repo}") if f.endswith(".parquet"))
    if WORLD > 1 and len(files) >= WORLD:
        files = files[RANK::WORLD]
    rng, buf = random.Random(seed), []
    while True:
        rng.shuffle(files)
        for f in files:
            try:
                pf = pq.ParquetFile(fs.open(f, "rb", block_size=4 << 20))
                groups = list(range(pf.num_row_groups))
                rng.shuffle(groups)
                for gi in groups:
                    for row in pf.read_row_group(gi).to_pylist():
                        buf.append(row)
                        if len(buf) >= buffer:
                            yield buf.pop(rng.randrange(len(buf)))
            except Exception as e:
                log(f"[{repo}] {f.split('/')[-1]}: {str(e)[:80]}")


def pack_sft(tok, B, L, seed, buffer=5000):
    buf, msk, rst = [], [], []
    rows = parquet_rows("allenai/Dolci-Instruct-SFT", seed, buffer)
    while True:
        for ex in rows:
            ids, m = chat_tokens(tok, ex["messages"], L)
            if sum(m) == 0:
                continue
            buf += ids; msk += m; rst += [1] + [0] * (len(ids) - 1)
            while len(buf) >= B * (L + 1):
                n = B * (L + 1)
                x = torch.tensor(buf[:n]).view(B, L + 1)
                mm = torch.tensor(msk[:n]).view(B, L + 1)
                r = torch.tensor(rst[:n]).view(B, L + 1)
                buf, msk, rst = buf[n:], msk[n:], rst[n:]
                r[:, 0] = 1
                yield x[:, :-1], x[:, 1:], r[:, :-1], mm[:, 1:].float()


def prefetch(gen, size=4):
    q = queue.Queue(size)

    def work():
        try:
            for item in gen:
                q.put(item)
        except Exception as e:
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if isinstance(item, Exception):
            raise item
        yield item


# ============================================================================ training
def needs_graph(a):
    return a.arch in ("colony", "moe", "flyformer", "flymind5", "flyslice") or (a.arch == "hybrid" and a.hy_graph != "plain")


def build(a, dev):
    tok = load_tokenizer()
    g = load_graph(a) if needs_graph(a) else None
    model = globals()[ARCHS[a.arch]](g, a, len(tok))
    if a.emb_init == "qwen" and not a.init_from:
        init_embedding_from_qwen(model.emb, a)
    return tok, g, model.to(dev)


def init_embedding_from_qwen(emb, a):
    """Optional head start: Qwen's input embeddings, PCA to d_emb dims and whitened."""
    V, d = emb.num_embeddings, emb.embedding_dim
    path = os.path.join(a.work, f"qwen_emb_pca{d}.npy")
    if not os.path.exists(path) and RANK == 0:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        try:
            idx = json.load(open(hf_hub_download(TOKENIZER, "model.safetensors.index.json")))
            shard = idx["weight_map"]["model.embed_tokens.weight"]
        except Exception:
            shard = "model.safetensors"
        with safe_open(hf_hub_download(TOKENIZER, shard), framework="pt") as f:
            E = f.get_tensor("model.embed_tokens.weight")[:V].float().to(device())
        E = E - E.mean(0, keepdim=True)
        _, _, Vt = torch.pca_lowrank(E, q=d, center=False, niter=6)
        Z = E @ Vt[:, :d]
        np.save(path, (Z / Z.std(0, keepdim=True)).cpu().numpy().astype(np.float32))
    if WORLD > 1:
        torch.distributed.barrier()
    with torch.no_grad():
        emb.weight.copy_(torch.from_numpy(np.load(path)))
    log("word embeddings initialised from Qwen (PCA, whitened)")


def stage_dir(a, stage):
    d = os.path.join(a.out, stage)
    os.makedirs(d, exist_ok=True)
    return d


def save(path, model, opt, step, a, extra=None):
    if RANK != 0:
        return
    m = model.module if hasattr(model, "module") else model
    obj = {"model": m.state_dict(), "cfg": m.cfg, "step": step, "args": vars(a)}
    if opt is not None:
        obj["opt"] = opt.state_dict()
    if extra:
        obj.update(extra)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_weights(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    (model.module if hasattr(model, "module") else model).load_state_dict(ck["model"])
    return ck


STAGE_DEFAULTS = {  # tokens, lr, seq_len, batch per GPU
    "pretrain": dict(tokens="pretrain_tokens", lr=1e-3, L="seq_len", B="batch"),
    "midtrain": dict(tokens="midtrain_tokens", lr=3e-4, L="seq_len", B="batch"),
    "longctx": dict(tokens="long_tokens", lr=1e-4, L="long_seq_len", B="long_batch"),
    "sft": dict(tokens="sft_tokens", lr=1e-4, L="sft_seq_len", B="batch"),
}
PREV = {"pretrain": None, "midtrain": "pretrain", "longctx": "midtrain", "sft": "longctx"}


def previous_final(a, stage):
    p = PREV[stage]
    while p:
        f = os.path.join(a.out, p, "final.pt")
        if os.path.exists(f):
            return f
        p = PREV[p]
    return None


def setup_dist():
    if WORLD > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=timedelta(hours=24))
        if torch.cuda.is_available():
            torch.cuda.set_device(LOCAL)


def cmd_train(a, stage):
    setup_dist()
    dev = device()
    sd = stage_dir(a, stage)
    final = os.path.join(sd, "final.pt")
    if os.path.exists(final):
        log(f"{stage}: final.pt exists, skipping"); return
    if stage == "pretrain" and "mimic" in parse_mix(a.mix) and not a.mimic_dua_ack:
        raise SystemExit(MIMIC_NOTICE)
    if a.amp == "bf16":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)                                            # identical initial weights on every GPU
    a.init_from = a.init_from or previous_final(a, stage)
    tok, g, model = build(a, dev)
    if a.init_from:
        load_weights(model, a.init_from)
        log(f"{stage}: initialised from {a.init_from}")
    if getattr(a, "compile", 0) and hasattr(model, "blocks"):
        import torch._dynamo as _dyn                                    # one graph per block instance (shared code object)
        _dyn.config.cache_size_limit = max(_dyn.config.cache_size_limit, 64)
        if hasattr(_dyn.config, "recompile_limit"):
            _dyn.config.recompile_limit = max(_dyn.config.recompile_limit, 64)
        if hasattr(_dyn.config, "accumulated_recompile_limit"):
            _dyn.config.accumulated_recompile_limit = max(_dyn.config.accumulated_recompile_limit, 512)
        def _fast(m_, T_):                                               # compiled only for full-length training batches;
            eager, comp = m_.forward, torch.compile(m_.forward, dynamic=False)   # probes/eval (any length) stay eager
            return lambda x, pos, mask: comp(x, pos, mask) if x.shape[2] == T_ else eager(x, pos, mask)
        for m_ in list(model.blocks) + list(getattr(model, "cx", {}).values()) + list(getattr(model, "mb", {}).values()):
            m_.forward = _fast(m_, int(getattr(a, STAGE_DEFAULTS[stage]["L"])))
        log(f"{stage}: torch.compile on {len(model.blocks)} blocks")
    spec = STAGE_DEFAULTS[stage]
    total_tokens = getattr(a, spec["tokens"])
    if total_tokens <= 0:
        log(f"{stage}: 0 tokens requested, skipping"); return
    L, B = getattr(a, spec["L"]), getattr(a, spec["B"])
    lr = a.lr or spec["lr"]
    steps = max(1, int(total_tokens // (B * L * WORLD * a.accum)))
    decay, no_decay = [], []
    for nme, p in model.named_parameters():
        (decay if p.dim() >= 2 and not nme.startswith(("emb", "cross_raw", "Mproj", "Xproj", "Wm", "code_", "ret_")) else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), eps=1e-8)
    warm = max(1, int(a.warmup * steps)) if stage == "pretrain" else max(1, int(0.01 * steps))
    final_frac = 0.1 if stage == "pretrain" else 0.0                     # mid/post-training anneal to zero (OLMo)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (
        final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    step0 = 0
    latest = os.path.join(sd, "latest.pt")
    if os.path.exists(latest):
        ck = load_weights(model, latest)
        opt.load_state_dict(ck["opt"]); step0 = ck["step"]
        for _ in range(step0):
            sched.step()
        log(f"{stage}: resumed at step {step0}")
    n_all = sum(p.numel() for p in model.parameters())
    log(f"{stage}: {n_all:,} parameters, {steps:,} steps x {B} x {L} tokens x {WORLD} GPUs x accum {a.accum} "
        f"= {steps * B * L * WORLD * a.accum / 1e9:.2f}B tokens, lr {lr}")
    if WORLD > 1:                                                        # belt and braces: start from rank 0's weights
        for p in model.parameters():
            torch.distributed.broadcast(p.data, 0)
    seed = a.seed * 1000 + RANK + step0
    if stage == "sft":
        batches = prefetch(pack_sft(tok, B, L, seed, a.shuffle_buffer))
    else:
        mix = parse_mix(a.mix) if stage == "pretrain" else MIXES[stage]
        log(f"{stage} data mix: " + ", ".join(f"{k} {v:.1%}" for k, v in mix.items()))
        batches = prefetch(pack_lm(text_stream(mix, a, seed), tok, B, L))
    t0, tok_seen = time.time(), 0
    tps = B * L * WORLD * a.accum                                        # processed tokens per optimizer step
    milestones = sorted(float(x) for x in a.milestones.split(",") if x.strip()) if stage == "pretrain" else []
    if stage == "pretrain" and step0 == 0 and a.probe == "inline":
        probe_at(model, tok, a, dev, 0)                                  # random init: the "distil from scratch" baseline
    teacher = Teacher(a.distill_teacher, tok, dev) if a.distill_teacher and stage == "pretrain" else None
    kd = None
    model.train()
    for step in range(step0, steps):
        for micro_i in range(a.accum):
            x, y, r, m = (t.to(dev) for t in next(batches))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp == "bf16"):
                feats, _, lb = model.run(x, r)
                ff = feats.transpose(0, 1)
                nll = model.token_nll(ff, y, m)
                if teacher is not None:
                    kd = model.token_kd(ff, teacher.logits(x, r), m, a.distill_temp)
            n_tok = m.sum().clamp_min(1)
            task = nll / n_tok if kd is None else (1 - a.distill_alpha) * nll / n_tok + a.distill_alpha * kd / n_tok
            loss = (task + a.lb_coef * lb) / a.accum
            loss.backward()
            tok_seen += int(n_tok)
        if WORLD > 1:                                                    # manual all-reduce (model.run is a custom entry)
            for p in model.parameters():
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad); p.grad /= WORLD
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        done = (step + 1) * tps
        for mt in milestones:                                            # 100M / 1B / 3B processed-token checkpoints
            mpath = os.path.join(sd, f"milestone_{tok_tag(mt)}.pt")
            if not os.path.exists(mpath) and (done >= mt or (step == steps - 1 and mt <= total_tokens)):
                save(mpath, model, None, step + 1, a, {"tokens": done})
                log(f"{stage}: milestone {tok_tag(mt)} tokens -> {mpath}")
                if a.probe == "inline":
                    probe_at(model, tok, a, dev, mt)
                model.train()
        if (step + 1) % a.log_every == 0 or step == step0:
            el = time.time() - t0
            lv = (nll / n_tok).item()
            log(f"{stage} step {step + 1}/{steps} loss {lv:.4f} ppl {math.exp(min(20, lv)):.1f} "
                + (f"kd {(kd / n_tok).item():.4f} " if kd is not None else "") +
                f"lb {lb.item():.3f} gnorm {float(gn):.2f} lr {sched.get_last_lr()[0]:.2e} "
                f"{tok_seen * WORLD / max(el, 1e-9):,.0f} tok/s  ETA {(steps - step - 1) * el / max(1, step + 1 - step0) / 3600:.1f} h")
        if (step + 1) % a.save_every == 0:
            save(latest, model, opt, step + 1, a)                        # weights + optimizer: for resuming
        if a.snapshot_every and (step + 1) % a.snapshot_every == 0:
            save(os.path.join(sd, f"step_{step + 1:09d}.pt"), model, None, step + 1, a)   # permanent milestone
            snaps = sorted(f for f in os.listdir(sd) if f.startswith("step_"))
            for f in snaps[:-a.keep_snapshots] if a.keep_snapshots and RANK == 0 else []:
                os.remove(os.path.join(sd, f))
        if a.eval_every and (step + 1) % a.eval_every == 0 and RANK == 0:
            evaluate_ppl(model, tok, a, dev, quick=True)
            model.train()
    save(final, model, None, steps, a)
    if RANK == 0:                                                        # for cross-architecture comparison
        el = time.time() - t0
        json.dump({"stage": stage, "arch": a.arch, "neuron": getattr(a, "neuron", None) if a.arch == "colony" else None,
                   "brains": a.brains if a.arch in ("colony", "moe", "flyformer") else (a.f5_brains if a.arch == "flymind5" else 0),
                   "layers": a.layers if a.arch in ("moe", "flyformer", "flymind5", "flyslice", "hybrid") else 0,
                   "preset": a.preset, "params": n_all, "steps": steps - step0,
                   "tokens": (steps - step0) * tps, "seconds": el, "tokens_per_s": (steps - step0) * tps / max(el, 1e-9),
                   "distill_teacher": a.distill_teacher if teacher is not None else None,
                   "distill_alpha": a.distill_alpha if teacher is not None else 0.0, "distill_temp": a.distill_temp,
                   "gpus": WORLD, "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0},
                  open(os.path.join(sd, "train_stats.json"), "w"), indent=2)
    if os.path.exists(latest) and RANK == 0:
        os.remove(latest)
    log(f"{stage}: done -> {final}")


# ============================================================================ fixed Hindi-QA teachability probe
# FlyMind plan section 6: at every checkpoint, clone it and run the SAME small fixed Hindi-QA training probe,
# never re-tuned. Train: chaii Hindi (746 native Hindi Wikipedia QA pairs). Test: 300 fixed XQuAD-hi questions.
# The token-0 probe (untrained model) is the "distil from random init" baseline; later probes measure how much
# pretraining makes the model more teachable.
PUNCT = set(string.punctuation) | set("।॥‘’“”–—")


def tok_tag(n):
    n = float(n)
    return "0" if n == 0 else (f"{n / 1e9:g}B" if n >= 1e9 else f"{n / 1e6:g}M")


def norm_answer(s):
    s = unicodedata.normalize("NFC", s).lower()
    return " ".join("".join(ch for ch in s if ch not in PUNCT).split())


def answer_f1(pred, gold):
    p, g = norm_answer(pred).split(), norm_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def probe_prompt(tok, q, ctx, budget):
    head = f"<|im_start|>user\nप्रश्न: {q}\n\nसंदर्भ:\n"
    tail = "<|im_end|>\n<|im_start|>assistant\n"
    h, c, t = (tok.encode(x, add_special_tokens=False) for x in (head, ctx, tail))
    c = c[:max(0, budget - len(h) - len(t))]
    return h + c + t, tok.decode(c)


def probe_data(tok, a):
    """Fixed probe data, built once and cached (identical for every checkpoint)."""
    path = os.path.join(a.work, f"probe_data_n{a.probe_eval}_p{a.probe_max_prompt}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from huggingface_hub import HfFileSystem, hf_hub_download
    import pyarrow.parquet as pq
    end = tok.encode("<|im_end|>", add_special_tokens=False)
    rng = random.Random(0)
    raw = open(hf_hub_download("nirantk/chaii-hindi-and-tamil-question-answering", "train.json",
                               repo_type="dataset"), encoding="utf-8").read().strip()
    rows = json.loads(raw) if raw.startswith("[") else [json.loads(x) for x in raw.splitlines() if x.strip()]
    train = []
    for r in sorted((r for r in rows if r.get("language") == "hindi"), key=lambda r: r["id"]):
        st = int(r["answer_start"])
        lo = max(0, st - rng.randint(50, 500))                           # window around the answer, random offset
        ids, ctx = probe_prompt(tok, r["question"], r["context"][lo:lo + 900], a.probe_max_prompt)
        if r["answer_text"] in ctx:
            train.append({"prompt": ids, "answer": tok.encode(r["answer_text"], add_special_tokens=False) + end})
    t = pq.read_table(HfFileSystem().open("datasets/google/xquad/xquad.hi/validation-00000-of-00001.parquet", "rb"))
    xs = sorted(t.to_pylist(), key=lambda r: r["id"])
    rng.shuffle(xs)
    test = []
    for r in xs[:a.probe_eval]:
        ans = r["answers"] if isinstance(r["answers"], dict) else eval(r["answers"])
        ids, _ = probe_prompt(tok, r["question"], r["context"], a.probe_max_prompt)
        test.append({"prompt": ids, "golds": list(ans["text"]),
                     "answer": tok.encode(ans["text"][0], add_special_tokens=False) + end})
    d = {"train": train, "test": test}
    json.dump(d, open(path, "w"))
    log(f"probe data: {len(train)} chaii-hi training pairs, {len(test)} XQuAD-hi test questions (fixed)")
    return d


def answer_nll(model, exs, dev):
    """Teacher-forced answer-token NLL sum and count for a batch of {prompt, answer}."""
    seqs = [e["prompt"] + e["answer"] for e in exs]
    Lm = max(len(q) for q in seqs) - 1
    x = torch.zeros(len(seqs), Lm, dtype=torch.long); y = torch.zeros_like(x); m = torch.zeros(len(seqs), Lm)
    for b, (q, e) in enumerate(zip(seqs, exs)):
        n = len(q) - 1
        x[b, :n] = torch.tensor(q[:-1]); y[b, :n] = torch.tensor(q[1:])
        m[b, len(e["prompt"]) - 1:n] = 1                                 # only answer tokens count
    r = torch.zeros_like(x); r[:, 0] = 1
    feats, _, _ = model.run(x.to(dev), r.to(dev))
    return model.token_nll(feats.transpose(0, 1), y.to(dev), m.to(dev)), m.sum()


@torch.no_grad()
def greedy_answers(model, tok, prompts, dev, max_new=24):
    """Batched greedy decoding; left padding + a state reset at each prompt's first token."""
    stops = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    Lp = max(len(p) for p in prompts)
    x = torch.zeros(len(prompts), Lp, dtype=torch.long); r = torch.zeros_like(x)
    for b, p in enumerate(prompts):
        x[b, Lp - len(p):] = torch.tensor(p); r[b, 0] = 1; r[b, Lp - len(p)] = 1
    feats, st, _ = model.run(x.to(dev), r.to(dev))
    f, outs, done = feats[-1], [[] for _ in prompts], [False] * len(prompts)
    for _ in range(max_new):
        nxt = model.logits(f).argmax(-1)
        for b, t in enumerate(nxt.tolist()):
            if not done[b]:
                if t in stops:
                    done[b] = True
                else:
                    outs[b].append(t)
        if all(done):
            break
        feats, st, _ = model.run(nxt[:, None], torch.zeros(len(prompts), 1, dtype=torch.long, device=dev), st)
        f = feats[-1]
    return [tok.decode(o) for o in outs]


def run_probe(model, tok, a, dev, tokens):
    """Train the given model in place with the fixed probe recipe, then score it on the fixed test set."""
    d = probe_data(tok, a)
    train, test = d["train"], d["test"]
    rng = random.Random(a.probe_seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.probe_lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    t0 = time.time()
    for step in range(a.probe_steps):
        for g_ in opt.param_groups:
            g_["lr"] = a.probe_lr * min(1.0, (step + 1) / 10)
        batch = [train[order[(step * a.probe_batch + j) % len(order)]] for j in range(a.probe_batch)]
        nll, n = answer_nll(model, batch, dev)
        (nll / n.clamp_min(1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    del opt
    model.eval()
    tot, cnt, em, f1, samples = 0.0, 0.0, 0.0, 0.0, []
    with torch.no_grad():
        for i in range(0, len(test), a.probe_batch * 2):
            chunk = test[i:i + a.probe_batch * 2]
            nll, n = answer_nll(model, chunk, dev)
            tot += float(nll); cnt += float(n)
            for e, pred in zip(chunk, greedy_answers(model, tok, [e["prompt"] for e in chunk], dev)):
                em += max(float(norm_answer(pred) == norm_answer(g)) for g in e["golds"])
                f1 += max(answer_f1(pred, g) for g in e["golds"])
                if len(samples) < 8:
                    samples.append({"pred": pred, "gold": e["golds"][0]})
    n_t = len(test)
    return {"tag": tok_tag(tokens), "tokens": tokens, "em": 100 * em / n_t, "f1": 100 * f1 / n_t,
            "answer_nll": tot / max(cnt, 1), "answer_ppl": math.exp(min(30, tot / max(cnt, 1))),
            "probe_steps": a.probe_steps, "probe_batch": a.probe_batch, "probe_lr": a.probe_lr,
            "n_test": n_t, "minutes": (time.time() - t0) / 60, "samples": samples}


def write_probe_curve(a):
    pdir = os.path.join(a.out, "probe")
    rows = sorted((json.load(open(os.path.join(pdir, f))) for f in os.listdir(pdir) if f.startswith("probe_")),
                  key=lambda r: r["tokens"])
    lines = ["Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)",
             "", "| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |", "|---|---|---|---|---|"]
    lines += [f"| {r['tag']}{' (random init)' if r['tokens'] == 0 else ''} | {r['em']:.1f} | {r['f1']:.1f} | "
              f"{r['answer_nll']:.3f} | {r['answer_ppl']:.1f} |" for r in rows]
    open(os.path.join(pdir, "curve.md"), "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(pdir, "curve.json"), "w"), indent=2, ensure_ascii=False)
    log("\n" + "\n".join(lines))


def probe_at(model, tok, a, dev, tokens):
    """Probe a COPY of the current weights: the model is restored afterwards, so pretraining is unaffected."""
    pdir = os.path.join(a.out, "probe")
    os.makedirs(pdir, exist_ok=True)
    path = os.path.join(pdir, f"probe_{tok_tag(tokens)}.json")
    if RANK == 0 and not os.path.exists(path):
        log(f"probe at {tok_tag(tokens)} tokens: {a.probe_steps} steps x {a.probe_batch}, lr {a.probe_lr}")
        backup = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        res = run_probe(model, tok, a, dev, tokens)
        model.load_state_dict(backup)
        del backup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        json.dump(res, open(path, "w"), indent=2, ensure_ascii=False)
        log(f"probe {res['tag']}: EM {res['em']:.1f}  F1 {res['f1']:.1f}  answer-NLL {res['answer_nll']:.3f} "
            f"({res['minutes']:.0f} min)")
        write_probe_curve(a)
    if WORLD > 1:
        torch.distributed.barrier()


def cmd_probe(a):
    """Probe random init + every saved pretraining milestone that has no probe result yet."""
    dev = device()
    torch.manual_seed(a.seed)                                            # same random init as pretraining
    tok, g, model = build(a, dev)
    probe_at(model, tok, a, dev, 0)
    sd = os.path.join(a.out, "pretrain")
    files = sorted((f for f in os.listdir(sd) if f.startswith("milestone_")) if os.path.isdir(sd) else [],
                   key=lambda f: torch.load(os.path.join(sd, f), map_location="cpu", weights_only=False).get("tokens", 0))
    for f in files:
        ck = load_weights(model, os.path.join(sd, f))
        probe_at(model, tok, a, dev, ck.get("tokens", 0))


# ============================================================================ evaluation and generation
@torch.no_grad()
def evaluate_ppl(model, tok, a, dev, quick=False):
    """Held-out perplexity per source (files never used for training)."""
    model.eval()
    cache = os.path.join(a.work, "eval_docs.json")
    if os.path.exists(cache):
        docs = json.load(open(cache))
    else:
        docs = {}
        for k in ("fineweb", "dolma", "pmc", "sangraha") + (("mimic",) if "mimic" in parse_mix(a.mix) and a.mimic_dua_ack else ()):
            try:
                docs[k] = make_source(k, a, 0).eval_docs(a.eval_docs)
            except Exception as e:
                log(f"eval source {k} unavailable: {e}")
        json.dump(docs, open(cache, "w"))
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    res, bpb = {}, {}
    for k, ds in docs.items():
        ds = ds[: max(4, len(ds) // 4)] if quick else ds
        nll, n, nb = 0.0, 0, 0
        for i in range(0, len(ds), a.batch):
            enc = [ids[: a.seq_len] + [eos] for ids in tok(ds[i:i + a.batch], add_special_tokens=False)["input_ids"]]
            nb += sum(len(tok.decode(e[1:-1]).encode("utf-8")) + 1 for e in enc)   # bytes of predicted text (+1 eos)
            Lm = max(len(e) for e in enc) - 1
            x = torch.zeros(len(enc), Lm, dtype=torch.long); y = torch.zeros_like(x); m = torch.zeros(len(enc), Lm)
            for b, e in enumerate(enc):
                x[b, :len(e) - 1] = torch.tensor(e[:-1]); y[b, :len(e) - 1] = torch.tensor(e[1:]); m[b, :len(e) - 1] = 1
            r = torch.zeros_like(x); r[:, 0] = 1
            feats, _, _ = model.run(x.to(dev), r.to(dev))
            nll += float(model.token_nll(feats.transpose(0, 1), y.to(dev), m.to(dev))); n += int(m.sum())
        res[k] = math.exp(nll / max(n, 1))
        bpb[k] = nll / max(nb, 1) / math.log(2)
    log("held-out perplexity: " + "  ".join(f"{k} {v:.2f}" for k, v in res.items()))
    log("held-out bits/byte: " + "  ".join(f"{k} {v:.4f}" for k, v in bpb.items()))
    if RANK == 0 and not quick:
        json.dump(bpb, open(os.path.join(a.out, "bpb.json"), "w"), indent=1)
    return res


@torch.no_grad()
def recall_eval(model, vocab, dev, pairs=64, batch=16, batches=8, seed=0):
    """In-context associative recall, no training: `pairs` random (key, value) token pairs, then every key once more
    in a new order, each followed by its value. Scored where the model must give the value of a repeated key.
    -> share of values ranked first, mean negative log-likelihood of the value (nats)."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    hit, nll, n = 0, 0.0, 0
    for _ in range(batches):
        toks = torch.stack([torch.randperm(vocab, generator=gen)[: 2 * pairs] for _ in range(batch)])
        keys, vals = toks[:, :pairs], toks[:, pairs:]
        order = torch.stack([torch.randperm(pairs, generator=gen) for _ in range(batch)])
        first = torch.stack([keys, vals], -1).reshape(batch, -1)
        again = torch.stack([keys.gather(1, order), vals.gather(1, order)], -1).reshape(batch, -1)
        ids = torch.cat([first, again], 1).to(dev)
        reset = torch.zeros_like(ids); reset[:, 0] = 1
        feats, _, _ = model.run(ids, reset)
        at = feats.transpose(0, 1)[:, 2 * pairs::2]                    # positions of the repeated keys
        lp = F.log_softmax(model.logits(at).float(), -1)
        y = vals.gather(1, order).to(dev)
        hit += int((lp.argmax(-1) == y).sum()); nll -= float(lp.gather(-1, y[..., None]).sum()); n += y.numel()
    return {"pairs": pairs, "accuracy": hit / n, "value_nll": nll / n, "chance_nll": math.log(vocab)}


@torch.no_grad()
def generate(model, tok, prompt, dev, max_new=100, temperature=0.8, top_p=0.95, chat=False):
    model.eval()
    if chat:
        prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], device=dev)
    r = torch.zeros_like(x); r[0, 0] = 1
    feats, state, _ = model.run(x, r)
    out, f = [], feats[-1]
    stops = {tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    for _ in range(max_new):
        logits = model.logits(f)[0] / max(temperature, 1e-5)
        p = torch.softmax(logits, -1)
        sp, si = p.sort(descending=True)
        keep = sp.cumsum(0) - sp < top_p
        nxt = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1)])
        if nxt in stops:
            break
        out.append(nxt)
        feats, state, _ = model.run(torch.tensor([[nxt]], device=dev), torch.zeros(1, 1, dtype=torch.long, device=dev), state)
        f = feats[-1]
    return tok.decode(out)


def latest_model(a):
    for st in ("sft", "longctx", "midtrain", "pretrain"):
        p = os.path.join(a.out, st, "final.pt")
        if os.path.exists(p):
            return st, p
    for st in ("pretrain", "midtrain", "longctx", "sft"):
        p = os.path.join(a.out, st, "latest.pt")
        if os.path.exists(p):
            return st + " (in progress)", p
    return None, None


def cmd_eval(a):
    dev = device()
    st, path = latest_model(a)
    tok, g, model = build(a, dev)
    if path:
        load_weights(model, path)
    log(f"evaluating {st or 'untrained model'}: {path}")
    res = evaluate_ppl(model, tok, a, dev)
    samples = {}
    for p in ["The history of India", "भारत की राजधानी", "Symptoms of iron-deficiency anaemia include",
              "प्रकाश संश्लेषण को सरल शब्दों में समझाइए।"]:
        samples[p] = generate(model, tok, p, dev, max_new=60, chat=st == "sft")
        log(f"--- {p!r}\n{samples[p]}")
    recall = None
    if a.recall_pairs > 0:
        with torch.no_grad():
            recall = recall_eval(model, len(tok), dev, pairs=a.recall_pairs)
        log(f"in-context recall ({a.recall_pairs} pairs): accuracy {recall['accuracy']:.4f}, "
            f"value nll {recall['value_nll']:.3f} (chance {recall['chance_nll']:.3f})")
    json.dump({"stage": st, "checkpoint": path, "perplexity": res, "recall": recall,
               "graph": getattr(model, "pg_info", None), "samples": samples},
              open(os.path.join(a.out, "eval.json"), "w"), indent=2, ensure_ascii=False)
    log(f"wrote {os.path.join(a.out, 'eval.json')}")


def cmd_generate(a):
    dev = device()
    st, path = latest_model(a)
    tok, g, model = build(a, dev)
    if path:
        load_weights(model, path)
    print(generate(model, tok, a.prompt, dev, max_new=a.max_new, chat=st == "sft"))


def cmd_params(a):
    """Exact parameter count of any preset, built on the meta device (no memory is allocated)."""
    tok = load_tokenizer()
    g = load_graph(a) if needs_graph(a) else None
    with torch.device("meta"):
        m = globals()[ARCHS[a.arch]](g, a, len(tok))
    groups = collections.OrderedDict()
    for nme, p in m.named_parameters():
        parts = nme.split(".")
        key = parts[0] + ("[*]" if len(parts) > 1 and parts[1].isdigit() else "")
        groups[key] = groups.get(key, 0) + p.numel()
    desc = (f"{a.brains} male brain(s) x 166,700 neurons, neuron = {a.neuron}, cross-links = {getattr(m, 'cross_mode', '-')}"
            if a.arch == "colony" else
            f"fly-brain MoE: {a.layers} layers x {a.brains} expert male brain(s) (ff neurons), top-{min(a.top_k, a.brains)}"
            if a.arch == "moe" else
            f"FlyFormer: {a.brains} brain(s) x {a.pops} populations x {a.pop_dim} dims, {a.layers} synaptic hops"
            if a.arch == "flyformer" else
            f"FlyMind-5: {a.f5_brains} brains over {a.pops} populations x {a.pop_dim} dims, {a.layers} layers, "
            f"window {a.f5_window}, HPA {'on' if a.f5_hpa else 'off'}, partition {a.f5_partition}, prior {a.f5_prior}"
            if a.arch == "flymind5" else f"control baseline: {a.arch}")
    print(f"\npreset {a.preset}: {desc}")
    for k, v in groups.items():
        print(f"  {k:40s} {v:>16,}")
    tot = sum(groups.values())
    if a.arch == "moe":
        core = sum(p.numel() for nme, p in m.named_parameters() if nme.split(".")[-1] in ("w_raw", "theta", "write", "read_gain"))
        print(f"  {'= BRAIN CORE (expert brains: synapses, neurons, read/write)':40s} {core:>16,}")
    if a.arch == "colony":
        core = sum(v for k, v in groups.items() if k.startswith(BRAIN_PARAM_PREFIXES))
        print(f"  {'= BRAIN CORE (synapses, neurons, links, read/write)':40s} {core:>16,}")
    if a.arch in ("flyformer", "flymind5", "flyslice", "hybrid"):
        print(f"  population graph: {m.pg_info}")
    print(f"  {'= TOTAL':40s} {tot:>16,}")
    print(f"  {'= without word embeddings / output bias':40s} {tot - m.emb.weight.numel() - m.out_bias.numel():>16,}")


# ============================================================================ cli
def colony_preset(neuron, K, scale):
    """One preset per (neuron type, number of brains, run length)."""
    short = scale == "s"
    p = dict(arch="colony", neuron=neuron, brains=K, min_syn=5, input_attn=1, colony_attn=1, mod_dim=64, edge_rank=8,
             gate_init=0.9, cross_links={1: "none", 10: "all", 50: "ring"}[K], conn_steps=3,
             micro_steps=4 if neuron == "spiking" else 2, tbptt=16 if neuron == "spiking" else 0,
             qk_rank=0 if neuron in ("spiking", "ff", "attnff") or (not short and K == 50) else 4)
    if short:      # one H100; budget shrinks with brain count so every run fits the month (see FlyMind_Plan.docx)
        tokens, ms = {1: (5.0e7, "1e6,1e7,5e7"), 10: (1.0e7, "1e6,1e7"), 50: (1.0e6, "1e6")}[K]   # 1M = common point
        p.update(d_emb=512, neuron_dim=4, mem_heads=8, mem_dim=64, stream_blocks=0, seq_len=512,
                 batch=4 if (neuron in FF_LIKE or K == 50) else 8, pretrain_tokens=tokens, milestones=ms,
                 midtrain_tokens=0, sft_tokens=0)
    elif scale == "l":   # multi-GPU full pipeline
        p.update(d_emb=1024, neuron_dim=8, mem_heads=16, mem_dim=128, stream_blocks=1, mlp_mult=4.0,
                 batch=4 if (neuron in FF_LIKE or K == 50) else 8, pretrain_tokens=3.0e9, milestones="1e8,1e9,3e9",
                 midtrain_tokens=1.0e8, sft_tokens=1.0e8)
    else:                # "xl": the original large colonies (50 brains ~1.5B parameters), multi-GPU
        p.update(d_emb=2048, neuron_dim=8, mem_heads=16, mem_dim=128, stream_blocks=5 if K == 50 else 1, mlp_mult=4.0,
                 cross_links="all", qk_rank=4 if neuron in ("state", "attn") else 0,
                 batch=4 if K == 50 else 8, pretrain_tokens=3.0e9, milestones="1e8,1e9,3e9",
                 midtrain_tokens=1.0e8, sft_tokens=1.0e8)
    return p


PRESETS = {f"{sc}-{nt}-{K}": colony_preset(nt, K, sc) for sc in ("s", "l") for nt in NEURONS for K in (1, 10, 50)}
PRESETS.update({f"xl-{nt}-{K}": colony_preset(nt, K, "xl") for nt in NEURONS for K in (10, 50)})


def moe_preset(E, scale):
    """Fly-brain MoE: compute per token depends on layers x top-2, not on the number of experts."""
    p = dict(arch="moe", brains=E, top_k=2, conn_steps=3, colony_attn=1, min_syn=5)
    if scale == "s":     # one H100; MoE is cheap enough for 50M tokens at every expert count
        p.update(layers=2, d_emb=512, batch=4, seq_len=512, pretrain_tokens=5.0e7, milestones="1e6,1e7,5e7",
                 midtrain_tokens=0, sft_tokens=0)
    else:
        p.update(layers=4, d_emb=1024 if scale == "l" else 2048, batch=4, pretrain_tokens=3.0e9,
                 milestones="1e8,1e9,3e9", midtrain_tokens=1.0e8, sft_tokens=1.0e8)
    return p


PRESETS.update({f"{sc}-moe-{E}": moe_preset(E, sc) for sc in ("s", "l") for E in (1, 10, 50)})
PRESETS.update({f"xl-moe-{E}": moe_preset(E, "xl") for E in (10, 50)})
PRESETS.update({   # non-fly control baselines (FlyMind plan requires Transformer and GRU controls)
    "s-transformer": dict(arch="transformer", layers=16, d_emb=512, mlp_mult=4.0, batch=8, pretrain_tokens=5.0e7,
                          milestones="1e7,5e7", midtrain_tokens=0, sft_tokens=0),
    "s-gru": dict(arch="gru", gru_hidden=4096, layers=1, d_emb=512, mlp_mult=4.0, batch=8, pretrain_tokens=5.0e7,
                  milestones="1e7,5e7", midtrain_tokens=0, sft_tokens=0),
    "l-transformer": dict(arch="transformer", layers=16, d_emb=1024, mlp_mult=4.0, batch=8, pretrain_tokens=3.0e9,
                          milestones="1e8,1e9,3e9", midtrain_tokens=1.0e8, sft_tokens=1.0e8),
    "l-gru": dict(arch="gru", gru_hidden=8192, layers=2, d_emb=1024, mlp_mult=4.0, batch=8, pretrain_tokens=3.0e9,
                  milestones="1e8,1e9,3e9", midtrain_tokens=1.0e8, sft_tokens=1.0e8),
    "s-flyformer-1": dict(arch="flyformer", brains=1, pops=64, pop_dim=48, layers=9, top_k=2, min_syn=5, batch=4,
                          seq_len=512, pretrain_tokens=5.0e7, milestones="1e6,1e7,5e7", midtrain_tokens=0, sft_tokens=0),
    "s-flyformer-2": dict(arch="flyformer", brains=2, pops=32, pop_dim=48, layers=9, top_k=2, min_syn=5, batch=4,
                          seq_len=512, pretrain_tokens=5.0e7, milestones="1e6,1e7,5e7", midtrain_tokens=0, sft_tokens=0),
    # parameter-matched to FlyFormer-FF (47.2M with the 49k tokenizer) and transformer-5L (46.2M): summaries are 64
    # wide and the population MLP is 2.5x instead of 4x to pay for the router
    # 5 layers like the matched transformer-5L (46.2M). The masks hold 3.5M of the stored state weights at zero, so
    # the MLP is 3.5x instead of 4x: 45.9M weights that can change, 49.5M stored. --mlp-mult 2.65 matches the stored count.
    "s-flyslice": dict(arch="flyslice", pops=64, layers=5, d_emb=512, mlp_mult=3.5, min_syn=5, batch=4, seq_len=512,
                       pretrain_tokens=5.0e7, milestones="1e6,1e7,5e7", midtrain_tokens=0, sft_tokens=0),
    "s-flymind5": dict(arch="flymind5", pops=64, pop_dim=48, layers=9, min_syn=5, batch=4, seq_len=512, lb_coef=1.0,
                       pop_mlp=2.5, f5_sum_dim=64, pretrain_tokens=5.0e7, milestones="1e6,1e7,5e7", midtrain_tokens=0, sft_tokens=0),
    # Gate 0b host matched to s-flymind5 (47,832,881 vs 47,854,520 parameters): 8 layers, attention at 4 and 8
    "s-hybrid": dict(arch="hybrid", layers=8, d_emb=512, hy_attn_every=4, hy_mlp=1024, hy_head_dim=128, hy_expand_v=1.0,
                     mlp_mult=2.0, pops=64, min_syn=5, batch=4, seq_len=512, pretrain_tokens=5.0e7, milestones="1e7,5e7",
                     midtrain_tokens=0, sft_tokens=0),
    "custom": {},
})
for old, new in (("1b", "xl-state-50"), ("colony50", "xl-state-50"), ("l-colony50", "xl-state-50"),
                 ("10b1", "xl-state-10"), ("colony10", "xl-state-10"), ("l-colony10", "xl-state-10")):
    PRESETS[old] = PRESETS[new]                       # names used by the earlier flycolony.py / flycolony_10b.py


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["params", "pretrain", "midtrain", "longctx", "sft", "probe", "eval", "generate", "all"])
    g = ap.add_argument_group("paths")
    g.add_argument("--data-dir", default="data/male_cns")
    g.add_argument("--work", default="runs/flymind", help="manifests, eval docs, embedding cache")
    g.add_argument("--out", default="output_flymind", help="checkpoints per stage + eval.json")
    g.add_argument("--init-from", default="")
    g = ap.add_argument_group("architecture")
    g.add_argument("--arch", choices=list(ARCHS), default="colony",
                   help="colony = fly-brain model (choose --neuron); moe = mixture of fly-brain experts (ff neurons); "
                        "transformer / gru = non-fly control baselines")
    g.add_argument("--neuron", choices=list(NEURONS), default="state",
                   help="neuron architecture inside the male fly brain: state | attn | spiking | ff | attnff")
    g.add_argument("--input-attn", type=int, default=1, help="self-attention blocks over tokens before the brains")
    g.add_argument("--tbptt", type=int, default=0,
                   help="cut gradients through neuron states every N tokens (spiking presets: 16; 0 = full BPTT)")
    g.add_argument("--layers", type=int, default=4, help="moe: MoE layers; transformer / gru: blocks")
    g.add_argument("--conn-steps", type=int, default=3, help="ff neuron: synaptic hops per token")
    g.add_argument("--gru-hidden", type=int, default=4096)
    g.add_argument("--colony-attn", type=int, default=1, help="self-attention blocks over the brains' messages")
    g = ap.add_argument_group("colony")
    g.add_argument("--preset", choices=list(PRESETS), default="s-state-1",
                   help="sets the size flags below unless you pass them explicitly")
    g.add_argument("--stream-blocks", type=int, default=0, help="dense SwiGLU blocks in the residual stream")
    g.add_argument("--mlp-mult", type=float, default=4.0)
    g.add_argument("--brains", type=int, default=30)
    g.add_argument("--neuron-dim", type=int, default=4, help="internal state size per neuron (1 = v1 scalar neurons)")
    g.add_argument("--cross-links", choices=["all", "ring", "none"], default="all",
                   help="all = each neuron linked to its counterpart in every other brain (K(K-1)N params); "
                        "ring = only the 2 neighbouring brains")
    g.add_argument("--edge-rank", type=int, default=8, help="GNCA edge-code rank r_b (paper 3.1)")
    g.add_argument("--qk-rank", type=int, default=4, help="GNCA content-relevance rank r (0 = no q.k term)")
    g.add_argument("--gate-init", type=float, default=0.9, help="initial edge gate value g0 (paper 4.3)")
    g.add_argument("--mem-heads", type=int, default=8)
    g.add_argument("--mem-dim", type=int, default=64)
    g.add_argument("--top-k", type=int, default=2, help="brains each token is routed into")
    g.add_argument("--min-syn", type=int, default=5)
    g.add_argument("--wiring", choices=["real", "shuffled", "rewired"], default="real",
                   help="shuffled: neuron-level control; rewired: degree-preserving rewiring of the population graph")
    g.add_argument("--shuffle-seed", type=int, default=0, help="seed of the shuffled wiring")
    g.add_argument("--rewire-seed", type=int, default=0, help="seed of the rewired population graph")
    g.add_argument("--hy-graph", choices=["plain", "fly", "flymask", "rewired", "random"], default="plain",
                   help="hybrid (Gate 0b): graph that masks the recurrent layers' MLPs (see HybridLM)")
    g.add_argument("--hy-graph-seed", type=int, default=0, help="hybrid --hy-graph random: seed of the random links")
    g.add_argument("--hy-attn-every", type=int, default=4, help="hybrid: one full-attention layer every k layers")
    g.add_argument("--hy-mlp", type=int, default=1536, help="hybrid: MLP width of the recurrent layers (multiple of --pops)")
    g.add_argument("--hy-head-dim", type=int, default=128, help="hybrid: Gated DeltaNet head size")
    g.add_argument("--hy-expand-v", type=float, default=2.0, help="hybrid: Gated DeltaNet value expansion")
    g.add_argument("--hy-cpu-mixer", type=int, default=0, help="hybrid: CPU stand-in mixer, for laptop tests only")
    g.add_argument("--d-emb", type=int, default=512)
    g.add_argument("--mod-dim", type=int, default=64)
    g.add_argument("--micro-steps", type=int, default=2)
    g.add_argument("--gamma-floor", type=float, default=0.9)
    g.add_argument("--tau-min", type=float, default=20.0)
    g.add_argument("--tau-max", type=float, default=2000.0)
    g.add_argument("--ckpt-tokens", type=int, default=2)
    g.add_argument("--subsample-neurons", type=int, default=0, help="smoke tests only")
    g = ap.add_argument_group("flyformer (brain = residual stream)")
    g.add_argument("--pops", type=int, default=64, help="populations per brain (coarse-grained connectome)")
    g.add_argument("--pop-dim", type=int, default=48, help="vector state per population")
    g.add_argument("--pop-mlp", type=float, default=4.0, help="population MLP expansion")
    g.add_argument("--pop-act", choices=["relu2", "gelu", "spike"], default="relu2",
                   help="relu2 = spike-sparse ReLU^2; spike = exact 0/1 forward with straight-through gradient")
    g.add_argument("--pop-head-dim", type=int, default=48, help="temporal attention head size inside a population")
    g.add_argument("--syn-heads", type=int, default=4, help="synaptic attention heads")
    g.add_argument("--syn-k", type=int, default=8, help="strongest presynaptic populations kept per population")
    g.add_argument("--membrane", type=int, default=3, help="leaky membrane kernel length over past tokens (0 = off)")
    g.add_argument("--pop-ckpt", type=int, default=0, help="activation checkpointing per block")
    g.add_argument("--cx-at", default="", help="FlyFormer-2: hop indices after which the central complex runs global attention, e.g. 2,4,6")
    g.add_argument("--cx-dim", type=int, default=512, help="width of the central-complex attention")
    g.add_argument("--cx-heads", type=int, default=8)
    g.add_argument("--cx-mlp", type=int, default=0, help="add a 4x MLP after central-complex attention")
    g.add_argument("--cx-write", choices=["cx", "all"], default="cx", help="cx: write back to central complex only; all: ablation, broadcast")
    g.add_argument("--mb-at", default="", help="FlyFormer-2: hop indices after which the mushroom-body memory runs, e.g. 1,4")
    g.add_argument("--mb-keys", type=int, default=4096, help="Kenyon-cell code size (all heads)")
    g.add_argument("--mb-heads", type=int, default=4)
    g.add_argument("--mb-frac", type=float, default=0.05, help="share of Kenyon-cell units active per head")
    g.add_argument("--mb-vdim", type=int, default=64, help="value size per memory head")
    g.add_argument("--compile", type=int, default=0, help="torch.compile every FlyFormer block (same math, ~1.9x faster)")
    g.add_argument("--pop-experts", type=int, default=0,
                   help="0 = dense population MLP (FlyFormer-FF); E > 0 = E experts per population (FlyFormer-MoE)")
    g.add_argument("--pop-topk", type=int, default=2, help="experts each population routes a token to")
    g.add_argument("--pop-capacity", type=float, default=0.0, help="0 = dropless experts; > 0 = capacity factor in training")
    g = ap.add_argument_group("flyformer-s (transformer-width stream sliced by fly population)")
    g.add_argument("--fs-state", type=int, default=1, help="0 = no synaptic recurrent state")
    g.add_argument("--fs-cx", type=int, default=1, help="0 = ordinary positions instead of central-complex path integration")
    g.add_argument("--fs-dan", type=int, default=1, help="0 = no dopamine gain on the attention heads")
    g.add_argument("--fs-io", choices=["full", "strict"], default="full",
                   help="strict: tokens enter only sensory slices, logits are read only from descending slices")
    g.add_argument("--fs-mask", choices=["real", "dense", "prior", "random"], default="real",
                   help="dense: state path ignores the wiring (control); prior: dense, initialised from the wiring; "
                        "random: as many links as the real mask, placed at random, no strengths or signs (control)")
    g.add_argument("--fs-wide", type=float, default=4.0, help="slice width of sensory and descending populations relative to the others")
    g.add_argument("--fs-gates", choices=["learned", "fixed"], default="learned", help="fixed: synapse strengths stay at the measured values")
    g = ap.add_argument_group("flymind-5 (five state-space brains + hierarchical population attention)")
    g.add_argument("--f5-brains", type=int, default=5, help="brains = communities of the population graph")
    g.add_argument("--f5-partition", choices=["real", "random", "equal"], default="real",
                   help="random: same brain sizes, random membership (gate G2 control); equal: random equal groups")
    g.add_argument("--f5-mask", choices=["real", "dense", "prior"], default="real",
                   help="links inside a brain. dense: all, no wiring; prior: all, real links start at their strength")
    g.add_argument("--f5-syn-prior", choices=["real", "zero"], default="real",
                   help="zero: links inside a brain start equal instead of at their synapse counts")
    g.add_argument("--f5-match-links", type=int, default=0,
                   help="1 = add random links inside the brains up to the number the real communities keep")
    g.add_argument("--f5-part-seed", type=int, default=0, help="seed of the random partition")
    g.add_argument("--f5-hpa", type=int, default=1, help="0 = no cross-brain routing (ablation)")
    g.add_argument("--f5-prior", choices=["real", "zero"], default="real",
                   help="zero: the 5 x 5 routing bias is learned from zero instead of the synapse counts")
    g.add_argument("--f5-window", type=int, default=64, help="local attention window in tokens")
    g.add_argument("--f5-sum-dim", type=int, default=64, help="width of a brain summary")
    g.add_argument("--f5-route-heads", type=int, default=4)
    g.add_argument("--f5-gates", choices=["token", "static", "fixed"], default="token",
                   help="token: per-token sender/receiver gates; static: learned strengths only; fixed: frozen")
    g.add_argument("--f5-route", type=float, default=0.01, help="routing-balance loss weight")
    g.add_argument("--f5-div", type=float, default=0.01, help="brain-diversity loss weight")
    g.add_argument("--f5-pred", type=float, default=0.05, help="predictive-state loss weight (0 = off)")
    g.add_argument("--f5-align", type=float, default=0.0, help="cross-brain agreement loss weight (0 = off)")
    g.add_argument("--tokenizer", default="qwen", help="qwen (151k, v0.1.0) | smol49k | any HF repo id")
    g.add_argument("--emb-init", choices=["qwen", "random"], default="random",
                   help="random = pure from-scratch pretraining; qwen = PCA of Qwen's embeddings")
    g = ap.add_argument_group("training")
    g.add_argument("--pretrain-tokens", type=float, default=7.2e9, help="~20 tokens/param (Chinchilla) for 358M")
    g.add_argument("--midtrain-tokens", type=float, default=3.0e8)
    g.add_argument("--long-tokens", type=float, default=0.0, help="0 = skip the long-context stage")
    g.add_argument("--sft-tokens", type=float, default=1.0e8)
    g.add_argument("--seq-len", type=int, default=512)
    g.add_argument("--long-seq-len", type=int, default=2048)
    g.add_argument("--sft-seq-len", type=int, default=1024)
    g.add_argument("--batch", type=int, default=4, help="sequences per GPU")
    g.add_argument("--long-batch", type=int, default=1)
    g.add_argument("--accum", type=int, default=1)
    g.add_argument("--amp", choices=["off", "bf16"], default="off",
                   help="bf16 autocast for training (off = fp32, the v0.1.0 protocol); also enables TF32 matmuls")
    g.add_argument("--lr", type=float, default=0.0, help="0 = stage default")
    g.add_argument("--warmup", type=float, default=0.01)
    g.add_argument("--lb-coef", type=float, default=0.01, help="router load-balancing loss weight")
    g.add_argument("--mix", default="fineweb=0.225,dolma=0.10,pmc=0.30,sangraha=0.225,mimic=0.15",
                   help="pretraining mix; mimic = clinical notes + ICD-10 codes (needs --mimic-dua-ack)")
    g.add_argument("--mimic-repo", default="rntc/mimic-icd-visit")
    g.add_argument("--mimic-dua-ack", action="store_true",
                   help="confirm you may use MIMIC-IV-Note data under the PhysioNet Data Use Agreement")
    g.add_argument("--dolma-exclude", default="adult_content|stack_edu",
                   help="regex of Dolma 3 mix folders to skip (adult content, code-heavy)")
    g.add_argument("--milestones", default="1e8,1e9,3e9", help="processed-token checkpoints during pretraining")
    g = ap.add_argument_group("pretraining distillation")
    g.add_argument("--distill-teacher", default="",
                   help="frozen HF causal LM with the student's tokenizer (smol49k: HuggingFaceTB/SmolLM2-1.7B); empty = off")
    g.add_argument("--distill-alpha", type=float, default=0.5, help="loss = (1-alpha) CE + alpha temp^2 KL(teacher||student)")
    g.add_argument("--distill-temp", type=float, default=1.0)
    g = ap.add_argument_group("teachability probe")
    g.add_argument("--probe", choices=["inline", "off"], default="inline",
                   help="inline = probe at token 0 and at every milestone during pretraining")
    g.add_argument("--probe-steps", type=int, default=150)
    g.add_argument("--probe-batch", type=int, default=4)
    g.add_argument("--probe-lr", type=float, default=3e-4)
    g.add_argument("--probe-eval", type=int, default=300)
    g.add_argument("--probe-max-prompt", type=int, default=448)
    g.add_argument("--probe-seed", type=int, default=0)
    g.add_argument("--shuffle-buffer", type=int, default=5000, help="SFT streaming shuffle buffer (examples)")
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--save-every", type=int, default=200, help="latest.pt (weights + optimizer) for resuming")
    g.add_argument("--snapshot-every", type=int, default=2000, help="permanent step_*.pt milestones (0 = off)")
    g.add_argument("--keep-snapshots", type=int, default=0, help="keep only the newest N milestones (0 = keep all)")
    g.add_argument("--eval-every", type=int, default=2000)
    g.add_argument("--eval-docs", type=int, default=64)
    g.add_argument("--recall-pairs", type=int, default=64, help="eval: in-context recall over this many pairs (0 = off)")
    g.add_argument("--seed", type=int, default=1234)
    g.add_argument("--prompt", default="The fruit fly brain")
    g.add_argument("--max-new", type=int, default=100)
    a = ap.parse_args()
    given = {x.split("=")[0].lstrip("-").replace("-", "_") for x in sys.argv[1:] if x.startswith("--")}
    for k, v in PRESETS[a.preset].items():
        if k not in given:
            setattr(a, k, v)
    set_tokenizer(a.tokenizer)
    if a.emb_init == "qwen" and a.tokenizer != "qwen":
        raise SystemExit("--emb-init qwen needs --tokenizer qwen")
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "params":
        return cmd_params(a)
    log(f"preset {a.preset}: " + (f"{a.brains} male fly brain(s), neuron = {a.neuron}" if a.arch == "colony" else
                                   f"fly-brain MoE, {a.layers} layers x {a.brains} expert brains" if a.arch == "moe"
                                   else f"FlyFormer, {a.brains} brain(s) x {a.pops} populations, {a.layers} hops"
                                   if a.arch == "flyformer" else
                                   f"FlyMind-5, {a.f5_brains} brains over {a.pops} populations, {a.layers} layers"
                                   if a.arch == "flymind5" else f"control baseline {a.arch}"))
    if a.cmd in ("pretrain", "midtrain", "longctx", "sft"):
        if a.cmd == "longctx" and a.long_tokens <= 0:
            log("longctx: --long-tokens is 0, skipping"); return
        return cmd_train(a, a.cmd)
    if a.cmd == "eval":
        return cmd_eval(a)
    if a.cmd == "probe":
        return cmd_probe(a)
    if a.cmd == "generate":
        return cmd_generate(a)
    import subprocess
    pos = sys.argv.index("all")
    for st in ["pretrain", "midtrain", "longctx", "sft", "eval"]:
        log(f"===== {st} =====")
        subprocess.run([sys.executable, os.path.abspath(__file__), st] + sys.argv[1:pos] + sys.argv[pos + 1:], check=True)


if __name__ == "__main__":
    main()
