"""CPU tests for FlyMind-5 on the 64-population graph shipped with the app (no connectome download needed).

    python -m pytest tests/test_flymind5.py -q
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import flymind as fm  # noqa: E402

VOCAB = 97


def pop_graph():
    raw = json.load(open(os.path.join(ROOT, "deploy", "streamlit", "assets", "popgraph.json")))
    P = len(raw["pops"])
    S = np.zeros((P, P))
    dale = np.ones((P, P), np.float32)
    for pre, post, w, dl in raw["edges"]:
        S[post, pre], dale[post, pre] = w, dl
    mask = (S > 0) | np.eye(P, dtype=bool)
    Sk = np.where(mask, S, 0.0) + np.eye(P) * 1e-3
    roles = np.array([p["role"] for p in raw["pops"]])
    return dict(P=np.int64(P), mask=mask, prior=np.log(Sk / Sk.sum(1, keepdims=True) + 1e-9).astype(np.float32),
                dale=dale, roles=roles, pop=np.repeat(np.arange(P), [p["n"] for p in raw["pops"]]),
                inp=np.where(roles == "input")[0], outp=np.where(roles == "output")[0],
                mod=np.where(roles == "mod")[0], S=S.astype(np.float32))


def args(**kw):
    a = dict(d_emb=32, pops=64, pop_dim=8, pop_mlp=2.0, pop_act="relu2", pop_head_dim=8, syn_k=8, min_syn=5,
             wiring="real", subsample_neurons=0, layers=2, pop_ckpt=0, tokenizer="test", arch="flymind5",
             f5_brains=5, f5_partition="real", f5_part_seed=0, f5_hpa=1, f5_prior="real", f5_window=16,
             f5_sum_dim=32, f5_route_heads=4, f5_gates="token", f5_route=0.01, f5_div=0.01, f5_pred=0.05,
             f5_align=0.0)
    a.update(kw)
    return argparse.Namespace(**a)


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    pg = pop_graph()
    monkeypatch.setattr(fm, "population_graph", lambda g, a, g_real=None: pg)


def model(seed=0, wake=True, **kw):
    torch.manual_seed(seed)
    m = fm.FlyMind5(None, args(**kw), VOCAB)
    if wake:                                   # zero-initialised output maps and gates would hide every path
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n.endswith(("Wo_a", "Wo_t", "W2")):
                    p.normal_(0, 0.2)
                if n.endswith("gamma"):
                    p.fill_(1.0)
    return m.eval()


def batch(B=2, T=75, seed=0, resets=(0, 23, 51)):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (B, T), generator=gen)
    reset = torch.zeros(B, T, dtype=torch.long)
    reset[:, list(resets)] = 1
    return ids, reset


def test_partition_matches_proposal():
    pg = pop_graph()
    lab, q = fm.brain_partition(fm.brain_synapses(None, pg), pg, args())
    assert sorted(np.bincount(lab).tolist()) == [7, 9, 13, 16, 19]
    assert abs(q - 0.579) < 0.005
    rnd, _ = fm.brain_partition(fm.brain_synapses(None, pg), pg, args(f5_partition="random"))
    assert sorted(np.bincount(rnd).tolist()) == [7, 9, 13, 16, 19] and (rnd != lab).any()


def test_scan_equals_loop():
    torch.manual_seed(0)
    la = F.logsigmoid(torch.randn(3, 2, 300, 4) * 2)
    la[:, :, [0, 120]] = -30.0
    b = torch.randn(3, 2, 300, 4)
    h, ref = torch.zeros(3, 2, 4), []
    for t in range(300):
        h = la[:, :, t].exp() * h + b[:, :, t]
        ref.append(h)
    assert torch.allclose(fm.f5_scan(la, b), torch.stack(ref, 2), atol=2e-4)


@pytest.mark.parametrize("T", [1, 2, 37, 64, 100])
def test_dyadic_blocks_cover_the_document_prefix_once(T):
    start = torch.zeros(1, T, dtype=torch.long)
    start[0, T // 3:] = T // 3                                  # second document starts at T // 3
    cover = torch.zeros(T, T, dtype=torch.long)
    for lv in range(T.bit_length()):
        k, ok = fm.dyadic_index(T, lv, start, "cpu")
        for t in range(T):
            if ok[0, t]:
                cover[t, int(k[t]) << lv:(int(k[t]) + 1) << lv] += 1
    for t in range(T):
        s = int(start[0, t])
        assert (cover[t, s:t + 1] == 1).all() and (cover[t, t + 1:] == 0).all()


def test_window_attention_equals_masked_full_attention():
    m = model(layers=1)
    blk = m.blocks[0]
    ids, reset = batch(T=75)
    pos, mask = fm.segment_info(reset)
    torch.manual_seed(1)
    x = torch.randn(64, 2, 75, 8)
    Pn, B, T, d = x.shape
    q, k, v = fm._pmm(blk.n2(x), blk.Wqkv).split(d, -1)
    q, k, v = fm._rope(blk._heads(q), pos), fm._rope(blk._heads(k), pos), blk._heads(v)
    idx = torch.arange(T)
    band = mask & ((idx[:, None] - idx[None, :]) < blk.w)[None, None]
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=band.transpose(0, 1))
    y = y.view(Pn, blk.th, B, T, d // blk.th).permute(0, 2, 3, 1, 4).reshape(Pn, B, T, d)
    assert torch.allclose(blk._window(x, pos), x + fm._pmm(y, blk.Wo_t), atol=1e-5)


@pytest.mark.parametrize("kw", [{}, {"f5_hpa": 0}, {"f5_gates": "fixed"}, {"f5_partition": "random"},
                                {"f5_prior": "zero", "f5_align": 0.1}])
def test_causal_and_document_blocked(kw):
    m = model(**kw)
    ids, reset = batch()
    with torch.no_grad():
        y0, _, lb = m.run(ids, reset)
        assert torch.isfinite(y0).all() and torch.isfinite(lb)
        ids2 = ids.clone()
        ids2[:, 40] = (ids2[:, 40] + 1) % VOCAB                 # token 40 lies in the document [23, 51)
        y1 = m.run(ids2, reset)[0]
    diff = (y0 - y1).abs().amax((1, 2))                         # per position
    assert diff[:40].max() == 0, "a later token changed an earlier output"
    # the log-space scan carries the running sum across the document boundary, so the next document sees
    # float32 rounding noise (~1e-6) from the previous one, never its content
    assert diff[51:].max() < 1e-4, "a token leaked into the next document"
    assert diff[40:51].min() > 100 * diff[51:].max(), "the token did not reach later positions of its own document"


def test_long_range_needs_the_router():
    """Beyond the window and after the recurrence has been cut, only HPA can carry a token forward."""
    ids, reset = batch(T=150, resets=(0,))
    out = {}
    for hpa in (1, 0):
        m = model(f5_hpa=hpa, f5_window=8)
        with torch.no_grad():
            for blk in m.blocks:
                blk.ba.fill_(-20.0)                             # retention ~ 0: the state forgets at once
            ids2 = ids.clone()
            ids2[:, 5] = (ids2[:, 5] + 1) % VOCAB
            out[hpa] = (m.run(ids, reset)[0] - m.run(ids2, reset)[0]).abs().amax((1, 2))
    # without the router only float32 rounding noise of the scan is left
    assert out[1][100:].min() > 100 * out[0][40:].max(), (out[1][100:].min(), out[0][40:].max())


def test_fresh_model_ignores_the_router():
    m = model(wake=False)
    ids, reset = batch()
    with torch.no_grad():
        y0 = m.run(ids, reset)[0]
        for blk in m.blocks:
            blk.hpa.delta.normal_()
            blk.hpa.Wq.normal_()
        assert torch.equal(y0, m.run(ids, reset)[0])


def test_stream_state_matches_full_run():
    m = model()
    ids, reset = batch(T=40, resets=(0, 17))
    with torch.no_grad():
        full = m.run(ids, reset)[0]
        a_, st, _ = m.run(ids[:, :25], reset[:, :25])
        b_ = m.run(ids[:, 25:], reset[:, 25:], st)[0]
    assert torch.allclose(full, torch.cat([a_, b_], 0), atol=1e-5)


def test_overfits_one_batch(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)      # old torch + new transformers: optimizers import it
    torch.manual_seed(0)
    m = fm.FlyMind5(None, args(), VOCAB).train()
    ids, reset = batch(B=4, T=48, resets=(0,))
    y, mask = torch.roll(ids, -1, 1), torch.ones_like(ids)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        feats, _, lb = m.run(ids, reset)
        loss = m.token_nll(feats.transpose(0, 1), y, mask) / ids.numel() + lb
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < 0.65 * losses[0], losses[::10]
    assert m.blocks[0].hpa.gamma.abs().max() > 0                # the router gate has opened


def test_runs_under_bf16_autocast():
    """--amp bf16: the token injection and the router write-back must not mix dtypes."""
    m = model()
    ids, reset = batch(T=40, resets=(0, 17))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y, _, lb = m.run(ids, reset)
    assert torch.isfinite(y.float()).all() and torch.isfinite(lb.float())
