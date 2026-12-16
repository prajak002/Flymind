"""CPU tests for FlyFormer-S (sliced stream) on the 64-population graph shipped with the app.

    python -m pytest tests/test_flyslice.py -q
"""
import argparse
import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from test_flymind5 import ROOT, VOCAB, batch, pop_graph
import flymind as fm

D = 256


def classes():
    raw = json.load(open(os.path.join(ROOT, "deploy", "streamlit", "assets", "popgraph.json")))
    return [(p["lab"].get("class") or [["none"]])[0][0] for p in raw["pops"]]


def args(**kw):
    a = dict(d_emb=D, pops=64, syn_k=8, min_syn=5, wiring="real", subsample_neurons=0, layers=2, mlp_mult=2.0,
             tokenizer="test", arch="flyslice", fs_state=1, fs_cx=1, fs_dan=1, fs_io="full", fs_mask="real",
             fs_wide=4.0, fs_gates="learned")
    a.update(kw)
    return argparse.Namespace(**a)


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    pg, cls = pop_graph(), classes()
    monkeypatch.setattr(fm, "population_graph", lambda g, a, g_real=None: pg)
    monkeypatch.setattr(fm, "pop_classes", lambda a: cls)


def model(seed=0, wake=True, **kw):
    torch.manual_seed(seed)
    m = fm.FlySlice(None, args(**kw), VOCAB)
    if wake:                                   # zero-initialised maps would hide every path
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.dim() >= 1 and float(p.abs().sum()) == 0 and "out_bias" not in n:
                    p.normal_(0, 0.3 if n.endswith(("wc", "Wd")) else 0.05)
    return m.eval()


def test_slices_cover_the_stream():
    w = fm.slice_widths(512, np.where(np.arange(64) < 18, 4.0, 1.0))
    assert w.sum() == 512 and w.min() >= 2 and w[:18].min() > w[18:].max()
    m = model()
    s = m.pg_info["slice_dims"]
    assert sum(s.values()) == D and s["sensory"] > 0 and s["descending"] > 0 and s["cx"] > 0 and s["dan"] > 0
    assert m.pg_info["populations"] == {"sensory": 10, "descending": 8, "cx": 5, "mb": 3, "dan": 1, "inter": 37}


def test_reduces_to_the_control_transformer():
    """Without state, path integration and dopamine gain the model IS the baseline transformer."""
    a = args(fs_state=0, fs_cx=0, fs_dan=0)
    torch.manual_seed(0)
    t = fm.SeqLM(None, a, VOCAB).eval()
    with torch.no_grad():
        for p in t.parameters():
            if float(p.abs().sum()) == 0:
                p.normal_(0, 0.05)
    s = fm.FlySlice(None, a, VOCAB).eval()
    s.load_state_dict(t.state_dict())
    ids, reset = batch(T=40, resets=(0, 17))
    with torch.no_grad():
        assert torch.allclose(t.run(ids, reset)[0], s.run(ids, reset)[0], atol=1e-6)


def test_fresh_model_starts_as_the_transformer():
    """State output, position steps and head gains are zero-initialised."""
    a = args()
    torch.manual_seed(0)
    t = fm.SeqLM(None, a, VOCAB).eval()
    with torch.no_grad():
        for p in t.parameters():
            if float(p.abs().sum()) == 0:
                p.normal_(0, 0.05)
    s = fm.FlySlice(None, a, VOCAB).eval()
    missing, unexpected = s.load_state_dict(t.state_dict(), strict=False)
    assert not unexpected and all(k.split(".")[-1] in ("rho", "Ws", "Wa", "ba", "Wo", "wc", "Wd", "weight", "bias") for k in missing)
    ids, reset = batch(T=40, resets=(0, 17))
    with torch.no_grad():
        assert torch.allclose(t.run(ids, reset)[0], s.run(ids, reset)[0], atol=1e-5)


@pytest.mark.parametrize("kw", [dict(), dict(fs_io="strict"), dict(fs_mask="dense"), dict(fs_mask="prior"), dict(fs_state=0)])
def test_causal_and_document_blocked(kw):
    m = model(**kw)
    ids, reset = batch(T=48, resets=(0, 20))
    with torch.no_grad():
        y0 = m.run(ids, reset)[0]
        late = ids.clone(); late[:, 30] = (late[:, 30] + 1) % VOCAB
        y1 = m.run(late, reset)[0]
        early = ids.clone(); early[:, 5] = (early[:, 5] + 1) % VOCAB
        y2 = m.run(early, reset)[0]
    assert torch.allclose(y0[:30], y1[:30], atol=1e-5) and not torch.allclose(y0[30:], y1[30:], atol=1e-5)
    assert torch.allclose(y0[20:], y2[20:], atol=1e-5) and not torch.allclose(y0[5:20], y2[5:20], atol=1e-5)


def test_state_follows_the_wiring():
    """One state step: a slice changes only if the perturbed population is itself or one of its real partners."""
    m = model()
    blk = m.blocks[0]
    blk.n1 = torch.nn.Identity()                                   # LayerNorm would couple every slice
    pg = pop_graph()
    sub = fm.subcircuits(pg["roles"], classes())
    widths = fm.slice_widths(D, np.where(np.isin(sub, ("sensory", "descending")), 4.0, 1.0))
    pidx = np.repeat(np.arange(64), widths)
    x = torch.randn(1, 6, D)
    pos = torch.arange(6)[None]
    src = 30
    x2 = x.clone(); x2[..., torch.from_numpy(pidx == src)] += 1.0
    with torch.no_grad():
        d = (blk._state(x2, pos) - blk._state(x, pos)).abs().amax((0, 1)).numpy()
    changed = np.array([d[pidx == p].max() > 1e-7 for p in range(64)])
    allowed = pg["mask"][:, src] | (np.arange(64) == src)
    assert changed[src] and not changed[~allowed].any() and changed[allowed].sum() > 1


def test_prior_is_dense_but_starts_from_the_wiring():
    """--fs-mask prior: every connection is open, real synapses start stronger than non-synapses; dense starts flat."""
    pg = pop_graph()
    sub = fm.subcircuits(pg["roles"], classes())
    pidx = np.repeat(np.arange(64), fm.slice_widths(D, np.where(np.isin(sub, ("sensory", "descending")), 4.0, 1.0)))
    real = (np.asarray(pg["mask"], bool) | np.eye(64, dtype=bool))[np.ix_(pidx, pidx)]
    gain = lambda b: (0.1 + 4.9 * torch.sigmoid(b.rho)).detach().numpy()
    pri, den = model(fs_mask="prior").blocks[0], model(fs_mask="dense").blocks[0]
    assert float(pri.M.min()) == 1.0 and float(den.M.min()) == 1.0
    g = gain(pri)
    assert g[real].mean() > 3 * g[~real].mean() and abs(g[~real].mean() - 0.11) < 0.01
    assert np.allclose(gain(den), gain(den).flat[0], atol=1e-4)
    assert (pri.sign.numpy()[real] < 0).any() and (pri.sign.numpy()[~real] > 0).all()


def test_path_integrated_position():
    m = model()
    blk = m.blocks[0]
    _, reset = batch(T=32, resets=(0, 11))
    pos, _ = fm.segment_info(reset)
    u = torch.randn(reset.shape[0], 32, D)
    with torch.no_grad():
        p = blk._position(u, pos)
        w = blk.wc.clone(); blk.wc.zero_()
        p0 = blk._position(u, pos)
        blk.wc.copy_(w)
    assert torch.allclose(p0, pos.float(), atol=1e-5)               # zero weights = ordinary positions
    assert (p[pos == 0] == 0).all() and not torch.allclose(p, pos.float(), atol=1e-3)
    step = p[:, 1:] - p[:, :-1]
    inside = pos[:, 1:] > 0
    assert (step[inside] > 0.49).all() and (step[inside] < 1.51).all()


@pytest.mark.parametrize("kw", [dict(), dict(fs_io="strict")])
def test_stream_state_matches_full_run(kw):
    m = model(**kw)
    ids, reset = batch(T=40, resets=(0, 17))
    with torch.no_grad():
        full = m.run(ids, reset)[0]
        a_, st, _ = m.run(ids[:, :25], reset[:, :25])
        b_ = m.run(ids[:, 25:], reset[:, 25:], st)[0]
    assert torch.allclose(full, torch.cat([a_, b_], 0), atol=1e-5)


@pytest.mark.parametrize("kw", [dict(), dict(fs_io="strict")])
def test_runs_under_bf16_autocast(kw):
    m = model(**kw)
    ids, reset = batch(T=40, resets=(0, 17))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = m.run(ids, reset)[0]
    assert torch.isfinite(y.float()).all()


@pytest.mark.parametrize("kw", [dict(), dict(fs_io="strict")])
def test_overfits_one_batch(kw):
    m = model(wake=False, **kw).train()
    ids, reset = batch(T=32, resets=(0,))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        y = m.run(ids, reset)[0]
        loss = F.cross_entropy(m.logits(y)[:-1].reshape(-1, VOCAB), ids.t()[1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.3 * losses[0]
    assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad and "out_bias" not in n)
