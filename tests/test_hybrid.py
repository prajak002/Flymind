"""CPU tests for the Gate 0b hybrid host (HybridLM): graph arms, block masks, document resets.
Gated DeltaNet needs a GPU (Triton), so these use the CPU stand-in mixer (--hy-cpu-mixer 1).

    python -m pytest tests/test_hybrid.py -q
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_flymind5 as t5  # noqa: E402

fm, VOCAB = t5.fm, t5.VOCAB
EYE = np.eye(64, dtype=bool)


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    pg = t5.pop_graph()

    def graph(g, a, g_real=None):
        return fm.rewire_population_graph(pg, a.rewire_seed) if a.wiring == "rewired" else pg
    monkeypatch.setattr(fm, "population_graph", graph)


def hargs(**kw):
    a = dict(arch="hybrid", layers=4, d_emb=64, hy_attn_every=4, hy_mlp=128, hy_head_dim=32, hy_expand_v=2.0,
             hy_graph="fly", hy_graph_seed=0, rewire_seed=1, hy_cpu_mixer=1, mlp_mult=2.0)
    a.update(kw)
    return t5.args(**a)


def model(seed=0, **kw):
    torch.manual_seed(seed)
    return fm.HybridLM(None, hargs(**kw), VOCAB).eval()


GRAPHS = ["plain", "fly", "flymask", "rewired", "random"]


def test_every_graph_arm_has_the_same_parameters():
    counts = {gr: sum(p.numel() for p in model(hy_graph=gr).parameters()) for gr in GRAPHS}
    assert len(set(counts.values())) == 1, counts


def test_sparse_arms_have_the_real_link_count():
    links = {gr: fm.hybrid_graph(None, hargs(hy_graph=gr))[2]["links"] for gr in GRAPHS}
    real = int((t5.pop_graph()["mask"] & ~EYE).sum())
    assert links["plain"] == 64 * 63
    assert all(links[gr] == real for gr in ("fly", "flymask", "rewired", "random")), links


def test_rewired_and_random_graphs_differ_from_real():
    real = fm.hybrid_graph(None, hargs(hy_graph="fly"))[0]
    for gr in ("rewired", "random"):
        m = fm.hybrid_graph(None, hargs(hy_graph=gr))[0]
        assert (m & ~EYE & real).sum() < 0.6 * (real & ~EYE).sum()
        assert m.diagonal().all()


def test_gains_average_one_on_real_links_and_are_flat_for_mask_only():
    m, g, _ = fm.hybrid_graph(None, hargs(hy_graph="fly"))
    assert np.allclose((g ** 2 * m).sum(1) / m.sum(1), 1.0, atol=1e-6)
    assert g[m].std() > 0.1
    assert np.all(fm.hybrid_graph(None, hargs(hy_graph="flymask"))[1] == 1.0)


def test_pop_linear_blocks_follow_the_mask():
    m, g, _ = fm.hybrid_graph(None, hargs(hy_graph="fly"))
    lin = fm.PopLinear(128, 256, m, g, repeat_out=2)
    x = torch.zeros(1, 128, requires_grad=True)
    lin(x)[0, 3 * 2].backward()                             # output channel 6 belongs to population 3 (2 channels each)
    reads = x.grad[0].reshape(64, 2).abs().sum(1) > 0
    assert not reads[~m[3]].any()                           # never reads a population without a link to 3
    lin.weight.grad = None
    out = lin(torch.randn(4, 128)).sum()
    out.backward()
    assert (lin.weight.grad * (1 - lin.m)).abs().max() == 0  # masked weights get no gradient


def test_documents_do_not_see_each_other():
    m = model(hy_graph="fly", layers=4)
    T = 40
    ids = torch.randint(0, VOCAB, (2, T))
    reset = torch.zeros(2, T, dtype=torch.long)
    reset[:, 0], reset[:, 20] = 1, 1
    ids2 = ids.clone()
    ids2[:, :20] = torch.randint(0, VOCAB, (2, 20))         # change only the first document
    with torch.no_grad():
        a, _, _ = m.run(ids, reset)
        b, _, _ = m.run(ids2, reset)
    assert torch.allclose(a[20:], b[20:], atol=1e-5)
    assert not torch.allclose(a[:20], b[:20])


def test_rows_of_the_batch_are_separate_documents():
    m = model(hy_graph="plain")
    ids = torch.randint(0, VOCAB, (2, 16))
    reset = torch.zeros(2, 16, dtype=torch.long)            # no reset flags: row starts still split the packed batch
    with torch.no_grad():
        a, _, _ = m.run(ids, reset)
        b, _, _ = m.run(ids[1:], reset[1:])
    assert torch.allclose(a[:, 1], b[:, 0], atol=1e-5)


def test_attention_every_k_layers():
    m = model(layers=8, hy_attn_every=4)
    assert m.is_attn == [False, False, False, True] * 2
    assert isinstance(m.blocks[3], fm.AttnBlock) and isinstance(m.blocks[0], fm.GDNBlock)


def test_generation_state_matches_full_pass():
    m = model()
    ids = torch.randint(0, VOCAB, (1, 12))
    reset = torch.zeros(1, 12, dtype=torch.long)
    reset[0, 0] = 1
    with torch.no_grad():
        full, _, _ = m.run(ids, reset)
        _, st, _ = m.run(ids[:, :11], reset[:, :11])
        last, _, _ = m.run(ids[:, 11:], reset[:, 11:], st)
    assert torch.allclose(full[-1], last[-1], atol=1e-5)
