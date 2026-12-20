"""CPU tests for the Gate 0 controls (docs/GATE0_SPEC.md) on the 64-population graph shipped with the app.

    python -m pytest tests/test_gate0.py -q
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


def use(monkeypatch, pg):
    monkeypatch.setattr(fm, "population_graph", lambda g, a, g_real=None: pg)


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    use(monkeypatch, t5.pop_graph())


def links(pg, **kw):
    a = t5.args(**kw)
    lab, _ = fm.brain_partition(fm.brain_synapses(None, pg), pg, a)
    return lab, fm.brain_links(pg, lab, a)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rewiring_keeps_degrees_weights_and_signs(seed):
    pg = t5.pop_graph()
    rw = fm.rewire_population_graph(pg, seed)
    m0, m1 = pg["mask"] & ~EYE, rw["mask"] & ~EYE
    assert not (rw["mask"] & ~EYE).diagonal().any() and rw["mask"].diagonal().all()
    assert (m0.sum(0) == m1.sum(0)).all() and (m0.sum(1) == m1.sum(1)).all()        # outputs, inputs per population
    assert np.allclose(np.sort(pg["S"][m0]), np.sort(rw["S"][m1]))                  # the same synapse counts
    assert np.allclose(np.sort(pg["dale"][m0]), np.sort(rw["dale"][m1]))            # the same Dale balances
    assert np.allclose(pg["S"][m0].reshape(-1).sum(), rw["S"][m1].sum())
    for t in range(64):                                                             # a link keeps its target
        assert np.allclose(np.sort(pg["S"][t][m0[t]]), np.sort(rw["S"][t][m1[t]]))
    assert (m0 != m1).mean() > 0.05, "the graph did not change"
    assert (rw["roles"] == pg["roles"]).all()
    assert np.allclose(np.exp(rw["prior"])[rw["mask"]].reshape(-1).sum(), 64, atol=1e-3)   # rows are shares


def test_rewirings_differ_and_repeat():
    pg = t5.pop_graph()
    a, b, a2 = (fm.rewire_population_graph(pg, s)["mask"] for s in (1, 2, 1))
    assert (a == a2).all() and (a != b).any()


def test_rewiring_lowers_modularity():
    """The communities are a property of the real graph: rewired graphs have weaker ones."""
    pg = t5.pop_graph()
    q = fm.greedy_communities(fm.brain_synapses(None, pg), 5)[1]
    qs = [fm.greedy_communities(fm.brain_synapses(None, fm.rewire_population_graph(pg, s)), 5)[1] for s in (1, 2, 3)]
    assert max(qs) < q


def test_equal_partition():
    pg = t5.pop_graph()
    lab, _ = fm.brain_partition(fm.brain_synapses(None, pg), pg, t5.args(f5_partition="equal"))
    assert sorted(np.bincount(lab).tolist()) == [12, 13, 13, 13, 13]


def test_real_links_are_unchanged_by_default():
    pg = t5.pop_graph()
    lab, (mask, prior, dale, added) = links(pg)
    same = lab[:, None] == lab[None, :]
    assert (mask == ((pg["mask"] & same) | EYE)).all() and added == 0
    assert np.allclose(prior, np.where(mask, pg["prior"], 0.0))
    assert np.allclose(dale[mask & ~EYE], pg["dale"][mask & ~EYE])


def test_random_partition_is_sparser_until_links_are_matched():
    pg = t5.pop_graph()
    n_real = int((links(pg)[1][0] & ~EYE).sum())
    n_rand = int((links(pg, f5_partition="random")[1][0] & ~EYE).sum())
    assert n_rand < 0.6 * n_real                                    # the confound of the plain random partition
    lab, (mask, prior, dale, added) = links(pg, f5_partition="random", f5_match_links=1)
    assert int((mask & ~EYE).sum()) == n_real and added == n_real - n_rand
    assert (lab[:, None] == lab[None, :])[mask].all()               # added links stay inside a brain
    assert np.isfinite(prior).all() and (np.abs(dale) <= 1).all()


def test_dense_and_prior_masks():
    pg = t5.pop_graph()
    lab, (mask, prior, dale, _) = links(pg, f5_mask="dense")
    same = lab[:, None] == lab[None, :]
    assert (mask == same).all() and (prior == 0).all()
    live = pg["mask"] & ~EYE
    assert set(np.unique(dale[same & ~EYE])) <= set(np.unique(pg["dale"][live]))
    lab, (mask, prior, dale, _) = links(pg, f5_mask="prior")
    assert (mask == same).all()
    real, rest = live & same, same & ~live & ~EYE
    assert np.allclose(prior[real], pg["prior"][real]) and np.allclose(dale[real], pg["dale"][real])
    assert np.allclose(prior[rest], pg["prior"][live].min()) and (dale[rest] == 1).all()


def test_zero_synaptic_prior_keeps_mask_and_signs():
    pg = t5.pop_graph()
    _, (m0, _, d0, _) = links(pg)
    _, (m1, p1, d1, _) = links(pg, f5_syn_prior="zero")
    assert (m0 == m1).all() and (p1 == 0).all() and np.allclose(d0, d1)


ARMS = [dict(f5_partition="equal", f5_mask="dense", f5_prior="zero"), dict(f5_partition="random", f5_match_links=1),
        dict(f5_syn_prior="zero", f5_prior="zero"), dict(f5_mask="prior")]


@pytest.mark.parametrize("kw", ARMS)
def test_arms_have_the_same_parameters_and_stay_causal(kw):
    base, m = t5.model(), t5.model(**kw)
    count = lambda mod: sum(p.numel() for p in mod.parameters())
    assert count(m) == count(base)
    ids, reset = t5.batch()
    with torch.no_grad():
        y0 = m.run(ids, reset)[0]
        ids2 = ids.clone()
        ids2[:, 40] = (ids2[:, 40] + 1) % VOCAB
        diff = (y0 - m.run(ids2, reset)[0]).abs().amax((1, 2))
    assert torch.isfinite(y0).all() and diff[:40].max() == 0 and diff[40:51].min() > 0
    assert m.pg_info["links_in_brains"] > 0 and 0 < m.pg_info["excitatory_share"] <= 1


def test_rewired_model_builds_and_reports_its_graph(monkeypatch):
    pg = t5.pop_graph()
    pg["hops_to_output"] = np.int64(fm.sensory_hops(pg["mask"], pg["inp"])[pg["outp"]].min())
    use(monkeypatch, fm.rewire_population_graph(pg, 1))
    m = t5.model(wiring="rewired")
    ids, reset = t5.batch()
    with torch.no_grad():
        assert torch.isfinite(m.run(ids, reset)[0]).all()
    info = m.pg_info
    assert info["wiring"] == "rewired" and info["graph_links"] == int((pg["mask"] & ~EYE).sum())
    assert info["hops_sensory_to_descending"] >= 1


class Lookup(torch.nn.Module):
    """Perfect in-context recall: at a key it returns the embedding of the token that followed the key earlier."""

    def __init__(self, vocab, hits=True):
        super().__init__()
        self.vocab, self.hits = vocab, hits

    def run(self, ids, reset):
        out = torch.zeros(*ids.shape, self.vocab)
        for b in range(ids.shape[0]):
            seen = {}
            for t in range(ids.shape[1]):
                tok = int(ids[b, t])
                if self.hits and tok in seen:
                    out[b, t, seen[tok]] = 50.0
                if t:
                    seen.setdefault(int(ids[b, t - 1]), tok)
        return out.transpose(0, 1), None, None

    def logits(self, feats):
        return feats


def test_recall_eval_scores_a_perfect_and_a_blind_model():
    good = fm.recall_eval(Lookup(VOCAB), VOCAB, "cpu", pairs=16, batch=4, batches=2)
    blind = fm.recall_eval(Lookup(VOCAB, hits=False), VOCAB, "cpu", pairs=16, batch=4, batches=2)
    assert good["accuracy"] == 1.0 and good["value_nll"] < 1e-3
    assert blind["accuracy"] < 0.2 and abs(blind["value_nll"] - blind["chance_nll"]) < 1e-4


def test_recall_eval_runs_on_flymind5():
    r = fm.recall_eval(t5.model(), VOCAB, "cpu", pairs=8, batch=2, batches=1)
    assert 0 <= r["accuracy"] <= 1 and np.isfinite(r["value_nll"])


def test_rewired_graph_is_matched_to_the_real_link_count(monkeypatch):
    pg = t5.pop_graph()
    n_real = int((links(pg)[1][0] & ~EYE).sum())
    monkeypatch.undo()                                              # the real population_graph, fed from a stub
    real = fm.population_graph
    monkeypatch.setattr(fm, "population_graph", lambda g, a, g_real=None: pg if a.wiring == "real" else real(g, a, g_real))
    a = t5.args(wiring="rewired", rewire_seed=2, f5_match_links=1)
    rw = fm.population_graph(None, a)
    assert int(rw["match_links"]) == n_real
    lab, _ = fm.brain_partition(fm.brain_synapses(None, rw), rw, a)
    plain = int((fm.brain_links(rw, lab, t5.args(wiring="rewired"))[0] & ~EYE).sum())
    mask, _, _, added = fm.brain_links(rw, lab, a)
    assert plain < n_real and int((mask & ~EYE).sum()) == n_real and added == n_real - plain
