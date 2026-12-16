"""CPU tests for pretraining distillation (TiedLMMixin.token_kd and the Teacher wrapper's mask).

    python -m pytest tests/test_distill.py -q
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import flymind as fm

V, D = 97, 16


class Head(fm.TiedLMMixin, nn.Module):
    def __init__(self):
        super().__init__()
        self._init_head(V, D)


def setup(seed=0):
    torch.manual_seed(seed)
    h = Head()
    f = torch.randn(2, 9, D, requires_grad=True)
    m = torch.ones(2, 9)
    return h, f, m


def test_kd_zero_when_teacher_equals_student():
    h, f, m = setup()
    with torch.no_grad():
        t = h.logits(f)
    assert abs(float(h.token_kd(f, t, m))) < 1e-4


def test_kd_matches_reference_kl_and_respects_mask():
    h, f, m = setup()
    t = torch.randn(2, 9, V)
    m[1, 4:] = 0
    for temp in (1.0, 2.0):
        ref = F.kl_div(F.log_softmax(h.logits(f) / temp, -1), F.log_softmax(t / temp, -1), log_target=True,
                       reduction="none").sum(-1)
        want = float((ref * m).sum()) * temp ** 2
        got = float(h.token_kd(f, t, m, temp, chunk=5))
        assert abs(got - want) < 1e-3 * max(1.0, abs(want))


def test_kd_gradient_reaches_features():
    h, f, m = setup()
    h.train()
    h.token_kd(f, torch.randn(2, 9, V), m).backward()
    assert f.grad is not None and float(f.grad.abs().sum()) > 0


def test_teacher_mask_is_document_blocked():
    reset = torch.tensor([[1, 0, 0, 1, 0, 0]])
    pos, mask = fm.segment_info(reset)
    assert pos.tolist() == [[0, 1, 2, 0, 1, 2]]
    assert not bool(mask[0, 0, 3, 2])           # second document cannot see the first
    assert bool(mask[0, 0, 5, 3]) and not bool(mask[0, 0, 3, 5])
