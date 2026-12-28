"""Head wiring (docs/HEADS_SPEC.md): dims each wiring selects, shapes, and that full keeps the old head layout."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import flytasks as ft  # noqa: E402

SUB = np.array(["sensory"] * 24 + ["descending"] * 20 + ["cx"] * 4 + ["mb"] * 6 + ["dan"] * 2 + ["inter"] * 16)
D = len(SUB)


class FakeBackbone(nn.Module):
    def __init__(self, sub=SUB):
        super().__init__()
        self.D = D
        self.sub_of_dim = sub
        self.lin = nn.Linear(D, D)


def test_dims():
    assert ft.head_dims(SUB, "full", "icd") is None
    assert set(SUB[ft.head_dims(SUB, "desc", "icd")]) == {"descending"}
    for task, circ in ft.HEAD_CIRCUITS.items():
        bio = ft.head_dims(SUB, "bio", task)
        assert set(SUB[bio]) == set(circ)
        rand = ft.head_dims(SUB, "rand", task, seed=1)
        assert len(rand) == len(bio) and len(set(rand)) == len(rand)
        assert (ft.head_dims(SUB, "rand", task, seed=1) == rand).all()          # deterministic per seed


def test_shapes_and_gate():
    h, v = torch.randn(3, 7, D), torch.ones(3, 7, dtype=torch.bool)
    for w in ft.HEAD_WIRINGS:
        tm = ft.TaskModel(FakeBackbone(), 5, 4, w)
        assert tm.heads["icd"](h, v).shape == (3, 5)
        assert tm.heads["specialty"](h, v).shape == (3, 4)
        info = tm.wiring_info()
        assert info["icd"]["wiring"] == w
    g = ft.TaskModel(FakeBackbone(), 5, 4, "learned").heads["icd"].gate_weights()
    assert torch.allclose(g.mean(), torch.tensor(1.0))


def test_full_keeps_old_state_names():
    keys = set(ft.TaskModel(FakeBackbone(), 5, 4, "full").heads.state_dict())
    assert "icd.q" in keys and "specialty.out.weight" in keys


def test_needs_flyslice():
    bb = FakeBackbone()
    del bb.sub_of_dim
    try:
        ft.TaskModel(bb, 5, 4, "bio")
    except SystemExit:
        return
    raise AssertionError("bio wiring on a backbone without populations should fail")
