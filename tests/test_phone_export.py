import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import flymind as fm


def test_segment_info_export_safe_matches_cummax():
    torch.manual_seed(0)
    reset = (torch.rand(3, 37) < 0.15).long()
    reset[:, 0] = 1
    fm.EXPORT_SAFE = False
    pos0, mask0 = fm.segment_info(reset)
    fm.EXPORT_SAFE = True
    try:
        pos1, mask1 = fm.segment_info(reset)
    finally:
        fm.EXPORT_SAFE = False
    assert torch.equal(pos0, pos1) and torch.equal(mask0, mask1)


def test_sdpa_export_safe_matches_torch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 11, 8) for _ in range(3))
    mask = torch.ones(11, 11, dtype=torch.bool).tril()
    ref = fm.sdpa(q, k, v, attn_mask=mask)
    fm.EXPORT_SAFE = True
    try:
        out = fm.sdpa(q, k, v, attn_mask=mask)
    finally:
        fm.EXPORT_SAFE = False
    assert torch.allclose(ref, out, atol=1e-5)
