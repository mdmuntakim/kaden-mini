import torch
from model.layers import build_rope_cache, apply_rotary_emb

def test_rope_shapes_and_finite():
    cos, sin = build_rope_cache(8, 16, 10000.0, torch.device("cpu"))
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 8, 16)
    qr, kr = apply_rotary_emb(q, k, cos, sin)
    assert qr.shape == q.shape
    assert kr.shape == k.shape
    assert torch.isfinite(qr).all()
    assert torch.isfinite(kr).all()
