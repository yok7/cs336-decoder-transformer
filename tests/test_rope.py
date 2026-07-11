import torch

from cs336_basics.rope import apply_rope, precompute_rope_cache


def test_rope_shape_and_norm():
    x = torch.randn(2, 4, 8, 16)
    cos, sin = precompute_rope_cache(seq_len=8, head_dim=16)
    print("cos.shape:", cos.shape)
    print("sin.shape:", sin.shape)

    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    # 旋转不应该改变每对维度的整体范数。
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)

