import torch

from cs336_basics.attention import CausalSelfAttention


def test_causal_mask_prevents_future_leakage():
    torch.manual_seed(0)
    attn = CausalSelfAttention(dim=32, n_heads=4, max_seq_len=8, dropout=0.0)
    attn.eval()
    x1 = torch.randn(1, 8, 32)
    x2 = x1.clone()
    x2[:, 5:, :] += 1000.0  # 大幅修改未来 token
    y1 = attn(x1)
    y2 = attn(x2)
    # 第 0~4 个位置不能看未来，因此输出应保持一致。
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-4)

