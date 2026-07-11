from __future__ import annotations

import torch


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算 RoPE 的 cos/sin 缓存。

    RoPE 的核心思想：不显式加位置向量，而是在 Q/K 的偶数-奇数维度上做旋转，
    让注意力分数天然携带相对位置信息。
    """

    if head_dim % 2 != 0:
        raise ValueError("RoPE 要求 head_dim 为偶数")

    half_dim = head_dim // 2 #得到配对的个数
    positions = torch.arange(seq_len, device=device, dtype=torch.float32) #位置索引，长度seq_len
    dim_ids = torch.arange(half_dim, device=device, dtype=torch.float32) #维度索引，长度half_dim
    inv_freq = base ** (-dim_ids / half_dim)
    angles = torch.outer(positions, inv_freq)  # [序列长度, D/2]
    return torch.cos(angles), torch.sin(angles)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """词向量[a, b, c, d]->[-b, a, -d, c]提前构造好了旋转公式中需要的[-b,a]"""

    #
    x = x.reshape(*x.shape[:-1], -1, 2) #对x的最后一个维度（词向量维度）两两分组
    x1, x2 = x[..., 0], x[..., 1]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 Q 或 K 应用 RoPE。

    x:   [B, H, T, D] B是几个句子，H是注意力头数量，T是该头下token数量，
    cos: [T, D/2]
    sin: [T, D/2]
    """

    cos = torch.repeat_interleave(cos, repeats=2, dim=-1)[None, None, :, :]
    sin = torch.repeat_interleave(sin, repeats=2, dim=-1)[None, None, :, :]
    # x * cos -> (a cosθ, b cosθ)；
    # rotate_half(x) * sin -> (-b sinθ, a sinθ)
    # (a cosθ - b sinθ,b cosθ + a sinθ)
    return x * cos + rotate_half(x) * sin

