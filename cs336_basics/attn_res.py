"""一个适合小模型实验的 Attention Residuals 简化实现。"""

from __future__ import annotations

import math

import torch
from torch import nn

from .layers import RMSNorm


class AttnResLite(nn.Module):
    """沿 Transformer 深度方向，对此前的 hidden states 做注意力聚合。

    完整 AttnRes 会在每个 attention/MLP 子层维护跨 block 的表示。本实现为了
    保持小项目清晰，把每个 Transformer block 当成一个 block：进入第 l 个 block
    前，使用一个可学习 pseudo-query 从 token embedding 和前 l-1 个 block 输出中
    为每个 token 选择信息来源。
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.pseudo_query = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.pseudo_query, mean=0.0, std=0.02)
        self.scale = math.sqrt(dim)

    def forward(self, history: list[torch.Tensor]) -> torch.Tensor:
        """history 中每个张量均为 [B, T, D]，返回相同 shape 的混合表示。"""

        if not history:
            raise ValueError("AttnRes-lite requires at least one previous hidden state")
        values = torch.stack(history, dim=0)  # [L, B, T, D]，L 是已可用的层数
        keys = self.norm(values)
        scores = torch.einsum("d,lbtd->lbt", self.pseudo_query, keys) / self.scale
        weights = torch.softmax(scores, dim=0)  # 每个 token 在层深度维度上归一化
        return torch.einsum("lbt,lbtd->btd", weights, values)
