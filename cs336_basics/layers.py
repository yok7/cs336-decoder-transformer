from __future__ import annotations

import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    """RMSNorm：现代大模型常用的归一化层。

    与 LayerNorm 不同，RMSNorm 不减均值，只用均方根做缩放，计算更简单。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()# 必须调用父类初始化，否则注册失效
        self.eps = eps #极小正数，防止除零，forward中使用
        self.weight = nn.Parameter(torch.ones(dim)) #定义可训练参数：长度为 dim 的一维数组

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 算出缩放系数rms = 1 / sqrt( mean(x^2) + eps )，让x * rms均方根为1
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x * rms


class SwiGLU(nn.Module):
    """SwiGLU 前馈网络。

    结构：down_proj(silu(gate_proj(x)) * up_proj(x))
    这是 LLaMA 等模型常见的 FFN 写法，比原始 Transformer 的 ReLU FFN 更现代。
    """

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        if hidden_dim is None:  #hidden_dim升维后的宽度
            # 约等于 4*dim 的参数量，但用 2/3 系数适配门控结构。
            hidden_dim = int(8 * dim / 3)
            hidden_dim = 256 * math.ceil(hidden_dim / 256) #向上取整到 256 的倍数，Tensor Core 计算效率最高

        #全连接层，用于产生两份扩维特征
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        #用于降维
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) #生成掩码张量，将某些元素强制为0（仅本次前向传播为0，梯度为0本次参数不更新）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(x))

