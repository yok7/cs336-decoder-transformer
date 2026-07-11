from __future__ import annotations

import math

import torch
from torch import nn

from .kv_cache import LayerKVCache
from .rope import apply_rope, precompute_rope_cache


class CausalSelfAttention(nn.Module):
    """手写 causal self-attention。

    禁止用 torch.nn.MultiheadAttention，这里直接用 matmul + softmax 实现。
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float = 0.0,
        use_rope: bool = True,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("dim 必须能整除 n_heads")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_seq_len = max_seq_len
        self.use_rope = use_rope

        self.q_proj = nn.Linear(dim, dim, bias=False) # 初始化QKV矩阵，维度不变
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False) #多个 head 合并以后再经过一次线性变换，重新融合信息
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # 下三角 mask：训练时一次输入完整序列，必须禁止看未来 token
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        # (batch, seq_len, dim)->(batch, heads, seq_len, head_dim)
        return x.view(bsz, seq_len, self.n_heads, dim // self.n_heads).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_heads, seq_len, head_dim = x.shape
        # _split_heads反过程
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, n_heads * head_dim)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        past_len = 0 if kv_cache is None else kv_cache.length

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        # 旋转位置编码
        if self.use_rope:
            cos, sin = precompute_rope_cache(
                start_pos + seq_len,
                self.head_dim,
                device=x.device,
            )
            cos = cos[start_pos : start_pos + seq_len]
            sin = sin[start_pos : start_pos + seq_len]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            # 生成阶段：把当前 token 的 K/V 追加到历史缓存。
            if start_pos != past_len:
                raise ValueError(f"KV cache start_pos={start_pos} must equal cached length={past_len}")
            k, v = kv_cache.append(k, v)

        #注意力计算：
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if kv_cache is None:
            # 训练阶段：完整序列用标准 causal mask。
            mask = self.causal_mask[:seq_len, :seq_len]
            attn_scores = attn_scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        else:
            # Cache 分支同样需要因果掩码：prefill 时不能让前面 token 看见未来。
            key_positions = torch.arange(k.size(2), device=x.device)
            query_positions = start_pos + torch.arange(seq_len, device=x.device)
            cache_mask = key_positions[None, :] <= query_positions[:, None]
            attn_scores = attn_scores.masked_fill(~cache_mask[None, None, :, :], float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        y = torch.matmul(attn_weights, v)
        y = self._merge_heads(y)
        return self.resid_dropout(self.out_proj(y))
