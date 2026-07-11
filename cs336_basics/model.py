from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .attn_res import AttnResLite
from .attention import CausalSelfAttention
from .kv_cache import LayerKVCache
from .layers import RMSNorm, SwiGLU


@dataclass
class TransformerConfig:
    vocab_size: int = 259
    max_seq_len: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dim: int = 256
    dropout: float = 0.1
    use_rope: bool = True
    use_attn_res: bool = False


class DecoderBlock(nn.Module):
    """Decoder-only Transformer 的基本块：PreNorm + Attention + FFN。"""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.dim)
        self.attn = CausalSelfAttention(
            dim=config.dim,
            n_heads=config.n_heads,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            use_rope=config.use_rope,
        )
        self.ffn_norm = RMSNorm(config.dim)
        self.ffn = SwiGLU(config.dim, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        # block 内部仍使用标准残差连接；AttnRes-lite 改造的是 block 之间的表示路由。
        attn_out = self.attn(self.attn_norm(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + attn_out
        ffn_out = self.ffn(self.ffn_norm(x))
        x = x + ffn_out
        return x


class DecoderOnlyTransformer(nn.Module):
    """手写 Decoder-only Transformer 语言模型。

    输入 token ids，输出每个位置预测下一个 token 的 logits。
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.attn_res_mixers = nn.ModuleList(
            [AttnResLite(config.dim) for _ in range(max(0, config.n_layers - 1))] if config.use_attn_res else []
        )
        self.final_norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        # 权重共享：输入 embedding 和输出分类头共用参数，语言模型常用技巧。
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[LayerKVCache] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len and kv_caches is None:
            raise ValueError(f"seq_len={seq_len} 超过 max_seq_len={self.config.max_seq_len}")

        x = self.token_embedding(input_ids)
        x = self.dropout(x)

        if kv_caches is None:
            kv_caches = [None] * len(self.blocks)  # type: ignore[list-item]

        # history 保存 token embedding 与此前 block 输出，供 AttnRes-lite 沿深度做选择。
        history = [x]
        for layer_index, (block, cache) in enumerate(zip(self.blocks, kv_caches)):
            if self.config.use_attn_res and layer_index > 0:
                x = self.attn_res_mixers[layer_index - 1](history)
            x = block(x, kv_cache=cache, start_pos=start_pos)
            history.append(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)

        if max_new_tokens <= 0:
            return input_ids
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be a positive integer or None")

        if not use_kv_cache:
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.config.max_seq_len :]
                logits, _ = self(context)
                next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
                input_ids = torch.cat([input_ids, next_id], dim=1)
            return input_ids

        caches = [LayerKVCache() for _ in self.blocks]
        # 先把 prompt 全部喂进去，建立缓存。
        logits, _ = self(input_ids, kv_caches=caches, start_pos=0)
        next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
        input_ids = torch.cat([input_ids, next_id], dim=1)

        for step in range(1, max_new_tokens):
            logits, _ = self(next_id, kv_caches=caches, start_pos=input_ids.size(1) - 1)
            next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
