from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LayerKVCache:
    """单层注意力的 KV cache。

    k/v 的形状均为 [B, H, T_cache, D]。
    生成阶段每次只输入最后一个 token，把新的 K/V 追加到缓存里，避免重复算历史 token。
    """

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None

    @property
    def length(self) -> int:
        """Return the number of cached tokens (0 before prefill)."""

        return 0 if self.k is None else self.k.size(2)

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k, self.v = k_new, v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=2)
            self.v = torch.cat([self.v, v_new], dim=2)
        return self.k, self.v
