from __future__ import annotations

from pathlib import Path

import torch

from .tokenizer import ByteTokenizer


DEFAULT_TINY_TEXT = """
Decoder-only Transformer 是一种只使用解码器堆叠的语言模型结构。
它通过因果注意力预测下一个 token，因此不能看见未来位置。
This tiny corpus is only for smoke testing. A real run should use TinyStories or OpenWebText.
PyTorch tensor operations, matrix multiplication, softmax attention, and residual connections are the core ideas.
"""


def load_text(path: str | None) -> str:
    if path is None:
        return DEFAULT_TINY_TEXT * 200
    return Path(path).read_text(encoding="utf-8")


def split_train_val_text(text: str, val_fraction: float = 0.05) -> tuple[str, str]:
    """Split text by position so validation text does not overlap training text."""

    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be in (0, 0.5)")
    split_idx = int(len(text) * (1 - val_fraction))
    if split_idx < 1 or split_idx >= len(text):
        raise ValueError("text is too short to split into train and validation parts")
    return text[:split_idx], text[split_idx:]


class TokenDataset:
    """把长 token 序列切成训练样本。

    x = tokens[i : i+T]
    y = tokens[i+1 : i+T+1]
    """

    def __init__(self, text: str, tokenizer: ByteTokenizer, seq_len: int):
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(ids) <= seq_len + 1:
            ids = ids * ((seq_len + 2) // max(1, len(ids)) + 1)
        self.tokens = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    def get_batch(self, batch_size: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.tokens) - self.seq_len - 1
        starts = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([self.tokens[i : i + self.seq_len] for i in starts])
        y = torch.stack([self.tokens[i + 1 : i + self.seq_len + 1] for i in starts])
        return x.to(device), y.to(device)
