from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cs336_basics.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="训练一个手写 Decoder-only Transformer")
    parser.add_argument("--text_file", type=str, default=None, help="训练文本路径；不传则使用内置小语料冒烟测试")
    parser.add_argument("--out_ckpt", type=str, default="checkpoints/decoder_transformer.pt")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no_rope", action="store_true")
    parser.add_argument("--attn_res_lite", action="store_true", help="启用跨 Transformer block 的 Attention Residuals 简化实现")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    kwargs = vars(args)
    kwargs["use_rope"] = not kwargs.pop("no_rope")
    kwargs["use_attn_res"] = kwargs.pop("attn_res_lite")
    train(**kwargs)


if __name__ == "__main__":
    main()
