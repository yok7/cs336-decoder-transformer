from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from cs336_basics.checkpoint import load_checkpoint
from cs336_basics.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 KV cache 开关的生成耗时")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/decoder_transformer.pt")
    parser.add_argument("--prompt", type=str, default="Decoder-only Transformer")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = ByteTokenizer()
    model, _ = load_checkpoint(args.checkpoint, map_location=device)
    model.to(device)
    input_ids = torch.tensor([tokenizer.encode(args.prompt, add_bos=True)], dtype=torch.long, device=device)

    for use_cache in [False, True]:
        torch.cuda.synchronize() if device == "cuda" else None
        start = time.time()
        _ = model.generate(input_ids, args.max_new_tokens, temperature=0.8, top_k=50, use_kv_cache=use_cache)
        torch.cuda.synchronize() if device == "cuda" else None
        print(f"use_kv_cache={use_cache} elapsed={time.time() - start:.3f}s")


if __name__ == "__main__":
    main()
