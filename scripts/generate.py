from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cs336_basics.generate import generate_text


def main() -> None:
    parser = argparse.ArgumentParser(description="用训练好的 Decoder-only Transformer 生成文本")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/decoder_transformer.pt")
    parser.add_argument("--prompt", type=str, default="Decoder-only Transformer")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--no_kv_cache", action="store_true")
    args = parser.parse_args()
    print(
        generate_text(
            checkpoint=args.checkpoint,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            use_kv_cache=not args.no_kv_cache,
        )
    )


if __name__ == "__main__":
    main()
