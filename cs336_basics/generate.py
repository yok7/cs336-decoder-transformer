from __future__ import annotations

import torch

from .checkpoint import load_checkpoint
from .tokenizer import ByteTokenizer


def generate_text(
    checkpoint: str,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    use_kv_cache: bool = True,
    device: str | None = None,
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = ByteTokenizer()
    model, _ = load_checkpoint(checkpoint, map_location=device)
    model.to(device)

    input_ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long, device=device)
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=use_kv_cache,
    )[0].tolist()
    return tokenizer.decode(output_ids)

