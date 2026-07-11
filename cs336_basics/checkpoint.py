from __future__ import annotations

from pathlib import Path

import torch

from .model import DecoderOnlyTransformer, TransformerConfig


def save_checkpoint(path: str, model: DecoderOnlyTransformer, optimizer=None, step: int = 0) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config.__dict__,
        "model": model.state_dict(),
        "step": step,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str | torch.device = "cpu") -> tuple[DecoderOnlyTransformer, dict]:
    payload = torch.load(path, map_location=map_location)
    config = TransformerConfig(**payload["config"])
    model = DecoderOnlyTransformer(config)
    model.load_state_dict(payload["model"])
    return model, payload

