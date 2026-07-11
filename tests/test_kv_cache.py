import torch

from cs336_basics.kv_cache import LayerKVCache
from cs336_basics.model import DecoderOnlyTransformer, TransformerConfig


def make_model() -> DecoderOnlyTransformer:
    torch.manual_seed(7)
    model = DecoderOnlyTransformer(
        TransformerConfig(vocab_size=259, max_seq_len=16, n_layers=2, n_heads=4, dim=32, dropout=0.0)
    )
    return model.eval()


def test_kv_cache_prefill_matches_full_forward():
    model = make_model()
    input_ids = torch.randint(0, 259, (2, 8))
    full_logits, _ = model(input_ids)
    cached_logits, _ = model(input_ids, kv_caches=[LayerKVCache() for _ in model.blocks], start_pos=0)
    assert torch.allclose(full_logits, cached_logits, atol=1e-5, rtol=1e-5)


def test_kv_cache_next_token_matches_full_forward():
    model = make_model()
    input_ids = torch.randint(0, 259, (1, 8))
    caches = [LayerKVCache() for _ in model.blocks]
    _ = model(input_ids[:, :7], kv_caches=caches, start_pos=0)
    cached_logits, _ = model(input_ids[:, 7:], kv_caches=caches, start_pos=7)
    full_logits, _ = model(input_ids)
    assert torch.allclose(cached_logits[:, -1], full_logits[:, -1], atol=1e-5, rtol=1e-5)
