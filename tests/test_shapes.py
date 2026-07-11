import torch

from cs336_basics.model import DecoderOnlyTransformer, TransformerConfig


def test_model_shapes():
    config = TransformerConfig(vocab_size=259, max_seq_len=16, n_layers=2, n_heads=4, dim=64)
    model = DecoderOnlyTransformer(config)
    x = torch.randint(0, config.vocab_size, (3, 16))
    y = torch.randint(0, config.vocab_size, (3, 16))
    logits, loss = model(x, targets=y)
    assert logits.shape == (3, 16, config.vocab_size)
    assert loss is not None

