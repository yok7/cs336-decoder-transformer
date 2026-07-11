import torch

from cs336_basics.model import DecoderOnlyTransformer, TransformerConfig


def test_model_runs_without_residual_connections():
    config = TransformerConfig(vocab_size=259, max_seq_len=12, n_layers=2, n_heads=4, dim=32, dropout=0.0, use_residual=False)
    model = DecoderOnlyTransformer(config)
    x = torch.randint(0, config.vocab_size, (2, 12))
    y = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None
    loss.backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
