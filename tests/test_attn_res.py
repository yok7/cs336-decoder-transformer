import torch

from cs336_basics.attn_res import AttnResLite
from cs336_basics.model import DecoderOnlyTransformer, TransformerConfig


def test_attn_res_lite_shape_and_backward() -> None:
    mixer = AttnResLite(dim=32)
    history = [torch.randn(2, 12, 32, requires_grad=True) for _ in range(3)]
    output = mixer(history)
    assert output.shape == (2, 12, 32)
    output.square().mean().backward()
    assert mixer.pseudo_query.grad is not None


def test_model_runs_with_attn_res_lite() -> None:
    config = TransformerConfig(vocab_size=259, max_seq_len=12, n_layers=3, n_heads=4, dim=32, dropout=0.0, use_attn_res=True)
    model = DecoderOnlyTransformer(config)
    x = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None
    loss.backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
