import torch

from cs336_basics.optim import AdamW


def test_adamw_updates_parameter():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    opt = AdamW([p], lr=1e-2, weight_decay=0.0)
    loss = (p**2).sum()
    loss.backward()
    old = p.detach().clone()
    opt.step()
    assert not torch.allclose(old, p.detach())

