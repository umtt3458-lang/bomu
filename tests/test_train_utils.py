import torch

from src.diffusion.model import TinyUNet
from src.diffusion.train_utils import (cosine_warmup_lr, edge_loss, sample_t_logit_normal,
                                       train_loop)


def test_logit_normal_range():
    t = sample_t_logit_normal(1000, "cpu")
    assert t.shape == (1000,) and 0 < t.min() and t.max() < 1


def test_edge_loss_zero_on_equal():
    x = torch.randn(2, 3, 8, 8)
    assert edge_loss(x, x).item() == 0
    assert edge_loss(x, torch.zeros_like(x)).item() > 0


def test_lr_warmup_then_decay():
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    lrs = [cosine_warmup_lr(opt, s, 100, 10) for s in (0, 9, 50, 100)]
    assert lrs[0] < lrs[1] == 1.0 > lrs[2] > lrs[3]


def test_train_loop_short():
    torch.manual_seed(0)
    model = TinyUNet()
    x = torch.randn(4, 3, 32, 32)
    ema, hist = train_loop(model, lambda: (x, None), minutes=1.0, max_steps=20, edge_weight=0.1)
    assert 0 < hist["steps"] <= 20
    assert all(torch.isfinite(torch.tensor(hist["losses"])))
    ema.copy_to(model)
