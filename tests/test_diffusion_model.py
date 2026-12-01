import pytest
import torch
from src.diffusion.model import TinyUNet, count_params


def test_output_shape():
    """Çıktı şekli girdiyle aynı olmalı."""
    torch.manual_seed(42)
    model = TinyUNet(base=32, mults=(1, 2, 4))
    x = torch.randn(2, 3, 32, 32)
    t = torch.rand(2)
    v = model(x, t)
    assert v.shape == x.shape


def test_backward():
    """Geri yayılım çalışmalı."""
    torch.manual_seed(42)
    model = TinyUNet(base=32, mults=(1, 2, 4))
    x = torch.randn(2, 3, 32, 32)
    t = torch.rand(2)
    v = model(x, t)
    loss = v.sum()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None


def test_checkpoint_consistency():
    """checkpoint=True ve False aynı çıktıyı vermeli (aynı tohum)."""
    torch.manual_seed(42)
    model1 = TinyUNet(base=32, mults=(1, 2, 4), checkpoint=False)
    torch.manual_seed(42)
    model2 = TinyUNet(base=32, mults=(1, 2, 4), checkpoint=True)

    # Ağırlıkları kopyala
    model2.load_state_dict(model1.state_dict())

    x = torch.randn(2, 3, 32, 32)
    t = torch.rand(2)

    v1 = model1(x, t)
    v2 = model2(x, t)

    assert torch.allclose(v1, v2, atol=1e-5)


def test_cond_with_n_classes():
    """n_classes>0 ile cond kabul etmeli."""
    torch.manual_seed(42)
    model = TinyUNet(base=32, mults=(1, 2, 4), n_classes=10)
    x = torch.randn(2, 3, 32, 32)
    t = torch.rand(2)
    cond = torch.randint(0, 10, (2,))
    v = model(x, t, cond=cond)
    assert v.shape == x.shape


def test_param_count():
    """Parametre sayısı 8M'dan az olmalı."""
    torch.manual_seed(42)
    model = TinyUNet(base=32, mults=(1, 2, 4))
    n_params = count_params(model)
    assert n_params < 8_000_000
