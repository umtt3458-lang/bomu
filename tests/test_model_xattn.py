import torch
import pytest
from src.diffusion.model_xattn import XAttnUNet, token_dropout, count_params
from src.diffusion.memory import enable_channels_last


def test_xattn_unet_shapes_and_forward():
    # Küçük bir model ile test et (hızlı CPU testi için base küçük tutulabilir)
    model = XAttnUNet(base=32, tok_dim=32, n_tok=4, mults=(1, 2, 4))
    model.eval()
    
    B = 2
    x = torch.randn(B, 3, 32, 32)
    t = torch.tensor([0.5, 0.8])
    tokens = torch.randn(B, 4, 32)
    
    # 1. tokens verilmiş forward
    out = model(x, t, tokens=tokens)
    assert out.shape == (B, 3, 32, 32), f"Beklenen şekil (2, 3, 32, 32), alınan {out.shape}"
    
    # 2. tokens=None ile forward (CFG null token kolu)
    out_none = model(x, t, tokens=None)
    assert out_none.shape == (B, 3, 32, 32)
    
    # 3. Parametre sayımı
    n_p = count_params(model)
    assert n_p > 0


def test_xattn_unet_backward_and_nan():
    model = XAttnUNet(base=16, tok_dim=16, n_tok=4, mults=(1, 2))
    model.train()
    
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    t = torch.tensor([0.2, 0.5])
    tokens = torch.randn(2, 4, 16, requires_grad=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    
    out = model(x, t, tokens=tokens)
    loss = out.sum()
    loss.backward()
    
    assert not torch.isnan(x.grad).any()
    assert not torch.isnan(tokens.grad).any()
    
    for p in model.parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any()


def test_token_dropout():
    tokens = torch.ones(10, 4, 16)
    dropped = token_dropout(tokens, p=1.0)
    assert torch.all(dropped == 0)
    
    kept = token_dropout(tokens, p=0.0)
    assert torch.all(kept == 1)


def test_channels_last_and_autocast():
    device = "cpu"
    model = XAttnUNet(base=16, tok_dim=16, n_tok=4, mults=(1, 2))
    enable_channels_last(model)
    
    x = torch.randn(1, 3, 32, 32)
    t = torch.tensor([0.1])
    
    with torch.autocast(device_type="cpu", enabled=False):
        out = model(x, t, tokens=None)
        assert out.shape == (1, 3, 32, 32)
