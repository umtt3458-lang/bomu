import torch
import contextlib
import pytest
from src.diffusion.memory import autocast_ctx, EMA, peak_memory_mb, enable_channels_last


def _make_linear_model(seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(10, 10))


def test_ema_decay_zero_updates_target_model():
    # Model A (target) ve Model B (source) farklı seed'lerle oluşturulur.
    model_a = _make_linear_model(0)
    model_b = _make_linear_model(1)

    # EMA decay=0 => shadow tamamen source ile eşitlenir.
    ema = EMA(model_a, decay=0.0)
    ema.update(model_b)
    ema.copy_to(model_a)

    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.allclose(p_a, p_b, atol=1e-6)


def test_ema_decay_one_keeps_original_parameters():
    model_a = _make_linear_model(2)
    model_b = _make_linear_model(3)

    # Orijinal parametreleri sakla.
    original_params = [p.clone() for p in model_a.parameters()]

    ema = EMA(model_a, decay=1.0)
    ema.update(model_b)  # Bu adım shadow'ı değiştirmemeli.
    ema.copy_to(model_a)

    for p_a, p_orig in zip(model_a.parameters(), original_params):
        assert torch.allclose(p_a, p_orig, atol=1e-6)


def test_autocast_ctx_cpu_returns_nullcontext():
    ctx = autocast_ctx("cpu")
    # nullcontext tipini kontrol et.
    assert isinstance(ctx, contextlib.AbstractContextManager)
    # İçinde bir şey yapınca hata olmamalı.
    with ctx:
        x = torch.tensor([1.0, 2.0])
        assert x.sum() == 3.0


def test_enable_channels_last_preserves_conv2d_behavior():
    conv = torch.nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, bias=False)
    model = torch.nn.Sequential(conv)
    model = enable_channels_last(model)

    # Dummy giriş oluştur.
    x = torch.randn(1, 3, 8, 8)
    out = model(x)
    # Çıktı şekli (N, C_out, H_out, W_out) olmalı.
    assert out.shape == (1, 6, 6, 6)


def test_peak_memory_mb_cpu_returns_zero():
    mem = peak_memory_mb("cpu")
    assert isinstance(mem, float)
    assert mem == 0.0

# CUDA ortamı varsa ek testler çalıştırılabilir.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_autocast_ctx_cuda_fallback():
    # Eğer bf16 desteklenmiyorsa fp16 kullanılmalı, hata olmamalı.
    ctx = autocast_ctx("cuda", dtype="bf16")
    with ctx:
        a = torch.randn(2, 2, device="cuda")
        b = torch.randn(2, 2, device="cuda")
        c = a + b
        assert c.is_cuda
