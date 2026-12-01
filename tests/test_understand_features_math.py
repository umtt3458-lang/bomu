import torch

from src.understand.features_math import (N_COLOR, N_EDGE, N_WAVELET, extract_math_features,
                                           feature_dim)


def test_shape_and_finite():
    x = torch.rand(10, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    out = extract_math_features(x)
    assert out.shape == (10, feature_dim())
    assert feature_dim() == N_COLOR + N_WAVELET + N_EDGE == 244
    assert torch.isfinite(out).all()
    assert out.dtype == torch.float32


def test_deterministic_and_batch_invariant():
    x = torch.rand(100, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    a = extract_math_features(x, batch_size=3)
    b = extract_math_features(x, batch_size=100)
    c = extract_math_features(x, batch_size=100)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.equal(b, c)


def test_constant_image_has_no_edges_or_wavelet_detail():
    x = torch.full((2, 3, 32, 32), 0.5)
    out = extract_math_features(x)
    # ilk 55 sütun renk (sıfır değil); gerisi dalgacık+kenar sıfır olmalı
    assert torch.allclose(out[:, N_COLOR:], torch.zeros_like(out[:, N_COLOR:]), atol=1e-6)
    assert out[:, :N_COLOR].abs().sum() > 0


def _hist_per_bin(out):
    h = out[:, N_COLOR + N_WAVELET:N_COLOR + N_WAVELET + 128].reshape(-1, 8, 16)
    return h.sum(dim=2)  # (N,8)


def test_edge_orientation():
    rows = ((torch.arange(32) // 4) % 2).float()
    horiz = rows[:, None].expand(32, 32)   # yatay çizgiler -> dikey gradyan (yön ~ pi/2: kutu 3-4)
    vert = rows[None, :].expand(32, 32)    # dikey çizgiler -> yatay gradyan (yön ~ 0: kutu 0 ve 7)
    x = torch.stack([horiz, vert])[:, None].expand(2, 3, 32, 32).contiguous()
    h = _hist_per_bin(extract_math_features(x))
    assert (h[0, 3] + h[0, 4]) / h[0].sum() > 0.99
    assert (h[1, 0] + h[1, 7]) / h[1].sum() > 0.99
