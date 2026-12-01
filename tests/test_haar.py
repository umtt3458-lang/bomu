import numpy as np
import pytest
from src.haar import haar2d, ihaar2d


def test_inverse_reconstruction_accuracy():
    rng = np.random.default_rng(42)
    img = rng.random((32, 32, 3), dtype=np.float64)
    ll, lh, hl, hh = haar2d(img)
    rec = ihaar2d(ll, lh, hl, hh)
    # Maksimum mutlak hata 1e-9 altında olmalı
    assert np.max(np.abs(img - rec)) < 1e-9


def test_energy_conservation():
    rng = np.random.default_rng(0)
    img = rng.random((32, 32), dtype=np.float64)
    ll, lh, hl, hh = haar2d(img)
    original_energy = np.sum(img ** 2)
    transformed_energy = (
        np.sum(ll ** 2) + np.sum(lh ** 2) + np.sum(hl ** 2) + np.sum(hh ** 2)
    )
    assert np.allclose(original_energy, transformed_energy, atol=1e-12)


def test_odd_dimension_raises():
    img_even = np.zeros((8, 8))
    # Çift boyutlu olması gerekir, tek boyutlu bir eksen hata fırlatmalı
    img_odd_h = np.zeros((7, 8))
    img_odd_w = np.zeros((8, 7))
    with pytest.raises(ValueError):
        haar2d(img_odd_h)
    with pytest.raises(ValueError):
        haar2d(img_odd_w)
    # Ters dönüşümde de aynı kontrol geçerli olmalı
    ll, lh, hl, hh = haar2d(img_even)
    with pytest.raises(ValueError):
        ihaar2d(ll[:, :-1], lh, hl, hh)  # şekil uyumsuzluğu
