import torch
import pytest
from src.understand.patch_dict import PatchDictionary, fit_whitening, sample_patches, kmeans


def test_sample_patches_shape_and_norm():
    torch.manual_seed(0)
    x = torch.randn(10, 3, 32, 32)
    patches = sample_patches(x, n_patches=20, patch=6, seed=42)
    assert patches.shape == (20, 3 * 6 * 6)
    # her yama sıfır ortalama ve yaklaşık birim varyansa sahip olmalı
    means = patches.mean(dim=1)
    vars = patches.var(dim=1, unbiased=False)
    assert torch.allclose(means, torch.zeros_like(means), atol=1e-5)
    assert torch.allclose(vars, torch.ones_like(vars), atol=0.2)


def test_fit_whitening_covariance():
    torch.manual_seed(0)
    # küçük bir boyut, hızlı test
    D = 12
    M = 200
    P = torch.randn(M, D)
    mean, W = fit_whitening(P, eps=1e-3)
    Pw = (P - mean) @ W.t()
    cov = (Pw.t() @ Pw) / M
    I = torch.eye(D)
    assert torch.allclose(cov, I, atol=0.1)


def test_kmeans_reproducibility():
    torch.manual_seed(0)
    P = torch.randn(100, 15)
    c1 = kmeans(P, k=5, iters=10, seed=123)
    c2 = kmeans(P, k=5, iters=10, seed=123)
    assert torch.allclose(c1, c2)


def test_patch_dictionary_fit_and_transform():
    torch.manual_seed(0)
    # çok küçük veri seti
    N = 32
    x = torch.randn(N, 3, 32, 32)
    pd = PatchDictionary(k=8, patch=6, stride=1, pool=3, n_patches=500, seed=7)
    pd.fit(x)
    # aynı tohumla ikinci kez oluşturulan sözlük aynı merkezlere sahip olmalı
    pd2 = PatchDictionary(k=8, patch=6, stride=1, pool=3, n_patches=500, seed=7)
    pd2.fit(x)
    assert torch.allclose(pd.centroids_, pd2.centroids_, atol=1e-5)
    # transform çıktısı kontrolü
    out = pd.transform(x, batch_size=16)
    assert out.shape == (N, 8 * 3 * 3)
    # negatif değer olmamalı
    assert (out >= 0).all()


def test_kmeans_empty_cluster_shape():
    import torch
    from src.understand.patch_dict import kmeans
    P = torch.zeros(50, 4)  # degenerate: forces empty clusters
    c = kmeans(P, 8, iters=3, seed=0)
    assert c.shape == (8, 4)
