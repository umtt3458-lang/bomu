import torch
import pytest
from src.understand.probe import signed_sqrt, RidgeProbe, select_and_score


def test_signed_sqrt():
    x = torch.tensor([-4.0, -0.25, 0.0, 0.25, 9.0])
    expected = torch.tensor([-2.0, -0.5, 0.0, 0.5, 3.0])
    out = signed_sqrt(x)
    assert torch.allclose(out, expected)


def _generate_synthetic(num_classes=4, dim=20, samples_per_class=200, seed=42):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(num_classes, dim, generator=g) * 3.0
    X_list = []
    y_list = []
    for cls in range(num_classes):
        Xc = means[cls] + torch.randn(samples_per_class, dim, generator=g)
        X_list.append(Xc)
        y_list.append(torch.full((samples_per_class,), cls, dtype=torch.long))
    X = torch.cat(X_list, dim=0)
    y = torch.cat(y_list, dim=0)
    # karıştır
    perm = torch.randperm(X.size(0), generator=g)
    return X[perm], y[perm]


def test_ridge_probe_accuracy():
    # veri üret
    X, y = _generate_synthetic()
    # eğitim/validasyon/test böl
    N = X.size(0)
    train_end = int(0.6 * N)
    val_end = int(0.8 * N)
    Xtr, ytr = X[:train_end], y[:train_end]
    Xval, yval = X[train_end:val_end], y[train_end:val_end]
    Xte, yte = X[val_end:], y[val_end:]
    lams = [0.1, 1.0, 10.0]
    result = select_and_score(Xtr, ytr, Xval, yval, Xte, yte, lams)
    # en iyi lambda listeden olmalı
    assert result["best_lam"] in lams
    # doğrulama ve test doğrulukları yüksek olmalı
    assert result["val_acc"] > 0.95
    assert result["test_acc"] > 0.95
    # her lambda için doğrulama skoru mevcut
    for lam in lams:
        assert lam in result["val_acc_by_lam"]
