import time

import torch

from src.understand.common import load_cifar10, Timer, get_device, set_seed


def test_device():
    dev = get_device()
    assert isinstance(dev, torch.device)
    # cihazın cuda ya da cpu olması yeterli
    assert str(dev) in ("cpu", "cuda")


def test_seed_reproducibility():
    seed = 1234
    data1 = load_cifar10(root="./data", n_train=8, n_val=4, n_test=5, seed=seed, synthetic=True)
    data2 = load_cifar10(root="./data", n_train=8, n_val=4, n_test=5, seed=seed, synthetic=True)
    for key in data1:
        assert torch.equal(data1[key], data2[key]), f"{key} not equal"


def test_shapes_and_ranges():
    seed = 42
    n_train, n_val, n_test = 10, 6, 7
    data = load_cifar10(root="./data", n_train=n_train, n_val=n_val, n_test=n_test, seed=seed, synthetic=True)
    # shape ve dtype kontrolleri
    assert data["x_train"].shape == (n_train, 3, 32, 32)
    assert data["x_train"].dtype == torch.float32
    assert data["y_train"].shape == (n_train,)
    assert data["y_train"].dtype == torch.int64
    # değer aralığı
    assert torch.all(data["x_train"] >= 0.0) and torch.all(data["x_train"] <= 1.0)
    # etiket aralığı 0-9
    assert torch.all((data["y_train"] >= 0) & (data["y_train"] <= 9))
    # val ve test aynı kontrolleri geçsin
    for split in ["val", "test"]:
        assert data[f"x_{split}"].shape[0] == (n_val if split == "val" else n_test)
        assert data[f"x_{split}"].dtype == torch.float32
        assert torch.all(data[f"x_{split}"] >= 0.0) and torch.all(data[f"x_{split}"] <= 1.0)
        assert torch.all((data[f"y_{split}"] >= 0) & (data[f"y_{split}"] <= 9))


def test_timer():
    with Timer() as t:
        time.sleep(0.2)
    # ölçülen süre 0.2 saniyeden az olmamalı (küçük tolerans)
    assert t.seconds >= 0.15


def test_split_cifar_arrays_shapes_and_disjoint():
    import numpy as np
    from src.understand.common import split_cifar_arrays
    rng = np.random.RandomState(0)
    tr = rng.randint(0, 256, size=(200, 32, 32, 3), dtype=np.uint8)
    te = rng.randint(0, 256, size=(50, 32, 32, 3), dtype=np.uint8)
    ytr, yte = rng.randint(0, 10, 200), rng.randint(0, 10, 50)
    d = split_cifar_arrays(tr, ytr, te, yte, 100, 40, 30, seed=1)
    assert d["x_train"].shape == (100, 3, 32, 32) and d["x_val"].shape == (40, 3, 32, 32)
    assert d["x_test"].shape == (30, 3, 32, 32) and d["y_test"].shape == (30,)
    assert d["x_train"].dtype == torch.float32 and 0.0 <= float(d["x_train"].min()) and float(d["x_train"].max()) <= 1.0
    assert d["y_train"].dtype == torch.int64
    # kanal sırası: ilk örneğin 0. kanalı ham dizinin R kanalıdır
    perm = np.random.RandomState(1).permutation(200)
    assert torch.allclose(d["x_train"][0, 0] * 255, torch.from_numpy(tr[perm[0], :, :, 0]).float())
    assert d["y_train"][0].item() == ytr[perm[0]]
    d2 = split_cifar_arrays(tr, ytr, te, yte, 100, 40, 30, seed=1)
    assert torch.equal(d["x_val"], d2["x_val"])
    import pytest
    with pytest.raises(ValueError):
        split_cifar_arrays(tr, ytr, te, yte, 180, 40, 30, seed=1)
