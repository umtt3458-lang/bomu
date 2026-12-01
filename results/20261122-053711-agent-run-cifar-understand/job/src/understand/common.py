import random
import time
from typing import Dict

import numpy as np
import torch


def get_device() -> torch.device:
    """CUDA varsa cuda, yoksa cpu döndürür."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed: int) -> None:
    """random, numpy, torch tohumlarını ayarlar."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Timer:
    """Bağlam yöneticisi; with Timer() as t: ...; t.seconds"""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._end = time.time()
        self.seconds = self._end - self._start
        return False


def _load_real_cifar10(root: str, n_train: int, n_val: int, n_test: int, seed: int) -> Dict[str, torch.Tensor]:
    """torchvision kullanarak gerçek CIFAR-10 verisini yükler."""
    # torchvision importunu fonksiyon içinde yapıyoruz (lazy)
    from torchvision import datasets, transforms

    # Dönüşüm: PIL -> Tensor (float32, [0,1])
    transform = transforms.Compose([transforms.ToTensor()])

    # Eğitim+doğrulama seti
    train_dataset = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)

    # Tüm eğitim verisini torch tensorlerine çevir
    x_all = torch.stack([img for img, _ in train_dataset])  # (50000, 3, 32, 32)
    y_all = torch.tensor([label for _, label in train_dataset], dtype=torch.int64)

    # Seedli karıştırma
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(x_all))
    x_all = x_all[perm]
    y_all = y_all[perm]

    # Bölme
    x_train = x_all[:n_train]
    y_train = y_all[:n_train]
    x_val = x_all[n_train:n_train + n_val]
    y_val = y_all[n_train:n_train + n_val]

    # Test setinden ilk n_test örnek
    x_test = torch.stack([img for img, _ in test_dataset[:n_test]])
    y_test = torch.tensor([label for _, label in test_dataset[:n_test]], dtype=torch.int64)

    return {
        'x_train': x_train,
        'y_train': y_train,
        'x_val': x_val,
        'y_val': y_val,
        'x_test': x_test,
        'y_test': y_test,
    }


def _load_synthetic_cifar10(n_train: int, n_val: int, n_test: int, seed: int) -> Dict[str, torch.Tensor]:
    """Deterministik sahte CIFAR-10 verisi üretir.
    Her sınıf için farklı ortalama renk ve basit desen oluşturulur, üzerine gürültü eklenir.
    """
    total = n_train + n_val + n_test
    rng = np.random.RandomState(seed)

    # Sınıf başına ortalama renk (3, 1, 1) aralığı [0,1]
    class_means = rng.rand(10, 3, 1, 1).astype(np.float32)

    # Etiketler deterministik olarak döngüsel dağıtılır
    labels = np.arange(total) % 10

    # Gürültü parametreleri
    noise_std = 0.1

    images = np.empty((total, 3, 32, 32), dtype=np.float32)
    for i, cls in enumerate(labels):
        base = class_means[cls]
        # Basit desen: sınıfın indeksine göre bir kare ekleyelim (örnek amaçlı)
        pattern = np.zeros((3, 32, 32), dtype=np.float32)
        start = (cls * 2) % 28
        end = start + 4
        pattern[:, start:end, start:end] = 0.2  # küçük kare
        img = base + pattern + rng.randn(3, 32, 32).astype(np.float32) * noise_std
        img = np.clip(img, 0.0, 1.0)
        images[i] = img

    images_tensor = torch.from_numpy(images)
    labels_tensor = torch.from_numpy(labels).long()

    # Bölme
    x_train = images_tensor[:n_train]
    y_train = labels_tensor[:n_train]
    x_val = images_tensor[n_train:n_train + n_val]
    y_val = labels_tensor[n_train:n_train + n_val]
    x_test = images_tensor[n_train + n_val:]
    y_test = labels_tensor[n_train + n_val:]

    return {
        'x_train': x_train,
        'y_train': y_train,
        'x_val': x_val,
        'y_val': y_val,
        'x_test': x_test,
        'y_test': y_test,
    }


def load_cifar10(root: str, n_train: int, n_val: int, n_test: int, seed: int = 0, synthetic: bool = False) -> Dict[str, torch.Tensor]:
    """CIFAR-10 veri setini yükler.
    synthetic=True ise internet/torchvision kullanılmaz, deterministik sahte veri üretilir.
    """
    set_seed(seed)
    if synthetic:
        return _load_synthetic_cifar10(n_train, n_val, n_test, seed)
    else:
        return _load_real_cifar10(root, n_train, n_val, n_test, seed)
