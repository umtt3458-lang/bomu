import torch
import torch.nn.functional as F
from typing import Dict, Any, List

from src.understand.patch_dict import get_device

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1200,
    "patch": 6,
    "stride": 1,
    "dilation_rates": [1, 2, 4],
    "alpha": 0.4,
}

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 300,
    "patch": 4,
    "stride": 2,
    "dilation_rates": [1, 2],
}


class MultiDilationPatchDict:
    """Çoklu genişletme (dilation) yama sözlüğü.

    Her dilation rate için boşluklu pencerelerle yamalar çıkarır,
    tüm yamaları birleştirip tek bir MiniBatchKMeans ile kümeleir.
    Transform aşamasında her dilation seviyesinden soft-assignment
    kodları üretilip yatay birleştirilir.
    """

    def __init__(
        self,
        k: int = 1200,
        patch: int = 6,
        stride: int = 1,
        dilation_rates: List[int] = None,
        alpha: float = 0.4,
        n_patches_fit: int = 50000,
        seed: int = 0,
        mb_batch_size: int = 1024,
        mb_iter: int = 20,
    ):
        self.k = k
        self.patch = patch
        self.stride = stride
        self.dilation_rates = dilation_rates if dilation_rates is not None else [1, 2, 4]
        self.alpha = alpha
        self.n_patches_fit = n_patches_fit
        self.seed = seed
        self.mb_batch_size = mb_batch_size
        self.mb_iter = mb_iter

        self.centroids_ = None  # (k, D) CPU tensor
        self.patch_dim_ = None  # 3 * patch * patch

    def _extract_dilated_patches(self, x: torch.Tensor, dilation: int) -> torch.Tensor:
        """Genişletmeli (dilated) yamaları çıkar.

        Args:
            x: (N, 3, 32, 32)
            dilation: dilation rate
        Returns:
            (N, L, D) – L: yama sayısı/görüntü, D: 3*patch*patch
        """
        # F.unfold: (N, C, H, W) -> (N, C*kh*kw, L)
        patches = F.unfold(
            x,
            kernel_size=self.patch,
            dilation=dilation,
            padding=0,
            stride=self.stride,
        )  # (N, D, L)
        patches = patches.permute(0, 2, 1)  # (N, L, D)
        return patches

    def _normalize_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Yama başına normalize et (sıfır ortalama, birim varyans)."""
        # patches: (N, L, D) veya (M, D)
        mean = patches.mean(dim=-1, keepdim=True)
        var = patches.var(dim=-1, unbiased=False, keepdim=True)
        patches = (patches - mean) / torch.sqrt(var + 1e-2)
        return patches

    def fit(self, x_train: torch.Tensor) -> "MultiDilationPatchDict":
        """Eğitim verisinden sözlüğü öğren (self döndürür).

        Args:
            x_train: (N, 3, 32, 32) float32 [0,1]
        """
        device = get_device()
        x_train = x_train.to(device)

        # Tüm dilation rate'ler için yamaları topla
        all_patches = []
        for dilation in self.dilation_rates:
            patches = self._extract_dilated_patches(x_train, dilation)  # (N, L, D)
            patches = self._normalize_patches(patches)
            patches = patches.reshape(-1, patches.shape[-1])  # (N*L, D)
            all_patches.append(patches)

        all_patches = torch.cat(all_patches, dim=0)  # (M_total, D)
        self.patch_dim_ = all_patches.shape[1]

        # Eğitim için alt küme örnele (bellek/hesap tasarrufu)
        M = all_patches.shape[0]
        if M > self.n_patches_fit:
            torch.manual_seed(self.seed)
            indices = torch.randperm(M, device=device)[:self.n_patches_fit]
            fit_patches = all_patches[indices]
        else:
            fit_patches = all_patches

        # MiniBatch K-Means
        self.centroids_ = self._mini_batch_kmeans(
            fit_patches,
            self.k,
            batch_size=self.mb_batch_size,
            max_iter=self.mb_iter,
            seed=self.seed,
        )

        # Merkezleri CPU'ya taşı (transform'da cihaza taşınacak)
        self.centroids_ = self.centroids_.cpu()
        return self

    def _mini_batch_kmeans(
        self,
        X: torch.Tensor,
        k: int,
        batch_size: int = 1024,
        max_iter: int = 20,
        seed: int = 0,
    ) -> torch.Tensor:
        """MiniBatch K-Means (Lloyd variantı).

        Args:
            X: (M, D) – cihazda
            k: küme sayısı
        Returns:
            centroids: (k, D) – aynı cihazda
        """
        device = X.device
        M, D = X.shape
        torch.manual_seed(seed)

        # Rastgele başlangıç merkezleri (k-means++ yerine basit örnekleme)
        indices = torch.randperm(M, device=device)[:k]
        centroids = X[indices].clone()  # (k, D)
        counts = torch.zeros(k, device=device)  # her merkez için örnek sayacı

        for _ in range(max_iter):
            # Veriyi karıştır
            perm = torch.randperm(M, device=device)
            X_shuffled = X[perm]

            # Mini-batch'ler halinde işle
            for i in range(0, M, batch_size):
                batch = X_shuffled[i : i + batch_size]  # (B, D)
                B = batch.shape[0]

                # Kare Öklid uzaklıkları: ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x·c
                x_norm = (batch**2).sum(dim=1, keepdim=True)  # (B, 1)
                c_norm = (centroids**2).sum(dim=1, keepdim=True).t()  # (1, k)
                cross = batch @ centroids.t()  # (B, k)
                dists_sq = x_norm + c_norm - 2 * cross  # (B, k)

                # En yakın merkeze ata
                labels = torch.argmin(dists_sq, dim=1)  # (B,)

                # Merkezleri mini-batch kuralıyla güncelle
                for j in range(k):
                    mask = labels == j
                    if mask.any():
                        batch_mean = batch[mask].mean(dim=0)
                        counts[j] += mask.sum().float()
                        lr = 1.0 / counts[j]
                        centroids[j] = (1 - lr) * centroids[j] + lr * batch_mean

        return centroids

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi çoklu-dilation soft-assignment kodlarına dönüştür.

        Args:
            x: (N, 3, 32, 32) float32 [0,1]
            batch_size: işlem batch boyutu
        Returns:
            (N, k * len(dilation_rates)) float32 CPU tensörü
        """
        if self.centroids_ is None:
            raise RuntimeError("MultiDilationPatchDict not fitted yet.")

        device = get_device()
        x = x.to(device)
        centroids = self.centroids_.to(device)  # (k, D)
        N = x.shape[0]

        all_encodings = []

        for dilation in self.dilation_rates:
            # Bu dilation rate için yamaları çıkar
            patches = self._extract_dilated_patches(x, dilation)  # (N, L, D)
            patches = self._normalize_patches(patches)

            # Batch'ler halinde işle
            encodings_list = []
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch_patches = patches[start:end]  # (B, L, D)
                B, L, D = batch_patches.shape

                # Öklid uzaklıkları (kareköklü)
                x_norm_sq = (batch_patches**2).sum(dim=2, keepdim=True)  # (B, L, 1)
                c_norm_sq = (centroids**2).sum(dim=1)  # (k,)
                cross = batch_patches @ centroids.t()  # (B, L, k)
                dists_sq = x_norm_sq - 2 * cross + c_norm_sq  # (B, L, k)
                dists_sq = torch.clamp(dists_sq, min=0.0)
                dists = torch.sqrt(dists_sq)  # (B, L, k) – Öklid uzaklığı

                # Soft-assignment: softmax(-alpha * dist)
                logits = -self.alpha * dists  # (B, L, k)
                logits_max = logits.max(dim=2, keepdim=True)[0]
                exp_logits = torch.exp(logits - logits_max)
                soft_assign = exp_logits / exp_logits.sum(dim=2, keepdim=True)  # (B, L, k)

                # Uzamsal havuzlama: yamalar ortalaması
                encoding = soft_assign.mean(dim=1)  # (B, k)
                encodings_list.append(encoding)

            dilation_encoding = torch.cat(encodings_list, dim=0)  # (N, k)
            all_encodings.append(dilation_encoding)

        # Tüm dilation seviyelerini yatay birleştir
        result = torch.cat(all_encodings, dim=1)  # (N, k * len(dilation_rates))
        return result.cpu().float()


def build(params: Dict[str, Any]) -> MultiDilationPatchDict:
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    kw = dict(_DEFAULTS)
    for key, value in params.items():
        if key in _DEFAULTS:
            if key == "alpha":
                kw[key] = float(value)
            elif key == "dilation_rates":
                kw[key] = list(value)
            else:
                kw[key] = int(value)
    return MultiDilationPatchDict(**kw)
