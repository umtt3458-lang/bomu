import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import get_device, kmeans

# Smoke test parametreleri (hızlı çalışacak)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 200,
    "patch": 4,
    "stride": 2,
    "use_dct": True,
    "freq_mask": "low_mid",
    "alpha": 0.25,
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1500,
    "patch": 6,
    "stride": 1,
    "use_dct": True,
    "freq_mask": "low_mid",
    "alpha": 0.25,
}

class DCTPatchDictionary:
    """DCT tabanlı yama sözlüğü.

    Params
    ------
    k : int
        Sözlük boyutu (centroid sayısı).
    patch : int
        Yama kenar uzunluğu.
    stride : int
        Yama kaydırma adımı.
    use_dct : bool
        DCT uygulanıp uygulanmayacağı.
    freq_mask : str
        "low_mid" seçildiğinde düşük‑orta frekans katsayıları seçilir.
    alpha : float
        Soft‑assign için sıcaklık parametresi.
    """

    def __init__(self, k: int = 1500, patch: int = 6, stride: int = 1,
                 use_dct: bool = True, freq_mask: str = "low_mid",
                 alpha: float = 0.25):
        self.k = int(k)
        self.patch = int(patch)
        self.stride = int(stride)
        self.use_dct = bool(use_dct)
        self.freq_mask = freq_mask
        self.alpha = float(alpha)
        self.centroids_: torch.Tensor | None = None
        self.proj_: torch.Tensor | None = None  # optional random projection
        self.max_dim = 10000
        # DCT mask hazırlanır (patch boyutuna göre dinamik)
        self._mask = self._create_mask(self.patch, self.freq_mask)

    @staticmethod
    def _create_mask(patch: int, mode: str) -> torch.BoolTensor:
        """Low‑mid frekans maskesi oluştur.
        Basit bir heuristik: i + j < patch seçilir.
        """
        idx = torch.arange(patch)
        i, j = torch.meshgrid(idx, idx, indexing="ij")
        if mode == "low_mid":
            mask = (i + j) < patch
        else:
            mask = torch.ones(patch, patch, dtype=torch.bool)
        return mask.reshape(-1)

    def _extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Tüm yamaları çıkar, DCT uygula ve maskeyi seç.
        Returns
        -------
        patches : torch.Tensor
            Shape (B, L, D) where D = C * num_selected_coeffs.
        """
        B, C, H, W = x.shape
        # unfold -> (B, C*P*P, L)
        patches = F.unfold(x, kernel_size=self.patch, stride=self.stride)  # (B, C*P*P, L)
        P = self.patch
        L = patches.shape[2]
        # (B, C, P, P, L)
        patches = patches.reshape(B, C, P, P, L).permute(0, 4, 1, 2, 3)  # (B, L, C, P, P)
        if self.use_dct:
            # 2‑D DCT via FFT (ortho norm) – gerçek kısmı alıyoruz.
            # torch.fft.dct2 is not available in all versions, bu yüzden FFT kullanıyoruz.
            dct = torch.fft.fft2(patches, norm="ortho").real  # (B, L, C, P, P)
        else:
            dct = patches
        # mask seç
        mask = self._mask.to(dct.device)
        dct_flat = dct.reshape(B, L, C, -1)  # (B, L, C, P*P)
        selected = dct_flat[..., mask]  # (B, L, C, M)
        selected = selected.reshape(B, L, -1)  # (B, L, C*M)
        # per‑patch normalize (zero‑mean, unit‑var + eps)
        mean = selected.mean(dim=2, keepdim=True)
        var = selected.var(dim=2, unbiased=False, keepdim=True)
        selected = (selected - mean) / torch.sqrt(var + 0.01)
        return selected  # (B, L, D)

    def fit(self, x_train: torch.Tensor) -> "DCTPatchDictionary":
        """Sözlüğü öğren.

        Args
        ----
        x_train : torch.Tensor
            (N, 3, 32, 32) float32 tensör.
        """
        device = get_device()
        x = x_train.to(device)
        # tüm yamaları çıkar (büyük veri setlerinde hafıza sorunu olabilir, ancak testlerde küçüktür)
        patches = self._extract_patches(x)  # (N, L, D)
        N, L, D = patches.shape
        patches = patches.reshape(N * L, D)  # (M, D)
        # k‑means (MiniBatch yerine basit Lloyd)
        self.centroids_ = kmeans(patches, self.k, iters=20, seed=0)
        # gerekirse rastgele projeksiyon hazırla
        if self.k > self.max_dim:
            torch.manual_seed(0)
            self.proj_ = torch.randn(self.k, self.max_dim, device=device, dtype=torch.float32)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi sözlüğe dönüştür.

        Returns
        -------
        feats : torch.Tensor
            (N, D_out) CPU float32 tensör, D_out = k veya max_dim.
        """
        if self.centroids_ is None:
            raise RuntimeError("DCTPatchDictionary not fitted yet.")
        device = get_device()
        N = x.shape[0]
        outputs = []
        centroids = self.centroids_.to(device)  # (k, D)
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)
            patches = self._extract_patches(batch)  # (B, L, D)
            B, L, D = patches.shape
            # Euclidean distances (squared) between patches ve centroids
            # (B, L, 1) + (k,) - 2 * patches @ centroids.T
            p_norm = (patches ** 2).sum(dim=2, keepdim=True)  # (B, L, 1)
            c_norm = (centroids ** 2).sum(dim=1)  # (k,)
            cross = patches @ centroids.t()  # (B, L, k)
            dists = p_norm - 2 * cross + c_norm  # (B, L, k)
            # soft‑assign
            weights = torch.softmax(-self.alpha * dists, dim=2)  # (B, L, k)
            # ortalama al (patchler üzerinden)
            feats = weights.mean(dim=1)  # (B, k)
            # opsiyonel projeksiyon
            if self.proj_ is not None:
                feats = feats @ self.proj_.to(device)  # (B, max_dim)
            outputs.append(feats.cpu())
        return torch.cat(outputs, dim=0)

def build(params: Dict[str, Any]):
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # Varsayılanları güncelle, int tipine zorla (alpha hariç).
    # Sadece int değerleri int'e çevir, bool ve str değerleri olduğu gibi bırak.
    kw: Dict[str, Any] = {}
    for k, v in params.items():
        if k in _DEFAULTS:
            if k == "alpha":
                kw[k] = float(v)
            elif isinstance(v, bool):
                kw[k] = v
            elif isinstance(v, (int, float)):
                kw[k] = int(v)
            else:
                kw[k] = v
    # Eksik parametreleri defaults ile doldur.
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return DCTPatchDictionary(**kw)
