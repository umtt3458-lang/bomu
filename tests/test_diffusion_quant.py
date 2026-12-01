import torch
import torch.nn as nn
from src.diffusion.quant import quantize_weights, model_bytes, max_error


class _TinyModel(nn.Module):
    """Test için küçük bir model.
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(8 * 32 * 32, 10)

    def forward(self, x, t):
        # t parametresini yok sayıyoruz, sadece x üzerinden işlem yapıyoruz
        x = self.conv(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x


def _build_small_model():
    return _TinyModel()


def test_quantization_error_and_memory():
    torch.manual_seed(0)
    model_fp = _build_small_model()
    x = torch.randn(2, 3, 32, 32)
    t = torch.rand(2)  # zaman vektörü (modelimiz sadece x ve t alıyor)

    # 8‑bit nicemleme
    model_q8 = quantize_weights(model_fp, bits=8, per_channel=True)
    err8 = max_error(model_fp, model_q8, x, t)
    assert err8 < 0.02, f"8‑bit hata çok yüksek: {err8}"
    
    # 4‑bit nicemleme
    model_q4 = quantize_weights(model_fp, bits=4, per_channel=True)
    err4 = max_error(model_fp, model_q4, x, t)
    assert err4 < 0.2, f"4‑bit hata çok yüksek: {err4}"

    # Bellek ölçümleri
    fp_bytes = sum(p.numel() * 4 for p in model_fp.parameters())
    q8_bytes = model_bytes(model_q8)
    q4_bytes = model_bytes(model_q4)
    
    # 8‑bit yaklaşık %27'den daha az, 4‑bit yaklaşık %15'den daha az olmalı
    assert q8_bytes < fp_bytes * 0.27, f"8‑bit bellek tasarrufu yeterli değil: {q8_bytes}/{fp_bytes}"
    assert q4_bytes < fp_bytes * 0.15, f"4‑bit bellek tasarrufu yeterli değil: {q4_bytes}/{fp_bytes}"
