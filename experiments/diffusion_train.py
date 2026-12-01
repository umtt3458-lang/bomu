#!/usr/bin/env python3
"""Difüzyon eğitim betiği.

Bu betik, `src.diffusion` paketindeki TinyUNet modelini CIFAR‑10 üzerinde
flow‑matching kaybı ile eğitir. Test amaçlı `--smoke` bayrağıyla rastgele
veri kullanılır ve çok kısa bir eğitim (örnek: 5 adım) yapılır.

Çıktılar:
  - `metrics.json` içinde loss eğrisi, adım/sn, peak memory, param sayısı
    ve model boyutları bulunur.
  - `samples.png` içinde Heun örnekleyicisiyle 8 örnek gösterilir.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# repo kökünü sys.path'e ekle (src paketine erişim için)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# src.diffusion paketinden gerekli fonksiyonları içe aktar
from src.diffusion.flow import flow_matching_loss, sample_heun
from src.diffusion.model import TinyUNet, count_params
from src.diffusion.quant import quantize_weights, model_bytes
from src.diffusion.memory import autocast_ctx, EMA, peak_memory_mb, enable_channels_last
from src.understand.common import load_cifar10, set_seed, get_device


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1000, help="Eğitim adım sayısı")
    ap.add_argument("--batch", type=int, default=64, help="Mini‑batch büyüklüğü")
    ap.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none",
                    help="Otomatik karışık hassasiyet (none, bf16, fp16)")
    ap.add_argument("--ckpt", action="store_true", help="Gradient checkpointing etkinleştir")
    ap.add_argument("--ema", action="store_true", help="EMA (exponential moving average) kullan")
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="Dakika cinsinden zaman bütçesi; aşılırsa temiz çıkış")
    ap.add_argument("--base", type=int, default=64, help="U-Net taban kanal sayısı")
    ap.add_argument("--out", default="out_diffusion", help="Çıktı dizini")
    ap.add_argument("--smoke", action="store_true",
                    help="Sentetik veri ile hızlı test (CPU, ~5 adım)")
    ap.add_argument("--data-root", default="./data", help="CIFAR‑10 veri kökü")
    return ap.parse_args(argv)


def _load_data(args, device):
    """CIFAR‑10 ya da sentetik veri döndürür.
    Geri dönüş: TensorDataset (x0, x1) çiftleri.
    """
    if args.smoke:
        # Sentetik veri: x0 ~ N(0,1), x1 ~ U(0,1) (CIFAR‑10 aralığı [0,1])
        n_samples = 256  # yeterli ama hafif
        x1 = torch.rand(n_samples, 3, 32, 32, device=device)
        dataset = TensorDataset(x1)
        return DataLoader(dataset, batch_size=args.batch, shuffle=True)
    else:
        # Gerçek CIFAR‑10 yükle (src.understand.common.load_cifar10)
        data = load_cifar10(args.data_root, n_train=45000, n_val=1000, n_test=0,
                             seed=0, synthetic=False)
        # Eğitim seti sadece x_train (float32 [0,1])
        x = data["x_train"].to(device)
        # Flow‑matching için x0 = gürültülü (N(0,1)), x1 = gerçek görüntü
        dataset = TensorDataset(x)
        return DataLoader(dataset, batch_size=args.batch, shuffle=True)


def _save_samples(model: nn.Module, out_dir: Path, device: torch.device):
    """Heun örnekleyicisiyle 8 örnek üretir ve `samples.png` olarak kaydeder.
    torchvision yerine sadece Pillow ve torch kullanılır.
    """
    shape = (8, 3, 32, 32)
    with torch.no_grad():
        samples = (sample_heun(model, shape, steps=8, device=device) + 1.0) / 2.0
    img = (samples.clamp(0.0, 1.0) * 255).to(torch.uint8).cpu()
    # Grid: 4 sütun, 2 satır
    grid_w, grid_h = 4, 2
    img_w, img_h = 32, 32
    torch.save(samples.cpu(), out_dir / "samples.pt")
    try:
        from PIL import Image
    except ImportError:
        print("Pillow yok; yalnız samples.pt yazıldı")
        return
    canvas = Image.new('RGB', (grid_w * img_w, grid_h * img_h))
    for idx in range(min(img.shape[0], grid_w * grid_h)):
        arr = img[idx].permute(1, 2, 0).numpy()
        pil_img = Image.fromarray(arr)
        x = (idx % grid_w) * img_w
        y = (idx // grid_w) * img_h
        canvas.paste(pil_img, (x, y))
    canvas.save(out_dir / "samples.png")


def main(argv=None):
    args = parse_args(argv)
    set_seed(0)
    device = get_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Model oluştur
    model = TinyUNet(base=args.base, checkpoint=args.ckpt).to(device)
    model = enable_channels_last(model)
    model.train()

    # Optimizasyon ve yardımcılar
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if args.amp != "none" and device.type == "cuda" else None
    ema = EMA(model, decay=0.999) if args.ema else None

    # Veri yükleyici
    loader = _load_data(args, device)

    # Eğitim döngüsü
    loss_history: List[float] = []
    start_time = time.time()
    steps_done = 0
    for epoch in range(1000000):  # büyük bir üst sınır, time‑budget ile kırılır
        for (x1,) in loader:
            x1 = x1 * 2.0 - 1.0  # [0,1] -> [-1,1]
            if args.time_budget_min is not None:
                elapsed_min = (time.time() - start_time) / 60.0
                if elapsed_min > args.time_budget_min:
                    print(f"time‑budget {args.time_budget_min} dk aşıldı, durduruluyor…")
                    break
            optimizer.zero_grad()
            with autocast_ctx(device, dtype=args.amp if args.amp != "none" else None):
                loss = flow_matching_loss(model, x1)  # x0 gürültüsü kayıp içinde üretilir
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            if ema:
                ema.update(model)
            loss_history.append(loss.item())
            steps_done += 1
            if steps_done >= args.steps:
                break
        if steps_done >= args.steps:
            break
        if args.time_budget_min is not None:
            elapsed_min = (time.time() - start_time) / 60.0
            if elapsed_min > args.time_budget_min:
                break

    total_seconds = time.time() - start_time
    steps_per_sec = steps_done / total_seconds if total_seconds > 0 else 0.0

    # EMA kopyala (isteğe bağlı, ölçüm için fp model yeterli)
    if ema:
        ema.copy_to(model)

    # Model boyutları
    fp_bytes = model_bytes(model)
    q_model = quantize_weights(model, bits=8)
    q_bytes = model_bytes(q_model)

    metrics = {
        "loss_curve": loss_history,
        "steps_per_sec": steps_per_sec,
        "peak_memory_mb": peak_memory_mb(device),
        "num_parameters": count_params(model),
        "model_bytes_fp": fp_bytes,
        "model_bytes_quantized": q_bytes,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"metrics kaydedildi: {out_dir / 'metrics.json'}")

    # Örnekler üret
    _save_samples(model, out_dir, device)
    print(f"samples kaydedildi: {out_dir / 'samples.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
