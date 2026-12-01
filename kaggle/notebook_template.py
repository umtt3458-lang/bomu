"""Kaggle için checkpoint'ten devam eden eğitim döngüsü ŞABLONU.

Bu dosyayı kopyalayıp experiments/ altına koy ve RUN_REQUEST.json'dan çağır.
Örnek oyuncak problem (numpy ile doğrusal regresyon); gerçek modelinle değiştir.

Önemli:
- Kaggle oturumu süre sınırlıdır; bu yüzden periyodik kaydedilir ve zaman bütçesi dolunca
  temiz biçimde durulur. Çıktı /kaggle/working altına (OUTPUT_DIR) yazılır.
- Yeni oturumda devam etmek için önceki sürümün çıktısını kernel-metadata.json içindeki
  "kernel_sources" ile girdi olarak ekle; aşağıdaki kod /kaggle/input/*/checkpoints/ içinde arar.
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "./working"))
CKPT_DIR = Path(os.environ.get("CHECKPOINT_DIR", OUTPUT_DIR / "checkpoints"))
TOTAL_STEPS = int(os.environ.get("TOTAL_STEPS", "20000"))
SAVE_EVERY_STEPS = int(os.environ.get("SAVE_EVERY_STEPS", "500"))
SAVE_EVERY_SEC = int(os.environ.get("SAVE_EVERY_SEC", "300"))
TIME_BUDGET_SEC = int(os.environ.get("TIME_BUDGET_SEC", str(11 * 3600)))  # oturum sınırının altında kal


def find_checkpoint():
    """Önce kendi çıktı klasörüne, sonra önceki sürümlerin girdisine bakar."""
    candidates = [CKPT_DIR / "ckpt.npz"] + [Path(p) for p in glob.glob("/kaggle/input/*/checkpoints/ckpt.npz")]
    for c in candidates:
        if c.exists():
            return c
    return None


def save_checkpoint(step, w, b):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CKPT_DIR / "ckpt.tmp.npz"
    np.savez(tmp, step=step, w=w, b=b)
    os.replace(tmp, CKPT_DIR / "ckpt.npz")  # atomik: yarım dosya kalmaz


def main():
    start = time.time()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1024, 8))
    true_w = np.arange(1, 9, dtype=float)
    y = x @ true_w + 0.5 + rng.normal(scale=0.1, size=1024)

    w, b, step = np.zeros(8), 0.0, 0
    ck = find_checkpoint()
    if ck is not None:
        data = np.load(ck)
        step, w, b = int(data["step"]), data["w"], float(data["b"])
        print(f"checkpoint yüklendi: adım {step} ({ck})")

    last_save = time.time()
    status = "finished"
    while step < TOTAL_STEPS:
        idx = rng.integers(0, len(x), size=64)
        err = x[idx] @ w + b - y[idx]
        w -= 0.01 * (x[idx].T @ err) / len(idx)
        b -= 0.01 * err.mean()
        step += 1
        if step % SAVE_EVERY_STEPS == 0 or time.time() - last_save > SAVE_EVERY_SEC:
            save_checkpoint(step, w, b)
            last_save = time.time()
            print(f"adım {step} kaydedildi, kayıp={float((err ** 2).mean()):.4f}")
        if time.time() - start > TIME_BUDGET_SEC:
            status = "time_budget_reached"  # yeni oturumda kaldığı yerden devam edilir
            break
    save_checkpoint(step, w, b)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "train_summary.json").write_text(
        json.dumps({"status": status, "step": step, "w": w.round(3).tolist(), "b": round(b, 3)}), encoding="utf-8")
    print(status, step)


if __name__ == "__main__":
    main()
