#!/usr/bin/env python3
"""Paylaşılan GAN'lı otokodlayıcıyı bir kez eğitir ve önbellek dosyasını (ae_cache_*.pt) çıktıya yazar.

Sonraki koşular bu kernel'in çıktısını isteklerindeki "inputs" ile bağlarsa AE'yi yeniden eğitmez
(latent_cond, latent_label, latent_tok, data30; varsayılan ayarlar: 50000 görüntü, ae_w 64, 28 dk).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from experiments.ae_gan import ARMS, sharp  # noqa: E402
from experiments.latent64 import decode, encode_all, load_images, psnr  # noqa: E402
from experiments.shared_ae import cache_key, fingerprint, load_or_train_ae  # noqa: E402
from src.understand.common import get_device, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=28.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--out", default="out_ae_shared")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.n_eval = 80, 0.04, 16, 20
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    ae, steps, stats, loss = load_or_train_ae("ae_gan", ARMS["ae_gan"], imgs, a, dev, out)
    hx = heldout.float() / 255
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m = {"data_source": src, "data_fingerprint": fingerprint(imgs), "cache_key": cache_key("ae_gan", ARMS["ae_gan"], imgs, a),
         "source": ae.source, "autoencoder": {"steps": steps, "loss": loss, "psnr_db": psnr(rec, hx),
                                              "sharpness_ratio": float(sharp(rec)) / float(sharp(hx)), **stats},
         "finite": bool(torch.isfinite(rec).all())}
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m, indent=1))
    return 0 if m["finite"] else 1


if __name__ == "__main__":
    sys.exit(main())
