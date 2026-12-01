#!/usr/bin/env python3
"""Eğitilmiş sınıf koşullu latent difüzyondan görüntü üretir (çıkarım).

Girdiler bir latent_cond / latent_label koşusunun çıktısından gelir:
  --ema    ckpt_ema_fp16.pt   (EMA ağırlıkları)      --stats latent_stats.pt   --ae ae_cache_*.pt
Örnek: python experiments/generate.py --ema ckpt_ema_fp16.pt --stats latent_stats.pt --ae ae_cache_x.pt \\
         --classes 0,8,1 --n 8 --out grid.png
Sınıflar CIFAR-10 sırasındadır: 0 uçak, 1 araba, 2 kuş, 3 kedi, 4 geyik, 5 köpek, 6 kurbağa, 7 at, 8 gemi, 9 kamyon.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from experiments.latent64 import AE, decode  # noqa: E402
from experiments.latent_core import CFG, build_model, save_grid  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import autocast_ctx  # noqa: E402
from src.understand.common import get_device  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ema", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--classes", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--base", type=int, default=160)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="generated.png")
    a = ap.parse_args(argv)
    dev = get_device()
    classes = [int(c) for c in a.classes.split(",")]
    model = build_model(a.base).to(dev).eval()
    model.load_state_dict({k: v.float() for k, v in torch.load(a.ema, map_location="cpu", weights_only=True).items()})
    ae = AE(a.ae_w).to(dev).eval()
    ae.load_state_dict(torch.load(a.ae, map_location="cpu", weights_only=True)["state"])
    st = torch.load(a.stats, map_location="cpu", weights_only=True)
    mu, sd = st["mu"].to(dev), st["sd"].to(dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    rows = []
    with torch.no_grad():
        for c in classes:
            cond = torch.full((a.n,), c, device=dev, dtype=torch.long)
            with autocast_ctx(dev.type, "fp16"):
                z = sample_heun(CFG(model, a.cfg).eval(), (a.n, 3, 16, 16), steps=a.steps, cond=cond,
                                device=str(dev), generator=gen)
            rows.append(decode(ae, z.float() * sd + mu, dev))
    save_grid(rows, a.out)
    print(f"yazıldı: {a.out} ({len(classes)} sınıf x {a.n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
