#!/usr/bin/env python3
"""GAN'lı otokodlayıcı (ağırlık 0.02) + düz REPA ile uzun 64x64 latent difüzyon. Soru: örnekler tanınır hale geliyor mu?
Veri, ayrılan görüntüler ve FD cetvelleri latent64.py ile aynı (karşılaştırma: repa, 12000 adım, fd_r9 59.2).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from experiments.ae_gan import ARMS, sharp, train_arm  # noqa: E402
from experiments.diffusion_attr import feats, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, train_ruler  # noqa: E402
from experiments.latent64 import decode, down32, encode_all, load_images, psnr, run_arm  # noqa: E402
from src.diffusion.memory import peak_memory_mb  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=28.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=96)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--out", default="out_latent_gan")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def save_grid(rows, path):
    from PIL import Image
    g = torch.cat([torch.cat(list(r), 2) for r in rows], 1).permute(1, 2, 0)
    arr = (g.clamp(0, 1) * 255).byte().numpy()
    Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.NEAREST).save(path)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.base, a.steps, a.evals, a.n_eval, a.sample_steps, a.net_epochs, width = 80, 0.04, 16, 16, 6, 2, 20, 2, 1, 0.25
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    m = {"data_source": src, "n_train_imgs": len(imgs), "config": vars(a)}

    def dump():
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev)
    hx = heldout.float() / 255
    real_f = feats(net, down32(hx), dev)
    real_r = ruler_feats(ruler, down32(hx), dev)
    print("teachers ready", flush=True)

    ae, ae_steps, stats, ae_loss = train_arm("ae_gan_lo", ARMS["ae_gan_lo"], imgs, a, dev)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    mu = lat0.float().mean((0, 2, 3), keepdim=True)
    sd = lat0.float().std((0, 2, 3), keepdim=True) + 1e-6
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m["autoencoder"] = {"steps": ae_steps, "loss": ae_loss, "psnr_db": psnr(rec, hx), "sharpness_ratio": sharp(rec) / sharp(hx),
                        "fd_r9_recon_vs_real": frechet(feats(net, down32(rec), dev), real_f),
                        "fd_ruler_recon_vs_real": frechet(ruler_feats(ruler, down32(rec), dev), real_r), **stats}
    print(m["autoencoder"], flush=True)
    dump()
    save_grid([hx[:8], rec[:8]], out / "grid_recon.png")

    curve, samples, m["params"] = run_arm("repa", a, dev, ae, imgs, lat0, latf, mu, sd, net, ruler, real_f, real_r, heldout)
    m["curve"] = curve
    m["summary"] = {k: curve[-1][k] for k in ("fd_r9", "fd_ruler", "confidence", "step")}
    save_grid([hx[:8], rec[:8], samples], out / "grid_latent_gan.png")
    m.update(peak_mem_mb=peak_memory_mb(dev), total_seconds=time.time() - t_all)
    dump()
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
