#!/usr/bin/env python3
"""Sınıf koşullu (CFG) latent difüzyon + REPA, GAN'lı otokodlayıcı (ağırlık 0.05), ~25M parametre, 64x64.

STL-10 'unlabeled' etiketsizdir: sınıf etiketi ResNet9 öğretmeninin (CIFAR-10 sınıfları) sözde etiketidir.
Sınıf uyumu iki ağla ölçülür: öğretmen (etiketi veren) ve bağımsız cetvel (FastConvNet).
Eğitim süre bütçelidir (değerlendirme süresi sayılmaz); ara değerlendirmeler eşit zaman aralıklıdır.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiments.ae_gan import ARMS, sharp  # noqa: E402
from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, teacher_map, train_ruler  # noqa: E402
from experiments.evalkit import image_metrics, sample_images  # noqa: E402
from experiments.latent64 import decode, down32, encode_all, load_images, psnr  # noqa: E402
from experiments.latent_core import CFG, NULL, build_model, save_grid, train_latent  # noqa: E402,F401
from experiments.shared_ae import fingerprint, load_or_train_ae  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.diffusion.train_utils import cosine_warmup_lr  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=28.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=160)
    ap.add_argument("--train-min", type=float, default=152.0)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="REPA hizalama ağırlığı")
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--ckpt-min", type=float, default=30.0, help="devam için ara kayıt aralığı (0=kapalı)")
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=25)
    ap.add_argument("--out", default="out_latent_cond")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    cuda = dev.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.base, a.train_min, a.evals = 80, 0.04, 16, 16, 0.08, 2
        a.batch, a.n_eval, a.sample_steps, a.net_epochs, width = 16, 20, 2, 1, 0.25
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    m = {"data_source": src, "data_fingerprint": fingerprint(imgs), "n_train_imgs": len(imgs), "config": dict(vars(a)), "curve": []}

    def dump():
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev).eval()
    for p in ruler.parameters():
        p.requires_grad_(False)
    hx = heldout.float() / 255
    real_f = feats(net, down32(hx), dev)
    real_r = ruler_feats(ruler, down32(hx), dev)
    real_sharp = float(sharp(hx))
    m["real_sharpness"] = real_sharp
    print("öğretmenler hazır", flush=True)

    ae, ae_steps, stats, ae_loss = load_or_train_ae("ae_gan", ARMS["ae_gan"], imgs, a, dev, out)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    mu = lat0.float().mean((0, 2, 3), keepdim=True)
    sd = lat0.float().std((0, 2, 3), keepdim=True) + 1e-6
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m["autoencoder"] = {"gan_weight": ARMS["ae_gan"], "steps": ae_steps, "loss": ae_loss,
                        "psnr_db": psnr(rec, hx), "sharpness_ratio": float(sharp(rec)) / real_sharp,
                        "fd_r9_recon_vs_real": frechet(feats(net, down32(rec), dev), real_f),
                        "fd_ruler_recon_vs_real": frechet(ruler_feats(ruler, down32(rec), dev), real_r), **stats}
    save_grid([hx[:8], rec[:8]], out / "grid_recon.png")
    print(m["autoencoder"], flush=True)

    imgs_g = imgs.to(dev)
    labels = torch.cat([logits(net, down32(imgs_g[i:i + 1000].float() / 255), dev).argmax(1)
                        for i in range(0, len(imgs_g), 1000)]).to(dev)
    m["pseudo_label_hist"] = torch.bincount(labels.cpu(), minlength=10).tolist()
    dump()

    torch.save({"mu": mu.cpu(), "sd": sd.cpu()}, out / "latent_stats.pt")
    ctx = {"dev": dev, "net": net, "ruler": ruler, "ae": ae, "lat0": lat0, "latf": latf, "imgs_g": imgs_g,
           "mu": mu, "sd": sd, "out": out, "real_f": real_f, "real_r": real_r, "real_sharp": real_sharp}
    want = torch.arange(a.n_eval) % 10
    m["params"] = count_params(build_model(a.base))

    def evaluate(ev, tag, ema):
        im = sample_images(ev, a, ctx, want)
        r = image_metrics(im, want, ctx)
        # Izgara: her satır bir sınıf (CIFAR-10 sırası), 8 örnek.
        rows = [im.cpu()[want == c][:8] for c in range(10)]
        save_grid([row for row in rows if len(row)], out / f"grid_{tag}.png")
        torch.save({k: v.half().cpu() for k, v in ema.shadow.items()}, out / "ckpt_ema_fp16.pt")
        return r

    def on_curve(curve):
        m["curve"] = list(curve)
        m.update(peak_mem_mb=peak_memory_mb(dev.type), total_seconds=time.time() - t_all)
        dump()

    m["curve"] = list(train_latent("main", labels, a, ctx, evaluate, on_curve))
    m.update(peak_mem_mb=peak_memory_mb(dev.type), total_seconds=time.time() - t_all)
    dump()
    m["summary"] = m["curve"][-1]
    dump()
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
