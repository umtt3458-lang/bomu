#!/usr/bin/env python3
"""Otokodlayıcıya ayırıcı (patch-GAN) ekleyince bulanıklık ne kadar azalıyor? Aynı süre, aynı veri, 3 kol:
ae_plain (L1+kenar), ae_gan (+hinge GAN, ağırlık 0.05), ae_gan_hi (ağırlık 0.2). Ölçüt: PSNR, iki bağımsız FD cetveli
(32x32 ve 64x64 girişli ResNet9; FastConvNet), keskinlik oranı (kenar enerjisi recon/gerçek, 1.0'a yakın iyi).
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402

from experiments.diffusion_attr import feats, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, sobel_mag, train_ruler  # noqa: E402
from experiments.latent64 import AE, decode, down32, encode_all, load_images, psnr  # noqa: E402
from src.diffusion.memory import autocast_ctx  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=10.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--arms", default="ae_plain,ae_gan_lo,ae_gan")
    ap.add_argument("--out", default="out_ae_gan")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


ARMS = {"ae_plain": 0.0, "ae_gan": 0.05, "ae_gan_lo": 0.02, "ae_gan_hi": 0.2}


class PatchD(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, w, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(w, 2 * w, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(2 * w, 4 * w, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(4 * w, 1, 3, 1, 1)))

    def forward(self, x):
        return self.net(x)


def train_arm(name, lam, imgs, a, dev):
    set_seed(0)
    ae = AE(a.ae_w).to(dev)
    D = PatchD(max(16, a.ae_w)).to(dev)
    opt = optim.AdamW(ae.parameters(), lr=2e-3)
    optd = optim.AdamW(D.parameters(), lr=2e-4, betas=(0.5, 0.9))
    cuda = dev.type == "cuda"
    sg = torch.cuda.amp.GradScaler() if cuda else None
    sd = torch.cuda.amp.GradScaler() if cuda else None
    ac = lambda: autocast_ctx(dev, dtype="fp16" if cuda else None)  # noqa: E731
    xg, t0, step = imgs.to(dev), time.time(), 0
    stats = {}
    while (time.time() - t0) / 60 < a.ae_min:
        idx = torch.randint(0, len(xg), (128,), device=dev)
        x = xg[idx].float() / 255
        if torch.rand(1).item() < 0.5:
            x = x.flip(3)
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1.0, (step + 1) / 200)
        frac = (time.time() - t0) / 60 / a.ae_min
        gan_on = lam > 0 and frac > 0.3          # önce yapı oturur, sonra ayırıcı devreye girer
        with ac():
            rec, z = ae(x)
            rec = rec.float()
            loss = F.l1_loss(rec, x) + 0.1 * F.l1_loss(sobel_mag(rec), sobel_mag(x)) + 1e-4 * (z.float() ** 2).mean()
            if gan_on:
                g_loss = -D(rec).float().mean()
                loss = loss + lam * g_loss
        opt.zero_grad()
        if sg:
            sg.scale(loss).backward()
            sg.step(opt)
            sg.update()
        else:
            loss.backward()
            opt.step()
        if gan_on:
            with ac():
                d_loss = F.relu(1 - D(x).float()).mean() + F.relu(1 + D(rec.detach()).float()).mean()
            optd.zero_grad()
            if sd:
                sd.scale(d_loss).backward()
                sd.step(optd)
                sd.update()
            else:
                d_loss.backward()
                optd.step()
            stats = {"d_loss": float(d_loss), "g_adv": float(g_loss)}
        step += 1
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae, step, stats, float(loss)


def sharp(x):
    return float(sobel_mag(x).mean())


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.n_eval, a.net_epochs, width = 80, 0.04, 16, 20, 1, 0.25
        a.arms = "ae_plain,ae_gan"
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    m = {}
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    m["data_source"] = src
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    hx = heldout.float() / 255
    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev)
    rf32, rf64, rr = feats(net, down32(hx), dev), feats(net, hx, dev), ruler_feats(ruler, down32(hx), dev)
    m["real_sharpness"] = sharp(hx)
    res, rows = {}, [heldout[:8].float() / 255]
    for name in [x.strip() for x in a.arms.split(",") if x.strip()]:
        ae, steps, stats, loss = train_arm(name, ARMS[name], imgs, a, dev)
        rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
        r = {"steps": steps, "loss": loss, "psnr_db": psnr(rec, hx), "sharpness_ratio": sharp(rec) / m["real_sharpness"],
             "fd_r9_32": frechet(feats(net, down32(rec), dev), rf32), "fd_r9_64": frechet(feats(net, rec, dev), rf64),
             "fd_ruler_32": frechet(ruler_feats(ruler, down32(rec), dev), rr), **stats}
        res[name] = r
        rows.append(rec[:8])
        print(name, r, flush=True)
        m["arms"] = res
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    try:
        from PIL import Image
        g = torch.cat([torch.cat(list(r_), 2) for r_ in rows], 1).permute(1, 2, 0)
        arr = (g.clamp(0, 1) * 255).byte().numpy()
        Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.NEAREST).save(out / "grid_ae_gan.png")
    except Exception as exc:  # noqa: BLE001
        m["grid_error"] = str(exc)[:120]
    m["total_seconds"] = time.time() - t_all
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
