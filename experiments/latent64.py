#!/usr/bin/env python3
"""64x64 latent difüzyon hazırlığı. (1) Otokodlayıcı 64x64x3 -> 16x16x3 (16x sıkıştırma), (2) önceden hesaplanmış latent
üstünde flow matching, (3) hız fikirleri: REPA hizalama + kayba göre uyarlanan zaman örneklemesi, (4) piksel uzayına karşı
hız/VRAM ölçümü, (5) iki bağımsız FD cetveli. Veri: STL-10 (yalnız iç deney, ürün verisi değil); olmazsa CIFAR x2 (not edilir).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402

from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, sobel_mag, teacher_map, train_ruler  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=12.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=96)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--evals", type=int, default=3)
    ap.add_argument("--arms", default="baseline,repa,repa_adapt")
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--out", default="out_latent64")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def load_images(n, smoke, data_root):
    if smoke:
        return (torch.rand(n, 3, 64, 64) * 255).to(torch.uint8), "synthetic"
    try:
        from torchvision.datasets import STL10
        ds = STL10(root="/tmp/stl10", split="unlabeled", download=True)
        data = torch.from_numpy(ds.data[:n])
        out = [F.interpolate(data[i:i + 2000].float(), size=64, mode="bilinear", antialias=True, align_corners=False)
               .round().clamp(0, 255).to(torch.uint8) for i in range(0, len(data), 2000)]
        return torch.cat(out), "stl10"
    except Exception as exc:  # noqa: BLE001
        print("STL-10 yok, CIFAR x2:", str(exc)[:100], flush=True)
        d = load_cifar10(data_root, n_train=min(n, 45000), n_val=1000, n_test=1000, seed=0, synthetic=False)
        x = F.interpolate(d["x_train"].cpu().float(), size=64, mode="bicubic", align_corners=False).clamp(0, 1)
        return (x * 255).round().to(torch.uint8), "cifar_upsampled"


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1),
                               nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(x)


class AE(nn.Module):
    def __init__(self, w=64, zc=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, w, 3, padding=1), Res(w), nn.Conv2d(w, 2 * w, 4, 2, 1), Res(2 * w),
                                 nn.Conv2d(2 * w, 2 * w, 4, 2, 1), Res(2 * w), nn.GroupNorm(8, 2 * w), nn.GELU(),
                                 nn.Conv2d(2 * w, zc, 1))
        self.dec = nn.Sequential(nn.Conv2d(zc, 2 * w, 3, padding=1), Res(2 * w), nn.ConvTranspose2d(2 * w, 2 * w, 4, 2, 1),
                                 Res(2 * w), nn.ConvTranspose2d(2 * w, w, 4, 2, 1), Res(w), nn.GroupNorm(8, w), nn.GELU(),
                                 nn.Conv2d(w, 3, 3, padding=1))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def psnr(a, b):
    mse = ((a - b) ** 2).mean((1, 2, 3)).clamp_min(1e-10)
    return float((10 * torch.log10(1 / mse)).mean())


def train_ae(imgs, a, dev):
    ae = AE(a.ae_w).to(dev)
    opt = optim.AdamW(ae.parameters(), lr=2e-3)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    xg, t0, step = imgs.to(dev), time.time(), 0
    while (time.time() - t0) / 60 < a.ae_min:
        idx = torch.randint(0, len(xg), (128,), device=dev)
        x = xg[idx].float() / 255
        if torch.rand(1).item() < 0.5:
            x = x.flip(3)
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1.0, (step + 1) / 200)
        opt.zero_grad()
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            rec, z = ae(x)
            loss = F.l1_loss(rec.float(), x) + 0.1 * F.l1_loss(sobel_mag(rec.float()), sobel_mag(x)) + 1e-4 * (z.float() ** 2).mean()
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        step += 1
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae, step, float(loss)


@torch.no_grad()
def encode_all(ae, imgs, dev, flip):
    out = []
    for i in range(0, len(imgs), 500):
        x = imgs[i:i + 500].to(dev).float() / 255
        out.append(ae.enc(x.flip(3) if flip else x).half())
    return torch.cat(out)


@torch.no_grad()
def decode(ae, z, dev):
    return torch.cat([ae.dec(z[i:i + 250].to(dev).float()).clamp(0, 1).cpu() for i in range(0, len(z), 250)])


def down32(x):
    return F.avg_pool2d(x, 2)


def bench(make, shape, dev, steps=25):
    m = make().to(dev)
    opt = optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randn(shape, device=dev)
    t = torch.rand(shape[0], device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(steps + 5):
        if i == 5:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad()
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            loss = m(x, t, None).float().pow(2).mean()
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.time() - t0) / steps
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else 0.0
    del m, opt
    return {"sec_per_step": sec, "steps_per_sec": 1 / sec, "peak_mb": mem}


def run_arm(name, a, dev, ae, imgs, lat0, latf, mu, sd, net, ruler, real_f, real_r, heldout, seed=0):
    set_seed(seed)
    lam = 0.0 if name == "baseline" else 1.0
    adapt = name == "repa_adapt"
    model = TinyUNet(base=a.base, mults=(1, 2, 4)).to(dev)
    ch = a.base * 4
    with torch.no_grad():
        tch = teacher_map(net, torch.rand(2, 3, 32, 32, device=dev)).shape[1]
    proj = nn.Sequential(nn.Conv2d(ch, 512, 1), nn.SiLU(), nn.Conv2d(512, tch, 1)).to(dev)
    st = {"on": False, "h": None}
    model.mid_attn.register_forward_hook(lambda m_, i, o: st.__setitem__("h", o) if st["on"] else None)
    ema = EMA(model, decay=0.999)
    params = list(model.parameters()) + (list(proj.parameters()) if lam > 0 else [])
    opt = optim.AdamW(params, lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    imgs_g = imgs.to(dev)
    NB = 16
    ema_l = torch.ones(NB, device=dev)
    ck = sorted({max(1, a.steps * (i + 1) // a.evals) for i in range(a.evals)})
    curve, t0, step, last_imgs = [], time.time(), 0, None
    import copy
    ev = copy.deepcopy(model)

    def evaluate():
        ema.copy_to(ev)
        ev.eval()
        st["on"] = False
        gd = torch.Generator(device=dev).manual_seed(7)
        outs = []
        with torch.no_grad():
            for i in range(0, a.n_eval, 250):
                n = min(250, a.n_eval - i)
                z = sample_heun(ev, (n, 3, 16, 16), steps=a.sample_steps, cond=None, device=dev, generator=gd)
                outs.append(decode(ae, z * sd + mu, dev))
        im = torch.cat(outs)
        r = {"fd_r9": frechet(feats(net, down32(im), dev), real_f), "confidence": F.softmax(logits(net, down32(im), dev), 1).max(1)[0].mean().item()}
        if ruler is not None:
            r["fd_ruler"] = frechet(ruler_feats(ruler, down32(im), dev), real_r)
        return im, r

    while step < a.steps:
        model.train()
        idx = torch.randint(0, len(lat0), (128,), device=dev)
        f = torch.rand(len(idx), device=dev) < 0.5
        z1 = torch.where(f[:, None, None, None], latf[idx].float(), lat0[idx].float())
        z1 = (z1 - mu) / sd
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1.0, (step + 1) / 200)
        b = len(idx)
        if adapt:
            p = ema_l.sqrt() + 1e-3
            bins = torch.multinomial(p / p.sum(), b, replacement=True)
            t = (bins.float() + torch.rand(b, device=dev)) / NB
        else:
            t = torch.rand(b, device=dev)
        tv = t.view(b, 1, 1, 1)
        x0 = torch.randn_like(z1)
        xt = (1 - tv) * x0 + tv * z1
        opt.zero_grad()
        st["on"] = lam > 0
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            vh = model(xt, t, None)
            per = ((vh.float() - (z1 - x0)) ** 2).mean((1, 2, 3))
            loss = per.mean()
            if lam > 0:
                img = imgs_g[idx].float() / 255
                img = torch.where(f[:, None, None, None], img.flip(3), img)
                tgt = teacher_map(net, down32(img)).float()
                z = F.interpolate(proj(st["h"]).float(), size=tgt.shape[-2:], mode="bilinear", align_corners=False)
                align = 1 - F.cosine_similarity(z, tgt, dim=1).mean()
                total = loss + lam * align
            else:
                align, total = torch.zeros(()), loss
        st["on"] = False
        if adapt:
            bi = (t * NB).long().clamp(max=NB - 1)
            sums = torch.zeros(NB, device=dev).index_add_(0, bi, per.detach())
            cnt = torch.bincount(bi, minlength=NB).float()
            m_ = cnt > 0
            ema_l[m_] = 0.9 * ema_l[m_] + 0.1 * sums[m_] / cnt[m_]
        if scaler:
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            total.backward()
            opt.step()
        ema.update(model)
        step += 1
        if step in ck:
            last_imgs, r = evaluate()
            r.update(step=step, minutes=(time.time() - t0) / 60, flow_loss=loss.item(), align=float(align))
            curve.append(r)
            print(name, r, flush=True)
    return curve, last_imgs[:8], count_params(model)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.base, a.steps, a.evals, a.n_eval, a.sample_steps, a.net_epochs, width = 80, 0.03, 16, 16, 6, 2, 20, 2, 1, 0.25
        a.arms = "baseline,repa_adapt"
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    m = {}
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    m["data_source"] = src
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    m["n_train_imgs"] = len(imgs)

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev)
    real_f = feats(net, down32(heldout.float() / 255), dev)
    real_r = ruler_feats(ruler, down32(heldout.float() / 255), dev)
    m["real_vs_real_fd"] = frechet(real_f[: len(real_f) // 2], real_f[len(real_f) // 2:]) if len(real_f) >= 4 else None
    print("teachers ready", flush=True)

    ae, ae_steps, ae_loss = train_ae(imgs, a, dev)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    mu = lat0.float().mean((0, 2, 3), keepdim=True)
    sd = lat0.float().std((0, 2, 3), keepdim=True) + 1e-6
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    hx = heldout.float() / 255
    m["autoencoder"] = {"steps": ae_steps, "loss": ae_loss, "psnr_db": psnr(rec, hx), "compression": 64 * 64 * 3 / (16 * 16 * 3),
                        "fd_r9_recon_vs_real": frechet(feats(net, down32(rec), dev), real_f),
                        "fd_ruler_recon_vs_real": frechet(ruler_feats(ruler, down32(rec), dev), real_r)}
    print(m["autoencoder"], flush=True)

    # hız / VRAM: piksel 64x64 ve latent 16x16 (aynı U-Net, aynı taban)
    mk = lambda: TinyUNet(base=a.base, mults=(1, 2, 4))  # noqa: E731
    bs = 128 if not a.smoke else 8
    m["bench"] = {"pixel_64": bench(mk, (bs, 3, 64, 64), dev), "latent_16": bench(mk, (bs, 3, 16, 16), dev)}
    m["bench"]["speedup_x"] = m["bench"]["latent_16"]["steps_per_sec"] / max(m["bench"]["pixel_64"]["steps_per_sec"], 1e-9)
    print(m["bench"], flush=True)

    res, rows = {}, [heldout[:8].float() / 255, rec[:8]]
    for name in [x.strip() for x in a.arms.split(",") if x.strip()]:
        c, g, npar = run_arm(name, a, dev, ae, imgs, lat0, latf, mu, sd, net, ruler, real_f, real_r, heldout)
        res[name] = c
        rows.append(g)
        m["params"] = npar
        m["curves"] = res
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    m["summary"] = {n: {"fd_r9": c[-1]["fd_r9"], "fd_ruler": c[-1]["fd_ruler"], "confidence": c[-1]["confidence"]} for n, c in res.items()}
    try:
        from PIL import Image
        g = torch.cat([torch.cat(list(r), 2) for r in rows], 1).permute(1, 2, 0)
        arr = (g.clamp(0, 1) * 255).byte().numpy()
        Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.NEAREST).save(out / "grid_latent64.png")
    except Exception as exc:  # noqa: BLE001
        m["grid_error"] = str(exc)[:120]
    m.update(peak_mem_mb=peak_memory_mb(dev), total_seconds=time.time() - t_all)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
