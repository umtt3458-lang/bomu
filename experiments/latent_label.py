#!/usr/bin/env python3
"""Plato deneyi: sözde etiket kalitesi sınıf koşullu latent difüzyonu sınırlıyor mu?

İki kol, aynı otokodlayıcı, aynı model/tohum, aynı eğitim süresi (latent_cond kurulumu):
  all   : her görüntü öğretmenin tahmin ettiği etiketle eğitilir.
  clean : güveni --conf altındaki ve --drop-classes (STL-10'da olmayan kurbağa) görüntüleri koşulsuz (NULL) sayılır.
İki kol da aynı sınıflarda (--drop-classes dışındakiler) değerlendirilir; sonuçlar bu yüzden eşleştirilmiştir.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import copy  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiments.ae_gan import ARMS, sharp, train_arm  # noqa: E402
from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, teacher_map, train_ruler  # noqa: E402
from experiments.latent64 import decode, down32, encode_all, load_images  # noqa: E402
from experiments.latent_cond import CFG, NULL, build_model, save_grid  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.train_utils import cosine_warmup_lr  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=28.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=160)
    ap.add_argument("--train-min", type=float, default=60.0, help="kol başına eğitim süresi")
    ap.add_argument("--evals", type=int, default=3)
    ap.add_argument("--arms", default="all,clean")
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--drop-classes", default="6", help="CIFAR sınıf numaraları, virgülle (6 = kurbağa)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=25)
    ap.add_argument("--out", default="out_latent_label")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def clean_labels(pred, conf, threshold, drop):
    """Güvensiz veya atılan sınıfa düşen görüntülere NULL etiketi ver."""
    bad = conf < threshold
    for c in drop:
        bad |= pred == c
    return torch.where(bad, torch.full_like(pred, NULL), pred)


def train_one(name, labels, a, ctx):
    """Bir kolu süre bütçesiyle eğit; ara değerlendirme eğrisini döndür."""
    set_seed(0)
    dev = ctx["dev"]
    net, ruler, ae, mu, sd = ctx["net"], ctx["ruler"], ctx["ae"], ctx["mu"], ctx["sd"]
    model = build_model(a.base).to(dev)
    with torch.no_grad():
        tch = teacher_map(net, torch.rand(2, 3, 32, 32, device=dev)).shape[1]
    proj = nn.Sequential(nn.Conv2d(a.base * 4, 512, 1), nn.SiLU(), nn.Conv2d(512, tch, 1)).to(dev)
    ev = copy.deepcopy(model).eval()
    hook = {"on": False, "h": None}
    model.mid_attn.register_forward_hook(lambda mod, i, o: hook.__setitem__("h", o) if hook["on"] else None)
    ema = EMA(model, decay=0.999)
    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    want = ctx["want"]

    @torch.no_grad()
    def evaluate(tag):
        ema.copy_to(ev)
        gen = torch.Generator(device=dev).manual_seed(7)
        wrapped = CFG(ev, a.cfg).eval()
        outs = []
        for i in range(0, len(want), 200):
            c = want[i:i + 200].to(dev)
            with autocast_ctx(dev.type, "fp16"):
                z = sample_heun(wrapped, (len(c), 3, 16, 16), steps=a.sample_steps, cond=c,
                                device=str(dev), generator=gen)
            outs.append(decode(ae, z.float() * sd + mu, dev))
        im = torch.cat(outs)
        small = down32(im)
        rows = [im[want == c][:8] for c in ctx["kept"]]
        width = min(len(r) for r in rows)
        save_grid([r[:width] for r in rows], ctx["out"] / f"grid_{name}_{tag}.png")
        return {"fd_r9": frechet(feats(net, small, dev), ctx["real_f"]),
                "fd_ruler": frechet(ruler_feats(ruler, small, dev), ctx["real_r"]),
                "sharpness_ratio": float(sharp(im)) / ctx["real_sharp"],
                "class_acc_teacher": float((logits(net, small, dev).argmax(1) == want).float().mean()),
                "class_acc_ruler": float((logits(ruler, small, dev).argmax(1) == want).float().mean())}

    lat0, latf, imgs_g = ctx["lat0"], ctx["latf"], ctx["imgs_g"]
    budget = a.train_min * 60
    marks = [budget * (i + 1) / a.evals for i in range(a.evals)]
    curve, step, trained, tick = [], 0, 0.0, time.time()
    while marks:
        model.train()
        idx = torch.randint(0, len(lat0), (a.batch,), device=dev)
        f = torch.rand(a.batch, device=dev) < 0.5
        z1 = (torch.where(f[:, None, None, None], latf[idx].float(), lat0[idx].float()) - mu) / sd
        t = torch.rand(a.batch, device=dev)
        tv = t.view(-1, 1, 1, 1)
        x0 = torch.randn_like(z1)
        xt = (1 - tv) * x0 + tv * z1
        lab = labels[idx].clone()
        lab[torch.rand(a.batch, device=dev) < 0.1] = NULL
        progress = min(1.0, (trained + time.time() - tick) / budget)
        if step < 500:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / 500
        else:
            for g in opt.param_groups:
                g["base_lr"] = a.lr
            cosine_warmup_lr(opt, int(progress * 10000), 10000, 0, min_ratio=0.1)
        opt.zero_grad(set_to_none=True)
        hook["on"] = True
        with autocast_ctx(dev.type, "fp16"):
            v = model(xt, t, lab)
            flow = F.mse_loss(v.float(), z1 - x0)
            img = imgs_g[idx].float() / 255
            img = torch.where(f[:, None, None, None], img.flip(3), img)
            with torch.no_grad():
                tgt = teacher_map(net, down32(img)).float()
            z = F.interpolate(proj(hook["h"]).float(), size=tgt.shape[-2:], mode="bilinear", align_corners=False)
            align = 1 - F.cosine_similarity(z, tgt, dim=1).mean()
            total = flow + align
        hook["on"] = False
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        ema.decay = min(0.999, (step + 1) / (step + 10))
        ema.update(model)
        step += 1
        if step % 500 == 0:
            print(f"{name} adim {step} flow {flow.item():.4f} hizalama {align.item():.4f}", flush=True)
            if not torch.isfinite(total):
                raise SystemExit(f"{name}: kayip sonlu degil, adim {step}")
        if trained + time.time() - tick >= marks[0]:
            trained += time.time() - tick
            marks.pop(0)
            r = evaluate(f"eval{a.evals - len(marks)}")
            r.update(step=step, train_minutes=trained / 60, flow_loss=flow.item(), align=float(align))
            curve.append(r)
            ctx["m"]["arms"][name] = curve
            ctx["dump"]()
            print(name, r, flush=True)
            tick = time.time()
    return curve


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.base, a.train_min, a.evals = 80, 0.04, 16, 16, 0.05, 1
        a.batch, a.n_eval, a.sample_steps, a.net_epochs, a.conf, width = 16, 27, 2, 1, 0.1, 0.25
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    m = {"data_source": src, "config": dict(vars(a)), "arms": {}}

    def dump():
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev).eval()
    for p in ruler.parameters():
        p.requires_grad_(False)
    ae, ae_steps, _, _ = train_arm("ae_gan", ARMS["ae_gan"], imgs, a, dev)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    hx = heldout.float() / 255
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m["ae_check"] = {"latent_finite": bool(torch.isfinite(lat0.float()).all()),
                     "recon_finite": bool(torch.isfinite(rec).all()), "recon_mean": float(rec.mean()),
                     "latent_absmax": float(lat0.float().abs().max())}
    print("AE kontrol", m["ae_check"], flush=True)
    dump()
    if not (m["ae_check"]["latent_finite"] and m["ae_check"]["recon_finite"]):
        raise SystemExit("otokodlayici bozuk (NaN/inf): latent veya yeniden uretim sonlu degil")
    imgs_g = imgs.to(dev)
    lg = torch.cat([logits(net, down32(imgs_g[i:i + 1000].float() / 255), dev)
                    for i in range(0, len(imgs_g), 1000)])
    conf, pred = lg.softmax(1).max(1)
    drop = [int(c) for c in a.drop_classes.split(",") if c.strip()]
    kept = [c for c in range(10) if c not in drop]
    sets = {"all": pred, "clean": clean_labels(pred, conf, a.conf, drop)}
    m["autoencoder_steps"] = ae_steps
    m["pseudo_label_hist"] = torch.bincount(pred, minlength=10).tolist()
    m["clean_label_hist"] = torch.bincount(sets["clean"], minlength=11).tolist()
    m["confidence_quantiles"] = torch.quantile(conf.float(), torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])).tolist()
    dump()
    ctx = {"dev": dev, "net": net, "ruler": ruler, "ae": ae, "lat0": lat0, "latf": latf, "imgs_g": imgs_g,
           "mu": lat0.float().mean((0, 2, 3), keepdim=True), "sd": lat0.float().std((0, 2, 3), keepdim=True) + 1e-6,
           "real_f": feats(net, down32(hx), dev), "real_r": ruler_feats(ruler, down32(hx), dev),
           "real_sharp": float(sharp(hx)), "want": torch.tensor(kept)[torch.arange(a.n_eval) % len(kept)],
           "kept": kept, "out": out, "m": m, "dump": dump}
    for name in a.arms.split(","):
        train_one(name, sets[name].to(dev), a, ctx)
    m.update(summary={k: v[-1] for k, v in m["arms"].items()}, peak_mem_mb=peak_memory_mb(dev.type),
             total_seconds=time.time() - t_all)
    dump()
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
