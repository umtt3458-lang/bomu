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

from experiments.ae_gan import ARMS, sharp  # noqa: E402
from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, teacher_map, train_ruler  # noqa: E402
from experiments.health import ae_report, ensure_ae_ok, guard_loss  # noqa: E402
from experiments.latent64 import decode, down32, encode_all, load_images  # noqa: E402
from experiments.evalkit import image_metrics, sample_images  # noqa: E402
from experiments.latent_core import NULL, save_grid, train_latent  # noqa: E402
from experiments.shared_ae import fingerprint, load_or_train_ae  # noqa: E402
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
    ap.add_argument("--ckpt-min", type=float, default=30.0, help="devam için ara kayıt aralığı (0=kapalı)")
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
    """Bir kolu eğit (ortak çekirdek: devam edebilir, NaN korumalı); ara değerlendirme eğrisini döndür."""
    want, out, kept = ctx["want"], ctx["out"], ctx["kept"]

    def evaluate(ev, tag, ema):
        im = sample_images(ev, a, ctx, want)
        r = image_metrics(im, want, ctx)
        rows = [im[want == c][:8] for c in kept]
        width = min(len(r_) for r_ in rows)
        save_grid([r_[:width] for r_ in rows], out / f"grid_{name}_{tag}.png")
        return r

    def on_curve(curve):
        ctx["m"]["arms"][name] = list(curve)
        ctx["dump"]()

    curve = train_latent(name, labels, a, ctx, evaluate, on_curve)
    ctx["m"]["arms"][name] = list(curve)
    ctx["dump"]()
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
    m = {"data_source": src, "data_fingerprint": fingerprint(imgs), "config": dict(vars(a)), "arms": {}}

    def dump():
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev).eval()
    for p in ruler.parameters():
        p.requires_grad_(False)
    ae, ae_steps, _, _ = load_or_train_ae("ae_gan", ARMS["ae_gan"], imgs, a, dev, out)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    hx = heldout.float() / 255
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m["ae_check"] = ae_report(lat0, rec)
    print("AE kontrol", m["ae_check"], flush=True)
    dump()
    ensure_ae_ok(m["ae_check"])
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
