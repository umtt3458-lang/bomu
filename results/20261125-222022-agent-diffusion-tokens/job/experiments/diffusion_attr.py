#!/usr/bin/env python3
"""Nesne + renk BİRLEŞTİRME: ResNet9 (%94) özelliği = nesne koşulu, piksellerden ortalama renk = renk koşulu.
Koşul parçaları bağımsız bırakılarak eğitilir; örneklemede kavram başına ayrı kılavuz (composable CFG):
  v = v0 + w_cls (v_cls - v0) + w_col (v_col - v0).
Sınav: eğitimde HİÇ görülmeyen (sınıf, renk) kombinasyonları (ör. mavi at, yeşil araba, kırmızı gemi).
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

from experiments.fast_convnet import ResNet9, augment_strong  # noqa: E402
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402
from src.understand.patch_dict import PatchDictionary  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
COLORS = ["kirmizi", "yesil", "mavi"]
HELD = [(7, 2), (3, 1), (1, 1), (8, 0), (6, 0)]   # (sınıf, renk) eğitimde yok: mavi at, yeşil kedi, yeşil araba, kırmızı gemi, kırmızı kurbağa


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net-epochs", type=int, default=20)
    ap.add_argument("--pca", type=int, default=16)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--diff-min", type=float, default=12.0)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--w-cls", type=float, default=2.0)
    ap.add_argument("--w-col", type=float, default=3.0)
    ap.add_argument("--gain", type=float, default=1.5)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--per-combo", type=int, default=6)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--out", default="out_attr")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def color_bucket(x):
    """0 kırmızı, 1 yeşil, 2 mavi, 3 nötr (ortalama RGB'nin gri'den sapmasına göre)."""
    m = x.mean((2, 3))
    dev = m - m.mean(1, keepdim=True)
    s, b = dev.max(1)
    return torch.where(s > 0.04, b, torch.full_like(b, 3))


def train_r9(x, y, epochs, width, dev):
    model = ResNet9(width=width).to(dev)
    pd_ = PatchDictionary(k=64, patch=3, stride=1, pool=3, n_patches=min(len(x), 5000), seed=0)
    pd_.fit(x)
    if pd_.centroids_ is not None:
        w = (pd_.centroids_.to(dev) @ pd_.W_.to(dev)).reshape(64, 3, 3, 3)
        with torch.no_grad():
            model.conv1.weight.copy_(w)
    bs = 512
    opt = optim.SGD(model.parameters(), lr=0.2, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=0.2, total_steps=epochs * ((len(x) + bs - 1) // bs), pct_start=0.2)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    xg, yg = x.to(dev), y.to(dev)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xg), device=dev)
        for i in range(0, len(xg), bs):
            idx = perm[i:i + bs]
            xb, yb = augment_strong(xg[idx]), yg[idx]
            opt.zero_grad()
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    loss = crit(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
            sch.step()
    return model.eval()


@torch.no_grad()
def feats(model, x, dev, bs=500):
    out = []
    for i in range(0, len(x), bs):
        h = x[i:i + bs].to(dev)
        h = model.act(model.bn1(model.conv1(h)))
        h = model.l3(model.l2(model.l1(h)))
        out.append(F.adaptive_max_pool2d(h, 1).flatten(1).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def logits(model, x, dev, bs=500):
    return torch.cat([model(x[i:i + bs].to(dev)).float().cpu() for i in range(0, len(x), bs)])


class Composed(nn.Module):
    """Kavram başına ayrı kılavuz: v = v0 + w_cls (v_cls - v0) + w_col (v_col - v0). cond = [sınıf(P) | renk(3)]."""

    def __init__(self, m, p, w_cls, w_col):
        super().__init__()
        self.m, self.p, self.wc, self.wk = m, p, w_cls, w_col

    def forward(self, x, t, cond):
        z = torch.zeros_like(cond)
        c_cls, c_col = z.clone(), z.clone()
        c_cls[:, :self.p] = cond[:, :self.p]
        c_col[:, self.p:] = cond[:, self.p:]
        v0 = self.m(x, t, z)
        v = v0
        if self.wc:
            v = v + self.wc * (self.m(x, t, c_cls) - v0)
        if self.wk:
            v = v + self.wk * (self.m(x, t, c_col) - v0)
        return v


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        x_all, y_all = torch.rand(400, 3, 32, 32), torch.arange(400) % 10
        x_te, y_te = torch.rand(60, 3, 32, 32), torch.arange(60) % 10
        a.net_epochs, a.base, a.pca, a.diff_min, a.per_combo, a.sample_steps, width = 1, 16, 4, 0.02, 1, 2, 0.25
    else:
        d = load_cifar10(a.data_root, n_train=a.n_train, n_val=1000, n_test=5000, seed=0, synthetic=False)
        x_all, y_all = d["x_train"].cpu(), d["y_train"].cpu().long()
        x_te, y_te = d["x_test"].cpu(), d["y_test"].cpu().long()
    m = {}
    net = train_r9(x_all, y_all, a.net_epochs, width, dev)
    m["convnet_test_acc"] = (logits(net, x_te, dev).argmax(1) == y_te).float().mean().item()
    print("ResNet9 test", m["convnet_test_acc"], flush=True)

    # koşullar
    f_all = feats(net, x_all, dev)
    fmean = f_all.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(f_all[:10000] - fmean, q=a.pca, center=False)
    c_cls = (f_all - fmean) @ V
    cs = c_cls.std(0, keepdim=True) + 1e-6
    c_cls = c_cls / cs
    col = x_all.mean((2, 3))
    cm_, csd = col.mean(0, keepdim=True), col.std(0, keepdim=True) + 1e-6
    c_col = (col - cm_) / csd
    bucket = color_bucket(x_all)
    # eğitimde görülmeyecek kombinasyonlar
    keep = torch.ones(len(x_all), dtype=torch.bool)
    for (k, j) in HELD:
        keep &= ~((y_all == k) & (bucket == j))
    m["train_images_used"], m["train_images_removed"] = int(keep.sum()), int((~keep).sum())
    xtr, ctr = x_all[keep], torch.cat([c_cls, c_col], 1)[keep]
    P = a.pca

    model = TinyUNet(base=a.base, feat_dim=P + 3).to(dev)
    ema = EMA(model, decay=0.999)
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    xg, cg = xtr.to(dev), ctr.to(dev)
    t0, n, last = time.time(), 0, 0.0
    while (time.time() - t0) / 60 < a.diff_min:
        idx = torch.randint(0, len(xg), (128,), device=dev)
        x1 = xg[idx] * 2 - 1
        if torch.rand(1).item() < 0.5:
            x1 = x1.flip(3)
        c = cg[idx].clone()
        u = torch.rand(len(idx), device=dev)
        c[u < 0.10] = 0.0                              # ikisi de yok
        c[(u >= 0.10) & (u < 0.25), :P] = 0.0           # yalnız renk kalır
        c[(u >= 0.25) & (u < 0.40), P:] = 0.0           # yalnız nesne kalır
        opt.zero_grad()
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            loss = flow_matching_loss(model, x1, c)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        ema.update(model)
        n += 1
        last = loss.item()
    ema.copy_to(model)
    model.eval()
    m["diffusion"] = {"steps": n, "loss_last": last, "params": count_params(model)}
    print(m["diffusion"], flush=True)

    # prompt vektörleri: sınıf prototipi (+gürültü) ve renk kovasının ortalama rengi
    mu = torch.stack([c_cls[y_all == k].mean(0) if (y_all == k).any() else torch.zeros(P) for k in range(10)])
    sd = torch.stack([c_cls[y_all == k].std(0) if (y_all == k).sum() > 1 else torch.ones(P) for k in range(10)])
    gmean = c_col.mean(0, keepdim=True)
    col_proto = []
    for j in range(3):
        sel = bucket == j
        v = c_col[sel].mean(0) if sel.any() else gmean[0]
        col_proto.append(gmean[0] + a.gain * (v - gmean[0]))
    col_proto = torch.stack(col_proto)

    def make_cond(g):
        rows, tags = [], []
        for k in range(10):
            for j in range(3):
                for _ in range(a.per_combo):
                    rows.append(torch.cat([mu[k] + a.temp * sd[k] * torch.randn(P), col_proto[j]]))
                    tags.append((k, j))
        return torch.stack(rows), tags

    def gen(w_cls, w_col, seed):
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        cond, tags = make_cond(g)
        wrap = Composed(model, P, w_cls, w_col).eval()
        res = []
        gd = torch.Generator(device=dev).manual_seed(seed)
        with torch.no_grad():
            for i in range(0, len(cond), 90):
                c = cond[i:i + 90].to(dev)
                s = sample_heun(wrap, (len(c), 3, 32, 32), steps=a.sample_steps, cond=c, device=dev, generator=gd)
                res.append(((s + 1) / 2).clamp(0, 1).cpu())
        return torch.cat(res), tags

    def score(images, tags):
        ck = torch.tensor([t[0] for t in tags])
        cj = torch.tensor([t[1] for t in tags])
        held = torch.tensor([(t in HELD) for t in tags])
        cls_ok = (logits(net, images, dev).argmax(1) == ck)
        col_ok = (color_bucket(images) == cj)
        r = {"class_acc": cls_ok.float().mean().item(), "color_acc": col_ok.float().mean().item(),
             "both_acc": (cls_ok & col_ok).float().mean().item()}
        for name, sel in (("seen", ~held), ("held_out", held)):
            if sel.any():
                r[f"{name}_class"] = cls_ok[sel].float().mean().item()
                r[f"{name}_color"] = col_ok[sel].float().mean().item()
                r[f"{name}_both"] = (cls_ok & col_ok)[sel].float().mean().item()
        return r

    imgs, tags = gen(a.w_cls, a.w_col, 1)
    m["composed"] = score(imgs, tags)
    imgs0, tags0 = gen(a.w_cls, 0.0, 1)
    m["no_color_guidance"] = score(imgs0, tags0)
    m["chance"] = {"class": 0.1, "color_naive": 1 / 3}
    m["held_out_combos"] = [f"{CLASSES[k]}-{COLORS[j]}" for k, j in HELD]
    # ızgara: satır = sınıf, sütun = renk x örnek
    try:
        from PIL import Image
        pc = a.per_combo
        take = min(pc, 4)
        g = imgs.reshape(10, 3, pc, 3, 32, 32)[:, :, :take]
        g = g.permute(0, 4, 1, 2, 5, 3).reshape(10 * 32, 3 * take * 32, 3)
        arr = (g.clamp(0, 1) * 255).byte().numpy()
        Image.fromarray(arr).resize((arr.shape[1] * 4, arr.shape[0] * 4), Image.NEAREST).save(out / "grid_attr.png")
    except Exception as exc:  # noqa: BLE001
        m["grid_error"] = str(exc)[:120]
    m.update(peak_mem_mb=peak_memory_mb(dev), total_seconds=time.time() - t_all, pca=a.pca)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
