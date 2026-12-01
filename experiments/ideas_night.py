#!/usr/bin/env python3
"""Gece deneyleri (anlama katmanını kalite artırıcı olarak kullanma). Fazlar:
 1  kendini kontrol eden üretim: sınıf koşullu latent difüzyon, N aday -> anlama katmanı en iyiyi seçer; hakem BAĞIMSIZ cetvel.
 5  veriyi akıllı seçmek: %30 veri, rastgele vs küme-dengeli (anlama katmanı gömmeleriyle) vs tüm veri.
 3  çok katmanlı REPA: tek katman hizalama vs 3 seviye (16x16<->l1, 8x8<->l2, 4x4<->l3).
 6  yerleşim kontrolü: 4x4 bölge-renk tokenları + sınıf tokenı (XAttnUNet); sipariş edilen bölge renklerine uyum (MAE).
Veri/ölçüt latent64.py ile aynı (STL-10 64x64, ResNet9 + FastConvNet cetvelleri, sözde etiket = anlama katmanı).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402

from experiments.ae_gan import ARMS, sharp, train_arm  # noqa: E402
from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, train_ruler  # noqa: E402
from experiments.latent64 import decode, down32, encode_all, load_images, psnr  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.diffusion.model_xattn import XAttnUNet  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phases", default="1,5,3,6")
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=20.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=96)
    ap.add_argument("--steps-cls", type=int, default=15000)
    ap.add_argument("--steps-sel", type=int, default=6000)
    ap.add_argument("--steps-ml", type=int, default=12000)
    ap.add_argument("--steps-layout", type=int, default=12000)
    ap.add_argument("--layout-min", type=float, default=35.0)
    ap.add_argument("--n-cand", type=int, default=8)
    ap.add_argument("--targets", type=int, default=60)
    ap.add_argument("--w-cls", type=float, default=3.0)
    ap.add_argument("--w-layout", type=float, default=2.0)
    ap.add_argument("--k-clusters", type=int, default=150)
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--budget-min", type=float, default=300.0)
    ap.add_argument("--out", default="out_ideas")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


@torch.no_grad()
def tmaps(net, x):
    h = net.act(net.bn1(net.conv1(x)))
    a1 = net.l1(h)
    a2 = net.l2(a1)
    a3 = net.l3(a2)
    return a1, a2, a3


def cos_loss(z, tgt):
    if z.shape[-2:] != tgt.shape[-2:]:
        z = F.interpolate(z, size=tgt.shape[-2:], mode="bilinear", align_corners=False)
    return 1 - F.cosine_similarity(z, tgt, dim=1).mean()


class CFGClass(nn.Module):
    def __init__(self, m, w):
        super().__init__()
        self.m, self.w = m, w

    def forward(self, x, t, c):
        vc = self.m(x, t, c)
        vu = self.m(x, t, torch.full_like(c, 10))
        return vu + self.w * (vc - vu)


class LayoutModel(nn.Module):
    """cond (B,50) = [bırak(1) | sınıf(1) | 16 bölge x RGB(48)] -> 17 token -> XAttnUNet."""

    def __init__(self, base, tok_dim=64):
        super().__init__()
        self.cls = nn.Embedding(10, tok_dim)
        self.reg = nn.Linear(3, tok_dim)
        self.pos = nn.Parameter(torch.randn(1, 16, tok_dim) * 0.02)
        self.null = nn.Parameter(torch.randn(1, 17, tok_dim) * 0.02)
        self.unet = XAttnUNet(base=base, tok_dim=tok_dim, n_tok=17)

    def forward(self, x, t, cond):
        b = cond.shape[0]
        drop = cond[:, 0] > 0.5
        lab = cond[:, 1].long().clamp(0, 9)
        reg = ((cond[:, 2:].reshape(b, 16, 3)) - 0.45) / 0.25
        tok = torch.cat([self.cls(lab)[:, None], self.reg(reg) + self.pos], 1)
        tok = torch.where(drop[:, None, None], self.null.expand(b, -1, -1).to(tok.dtype), tok)
        return self.unet(x, t, tok)


class CFGLayout(nn.Module):
    def __init__(self, m, w):
        super().__init__()
        self.m, self.w = m, w

    def forward(self, x, t, c):
        vc = self.m(x, t, c)
        cu = c.clone()
        cu[:, 0] = 1.0
        vu = self.m(x, t, cu)
        return vu + self.w * (vc - vu)


def region16(img):
    """(B,3,H,W) -> (B,16,3) 4x4 bölge ortalama renkleri."""
    return F.adaptive_avg_pool2d(img, 4).reshape(img.shape[0], 3, 16).transpose(1, 2)


def sample_decode(model_fn, n, cond, ctx, a, dev, seed=7):
    gd = torch.Generator(device=dev).manual_seed(seed)
    outs = []
    with torch.no_grad():
        for i in range(0, n, 250):
            k = min(250, n - i)
            c = None if cond is None else cond[i:i + k]
            z = sample_heun(model_fn, (k, 3, 16, 16), steps=a.sample_steps, cond=c, device=dev, generator=gd)
            outs.append(decode(ctx.ae, z * ctx.sd + ctx.mu, dev))
    return torch.cat(outs)


def quality(im, ctx, dev):
    return {"fd_r9": frechet(feats(ctx.net, down32(im), dev), ctx.real_f),
            "fd_ruler": frechet(ruler_feats(ctx.ruler, down32(im), dev), ctx.real_r),
            "confidence": F.softmax(logits(ctx.net, down32(im), dev), 1).max(1)[0].mean().item()}


def train_lat(a, dev, ctx, steps, align="single", cls=False, idx=None):
    set_seed(0)
    cuda = dev.type == "cuda"
    base = a.base
    model = TinyUNet(base=base, mults=(1, 2, 4), n_classes=11 if cls else 0).to(dev)
    with torch.no_grad():
        ch = [t.shape[1] for t in tmaps(ctx.net, torch.rand(2, 3, 32, 32, device=dev))]
    mk = lambda i, o: nn.Sequential(nn.Conv2d(i, 512, 1), nn.SiLU(), nn.Conv2d(512, o, 1)).to(dev)  # noqa: E731
    heads = nn.ModuleList()
    if align == "single":
        heads.append(mk(4 * base, ch[1]))
    elif align == "multi":
        heads.extend([mk(base, ch[0]), mk(2 * base, ch[1]), mk(4 * base, ch[2])])
    st = {"on": False, "h": [None, None, None]}
    model.down_blocks[0].register_forward_hook(lambda m_, i, o: st["h"].__setitem__(0, o) if st["on"] else None)
    model.down_blocks[1].register_forward_hook(lambda m_, i, o: st["h"].__setitem__(1, o) if st["on"] else None)
    model.mid_attn.register_forward_hook(lambda m_, i, o: st["h"].__setitem__(2, o) if st["on"] else None)
    ema = EMA(model, decay=0.999)
    params = list(model.parameters()) + list(heads.parameters())
    opt = optim.AdamW(params, lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if cuda else None
    idx = torch.arange(len(ctx.lat0), device=dev) if idx is None else idx
    t0, step, last = time.time(), 0, 0.0
    while step < steps:
        model.train()
        bi = idx[torch.randint(0, len(idx), (128,), device=dev)]
        f = torch.rand(len(bi), device=dev) < 0.5
        z1 = (torch.where(f[:, None, None, None], ctx.latf[bi].float(), ctx.lat0[bi].float()) - ctx.mu) / ctx.sd
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1.0, (step + 1) / 200)
        b = len(bi)
        t = torch.rand(b, device=dev)
        tv = t.view(b, 1, 1, 1)
        x0 = torch.randn_like(z1)
        xt = (1 - tv) * x0 + tv * z1
        lab = None
        if cls:
            lab = ctx.labels[bi].clone()
            lab[torch.rand(b, device=dev) < 0.1] = 10
        opt.zero_grad()
        st["on"] = align != "none"
        with autocast_ctx(dev, dtype="fp16" if cuda else None):
            vh = model(xt, t, lab)
            loss = F.mse_loss(vh.float(), (z1 - x0).float())
            total = loss
            if align != "none":
                img = ctx.imgs_g[bi].float() / 255
                img = torch.where(f[:, None, None, None], img.flip(3), img)
                a1, a2, a3 = tmaps(ctx.net, down32(img))
                if align == "single":
                    al = cos_loss(heads[0](st["h"][2]).float(), a2.float())
                else:
                    al = (cos_loss(heads[0](st["h"][0]).float(), a1.float()) + cos_loss(heads[1](st["h"][1]).float(), a2.float())
                          + cos_loss(heads[2](st["h"][2]).float(), a3.float())) / 3
                total = loss + al
        st["on"] = False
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
        last = float(loss)
    ev = copy.deepcopy(model)
    ema.copy_to(ev)
    ev.eval()
    return ev, {"steps": step, "minutes": (time.time() - t0) / 60, "flow_loss": last, "params": count_params(model)}


def kmeans_labels(x, k, iters=10, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        lab = torch.cdist(x, c).argmin(1)
        for j in range(k):
            mk = lab == j
            if mk.any():
                c[j] = x[mk].mean(0)
    return lab


def cluster_balanced(lab, n_target, k, seed=0):
    rng = np.random.RandomState(seed)
    lab = lab.cpu().numpy()
    chosen = []
    per = max(1, n_target // k)
    for j in range(k):
        ids = np.where(lab == j)[0]
        rng.shuffle(ids)
        chosen += list(ids[:per])
    rest = np.setdiff1d(np.arange(len(lab)), np.array(chosen, dtype=np.int64))
    rng.shuffle(rest)
    chosen += list(rest[:max(0, n_target - len(chosen))])
    return np.array(chosen[:n_target], dtype=np.int64)


def phase1(a, dev, ctx):
    ev, tr = train_lat(a, dev, ctx, a.steps_cls, align="single", cls=True)
    wrap = CFGClass(ev, a.w_cls).eval()
    T, N = a.targets, a.n_cand
    firsts, bests, labs = [], [], []
    for c in range(10):
        lab = torch.full((T * N,), c, device=dev, dtype=torch.long)
        im = sample_decode(wrap, T * N, lab, ctx, a, dev, seed=100 + c)
        p = F.softmax(logits(ctx.net, down32(im), dev), 1)[:, c].view(T, N)
        best = p.argmax(1)
        im = im.view(T, N, *im.shape[1:])
        firsts.append(im[:, 0])
        bests.append(im[torch.arange(T), best])
        labs.append(torch.full((T,), c))
    first, best, lab = torch.cat(firsts), torch.cat(bests), torch.cat(labs)

    def acc(model, x):
        return float((logits(model, down32(x), dev).argmax(1) == lab).float().mean())

    r = {"train": tr, "targets": int(len(lab)), "n_cand": N,
         "teacher_acc_first": acc(ctx.net, first), "teacher_acc_best": acc(ctx.net, best),
         "judge_ruler_acc_first": acc(ctx.ruler, first), "judge_ruler_acc_best": acc(ctx.ruler, best),
         "quality_first": quality(first, ctx, dev), "quality_best": quality(best, ctx, dev)}
    r["judge_gain_pts"] = 100 * (r["judge_ruler_acc_best"] - r["judge_ruler_acc_first"])
    return r, [first[::max(1, len(first) // 8)][:8], best[::max(1, len(best) // 8)][:8]]


def phase5(a, dev, ctx):
    n = len(ctx.lat0)
    ntar = max(8, int(0.3 * n))
    k = max(2, min(a.k_clusters, n // 4))
    emb = feats(ctx.net, down32(ctx.imgs_g.float() / 255), dev).to(dev)
    lab = kmeans_labels(emb, k)
    sel = {"all": None,
           "random30": torch.tensor(np.random.RandomState(0).permutation(n)[:ntar], device=dev),
           "diverse30": torch.tensor(cluster_balanced(lab, ntar, k), device=dev)}
    out, rows = {}, []
    for name, idx in sel.items():
        ev, tr = train_lat(a, dev, ctx, a.steps_sel, align="single", cls=False, idx=idx)
        im = sample_decode(ev, a.n_eval, None, ctx, a, dev)
        out[name] = {**tr, "n_data": n if idx is None else int(len(idx)), **quality(im, ctx, dev)}
        rows.append(im[:8])
        print("faz5", name, out[name], flush=True)
    return out, rows


def phase3(a, dev, ctx):
    out, rows = {}, []
    for name in ("single", "multi"):
        ev, tr = train_lat(a, dev, ctx, a.steps_ml, align=name, cls=False)
        im = sample_decode(ev, a.n_eval, None, ctx, a, dev)
        out[name] = {**tr, **quality(im, ctx, dev)}
        rows.append(im[:8])
        print("faz3", name, out[name], flush=True)
    b = out["single"]["fd_r9"]
    out["multi_gain_pct_vs_single_fd_r9"] = 100 * (b - out["multi"]["fd_r9"]) / max(b, 1e-9)
    return out, rows


def phase6(a, dev, ctx):
    set_seed(0)
    cuda = dev.type == "cuda"
    model = LayoutModel(max(16, a.base * 2 // 3) if not a.smoke else 16).to(dev)
    ema = EMA(model, decay=0.999)
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if cuda else None
    n, t0, step, last = len(ctx.lat0), time.time(), 0, 0.0
    while step < a.steps_layout and (time.time() - t0) / 60 < a.layout_min:
        model.train()
        bi = torch.randint(0, n, (128,), device=dev)
        f = torch.rand(len(bi), device=dev) < 0.5
        z1 = (torch.where(f[:, None, None, None], ctx.latf[bi].float(), ctx.lat0[bi].float()) - ctx.mu) / ctx.sd
        img = ctx.imgs_g[bi].float() / 255
        img = torch.where(f[:, None, None, None], img.flip(3), img)
        b = len(bi)
        cond = torch.cat([(torch.rand(b, device=dev) < 0.15).float()[:, None], ctx.labels[bi].float()[:, None],
                          region16(img).reshape(b, 48)], 1)
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1.0, (step + 1) / 200)
        t = torch.rand(b, device=dev)
        tv = t.view(b, 1, 1, 1)
        x0 = torch.randn_like(z1)
        xt = (1 - tv) * x0 + tv * z1
        opt.zero_grad()
        with autocast_ctx(dev, dtype="fp16" if cuda else None):
            loss = F.mse_loss(model(xt, t, cond).float(), (z1 - x0).float())
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        ema.update(model)
        step += 1
        last = float(loss)
    ev = copy.deepcopy(model)
    ema.copy_to(ev)
    ev.eval()
    nq = min(500, ctx.heldout_f.shape[0])
    prompt = region16(ctx.heldout_f[:nq])
    cond = torch.cat([torch.zeros(nq, 1, device=dev), ctx.heldout_lab[:nq].float()[:, None].to(dev), prompt.reshape(nq, 48).to(dev)], 1)
    im = sample_decode(CFGLayout(ev, a.w_layout).eval(), nq, cond, ctx, a, dev)
    got = region16(im.to(dev))
    prompt = prompt.to(dev)
    mae = float((got - prompt).abs().mean())
    mae_shuf = float((got - prompt.roll(1, 0)).abs().mean())
    r = {"train": {"steps": step, "minutes": (time.time() - t0) / 60, "flow_loss": last, "params": count_params(model)},
         "layout_mae_prompt": mae, "layout_mae_shuffled": mae_shuf, "adherence_ratio": mae / max(mae_shuf, 1e-9),
         **quality(im, ctx, dev)}
    return r, [ctx.heldout_f[:8].cpu(), im[:8]]


def save_grid(rows, path):
    from PIL import Image
    g = torch.cat([torch.cat(list(r.cpu()), 2) for r in rows], 1).permute(1, 2, 0)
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
        a.n_img, a.ae_min, a.ae_w, a.base, a.n_eval, a.sample_steps, a.net_epochs, width = 80, 0.03, 16, 16, 20, 2, 1, 0.25
        a.steps_cls = a.steps_sel = a.steps_ml = a.steps_layout = 6
        a.targets, a.n_cand, a.k_clusters, a.layout_min = 2, 2, 4, 1.0
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    m = {"config": {k: v for k, v in vars(a).items()}}
    imgs_all, m["data_source"] = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev)
    hx = heldout.float() / 255
    real_f, real_r = feats(net, down32(hx), dev), ruler_feats(ruler, down32(hx), dev)
    ae, ae_steps, stats, _ = train_arm("ae_gan_lo", ARMS["ae_gan_lo"], imgs, a, dev)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    mu = lat0.float().mean((0, 2, 3), keepdim=True)
    sd = lat0.float().std((0, 2, 3), keepdim=True) + 1e-6
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m["autoencoder"] = {"steps": ae_steps, "psnr_db": psnr(rec, hx), "sharpness_ratio": sharp(rec) / sharp(hx)}
    imgs_g = imgs.to(dev)
    lab_tr = torch.cat([logits(net, down32(imgs_g[i:i + 1000].float() / 255), dev).argmax(1) for i in range(0, len(imgs_g), 1000)]).to(dev)
    lab_ho = logits(net, down32(hx), dev).argmax(1)
    ctx = SimpleNamespace(ae=ae, imgs_g=imgs_g, lat0=lat0, latf=latf, mu=mu, sd=sd, net=net, ruler=ruler, real_f=real_f, real_r=real_r,
                          labels=lab_tr, heldout_f=hx.to(dev), heldout_lab=lab_ho.to(dev))
    m["pseudo_label_hist"] = torch.bincount(lab_tr.cpu(), minlength=10).tolist()
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print("hazır", m["autoencoder"], flush=True)

    fns = {"1": ("faz1_oz_denetim", phase1), "5": ("faz5_veri_secimi", phase5), "3": ("faz3_cok_katmanli_repa", phase3), "6": ("faz6_yerlesim", phase6)}
    for ph in [x.strip() for x in a.phases.split(",") if x.strip()]:
        name, fn = fns[ph]
        if (time.time() - t_all) / 60 > a.budget_min:
            m[name] = {"skipped": "bütçe doldu"}
            continue
        try:
            res, rows = fn(a, dev, ctx)
            m[name] = res
            save_grid([hx[:8].cpu()] + [r.cpu() for r in rows], out / f"grid_{name}.png")
        except Exception as exc:  # noqa: BLE001
            m[name] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            print("HATA", name, m[name], flush=True)
        m["total_seconds"] = time.time() - t_all
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    m["peak_mem_mb"] = peak_memory_mb(dev)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k.startswith("faz")}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
