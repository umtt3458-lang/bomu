#!/usr/bin/env python3
"""Çok tokenlı koşul + çapraz dikkat (XAttnUNet): nesne tokenı + renk tokenı + 4 bölge renk tokenı.
Kavram başına ayrı kılavuz (nesne / renk). Sınav: eğitimde görülmeyen (sınıf,renk) kombinasyonları.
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
import torch.optim as optim  # noqa: E402

from experiments.diffusion_attr import CLASSES, COLORS, HELD, color_bucket, feats, logits, train_r9  # noqa: E402,F401
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model_xattn import XAttnUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--pca", type=int, default=16)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--tok-dim", type=int, default=64)
    ap.add_argument("--diff-min", type=float, default=20.0)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--w-obj", type=float, default=2.0)
    ap.add_argument("--w-col", type=float, default=2.0)
    ap.add_argument("--gain", type=float, default=1.5)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--per-combo", type=int, default=6)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--out", default="out_tokens")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--sweep", action="store_true", help="birden çok (w_obj,w_col) çifti dene")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


class TokenModel(nn.Module):
    """cond = [nesne(P) | renk(3) | bölge renkleri(12)] -> 6 token (nesne, renk, 4 bölge). Sıfır parça -> o slotun null tokenı."""

    def __init__(self, base, tok_dim, p):
        super().__init__()
        self.p = p
        self.obj = nn.Linear(p, tok_dim)
        self.col = nn.Linear(3, tok_dim)
        self.reg = nn.Linear(3, tok_dim)
        self.pos = nn.Parameter(torch.randn(1, 4, tok_dim) * 0.02)
        self.null = nn.Parameter(torch.randn(1, 6, tok_dim) * 0.02)
        self.unet = XAttnUNet(base=base, tok_dim=tok_dim, n_tok=6)

    def tokens(self, cond):
        b, p = cond.shape[0], self.p
        o = self.obj(cond[:, :p])[:, None]
        c = self.col(cond[:, p:p + 3])[:, None]
        r = self.reg(cond[:, p + 3:].reshape(b, 4, 3)) + self.pos
        tok = torch.cat([o, c, r], 1)
        has = torch.cat([(cond[:, :p].abs().sum(1) > 0)[:, None], (cond[:, p:p + 3].abs().sum(1) > 0)[:, None],
                         (cond[:, p + 3:].reshape(b, 4, 3).abs().sum(2) > 0)], 1)
        return torch.where(has[..., None], tok, self.null.expand(b, -1, -1).to(tok.dtype))

    def forward(self, x, t, cond):
        tok = self.tokens(cond)
        return self.unet(x, t, tok)


class Composed(nn.Module):
    def __init__(self, m, p, w_obj, w_col):
        super().__init__()
        self.m, self.p, self.wo, self.wk = m, p, w_obj, w_col

    def forward(self, x, t, cond):
        z = torch.zeros_like(cond)
        co, ck = z.clone(), z.clone()
        co[:, :self.p] = cond[:, :self.p]
        ck[:, self.p:] = cond[:, self.p:]
        v0 = self.m(x, t, z)
        v = v0
        if self.wo:
            v = v + self.wo * (self.m(x, t, co) - v0)
        if self.wk:
            v = v + self.wk * (self.m(x, t, ck) - v0)
        return v


def color_feats(x):
    g = x.mean((2, 3))
    r = x.reshape(len(x), 3, 2, 16, 2, 16).mean((3, 5))      # (N,3,2,2)
    return torch.cat([g, r.permute(0, 2, 3, 1).reshape(len(x), 12)], 1)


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
        a.net_epochs, a.base, a.pca, a.tok_dim, a.diff_min, a.per_combo, a.sample_steps, width = 1, 16, 4, 16, 0.02, 1, 2, 0.25
    else:
        d = load_cifar10(a.data_root, n_train=a.n_train, n_val=1000, n_test=5000, seed=0, synthetic=False)
        x_all, y_all = d["x_train"].cpu(), d["y_train"].cpu().long()
        x_te, y_te = d["x_test"].cpu(), d["y_test"].cpu().long()
    m = {}
    net = train_r9(x_all, y_all, a.net_epochs, width, dev)
    m["convnet_test_acc"] = (logits(net, x_te, dev).argmax(1) == y_te).float().mean().item()
    print("ResNet9 test", m["convnet_test_acc"], flush=True)

    f_all = feats(net, x_all, dev)
    fmean = f_all.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(f_all[:10000] - fmean, q=a.pca, center=False)
    c_obj = (f_all - fmean) @ V
    c_obj = c_obj / (c_obj.std(0, keepdim=True) + 1e-6)
    cf = color_feats(x_all)
    cmu, csd = cf.mean(0, keepdim=True), cf.std(0, keepdim=True) + 1e-6
    c_col = (cf - cmu) / csd
    bucket = color_bucket(x_all)
    keep = torch.ones(len(x_all), dtype=torch.bool)
    for (k, j) in HELD:
        keep &= ~((y_all == k) & (bucket == j))
    m["train_images_used"], m["train_images_removed"] = int(keep.sum()), int((~keep).sum())
    P = a.pca
    xtr, ctr = x_all[keep], torch.cat([c_obj, c_col], 1)[keep]

    model = TokenModel(a.base, a.tok_dim, P).to(dev)
    ema = EMA(model, decay=0.999)
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    xg, cg = xtr.to(dev), ctr.to(dev)
    t0, n, last = time.time(), 0, 0.0
    while (time.time() - t0) / 60 < a.diff_min:
        idx = torch.randint(0, len(xg), (128,), device=dev)
        x1 = xg[idx] * 2 - 1
        c = cg[idx].clone()
        if torch.rand(1).item() < 0.5:
            x1 = x1.flip(3)
            c[:, P + 3:] = c[:, P + 3:].reshape(-1, 2, 2, 3).flip(2).reshape(-1, 12)
        u = torch.rand(len(idx), device=dev)
        c[u < 0.10] = 0.0
        c[(u >= 0.10) & (u < 0.25), :P] = 0.0
        c[(u >= 0.25) & (u < 0.40), P:] = 0.0
        opt.zero_grad()
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            loss = flow_matching_loss(model, x1, c)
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
        n += 1
        last = loss.item()
    ema.copy_to(model)
    model.eval()
    m["diffusion"] = {"steps": n, "loss_last": last, "params": count_params(model)}
    print(m["diffusion"], flush=True)

    mu = torch.stack([c_obj[y_all == k].mean(0) if (y_all == k).any() else torch.zeros(P) for k in range(10)])
    sd = torch.stack([c_obj[y_all == k].std(0) if (y_all == k).sum() > 1 else torch.ones(P) for k in range(10)])
    gm = c_col.mean(0, keepdim=True)
    col_proto = torch.stack([gm[0] + a.gain * ((c_col[bucket == j].mean(0) if (bucket == j).any() else gm[0]) - gm[0]) for j in range(3)])

    def gen(w_obj, w_col, seed):
        torch.manual_seed(seed)
        rows, tags = [], []
        for k in range(10):
            for j in range(3):
                for _ in range(a.per_combo):
                    rows.append(torch.cat([mu[k] + a.temp * sd[k] * torch.randn(P), col_proto[j]]))
                    tags.append((k, j))
        cond = torch.stack(rows)
        wrap = Composed(model, P, w_obj, w_col).eval()
        gd = torch.Generator(device=dev).manual_seed(seed)
        res = []
        with torch.no_grad():
            for i in range(0, len(cond), 90):
                c = cond[i:i + 90].to(dev)
                s = sample_heun(wrap, (len(c), 3, 32, 32), steps=a.sample_steps, cond=c, device=dev, generator=gd)
                res.append(((s + 1) / 2).clamp(0, 1).cpu())
        return torch.cat(res), tags

    def score(images, tags):
        ck, cj = torch.tensor([t[0] for t in tags]), torch.tensor([t[1] for t in tags])
        held = torch.tensor([(t in HELD) for t in tags])
        cls_ok = logits(net, images, dev).argmax(1) == ck
        col_ok = color_bucket(images) == cj
        r = {"class_acc": cls_ok.float().mean().item(), "color_acc": col_ok.float().mean().item(),
             "both_acc": (cls_ok & col_ok).float().mean().item()}
        for name, sel in (("seen", ~held), ("held_out", held)):
            if sel.any():
                r[f"{name}_class"] = cls_ok[sel].float().mean().item()
                r[f"{name}_color"] = col_ok[sel].float().mean().item()
                r[f"{name}_both"] = (cls_ok & col_ok)[sel].float().mean().item()
        return r

    imgs, tags = gen(a.w_obj, a.w_col, 1)
    m["composed"] = score(imgs, tags)
    imgs0, tags0 = gen(a.w_obj, 0.0, 1)
    m["no_color_guidance"] = score(imgs0, tags0)
    if a.sweep:
        m["sweep"] = {}
        best = (-1.0, imgs)
        for wo, wk in ((2.0, 1.0), (2.5, 1.0), (3.0, 1.0), (3.0, 0.5), (2.0, 1.5), (4.0, 1.5)):
            im, tg = gen(wo, wk, 1)
            sc = score(im, tg)
            m["sweep"][f"obj{wo}_col{wk}"] = sc
            if sc["both_acc"] > best[0]:
                best = (sc["both_acc"], im)
        m["sweep_best_both_acc"] = best[0]
        imgs = best[1]
    m["held_out_combos"] = [f"{CLASSES[k]}-{COLORS[j]}" for k, j in HELD]
    try:
        from PIL import Image
        pc, take = a.per_combo, min(a.per_combo, 4)
        g = imgs.reshape(10, 3, pc, 3, 32, 32)[:, :, :take]
        g = g.permute(0, 4, 1, 2, 5, 3).reshape(10 * 32, 3 * take * 32, 3)
        arr = (g.clamp(0, 1) * 255).byte().numpy()
        Image.fromarray(arr).resize((arr.shape[1] * 4, arr.shape[0] * 4), Image.NEAREST).save(out / "grid_tokens.png")
    except Exception as exc:  # noqa: BLE001
        m["grid_error"] = str(exc)[:120]
    m.update(peak_mem_mb=peak_memory_mb(dev), total_seconds=time.time() - t_all)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
