#!/usr/bin/env python3
"""Hızlı + Yüksek Kalite + Düşük VRAM difüzyon reçetesi.

Hedef:
- T4'te rahat çalışsın (peak ~2-4 GB)
- 6-8 adımda iyi kalite
- Kısa eğitim (15-25 dk)
- Soft_flip özellik koşulu (düşük boyutlu PCA)

Kullanım (Kaggle):
  python experiments/diffusion_fast_hq.py --out results/fast_hq

Smoke:
  python experiments/diffusion_fast_hq.py --smoke --out /tmp/smoke_fhq
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from experiments.plugins.pd_soft_flip import build
from src.diffusion.flow import flow_matching_loss, sample_heun
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb, enable_channels_last
from src.diffusion.model import TinyUNet, count_params
from src.understand.common import get_device, load_cifar10, set_seed


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--pca", type=int, default=32)
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--guidance", type=float, default=1.8)
    ap.add_argument("--sample-steps", type=int, default=8)
    ap.add_argument("--shift", type=float, default=1.6)
    ap.add_argument("--time-budget-min", type=float, default=22)
    ap.add_argument("--out", default="out_fast_hq")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def ssqrt(x):
    return torch.sign(x) * torch.sqrt(x.abs() + 1e-6)


def extract(plug, x, bs=800):
    return torch.cat([ssqrt(plug.transform(x[i:i + bs]).cpu()) for i in range(0, len(x), bs)])


class CFG(nn.Module):
    def __init__(self, m, w):
        super().__init__()
        self.m, self.w = m, w

    def forward(self, x, t, cond):
        vc = self.m(x, t, cond)
        vu = self.m(x, t, torch.zeros_like(cond))
        return vu + self.w * (vc - vu)


def save_grid(gen, path, nrow=10):
    try:
        from PIL import Image
    except ImportError:
        return
    n = min(nrow * 4, len(gen))
    g = (gen[:n].clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    rows = []
    for r in range(0, n, nrow):
        row = np.concatenate(list(g[r:r + nrow]), axis=1)
        rows.append(row)
    canvas = np.concatenate(rows, axis=0)
    Image.fromarray(canvas).resize((canvas.shape[1] * 3, canvas.shape[0] * 3), Image.NEAREST).save(path)


def main(argv=None):
    args = parse_args(argv)
    set_seed(0)
    device = get_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        x_tr = torch.rand(200, 3, 32, 32)
        x_val = torch.rand(40, 3, 32, 32)
        params = {"k": 16, "alpha": args.alpha}
        args.base, args.pca, args.steps, args.batch = 16, 8, 40, 32
    else:
        d = load_cifar10(args.data_root, n_train=args.n_train, n_val=1000, n_test=0, seed=0, synthetic=False)
        x_tr, x_val = d["x_train"].cpu(), d["x_val"].cpu()
        params = {"k": args.k, "alpha": args.alpha}

    # Anlam katmanı (hızlı)
    plug = build(params)
    plug.fit(x_tr)
    f_tr = extract(plug, x_tr)
    mean = f_tr.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank((f_tr[:8000] - mean), q=args.pca, center=False)
    c_tr = ((f_tr - mean) @ V)
    cstd = c_tr.std(0, keepdim=True) + 1e-6
    c_tr = c_tr / cstd

    model = TinyUNet(base=args.base, feat_dim=args.pca, checkpoint=False).to(device)
    model = enable_channels_last(model)
    ema = EMA(model, decay=0.9993)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    xg = x_tr.to(device)
    cg = c_tr.to(device)
    n = len(xg)
    losses = []
    t0 = time.time()

    for step in range(args.steps):
        if args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min:
            print("süre bütçesi doldu", flush=True)
            break

        idx = torch.randint(0, n, (args.batch,), device=device)
        x1 = xg[idx] * 2 - 1
        if torch.rand(1).item() < 0.5:
            x1 = x1.flip(3)
        # classifier-free: %12 sıfırla
        c = cg[idx] * (torch.rand(len(idx), 1, device=device) > 0.12).float()

        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device, dtype="fp16" if device.type == "cuda" else None):
            loss = flow_matching_loss(model, x1, c)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        ema.update(model)
        losses.append(loss.item())

        if step % 1500 == 0:
            print(f"adım {step} kayıp {loss.item():.4f} peak={peak_memory_mb(device):.0f}MB", flush=True)

    ema.copy_to(model)
    model.eval()

    # Örnekleme
    cfg = CFG(model, args.guidance).eval()
    to_cond = lambda x: ((extract(plug, x) - mean) @ V) / cstd

    g = torch.Generator(device=device).manual_seed(42)
    # rastgele sınıf-benzeri koşullar
    conds = torch.randn(40, args.pca) * 0.7
    gen = []
    with torch.no_grad():
        for i in range(0, len(conds), 20):
            c = conds[i:i + 20].to(device)
            s = sample_heun(
                cfg, (len(c), 3, 32, 32),
                steps=args.sample_steps,
                cond=c,
                device=device,
                generator=g,
                shift=args.shift,
            )
            gen.append(((s + 1) / 2).clamp(0, 1).cpu())
    gen = torch.cat(gen)
    save_grid(gen, out / "samples.png")

    metrics = {
        "steps_done": len(losses),
        "loss_last": float(np.mean(losses[-40:])) if losses else None,
        "params": count_params(model),
        "peak_mem_mb": peak_memory_mb(device),
        "sample_steps": args.sample_steps,
        "shift": args.shift,
        "base": args.base,
        "pca": args.pca,
        "train_seconds": time.time() - t0,
        "guidance": args.guidance,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
