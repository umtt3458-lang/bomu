#!/usr/bin/env python3
"""Anlam katmanı koşullu difüzyon (flow matching).

Koşul = eğitimsiz anlam katmanı özellikleri (pd_soft_flip) -> signed_sqrt -> PCA(P) -> standartlaştırma.
Eğitim: özellik vektörü %10 sıfırlanır (classifier-free). Örnekleme: v_u + w (v_c - v_u).
Değerlendirme: özellikten resmi geri üret; üretilenin özelliği ile koşulun benzerliği ve
'kimlik geri kazanımı' (üretilen resim hangi özgün resme en yakın özellikte?) ölçülür.
İsteğe bağlı: data/people<N>.npy (yalnız iç deney; repoya girmez).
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

from experiments.plugins.pd_soft_flip import build  # noqa: E402
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--sample-steps", type=int, default=16)
    ap.add_argument("--time-budget-min", type=float, default=None)
    ap.add_argument("--people", default="data/people100.npy")
    ap.add_argument("--out", default="out_cond")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def ssqrt(x):
    return torch.sign(x) * torch.sqrt(x.abs() + 1e-6)


def extract(plug, x, bs=1000):
    return torch.cat([ssqrt(plug.transform(x[i:i + bs]).cpu()) for i in range(0, len(x), bs)])


class CFG(nn.Module):
    def __init__(self, m, w):
        super().__init__()
        self.m, self.w = m, w

    def forward(self, x, t, cond):
        vc = self.m(x, t, cond)
        vu = self.m(x, t, torch.zeros_like(cond))
        return vu + self.w * (vc - vu)


def save_grid(orig, gen, path, n=8):
    try:
        from PIL import Image
    except ImportError:
        return
    n = min(n, len(orig))
    o = (orig[:n].clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    g = (gen[:n].clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    h, w = o.shape[1:3]
    canvas = np.concatenate([np.concatenate(list(o), 1), np.concatenate(list(g), 1)], 0)
    im = Image.fromarray(canvas).resize((canvas.shape[1] * 4, canvas.shape[0] * 4), Image.NEAREST)
    im.save(path)


def evaluate(name, model, plug, mean, V, cstd, x01, args, device, out):
    """x01: (N,3,32,32) [0,1]. Özellikten resim üret, geri kazanımı ölç."""
    feats = (extract(plug, x01) - mean) @ V / cstd
    gen = []
    g = torch.Generator(device=device).manual_seed(1)
    cfg = CFG(model, args.guidance).eval()
    with torch.no_grad():
        for i in range(0, len(x01), 100):
            c = feats[i:i + 100].to(device)
            s = sample_heun(cfg, (len(c), 3, 32, 32), steps=args.sample_steps, cond=c, device=device, generator=g)
            gen.append(((s + 1) / 2).clamp(0, 1).cpu())
    gen = torch.cat(gen)
    gfeats = (extract(plug, gen) - mean) @ V / cstd
    fn, gn = nn.functional.normalize(feats, dim=1), nn.functional.normalize(gfeats, dim=1)
    sim = fn @ gn.t()                               # (orijinal, üretilen)
    own = sim.diag().mean().item()
    other = (sim.sum() - sim.diag().sum()).item() / (len(sim) * (len(sim) - 1) or 1)
    top1 = (sim.argmax(0) == torch.arange(len(sim))).float().mean().item()
    mse = ((gen - x01) ** 2).mean().item()
    save_grid(x01, gen, out / f"grid_{name}.png")
    torch.save(gen, out / f"gen_{name}.pt")
    return {"n": len(x01), "cos_own": own, "cos_other": other, "identity_top1": top1,
            "chance_top1": 1.0 / len(sim), "pixel_mse": mse}


def main(argv=None):
    args = parse_args(argv)
    set_seed(0)
    device = get_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.smoke:
        x_tr = torch.rand(256, 3, 32, 32)
        x_val = torch.rand(40, 3, 32, 32)
        params = {"k": 8, "pool": 2, "n_patches": 500, "alpha": args.alpha}
        args.pca, args.base = 8, 16
    else:
        d = load_cifar10(args.data_root, n_train=args.n_train, n_val=1000, n_test=0, seed=0, synthetic=False)
        x_tr, x_val = d["x_train"].cpu(), d["x_val"].cpu()
        params = {"k": args.k, "alpha": args.alpha}
    plug = build(params)
    plug.fit(x_tr)
    f_tr = extract(plug, x_tr)
    mean = f_tr.mean(0, keepdim=True)
    sub = (f_tr[:10000] - mean)
    _, _, V = torch.pca_lowrank(sub, q=args.pca, center=False)
    c_tr = (f_tr - mean) @ V
    cstd = c_tr.std(0, keepdim=True) + 1e-6
    c_tr = (c_tr / cstd)
    print(f"özellik boyutu {f_tr.shape[1]} -> PCA {args.pca}; özellik süresi {time.time() - t0:.0f} sn", flush=True)

    model = TinyUNet(base=args.base, feat_dim=args.pca).to(device)
    ema = EMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    x_gpu, c_gpu = x_tr.to(device), c_tr.to(device)
    n, losses, start = len(x_gpu), [], time.time()
    for step in range(args.steps):
        if args.time_budget_min and (time.time() - start) / 60 > args.time_budget_min:
            print("süre bütçesi doldu", flush=True)
            break
        idx = torch.randint(0, n, (args.batch,), device=device)
        x1 = x_gpu[idx] * 2 - 1
        if torch.rand(1).item() < 0.5:
            x1 = x1.flip(3)
        c = c_gpu[idx] * (torch.rand(len(idx), 1, device=device) > 0.1).float()
        opt.zero_grad()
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
        if step % 2000 == 0:
            print(f"adım {step} kayıp {loss.item():.4f}", flush=True)
    ema.copy_to(model)
    model.eval()
    train_s = time.time() - start

    metrics = {"steps_done": len(losses), "loss_last": float(np.mean(losses[-50:])), "train_seconds": train_s,
               "params": count_params(model), "peak_mem_mb": peak_memory_mb(device),
               "feature_dim": int(f_tr.shape[1]), "pca": args.pca, "k": params["k"], "guidance": args.guidance}
    metrics["val"] = evaluate("val", model, plug, mean, V, cstd, x_val[:200], args, device, out)
    pp = Path(args.people)
    if not args.smoke and not pp.is_absolute():
        pp = ROOT / pp
    if pp.is_file():
        xp = torch.from_numpy(np.load(pp)).float() / 255.0
        metrics["people"] = evaluate("people", model, plug, mean, V, cstd, xp, args, device, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
