#!/usr/bin/env python3
"""Anlama katmanı hizalaması (REPA tarzı) ile difüzyon eğitimini hızlandırma deneyi (CIFAR-10).
İki kol, aynı başlangıç, aynı adım: (A) normal flow matching, (B) + hizalama kaybı:
difüzyon U-Net'in orta özelliği (8x8) küçük bir projeksiyonla, ResNet9 (anlama katmanı) l2 özelliğine
(temiz resimden, 8x8) cosine ile yaklaştırılır. Ölçüt: doğrulama flow kaybı, ResNet9 özellik uzayında
Frechet mesafesi (FD_r9, düşük iyi), üretilen resimlerde sınıflayıcı güveni. Adım başına eğitim eğrisi çıkar.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402

from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--max-min", type=float, default=20.0)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--out", default="out_repa")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


@torch.no_grad()
def teacher_map(net, x):
    h = net.act(net.bn1(net.conv1(x)))
    return net.l2(net.l1(h))            # (B,C,8,8)


def frechet(a, b):
    a, b = a.double().numpy(), b.double().numpy()
    m1, m2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    ev = np.linalg.eigvals(c1 @ c2)
    tr = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * tr)


def run_arm(name, lam, a, dev, net, xtr, x_val, real_feats, max_min):
    set_seed(0)
    model = TinyUNet(base=a.base).to(dev)
    ch = a.base * 4
    with torch.no_grad():
        tch = teacher_map(net, xtr[:2].to(dev)).shape[1]
    proj = nn.Sequential(nn.Conv2d(ch, 512, 1), nn.SiLU(), nn.Conv2d(512, tch, 1)).to(dev)
    state = {"on": False, "h": None}
    model.mid_attn.register_forward_hook(lambda m, i, o: state.__setitem__("h", o) if state["on"] else None)
    ema = EMA(model, decay=0.999)
    params = list(model.parameters()) + (list(proj.parameters()) if lam > 0 else [])
    opt = optim.AdamW(params, lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    xg = xtr.to(dev)
    ck = sorted({max(1, a.steps * (i + 1) // a.evals) for i in range(a.evals)})
    curve, t0, step = [], time.time(), 0
    ev_model = copy.deepcopy(model)

    def evaluate():
        ema.copy_to(ev_model)
        ev_model.eval()
        state["on"] = False
        with torch.no_grad():
            g = torch.Generator().manual_seed(123)
            xv = x_val[:1000].to(dev) * 2 - 1
            ls = []
            for tt in (0.1, 0.3, 0.5, 0.7, 0.9):
                x0 = torch.randn(xv.shape, generator=g).to(dev)
                t = torch.full((len(xv),), tt, device=dev)
                xt = (1 - tt) * x0 + tt * xv
                ls.append(F.mse_loss(ev_model(xt, t, None), xv - x0).item())
            gd = torch.Generator(device=dev).manual_seed(7)
            outs = []
            for i in range(0, a.n_eval, 500):
                n = min(500, a.n_eval - i)
                s = sample_heun(ev_model, (n, 3, 32, 32), steps=a.sample_steps, cond=None, device=dev, generator=gd)
                outs.append(((s + 1) / 2).clamp(0, 1).cpu())
            imgs = torch.cat(outs)
            fk = feats(net, imgs, dev)
            conf = F.softmax(logits(net, imgs, dev), 1).max(1)[0].mean().item()
        return imgs, {"val_flow_loss": float(np.mean(ls)), "fd_r9": frechet(fk, real_feats), "confidence": conf}

    imgs = None
    while step < a.steps and (time.time() - t0) / 60 < max_min:
        model.train()
        idx = torch.randint(0, len(xg), (128,), device=dev)
        x1 = xg[idx] * 2 - 1
        if torch.rand(1).item() < 0.5:
            x1 = x1.flip(3)
        for gp in opt.param_groups:
            gp["lr"] = 1e-3 * min(1.0, (step + 1) / 200)
        opt.zero_grad()
        state["on"] = lam > 0
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            loss = flow_matching_loss(model, x1, None)
            if lam > 0:
                z = proj(state["h"]).float()
                tgt = teacher_map(net, (x1 + 1) / 2).float()
                z = F.interpolate(z, size=tgt.shape[-2:], mode="bilinear", align_corners=False) if z.shape[-2:] != tgt.shape[-2:] else z
                align = 1 - F.cosine_similarity(z, tgt, dim=1).mean()
                total = loss + lam * align
            else:
                align, total = torch.zeros(()), loss
        state["on"] = False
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
            imgs, m = evaluate()
            m.update(step=step, minutes=(time.time() - t0) / 60, flow_loss_train=loss.item(), align_loss=float(align))
            curve.append(m)
            print(name, m, flush=True)
    if imgs is None:
        imgs, m = evaluate()
        m.update(step=step, minutes=(time.time() - t0) / 60)
        curve.append(m)
    return curve, imgs[:16], count_params(model)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        x_all, y_all = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
        x_te, y_te = torch.rand(120, 3, 32, 32), torch.arange(120) % 10
        a.net_epochs, a.base, a.steps, a.evals, a.n_eval, a.sample_steps, a.max_min, width = 1, 16, 6, 2, 20, 2, 2.0, 0.25
    else:
        d = load_cifar10(a.data_root, n_train=a.n_train, n_val=1000, n_test=5000, seed=0, synthetic=False)
        x_all, y_all = d["x_train"].cpu(), d["y_train"].cpu().long()
        x_te, y_te = d["x_test"].cpu(), d["y_test"].cpu().long()
    m = {}
    net = train_r9(x_all, y_all, a.net_epochs, width, dev)
    for p_ in net.parameters():
        p_.requires_grad_(False)
    m["teacher_test_acc"] = (logits(net, x_te, dev).argmax(1) == y_te).float().mean().item()
    print("ResNet9 test", m["teacher_test_acc"], flush=True)
    real = feats(net, x_te[:a.n_eval], dev)
    m["real_vs_real_fd"] = frechet(real[: len(real) // 2], real[len(real) // 2:]) if len(real) >= 4 else None

    res, grids = {}, {}
    for name, lam in (("baseline", 0.0), ("repa", a.lam)):
        res[name], grids[name], npar = run_arm(name, lam, a, dev, net, x_all, x_te, real, a.max_min)
        m["params"] = npar
    m["curves"] = res
    b, r = res["baseline"][-1], res["repa"][-1]
    m["final"] = {"baseline_fd": b["fd_r9"], "repa_fd": r["fd_r9"], "fd_gain_pct": 100 * (b["fd_r9"] - r["fd_r9"]) / max(b["fd_r9"], 1e-9),
                  "baseline_val_loss": b["val_flow_loss"], "repa_val_loss": r["val_flow_loss"],
                  "baseline_conf": b["confidence"], "repa_conf": r["confidence"], "steps_equal": b["step"] == r["step"]}
    # hız kazancı: baseline'ın REPA'nın son FD'sine kaç adımda ulaştığı
    reach = [c["step"] for c in res["baseline"] if c["fd_r9"] <= r["fd_r9"]]
    m["final"]["baseline_steps_to_reach_repa_final_fd"] = reach[0] if reach else None
    try:
        from PIL import Image
        rows = [torch.cat(list(grids[k][:8]), 2) for k in ("baseline", "repa")]
        g = torch.cat(rows, 1).permute(1, 2, 0)
        arr = (g.clamp(0, 1) * 255).byte().numpy()
        Image.fromarray(arr).resize((arr.shape[1] * 4, arr.shape[0] * 4), Image.NEAREST).save(out / "grid_repa.png")
    except Exception as exc:  # noqa: BLE001
        m["grid_error"] = str(exc)[:120]
    m.update(peak_mem_mb=peak_memory_mb(dev), total_seconds=time.time() - t_all)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m["final"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
