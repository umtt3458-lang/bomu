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

from experiments.diffusion_concept import parse_args, save_grid  # noqa: E402
from experiments.diffusion_cond import CFG, extract  # noqa: E402
from experiments.plugins.pd_soft_flip import build  # noqa: E402
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        x_tr, y_tr = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
        x_val, y_val = torch.rand(40, 3, 32, 32), torch.arange(40) % 10
        params = {"k": 8, "pool": 2, "n_patches": 500, "alpha": a.alpha}
        a.base, a.pca, a.no_text = 16, 4, True
    else:
        d = load_cifar10(a.data_root, n_train=a.n_train, n_val=1000, n_test=0, seed=0, synthetic=False)
        x_tr, y_tr, x_val, y_val = d["x_train"].cpu(), d["y_train"].cpu().long(), d["x_val"].cpu(), d["y_val"].cpu().long()
        params = {"k": a.k, "alpha": a.alpha}
    plug = build(params)
    plug.fit(x_tr)
    f_tr = extract(plug, x_tr)
    mean = f_tr.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(f_tr[:10000] - mean, q=a.pca, center=False)
    c_tr = (f_tr - mean) @ V
    cstd = c_tr.std(0, keepdim=True) + 1e-6
    c_tr = c_tr / cstd
    to_cond = lambda x: (extract(plug, x) - mean) @ V / cstd  # noqa: E731

    # Sınıf prototipleri ve sahne yönü
    mu = torch.stack([c_tr[y_tr == c].mean(0) for c in range(10)])
    # Su/kara yönü: gemi+uçak - kara sınıfları
    water = (mu[[9, 0]].mean(0) - mu[[1, 2, 3, 4, 5, 6, 7, 8]].mean(0)).float()
    land = -water
    water = water / water.norm()
    land = land / land.norm()

    # Ridge probe için W matrisi (diffusion_concept.py ile aynı)
    Y = torch.nn.functional.one_hot(y_tr, 10).float() - 0.1
    Xb = torch.cat([c_tr, torch.ones(len(c_tr), 1)], 1)
    W = torch.linalg.solve(Xb.t() @ Xb + 1.0 * torch.eye(Xb.shape[1]), Xb.t() @ Y)
    scores = lambda c: torch.cat([c, torch.ones(len(c), 1)], 1) @ W  # noqa: E731
    probe = lambda c: scores(c).argmax(1)  # noqa: E731

    model = TinyUNet(base=a.base, feat_dim=a.pca).to(dev)
    ema = EMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    xg, cg = x_tr.to(dev), c_tr.to(dev)
    losses, t0 = [], time.time()
    for step in range(a.steps):
        if a.time_budget_min and (time.time() - t0) / 60 > a.time_budget_min:
            break
        idx = torch.randint(0, len(xg), (a.batch,), device=dev)
        x1 = xg[idx] * 2 - 1
        if torch.rand(1).item() < 0.5:
            x1 = x1.flip(3)
        c = cg[idx] * (torch.rand(len(idx), 1, device=dev) > 0.1).float()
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
        losses.append(loss.item())
        if step % 2000 == 0:
            print(f"adım {step} kayıp {loss.item():.4f}", flush=True)
    ema.copy_to(model)
    model.eval()
    cfg = CFG(model, a.guidance).eval()

    def generate(cond, seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        res = []
        with torch.no_grad():
            for i in range(0, len(cond), 100):
                c = cond[i:i + 100].to(dev)
                s = sample_heun(cfg, (len(c), 3, 32, 32), steps=a.sample_steps, cond=c, device=dev, generator=g)
                res.append(((s + 1) / 2).clamp(0, 1).cpu())
        return torch.cat(res)

    def nn_pixel_dist(gen):
        tr = xg.reshape(len(xg), -1)
        r = []
        for i in range(0, len(gen), 50):
            q = gen[i:i + 50].to(dev).reshape(-1, 3 * 32 * 32)
            r.append(torch.cdist(q, tr).min(1)[0].cpu())
        return torch.cat(r)

    m = {"steps_done": len(losses), "loss_last": float(np.mean(losses[-50:])), "params": count_params(model),
         "peak_mem_mb": peak_memory_mb(dev), "pca": a.pca, "train_seconds": time.time() - t0}

    # Nesne sınıfları: at, kedi, köpek, geyik
    obj_classes = [7, 3, 5, 4]
    obj_protos = mu[obj_classes]
    lambdas = [0, 0.5, 1, 1.5]
    conds = [obj_protos + l * water for l in lambdas]

    # Üretim
    gen = []
    for cond in conds:
        gen.append(generate(cond, seed=1))

    # Ölçümler
    metrics = []
    for i, g in enumerate(gen):
        obj_acc = (probe(to_cond(g)) == torch.tensor(obj_classes).repeat(len(g) // 4)).float().mean().item()
        scene_score = torch.nn.functional.softmax(scores(to_cond(g)) * 10, dim=1)[:, 8].mean().item()  # 8 = gemi (su sahnesi)
        nn_dist = nn_pixel_dist(g).mean().item()
        div = torch.pdist(g.reshape(len(g), -1)).mean().item()
        metrics.append({"lambda": lambdas[i], "obj_acc": obj_acc, "scene_score": scene_score,
                        "nn_dist": nn_dist, "diversity": div})

    # Çıktı
    grid = torch.cat([torch.cat([gen[j][i] for j in range(len(lambdas))], dim=2) for i in range(len(gen[0]) // 4)], dim=1)
    try:
        from PIL import Image
        arr = (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(arr).resize((arr.shape[1] * 3, arr.shape[0] * 3), Image.NEAREST).save(out / "grid_compose.png")
    except ImportError:
        pass

    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
