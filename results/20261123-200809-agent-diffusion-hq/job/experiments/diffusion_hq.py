#!/usr/bin/env python3
"""Yüksek kaliteli difüzyon: uzun eğitim + 50 adım örnekleme.

experiments/diffusion_concept.py'yi temel alır, aşağıdaki değişikliklerle:
- --base varsayılan 96
- EMA 0.9995
- Kosinüs öğrenme oranı (1e-3 -> 1e-4) ve 500 adım ısınma
- --sample-steps 50 (Heun)
- guidance 1.5
- Sınıf koşulu için --pca 16
- 45k eğitim adımı
- --time-budget-min 35

Çıktılar:
- grid_prototype.png (10 sınıf x 8 örnek, 3x büyütülmüş)
- metrics.json (kayıp, en yakın eğitim uzaklığı, sınıf doğruluğu)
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

from experiments.diffusion_cond import CFG, extract, save_grid  # noqa: E402
from experiments.plugins.pd_soft_flip import build  # noqa: E402
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TRAIN_WORDS = {"airplane": ["airplane", "aeroplane", "jet plane", "aircraft"], "automobile": ["car", "automobile", "sedan", "vehicle"],
               "bird": ["bird", "sparrow", "small bird", "eagle"], "cat": ["cat", "kitten", "tabby cat"],
               "deer": ["deer", "stag", "fawn"], "dog": ["dog", "puppy", "hound"], "frog": ["frog", "toad"],
               "horse": ["horse", "pony", "mare"], "ship": ["ship", "boat", "vessel"], "truck": ["truck", "lorry", "pickup truck"]}
TEST_WORDS = {"airplane": "jetliner", "automobile": "coupe", "bird": "parrot", "cat": "feline", "deer": "antelope",
              "dog": "terrier", "frog": "amphibian", "horse": "stallion", "ship": "freighter", "truck": "tractor trailer"}
TEMPLATES = ["a photo of a {}", "a {}", "an image of a {}"]

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=45000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--base", type=int, default=96)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--pca", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--time-budget-min", type=float, default=35)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--out", default="out_hq")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)

def text_embed(texts, device):
    from transformers import AutoModel, AutoTokenizer
    name = "sentence-transformers/all-MiniLM-L6-v2"  # Apache-2.0
    tok, mdl = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()
    with torch.no_grad():
        b = tok(texts, padding=True, truncation=True, return_tensors="pt").to(device)
        h = mdl(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
    return torch.nn.functional.normalize(e, dim=1).cpu()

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

    # Sınıf prototipleri ve kapalı biçimli ridge probe (kavram ölçümü)
    mu = torch.stack([c_tr[y_tr == c].mean(0) for c in range(10)])
    sd = torch.stack([c_tr[y_tr == c].std(0) for c in range(10)])
    Y = torch.nn.functional.one_hot(y_tr, 10).float() - 0.1
    Xb = torch.cat([c_tr, torch.ones(len(c_tr), 1)], 1)
    W = torch.linalg.solve(Xb.t() @ Xb + 1.0 * torch.eye(Xb.shape[1]), Xb.t() @ Y)
    probe = lambda c: (torch.cat([c, torch.ones(len(c), 1)], 1) @ W).argmax(1)  # noqa: E731
    real_acc = (probe(to_cond(x_val)) == y_val).float().mean().item()
    print(f"özellik {f_tr.shape[1]} -> PCA {a.pca}; gerçek val probe doğruluğu (PCA uzayında): {real_acc:.3f}", flush=True)

    model = TinyUNet(base=a.base, feat_dim=a.pca).to(dev)
    ema = EMA(model, decay=0.9995)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500, eta_min=1e-5)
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
        scheduler.step()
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
         "peak_mem_mb": peak_memory_mb(dev), "pca": a.pca, "probe_real_val_acc": real_acc, "train_seconds": time.time() - t0}
    # (A) örnek koşulu: val resminin kendi özelliğinden
    cv = to_cond(x_val[:200])
    gv = generate(cv)
    sim = torch.nn.functional.normalize(cv, dim=1) @ torch.nn.functional.normalize(to_cond(gv), dim=1).t()
    m["instance"] = {"top1_identity": (sim.argmax(0) == torch.arange(len(sim))).float().mean().item(),
                     "pixel_mse": ((gv - x_val[:200]) ** 2).mean().item(),
                     "class_acc": (probe(to_cond(gv)) == y_val[:200]).float().mean().item()}
    save_grid(x_val[:200], gv, out / "grid_instance.png")
    # (B) sınıf prototipi: YENİ örnekler
    pc = a.per_class
    z = torch.randn(10 * pc, a.pca)
    cls = torch.arange(10).repeat_interleave(pc)
    cp = mu[cls] + a.temp * sd[cls] * z
    gp = generate(cp, seed=2)
    nn_g = nn_pixel_dist(gp)
    nn_v = nn_pixel_dist(x_val[:100])
    div = np.mean([torch.pdist(gp[cls == c].reshape(pc, -1)).mean().item() for c in range(10)])
    m["prototype"] = {"class_acc": (probe(to_cond(gp)) == cls).float().mean().item(), "chance": 0.1,
                      "nn_dist_generated": nn_g.mean().item(), "nn_dist_real_val": nn_v.mean().item(),
                      "within_class_diversity": float(div)}
    rows = torch.cat([gp[cls == c][:8] for c in range(10)])
    try:
        from PIL import Image
        gg = (rows.clamp(0, 1) * 255).byte().reshape(10, pc, 3, 32, 32).permute(0, 3, 1, 4, 2).reshape(10 * 32, pc * 32, 3).numpy()
        Image.fromarray(gg).resize((gg.shape[1] * 3, gg.shape[0] * 3), Image.NEAREST).save(out / "grid_prototype.png")
    except ImportError:
        pass
    # (C) yazı -> kavram köprüsü
    if not a.no_text:
        try:
            tr_t, tr_y = [], []
            for c, ws in TRAIN_WORDS.items():
                for w in ws:
                    for t in TEMPLATES:
                        tr_t.append(t.format(w))
                        tr_y.append(CLASSES.index(c))
            te_t = [TEMPLATES[0].format(TEST_WORDS[c]) for c in CLASSES]
            E = text_embed(tr_t + te_t, dev)
            Etr, Ete = E[:len(tr_t)], E[len(tr_t):]
            T = mu[torch.tensor(tr_y)]
            Wt = torch.linalg.solve(Etr.t() @ Etr + 0.1 * torch.eye(Etr.shape[1]), Etr.t() @ T)
            cte = (Ete @ Wt).repeat_interleave(pc, 0) + a.temp * sd[torch.arange(10).repeat_interleave(pc)] * torch.randn(10 * pc, a.pca) * 0.5
            gt = generate(cte, seed=3)
            tc = torch.arange(10).repeat_interleave(pc)
            m["text"] = {"class_acc_unseen_words": (probe(to_cond(gt)) == tc).float().mean().item(), "chance": 0.1,
                         "test_prompts": te_t}
            rows = torch.cat([gt[tc == c][:8] for c in range(10)])
            from PIL import Image
            gg = (rows.clamp(0, 1) * 255).byte().reshape(10, pc, 3, 32, 32).permute(0, 3, 1, 4, 2).reshape(10 * 32, pc * 32, 3).numpy()
            Image.fromarray(gg).resize((gg.shape[1] * 3, gg.shape[0] * 3), Image.NEAREST).save(out / "grid_text.png")
        except Exception as exc:  # noqa: BLE001
            m["text"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m, indent=1))
    return 0

if __name__ == "__main__":
    sys.exit(main())