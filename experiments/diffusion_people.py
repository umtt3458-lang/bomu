#!/usr/bin/env python3
"""%87 öğrenen katman (FastConvNet, ilk katman yama sözlüğünden) -> özellik -> koşullu difüzyon.
Aşamalar: (1) ağı CIFAR'da eğit, (2) difüzyonu CIFAR'da önden eğit, (3) 200 gerçek insan resmiyle ince ayar,
(4) insan koşul dağılımından 5 YENİ resim üret + en yakın eğitim resmiyle karşılaştır (kopya mı?).
İnsan resimleri yalnız iç deney: grid_people*.png dosyaları .gitignore'da, repoya girmez.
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
import torch.optim as optim  # noqa: E402

from experiments.diffusion_cond import CFG  # noqa: E402
from experiments.fast_convnet import FastConvNet, augment  # noqa: E402
from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402
from src.understand.patch_dict import PatchDictionary  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net-epochs", type=int, default=30)
    ap.add_argument("--pca", type=int, default=16)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--pre-min", type=float, default=8.0)
    ap.add_argument("--ft-min", type=float, default=4.0)
    ap.add_argument("--ft-lr", type=float, default=3e-4)
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--n-new", type=int, default=5)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--people", default="data/people200.npy")
    ap.add_argument("--out", default="out_people")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def train_convnet(x, y, epochs, dev):
    model = FastConvNet().to(dev)
    pd = PatchDictionary(k=64, patch=3, stride=1, pool=3, n_patches=min(len(x), 5000), seed=0)
    pd.fit(x)
    if pd.centroids_ is not None:
        w = (pd.centroids_.to(dev) @ pd.W_.to(dev)).reshape(64, 3, 3, 3)
        with torch.no_grad():
            model.conv1.weight.copy_(w)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = epochs * ((len(x) + 511) // 512)
    sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps, pct_start=0.2)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 512):
            idx = perm[i:i + 512]
            xb, yb = augment(x[idx].to(dev)), y[idx].to(dev)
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
def embed(model, x, dev, bs=500):
    out = []
    for i in range(0, len(x), bs):
        h = x[i:i + bs].to(dev)
        h = model.pool(model.relu(model.bn1(model.conv1(h))))
        h = model.pool(model.relu(model.bn2(model.conv2(h))))
        h = model.pool(model.relu(model.bn3(model.conv3(h))))
        out.append(h.reshape(len(h), -1).float().cpu())
    return torch.cat(out)


def save_rows(rows, path, scale=6):
    from PIL import Image
    g = torch.cat([torch.cat(list(r), dim=2) for r in rows], dim=1)
    a = (g.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST).save(path)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    if a.smoke:
        x_tr, y_tr = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
        xp = torch.rand(40, 3, 32, 32)
        a.net_epochs, a.base, a.pca, a.n_new, a.sample_steps = 1, 16, 4, 2, 2
        a.pre_min, a.ft_min = 0.02, 0.02
    else:
        d = load_cifar10(a.data_root, n_train=a.n_train, n_val=1000, n_test=5000, seed=0, synthetic=False)
        x_tr, y_tr = d["x_train"].cpu(), d["y_train"].cpu().long()
        pp = Path(a.people)
        pp = pp if pp.is_absolute() else ROOT / pp
        if not pp.is_file():
            print("insan dosyası yok:", pp)
            return 1
        if pp.suffix == ".npz":      # JPEG baytları (Kaggle paketi küçük kalsın diye)
            import io
            from PIL import Image
            z = np.load(pp)
            xp = torch.from_numpy(np.stack([np.array(Image.open(io.BytesIO(z[k].tobytes())).convert("RGB")) for k in sorted(z.files, key=lambda s: int(s.split("_")[1]))])).permute(0, 3, 1, 2).float() / 255.0
        else:
            xp = torch.from_numpy(np.load(pp)).float() / 255.0
    m = {}
    # 1) öğrenen katman
    net = train_convnet(x_tr, y_tr, a.net_epochs, dev)
    if not a.smoke:
        with torch.no_grad():
            xt = d["x_test"].cpu()
            pred = torch.cat([net(xt[i:i + 500].to(dev)).argmax(1).cpu() for i in range(0, len(xt), 500)])
        m["convnet_test_acc"] = (pred == d["y_test"].cpu().long()).float().mean().item()
        print("ağ test doğruluğu", m["convnet_test_acc"], flush=True)
    f_tr = embed(net, x_tr, dev)
    mean = f_tr.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(f_tr[:10000] - mean, q=a.pca, center=False)
    c_tr = (f_tr - mean) @ V
    cstd = c_tr.std(0, keepdim=True) + 1e-6
    c_tr = c_tr / cstd
    to_cond = lambda x: (embed(net, x, dev) - mean) @ V / cstd  # noqa: E731
    # insan: son 20 resim ayrılır (kopya testi), geri kalan eğitim
    nh = min(20, len(xp) // 5)
    xp_tr, xp_ho = xp[:-nh], xp[-nh:]
    cp_tr, cp_ho = to_cond(xp_tr), to_cond(xp_ho)

    # 2) difüzyon CIFAR ön eğitimi
    model = TinyUNet(base=a.base, feat_dim=a.pca).to(dev)
    ema = EMA(model, decay=0.999)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None

    def run(xs, cs, minutes, lr, batch, tag):
        opt = optim.AdamW(model.parameters(), lr=lr)
        xg, cg = xs.to(dev), cs.to(dev)
        t0, n, last = time.time(), 0, 0.0
        while (time.time() - t0) / 60 < minutes:
            idx = torch.randint(0, len(xg), (batch,), device=dev)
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
            n += 1
            last = loss.item()
        m[tag] = {"steps": n, "loss_last": last}
        print(tag, m[tag], flush=True)

    run(x_tr, c_tr, a.pre_min, 1e-3, 128, "pretrain")
    ema.copy_to(model)
    pre_model = copy.deepcopy(model).eval()
    # 3) insan ince ayarı
    run(xp_tr, cp_tr, a.ft_min, a.ft_lr, 32, "finetune_people")
    ema.copy_to(model)
    model.eval()

    def gen(mdl, cond, seed):
        cfg = CFG(mdl, a.guidance).eval()
        g = torch.Generator(device=dev).manual_seed(seed)
        with torch.no_grad():
            s = sample_heun(cfg, (len(cond), 3, 32, 32), steps=a.sample_steps, cond=cond.to(dev), device=dev, generator=g)
        return ((s + 1) / 2).clamp(0, 1).cpu()

    # 4) 5 yeni insan: insan koşul dağılımından
    mu, sd = cp_tr.mean(0, keepdim=True), cp_tr.std(0, keepdim=True)
    z = torch.randn(a.n_new, a.pca)
    cn = mu + a.temp * sd * z
    g_new = gen(model, cn, 1)
    g_pre = gen(pre_model, cn, 1)
    flat_tr = xp_tr.reshape(len(xp_tr), -1)

    def nearest(g):
        d_ = torch.cdist(g.reshape(len(g), -1), flat_tr)
        v, i = d_.min(1)
        return v, xp_tr[i]

    nd_new, near = nearest(g_new)
    nd_ho, _ = nearest(xp_ho)
    m["people"] = {"n_train": len(xp_tr), "n_heldout": len(xp_ho),
                   "nn_dist_generated": nd_new.mean().item(), "nn_dist_heldout_real": nd_ho.mean().item(),
                   "note": "üretilen mesafe gerçek held-out'tan çok küçükse eğitim resmini kopyalıyor demektir"}
    # örnek koşulu: held-out insanların kendi özelliğinden yeniden kurma
    g_rec = gen(model, cp_ho[:a.n_new], 2)
    save_rows([g_new, near], out / "grid_people_new.png")
    save_rows([g_pre], out / "grid_people_cifar_only.png")
    save_rows([xp_ho[:a.n_new], g_rec], out / "grid_people_recon.png")
    m.update(params=count_params(model), peak_mem_mb=peak_memory_mb(dev), total_seconds=time.time() - t_all, pca=a.pca)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
