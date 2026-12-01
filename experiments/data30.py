#!/usr/bin/env python3
"""Verinin rastgele %30'u uzun eğitimde de yetiyor mu? Koşulsuz latent difüzyon + REPA (latent64.run_arm).

Kollar: all (tüm veri) ve random30; ikisi de aynı adım sayısı, birden çok tohum.
Not: otokodlayıcı tüm veriyle bir kez eğitilir; azaltılan yalnız difüzyon verisidir.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from experiments.ae_gan import ARMS  # noqa: E402
from experiments.shared_ae import fingerprint, load_or_train_ae  # noqa: E402
from experiments.diffusion_attr import feats, train_r9  # noqa: E402
from experiments.diffusion_repa import ruler_feats, train_ruler  # noqa: E402
from experiments.latent64 import down32, encode_all, load_images, run_arm  # noqa: E402
from experiments.latent_cond import save_grid  # noqa: E402
from src.diffusion.memory import peak_memory_mb  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=28.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=96)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--evals", type=int, default=3)
    ap.add_argument("--fraction", type=float, default=0.3)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--budget-min", type=float, default=290.0, help="yeni kol başlatma sınırı")
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--out", default="out_data30")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def summarize(runs):
    out = {}
    for arm in ("all", "random30"):
        rows = [r["curve"][-1] for r in runs.values() if r["arm"] == arm]
        if rows:
            out[arm] = {"n_seeds": len(rows)}
            for k in ("fd_r9", "fd_ruler"):
                vals = [row[k] for row in rows]
                out[arm][k + "_mean"] = statistics.mean(vals)
                out[arm][k + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return out


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.base, a.steps, a.evals = 80, 0.04, 16, 16, 4, 2
        a.n_eval, a.sample_steps, a.net_epochs, width = 20, 2, 1, 0.25
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    m = {"data_source": src, "data_fingerprint": fingerprint(imgs), "config": dict(vars(a)), "runs": {}, "skipped": []}

    def dump():
        m["summary"] = summarize(m["runs"])
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev)
    hx = heldout.float() / 255
    real_f, real_r = feats(net, down32(hx), dev), ruler_feats(ruler, down32(hx), dev)
    ae, ae_steps, _, _ = load_or_train_ae("ae_gan", ARMS["ae_gan"], imgs, a, dev, out)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    mu = lat0.float().mean((0, 2, 3), keepdim=True)
    sd = lat0.float().std((0, 2, 3), keepdim=True) + 1e-6
    m["autoencoder_steps"] = ae_steps
    longest = 0.0
    # Tohum tohum ilerle: süre yetmezse eldeki tohumların iki kolu da tamam olur.
    for seed in (int(s) for s in a.seeds.split(",")):
        g = torch.Generator().manual_seed(1000 + seed)
        subset = torch.randperm(len(imgs), generator=g)[:max(8, int(a.fraction * len(imgs)))]
        pair = 2 * longest
        if longest and (time.time() - t_all) / 60 + pair > a.budget_min:
            m["skipped"].append(f"seed {seed}: süre yetmez")
            continue
        for arm, ix in (("all", torch.arange(len(imgs))), ("random30", subset)):
            t0 = time.time()
            gix = ix.to(lat0.device)
            curve, samples, params = run_arm("repa", a, dev, ae, imgs[ix], lat0[gix], latf[gix], mu, sd, net,
                                             ruler, real_f, real_r, heldout, seed=seed)
            longest = max(longest, (time.time() - t0) / 60)
            m["runs"][f"{arm}@{seed}"] = {"arm": arm, "seed": seed, "n_data": len(ix), "params": params,
                                          "curve": curve}
            save_grid([samples], out / f"grid_{arm}_{seed}.png")
            dump()
    m.update(peak_mem_mb=peak_memory_mb(dev.type), total_seconds=time.time() - t_all)
    dump()
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
