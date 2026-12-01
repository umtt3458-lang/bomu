"""Ortak değerlendirme: örnekleme, FD (R9 ve bağımsız cetvel) güven aralığı, keskinlik, sınıf doğruluğu.

FD yüzlerce örnekle hesaplandığı için gürültülüdür; `*_std` alanı üretilen örnekler üzerinden bootstrap
(yeniden örnekleme) standart sapmasıdır. Fark bu değerin birkaç katından küçükse "daha iyi" denmemeli.
"""
import torch

from experiments.ae_gan import sharp
from experiments.diffusion_attr import feats, logits
from experiments.diffusion_repa import frechet, ruler_feats
from experiments.latent64 import decode, down32
from experiments.latent_core import CFG
from src.diffusion.flow import sample_heun
from src.diffusion.memory import autocast_ctx


def fd_ci(gen, real, boots=16, seed=0):
    """(FD, bootstrap std). gen ve real özellik matrisleridir (örnek x boyut)."""
    fd = frechet(gen, real)
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(boots):
        try:
            vals.append(frechet(gen[torch.randint(0, len(gen), (len(gen),), generator=g)], real))
        except Exception:  # noqa: BLE001  tekil kovaryansta tek yeniden örnekleme atlanır
            continue
    return fd, float(torch.tensor(vals).std()) if len(vals) > 1 else float("nan")


@torch.no_grad()
def sample_images(ev, a, ctx, want):
    """EMA modeliyle CFG'li örnekleme; çıktı CPU'da [0,1] görüntüleri."""
    dev, ae, mu, sd = ctx["dev"], ctx["ae"], ctx["mu"], ctx["sd"]
    gen = torch.Generator(device=dev).manual_seed(7)
    wrapped = CFG(ev, a.cfg).eval()
    outs = []
    for i in range(0, len(want), 200):
        c = want[i:i + 200].to(dev)
        with autocast_ctx(dev.type, "fp16"):
            z = sample_heun(wrapped, (len(c), 3, 16, 16), steps=a.sample_steps, cond=c,
                            device=str(dev), generator=gen)
        outs.append(decode(ae, z.float() * sd + mu, dev))
    return torch.cat(outs)


@torch.no_grad()
def image_metrics(im, want, ctx, boots=16):
    dev = ctx["dev"]
    small = down32(im)
    fd9, s9 = fd_ci(feats(ctx["net"], small, dev), ctx["real_f"], boots)
    fdr, sr = fd_ci(ruler_feats(ctx["ruler"], small, dev), ctx["real_r"], boots)
    return {"fd_r9": fd9, "fd_r9_std": s9, "fd_ruler": fdr, "fd_ruler_std": sr,
            "sharpness_ratio": float(sharp(im)) / ctx["real_sharp"],
            "class_acc_teacher": float((logits(ctx["net"], small, dev).argmax(1) == want).float().mean()),
            "class_acc_ruler": float((logits(ctx["ruler"], small, dev).argmax(1) == want).float().mean())}
