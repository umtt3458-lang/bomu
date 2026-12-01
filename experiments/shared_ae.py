"""Paylaşılan otokodlayıcı (AE) önbelleği: aynı ayar + aynı veri için AE'yi bir kez eğit, sonra yeniden kullan.

Önbellek dosyası `ae_cache_<anahtar>.pt` koşunun çıktı klasörüne yazılır. Başka bir koşu onu şu yerlerde arar:
çıktı klasörü ve /kaggle/input/** (istek dosyasındaki "inputs" ile önceki bir kernel'in çıktısı bağlanırsa).
Anahtar: kol adı, GAN ağırlığı, ae_w, ae_min, görüntü sayısı ve veri parmak izi; biri değişirse yeniden eğitilir.
"""
import hashlib
from pathlib import Path

import torch

from experiments.ae_gan import train_arm
from experiments.latent64 import AE

KAGGLE_INPUT = Path("/kaggle/input")


def fingerprint(imgs):
    """Verinin kısa parmak izi (şekil + ilk/son 32 görüntü). Veri sürümünü izlemek için."""
    x = imgs.cpu()
    h = hashlib.sha1(str(tuple(x.shape)).encode())
    h.update(x[:32].numpy().tobytes())
    h.update(x[-32:].numpy().tobytes())
    return h.hexdigest()[:12]


def cache_key(name, lam, imgs, a):
    return f"{name}_{lam:g}_w{a.ae_w}_m{a.ae_min:g}_n{len(imgs)}_{fingerprint(imgs)}"


def find_file(fname, out):
    """Önce çıktı klasöründe, sonra Kaggle'a bağlı girdilerde ara."""
    cands = [Path(out) / fname]
    if KAGGLE_INPUT.exists():
        cands += list(KAGGLE_INPUT.glob(f"**/{fname}"))
    return next((c for c in cands if c.is_file()), None)


def load_or_train_ae(name, lam, imgs, a, dev, out):
    """ae_gan.train_arm yerine geçer: (ae, adım, istatistik, kayıp) döndürür; ae.source 'cache' ya da 'trained'."""
    fname = f"ae_cache_{cache_key(name, lam, imgs, a)}.pt"
    path = find_file(fname, out)
    if path is not None:
        try:
            blob = torch.load(path, map_location="cpu", weights_only=True)
            ae = AE(a.ae_w).to(dev)
            ae.load_state_dict(blob["state"])
            ae.eval()
            for p in ae.parameters():
                p.requires_grad_(False)
            ae.source = "cache"
            print(f"AE önbellekten yüklendi: {path.name}", flush=True)
            return ae, blob["steps"], blob["stats"], blob["loss"]
        except Exception as exc:  # noqa: BLE001  önbellek bozuksa yeniden eğit
            print("AE önbelleği okunamadı, yeniden eğitiliyor:", str(exc)[:120], flush=True)
    ae, steps, stats, loss = train_arm(name, lam, imgs, a, dev)
    ae.source = "trained"
    Path(out).mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.detach().cpu() for k, v in ae.state_dict().items()}, "steps": steps,
                "stats": {k: float(v) for k, v in stats.items()}, "loss": float(loss)}, Path(out) / fname)
    return ae, steps, stats, loss
