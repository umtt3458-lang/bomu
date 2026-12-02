"""Sentetik hareket videoları: siyah zeminde sabit hızla giden renkli disk. Koşul = hareket yönü (8 yön).

Gerçek video verisi gelmeden altyapıyı (zamansal model, eğitim, metrik) doğru ve ucuz sınamak içindir.
Videolar (B, T, 3, H, W), değer aralığı [-1, 1]. Yön vektörleri görüntü koordinatındadır (x sağa, y aşağı).
"""
import math

import torch

N_DIRS = 8
DIRS = torch.tensor([[math.cos(2 * math.pi * k / N_DIRS), math.sin(2 * math.pi * k / N_DIRS)] for k in range(N_DIRS)])


def make_clips(n, T=8, size=32, generator=None, device="cpu"):
    """(videolar [-1,1], yön etiketleri, merkez yolları (n,T,2)) döndürür; disk her karede tamamen içeride kalır."""
    g = generator
    d = torch.randint(0, N_DIRS, (n,), generator=g, device=device)
    v = DIRS.to(device)[d]
    speed = 1.2 + 1.2 * torch.rand(n, generator=g, device=device)
    r = 3.0 + 2.0 * torch.rand(n, generator=g, device=device)
    disp = v * (speed * (T - 1))[:, None]                      # toplam yer değiştirme
    lo = r[:, None] + (-disp).clamp(min=0)
    hi = (size - 1 - r)[:, None] - disp.clamp(min=0)
    start = lo + (hi - lo).clamp(min=0) * torch.rand(n, 2, generator=g, device=device)
    steps = torch.arange(T, device=device).float()[None, :, None]
    path = start[:, None, :] + steps * (v * speed[:, None])[:, None, :]        # (n, T, 2) = (x, y)
    ys, xs = torch.meshgrid(torch.arange(size, device=device).float(), torch.arange(size, device=device).float(),
                            indexing="ij")
    dist = ((xs[None, None] - path[..., 0, None, None]) ** 2 + (ys[None, None] - path[..., 1, None, None]) ** 2).sqrt()
    mask = (r[:, None, None, None] + 0.5 - dist).clamp(0, 1)                   # (n, T, H, W)
    color = 0.45 + 0.55 * torch.rand(n, 3, generator=g, device=device)
    clips = torch.full((n, T, 3, size, size), -1.0, device=device)
    clips = torch.where(mask[:, :, None] > 0, mask[:, :, None] * color[:, None, :, None, None] * 2 - 1,
                        torch.full_like(clips, -1.0))
    return clips, d, path


def centroids(videos, thresh=0.3):
    """Her karedeki parlak piksellerin ağırlık merkezi (x, y) ve kütlesi; kütle azsa NaN."""
    w = ((videos + 1) / 2).amax(2)                                             # (B, T, H, W)
    w = torch.where(w > thresh, w, torch.zeros_like(w))
    B, T, H, W = w.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=w.device).float(), torch.arange(W, device=w.device).float(),
                            indexing="ij")
    mass = w.sum((2, 3))
    cx, cy = (w * xs).sum((2, 3)) / mass.clamp(min=1e-6), (w * ys).sum((2, 3)) / mass.clamp(min=1e-6)
    c = torch.stack([cx, cy], -1)
    c[mass < 4.0] = float("nan")
    return c, mass


def motion_metrics(videos, dirs):
    """Üretilen videoların hareketi koşula uyuyor mu, akıcı mı, nesne kalıyor mu.

    direction_acc: ilk ve son görünür karedeki merkezden bulunan yön = koşul yönü oranı.
    jerk: merkez yolunun 2. farkının ortalama mutlak değeri (düşük = akıcı).
    visible_frac: nesnenin göründüğü kare oranı. mean_speed: piksel/kare.
    """
    c, _ = centroids(videos.float())
    B, T, _ = c.shape
    ok = ~torch.isnan(c[..., 0])
    acc, speeds = [], []
    for b in range(B):
        idx = ok[b].nonzero().flatten()
        if len(idx) < 2:
            acc.append(0.0)
            continue
        delta = c[b, idx[-1]] - c[b, idx[0]]
        speeds.append(float(delta.norm() / (idx[-1] - idx[0])))
        ang = torch.atan2(delta[1], delta[0]) % (2 * math.pi)
        acc.append(float(int(round(float(ang) / (2 * math.pi / N_DIRS))) % N_DIRS == int(dirs[b])))
    jerk = (c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]).abs()
    return {"direction_acc": sum(acc) / max(1, len(acc)),
            "jerk": float(jerk[~torch.isnan(jerk)].mean()) if (~torch.isnan(jerk)).any() else float("nan"),
            "visible_frac": float(ok.float().mean()), "mean_speed": sum(speeds) / max(1, len(speeds))}
