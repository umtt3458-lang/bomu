"""Sentetik hareket videoları: sabit arka plan üstünde sabit hızla giden renkli disk. Koşul = hareket yönü (8 yön).

Gerçek video verisi gelmeden altyapıyı (zamansal model, eğitim, metrik) doğru ve ucuz sınamak içindir.
Videolar (B, T, 3, H, W), değer aralığı [-1, 1]. Yön vektörleri görüntü koordinatındadır (x sağa, y aşağı).
Arka plan: "black" (siyah), "smooth" (rastgele yumuşak doku) ya da gerçek fotoğraflar (bg_images). Arka plan kare boyunca sabittir
(kamera sabit); disk rengi arka planla zıt seçilir, böylece hareket ölçütü arka planı bilmeden çalışır.
"""
import math

import torch
import torch.nn.functional as F

N_DIRS = 8
DIRS = torch.tensor([[math.cos(2 * math.pi * k / N_DIRS), math.sin(2 * math.pi * k / N_DIRS)] for k in range(N_DIRS)])


def load_photos(path_glob_dirs, size, device, hold_out=1000):
    """PD12M probu çıktısından (pd12m_*.npy, N x 64 x 64 x 3 uint8) fotoğraf arka planları: (eğitim, bekletilen)."""
    from pathlib import Path

    import numpy as np
    files = []
    for d in path_glob_dirs:
        p = Path(d)
        files += [p] if p.is_file() else list(p.glob("**/pd12m_*.npy"))
    if not files:
        raise SystemExit("fotoğraf arka planı için pd12m_*.npy bulunamadı (isteğe inputs: agent-pd12m-probe ekle)")
    x = torch.from_numpy(np.load(files[0])).permute(0, 3, 1, 2).float() / 127.5 - 1
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="area")
    x = x.half().to(device)
    return x[:-hold_out], x[-hold_out:]


def make_clips(n, T=8, size=32, generator=None, device="cpu", bg="black", bg_images=None):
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
    mask = (r[:, None, None, None] + 0.5 - dist).clamp(0, 1)[:, :, None]       # (n, T, 1, H, W)
    rnd = torch.rand(n, 3, generator=g, device=device)
    if bg_images is not None:
        bgi = bg_images[torch.randint(0, len(bg_images), (n,), generator=g, device=device)].float()
    elif bg == "smooth":
        low = torch.rand(n, 3, 4, 4, generator=g, device=device) * 1.8 - 0.9
        bgi = F.interpolate(low, size=(size, size), mode="bilinear", align_corners=False)
    else:
        bgi = None
    if bgi is None:                                                             # siyah zemin
        bgi = torch.full((n, 3, size, size), -1.0, device=device)
        color = (0.45 + 0.55 * rnd) * 2 - 1
    else:                                                                       # arka plana zıt renk
        lum = bgi.mean((1, 2, 3))[:, None]
        color = torch.where(lum < 0, 0.5 + 0.5 * rnd, -1.0 + 0.5 * rnd)
    clips = mask * color[:, None, :, None, None] + (1 - mask) * bgi[:, None]
    return clips.clamp(-1, 1), d, path


def centroids(videos, thresh=0.15):
    """Ardışık kareler arasındaki |fark|'ın ağırlık merkezi (x, y) ve kütlesi: (B, T-1, 2), (B, T-1).

    Arka plan sabit olduğu için fark yalnız hareketli nesneden gelir; arka planı bilmeye gerek yok.
    Kütle azsa NaN (nesne yok / hareket yok).
    """
    w = ((videos[:, 1:] - videos[:, :-1]).abs().amax(2)) / 2                   # (B, T-1, H, W)
    w = torch.where(w > thresh, w, torch.zeros_like(w))
    H, W = w.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(H, device=w.device).float(), torch.arange(W, device=w.device).float(),
                            indexing="ij")
    mass = w.sum((2, 3))
    c = torch.stack([(w * xs).sum((2, 3)), (w * ys).sum((2, 3))], -1) / mass.clamp(min=1e-6)[..., None]
    c[mass < 4.0] = float("nan")
    return c, mass


def motion_metrics(videos, dirs):
    """Üretilen videoların hareketi koşula uyuyor mu, akıcı mı, hareket sürüyor mu.

    direction_acc: ilk ve son hareketli adımın merkezinden bulunan yön = koşul yönü oranı.
    jerk: merkez yolunun 2. farkının ortalama mutlak değeri (düşük = akıcı).
    visible_frac: hareketin bulunduğu adım oranı. mean_speed: piksel/kare.
    """
    c, _ = centroids(videos.float())
    B = c.shape[0]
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
