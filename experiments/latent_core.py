"""Latent difüzyon deneyleri için ortak eğitim çekirdeği: model, CFG, ızgara kaydı ve devam edebilen eğitim döngüsü.

Devam etme: her `--ckpt-min` dakikada ve her değerlendirmeden sonra `ckpt_<kol>.pt` yazılır. Koşu yarıda kalırsa
(kota, oturum kapanması) aynı ayarlarla yeniden başlatılan koşu onu çıktı klasöründe ya da /kaggle/input/**
altında (istekteki "inputs" ile önceki kernel bağlanırsa) bulup kaldığı yerden sürer. Bitince büyük dosya
silinir, yerine küçük `done_<kol>.json` yazılır; tamamlanmış kol yeniden eğitilmez.
Sınırlar: rastgele sayı üreteçleri yeniden kurulmaz, yani devam eden koşu bit düzeyinde aynı değildir.
"""
import copy
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.diffusion_repa import teacher_map
from experiments.health import guard_loss
from experiments.latent64 import down32
from experiments.shared_ae import find_file
from src.diffusion.memory import EMA, autocast_ctx
from src.diffusion.model import TinyUNet
from src.diffusion.train_utils import cosine_warmup_lr
from src.understand.common import set_seed

NULL = 10  # koşulsuz sınıf
SIG_KEYS = ("base", "lr", "batch", "lam", "train_min", "evals", "cfg")


def build_model(base):
    return TinyUNet(base=base, mults=(1, 2, 4), n_classes=NULL + 1)


class CFG(nn.Module):
    def __init__(self, model, w):
        super().__init__()
        self.model, self.w = model, w

    def forward(self, x, t, c):
        both = self.model(torch.cat([x, x]), torch.cat([t, t]),
                          torch.cat([c, torch.full_like(c, NULL)]))
        cond, uncond = both.chunk(2)
        return uncond + self.w * (cond - uncond)


def save_grid(rows, path):
    from PIL import Image
    g = torch.cat([torch.cat(list(r.cpu()), 2) for r in rows], 1).permute(1, 2, 0)
    arr = (g.clamp(0, 1) * 255).byte().numpy()
    Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.NEAREST).save(path)


def _save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_latent(name, labels, a, ctx, evaluate, on_curve=None):
    """Bir kolu süre bütçesiyle eğit; ara değerlendirme eğrisini döndür (gerekirse kaldığı yerden).

    evaluate(ev_model, etiket, ema) -> metrik sözlüğü; on_curve(curve) her değerlendirmeden sonra çağrılır.
    ctx: dev, net, ae(kullanılmaz), lat0, latf, imgs_g, mu, sd, out.
    """
    dev, out = ctx["dev"], Path(ctx["out"])
    sig = {k: getattr(a, k, None) for k in SIG_KEYS}
    sig["name"] = name
    done = find_file(f"done_{name}.json", out)
    if done is not None:
        d = json.loads(done.read_text(encoding="utf-8"))
        if d.get("sig") == sig:
            print(f"{name}: tamamlanmış kol bulundu, yeniden eğitilmiyor", flush=True)
            return d["curve"]
    set_seed(0)
    net, mu, sd = ctx["net"], ctx["mu"], ctx["sd"]
    lat0, latf, imgs_g = ctx["lat0"], ctx["latf"], ctx["imgs_g"]
    lam = getattr(a, "lam", 1.0)
    model = build_model(a.base).to(dev)
    with torch.no_grad():
        tch = teacher_map(net, torch.rand(2, 3, 32, 32, device=dev)).shape[1]
    proj = nn.Sequential(nn.Conv2d(a.base * 4, 512, 1), nn.SiLU(), nn.Conv2d(512, tch, 1)).to(dev)
    ev = copy.deepcopy(model).eval()           # kancadan önce kopyalanır
    hook = {"on": False, "h": None}
    model.mid_attn.register_forward_hook(lambda mod, i, o: hook.__setitem__("h", o) if hook["on"] else None)
    ema = EMA(model, decay=0.999)
    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    budget = a.train_min * 60
    step, trained, curve = 0, 0.0, []

    ck_path = out / f"ckpt_{name}.pt"
    found = find_file(f"ckpt_{name}.pt", out)
    if found is not None:
        try:
            blob = torch.load(found, map_location=dev, weights_only=True)
            if blob["sig"] == sig:
                model.load_state_dict(blob["model"])
                proj.load_state_dict(blob["proj"])
                opt.load_state_dict(blob["opt"])
                scaler.load_state_dict(blob["scaler"])
                ema.shadow = {k: v.to(dev) for k, v in blob["ema"].items()}
                step, trained, curve = int(blob["step"]), float(blob["trained"]), list(blob["curve"])
                print(f"{name}: devam ediliyor (adım {step}, {trained / 60:.1f} dk, {len(curve)} değerlendirme)", flush=True)
            else:
                print(f"{name}: ckpt ayarları uyuşmuyor, sıfırdan başlanıyor", flush=True)
        except Exception as exc:  # noqa: BLE001  bozuk/uyumsuz ckpt eğitimi engellemesin
            print(f"{name}: ckpt okunamadı, sıfırdan başlanıyor: {str(exc)[:120]}", flush=True)

    def save_ckpt():
        _save_atomic({"model": model.state_dict(), "proj": proj.state_dict(), "opt": opt.state_dict(),
                      "scaler": scaler.state_dict(), "ema": ema.shadow, "step": step, "trained": trained,
                      "curve": curve, "sig": sig}, ck_path)

    ckpt_every = getattr(a, "ckpt_min", 0) * 60
    marks = [budget * (i + 1) / a.evals for i in range(len(curve), a.evals)]
    tick = last_save = time.time()
    flow = align = torch.zeros(())
    while marks:
        model.train()
        idx = torch.randint(0, len(lat0), (a.batch,), device=dev)
        f = torch.rand(a.batch, device=dev) < 0.5
        z1 = (torch.where(f[:, None, None, None], latf[idx].float(), lat0[idx].float()) - mu) / sd
        t = torch.rand(a.batch, device=dev)
        tv = t.view(-1, 1, 1, 1)
        x0 = torch.randn_like(z1)
        xt = (1 - tv) * x0 + tv * z1
        lab = labels[idx].clone()
        lab[torch.rand(a.batch, device=dev) < 0.1] = NULL
        progress = min(1.0, (trained + time.time() - tick) / budget)
        if step < 500:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / 500
        else:
            for g in opt.param_groups:
                g["base_lr"] = a.lr
            cosine_warmup_lr(opt, int(progress * 10000), 10000, 0, min_ratio=0.1)
        opt.zero_grad(set_to_none=True)
        hook["on"] = True
        with autocast_ctx(dev.type, "fp16"):
            v = model(xt, t, lab)
            flow = F.mse_loss(v.float(), z1 - x0)
            img = imgs_g[idx].float() / 255
            img = torch.where(f[:, None, None, None], img.flip(3), img)
            with torch.no_grad():
                tgt = teacher_map(net, down32(img)).float()
            z = F.interpolate(proj(hook["h"]).float(), size=tgt.shape[-2:], mode="bilinear", align_corners=False)
            align = 1 - F.cosine_similarity(z, tgt, dim=1).mean()
            total = flow + lam * align
        hook["on"] = False
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        ema.decay = min(0.999, (step + 1) / (step + 10))
        ema.update(model)
        step += 1
        if step % 500 == 0:
            print(f"{name} adım {step} flow {flow.item():.4f} hizalama {align.item():.4f} "
                  f"dk {(trained + time.time() - tick) / 60:.1f}", flush=True)
            guard_loss(name, step, total)
        if ckpt_every and time.time() - last_save > ckpt_every:
            trained += time.time() - tick
            tick = time.time()
            save_ckpt()
            last_save = time.time()
        if trained + time.time() - tick >= marks[0]:
            trained += time.time() - tick
            marks.pop(0)
            r = evaluate(ev_from(ema, ev), f"eval{len(curve) + 1}", ema)
            r.update(step=step, train_minutes=trained / 60, flow_loss=flow.item(), align=float(align))
            curve.append(r)
            if on_curve:
                on_curve(curve)
            print("DEĞERLENDİRME", name, r, flush=True)
            save_ckpt()
            tick = last_save = time.time()
    (out / f"done_{name}.json").write_text(json.dumps({"sig": sig, "curve": curve}), encoding="utf-8")
    if ck_path.exists():
        ck_path.unlink()                       # büyük dosya biter bitmez silinir
    return curve


def ev_from(ema, ev):
    ema.copy_to(ev)
    return ev
