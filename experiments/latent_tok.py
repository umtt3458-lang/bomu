#!/usr/bin/env python3
"""Token koşullu (cross-attention) latent difüzyon: sınıf tokeni + 4x4 bölge renk tokenleri, REPA, GAN'lı AE (0.05), 64x64.

İstem = (sınıf, 4x4 renk yerleşimi). Ölçüler: sınıf uyumu, yerleşim uyumu (istem vs üretim bölge renk hatası, karıştırılmış istemle kıyas), FD.
Üretim B: aynı yerleşim, farklı sınıf (kontrol ayrışıyor mu).

STL-10 'unlabeled' etiketsizdir: sınıf etiketi ResNet9 öğretmeninin (CIFAR-10 sınıfları) sözde etiketidir.
Sınıf uyumu iki ağla ölçülür: öğretmen (etiketi veren) ve bağımsız cetvel (FastConvNet).
Eğitim süre bütçelidir (değerlendirme süresi sayılmaz); ara değerlendirmeler eşit zaman aralıklıdır.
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

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiments.ae_gan import ARMS, sharp  # noqa: E402
from experiments.shared_ae import load_or_train_ae  # noqa: E402
from experiments.diffusion_attr import feats, logits, train_r9  # noqa: E402
from experiments.diffusion_repa import frechet, ruler_feats, teacher_map, train_ruler  # noqa: E402
from experiments.latent64 import decode, down32, encode_all, load_images, psnr  # noqa: E402
from experiments.ideas_night import CFGLayout, LayoutModel, region16  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx, peak_memory_mb  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.diffusion.train_utils import cosine_warmup_lr  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402

NULL = 10  # koşulsuz sınıf


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-img", type=int, default=50000)
    ap.add_argument("--ae-min", type=float, default=28.0)
    ap.add_argument("--ae-w", type=int, default=64)
    ap.add_argument("--base", type=int, default=96)
    ap.add_argument("--w-layout", type=float, default=2.0)
    ap.add_argument("--train-min", type=float, default=170.0)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="REPA hizalama ağırlığı")
    ap.add_argument("--net-epochs", type=int, default=15)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--sample-steps", type=int, default=25)
    ap.add_argument("--out", default="out_latent_tok")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def build_model(base):
    return LayoutModel(base)


def save_grid(rows, path):
    from PIL import Image
    g = torch.cat([torch.cat(list(r.cpu()), 2) for r in rows], 1).permute(1, 2, 0)
    arr = (g.clamp(0, 1) * 255).byte().numpy()
    Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.NEAREST).save(path)


def main(argv=None):
    a = parse_args(argv)
    set_seed(0)
    dev = get_device()
    cuda = dev.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    width = 1.0
    if a.smoke:
        a.n_img, a.ae_min, a.ae_w, a.base, a.train_min, a.evals = 80, 0.04, 16, 16, 0.08, 2
        a.batch, a.n_eval, a.sample_steps, a.net_epochs, width = 16, 20, 2, 1, 0.25
        xc, yc = torch.rand(300, 3, 32, 32), torch.arange(300) % 10
    else:
        d = load_cifar10(a.data_root, n_train=45000, n_val=1000, n_test=5000, seed=0, synthetic=False)
        xc, yc = d["x_train"].cpu(), d["y_train"].cpu().long()
    imgs_all, src = load_images(a.n_img + a.n_eval, a.smoke, a.data_root)
    heldout, imgs = imgs_all[-a.n_eval:], imgs_all[:-a.n_eval]
    m = {"data_source": src, "n_train_imgs": len(imgs), "config": dict(vars(a)), "curve": []}

    def dump():
        (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    net = train_r9(xc, yc, a.net_epochs, width, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    ruler = train_ruler(xc, yc, a.net_epochs, width, dev).eval()
    for p in ruler.parameters():
        p.requires_grad_(False)
    hx = heldout.float() / 255
    real_f = feats(net, down32(hx), dev)
    real_r = ruler_feats(ruler, down32(hx), dev)
    real_sharp = float(sharp(hx))
    m["real_sharpness"] = real_sharp
    print("öğretmenler hazır", flush=True)

    ae, ae_steps, stats, ae_loss = load_or_train_ae("ae_gan", ARMS["ae_gan"], imgs, a, dev, out)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    lat0, latf = encode_all(ae, imgs, dev, False), encode_all(ae, imgs, dev, True)
    mu = lat0.float().mean((0, 2, 3), keepdim=True)
    sd = lat0.float().std((0, 2, 3), keepdim=True) + 1e-6
    rec = decode(ae, encode_all(ae, heldout, dev, False), dev)
    m["autoencoder"] = {"gan_weight": ARMS["ae_gan"], "steps": ae_steps, "loss": ae_loss,
                        "psnr_db": psnr(rec, hx), "sharpness_ratio": float(sharp(rec)) / real_sharp,
                        "fd_r9_recon_vs_real": frechet(feats(net, down32(rec), dev), real_f),
                        "fd_ruler_recon_vs_real": frechet(ruler_feats(ruler, down32(rec), dev), real_r), **stats}
    save_grid([hx[:8], rec[:8]], out / "grid_recon.png")
    print(m["autoencoder"], flush=True)

    imgs_g = imgs.to(dev)
    labels = torch.cat([logits(net, down32(imgs_g[i:i + 1000].float() / 255), dev).argmax(1)
                        for i in range(0, len(imgs_g), 1000)]).to(dev)
    m["pseudo_label_hist"] = torch.bincount(labels.cpu(), minlength=10).tolist()
    dump()

    set_seed(0)
    model = build_model(a.base).to(dev)
    m["params"] = count_params(model)
    ch = a.base * 8
    with torch.no_grad():
        tch = teacher_map(net, torch.rand(2, 3, 32, 32, device=dev)).shape[1]
    proj = nn.Sequential(nn.Conv2d(ch, 512, 1), nn.SiLU(), nn.Conv2d(512, tch, 1)).to(dev)
    hook = {"on": False, "h": None}
    model.unet.mid_attn.register_forward_hook(
        lambda mod, i, o: hook.__setitem__("h", o) if hook["on"] else None)
    ev = copy.deepcopy(model).eval()
    ev.unet.mid_attn._forward_hooks.clear()
    ema = EMA(model, decay=0.999)
    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    hl = labels.new_tensor(torch.cat([logits(net, down32(hx[i:i + 500]), dev).argmax(1) for i in range(0, a.n_eval, 500)]).cpu())
    prompt = region16(hx).to(dev)

    def make_cond(lab, reg, drop=0.0):
        b = len(lab)
        return torch.cat([(torch.rand(b, device=dev) < drop).float()[:, None], lab.float()[:, None], reg.reshape(b, 48)], 1)

    @torch.no_grad()
    def gen(wrapped, lab, reg, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        outs = []
        for i in range(0, a.n_eval, 200):
            c = make_cond(lab[i:i + 200].to(dev), reg[i:i + 200])
            with autocast_ctx(dev.type, "fp16"):
                z = sample_heun(wrapped, (len(c), 3, 16, 16), steps=a.sample_steps, cond=c, device=str(dev), generator=g)
            outs.append(decode(ae, z.float() * sd + mu, dev))
        return torch.cat(outs)

    @torch.no_grad()
    def evaluate(tag):
        ema.copy_to(ev)
        wrapped = CFGLayout(ev, a.w_layout).eval()
        lab = hl.to(dev)
        im = gen(wrapped, lab, prompt, 7)
        other = (lab + 3) % 10
        imb = gen(wrapped, other, prompt, 8)
        small, smallb = down32(im), down32(imb)
        got = region16(im.to(dev))
        gotb = region16(imb.to(dev))
        mae = float((got - prompt).abs().mean())
        mae_sh = float((got - prompt.roll(1, 0)).abs().mean())
        r = {"fd_r9": frechet(feats(net, small, dev), real_f),
             "fd_ruler": frechet(ruler_feats(ruler, small, dev), real_r),
             "sharpness_ratio": float(sharp(im)) / real_sharp,
             "class_acc_teacher": float((logits(net, small, dev).argmax(1).to(dev) == lab).float().mean()),
             "class_acc_ruler": float((logits(ruler, small, dev).argmax(1).to(dev) == lab).float().mean()),
             "layout_mae": mae, "layout_mae_shuffled": mae_sh, "adherence_ratio": mae / max(mae_sh, 1e-9),
             "B_class_acc_teacher": float((logits(net, smallb, dev).argmax(1).to(dev) == other).float().mean()),
             "B_class_acc_ruler": float((logits(ruler, smallb, dev).argmax(1).to(dev) == other).float().mean()),
             "B_layout_mae": float((gotb - prompt).abs().mean())}
        save_grid([hx[:8], im[:8], imb[:8]], out / f"grid_{tag}.png")
        torch.save({k: v.half().cpu() for k, v in ema.shadow.items()}, out / "ckpt_ema_fp16.pt")
        return r

    n = len(lat0)
    budget = a.train_min * 60
    step, trained = 0, 0.0
    marks = [budget * (i + 1) / a.evals for i in range(a.evals)]
    tick = time.time()
    while marks:
        model.train()
        idx = torch.randint(0, n, (a.batch,), device=dev)
        f = torch.rand(a.batch, device=dev) < 0.5
        z1 = (torch.where(f[:, None, None, None], latf[idx].float(), lat0[idx].float()) - mu) / sd
        t = torch.rand(a.batch, device=dev)
        tv = t.view(-1, 1, 1, 1)
        x0 = torch.randn_like(z1)
        xt = (1 - tv) * x0 + tv * z1
        img = imgs_g[idx].float() / 255
        img = torch.where(f[:, None, None, None], img.flip(3), img)
        cond = make_cond(labels[idx], region16(img), drop=0.1)
        progress = min(1.0, (trained + time.time() - tick) / budget)
        # Isınma ilk 500 adım; sonra süreye göre kosinüs (en az %10).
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
            v = model(xt, t, cond)
            flow = F.mse_loss(v.float(), z1 - x0)
            with torch.no_grad():
                tgt = teacher_map(net, down32(img)).float()
            z = F.interpolate(proj(hook["h"]).float(), size=tgt.shape[-2:], mode="bilinear", align_corners=False)
            align = 1 - F.cosine_similarity(z, tgt, dim=1).mean()
            total = flow + a.lam * align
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
            print(f"adım {step} flow {flow.item():.4f} hizalama {align.item():.4f} "
                  f"dk {(trained + time.time() - tick) / 60:.1f}", flush=True)
        if trained + time.time() - tick >= marks[0]:
            trained += time.time() - tick
            marks.pop(0)
            k = a.evals - len(marks)
            r = evaluate(f"eval{k}")
            r.update(step=step, train_minutes=trained / 60, flow_loss=flow.item(), align=align.item())
            m["curve"].append(r)
            m.update(peak_mem_mb=peak_memory_mb(dev.type), total_seconds=time.time() - t_all)
            dump()
            print("DEĞERLENDİRME", r, flush=True)
            tick = time.time()
    m["summary"] = m["curve"][-1]
    dump()
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
