#!/usr/bin/env python3
"""256px (32x32 latent) için eğitim hızı/VRAM matrisi: model boyutu x {fp16, +channels_last, +torch.compile, +checkpoint}.
Çıktı: görüntü/sn, tepe VRAM, parametre sayısı. OOM kayıt edilir. Piksel 256 referansı da denenir."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.optim as optim  # noqa: E402

from src.diffusion.memory import autocast_ctx, enable_channels_last  # noqa: E402
from src.diffusion.model import TinyUNet, count_params  # noqa: E402
from src.understand.common import get_device  # noqa: E402


def run(base, mults, shape, mode, dev, steps):
    torch.manual_seed(0)
    m = TinyUNet(base=base, mults=mults, checkpoint=("ckpt" in mode)).to(dev)
    if "cl" in mode:
        m = enable_channels_last(m)
    fwd = m
    if "compile" in mode:
        fwd = torch.compile(m)
    opt = optim.AdamW(m.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler() if dev.type == "cuda" else None
    x = torch.randn(shape, device=dev)
    if "cl" in mode:
        x = x.contiguous(memory_format=torch.channels_last)
    t = torch.rand(shape[0], device=dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = None
    for i in range(steps + 4):
        if i == 4:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(dev, dtype="fp16" if dev.type == "cuda" else None):
            loss = fwd(x, t, None).float().pow(2).mean()
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.time() - t0) / steps
    r = {"params_m": count_params(m) / 1e6, "img_per_s": shape[0] / sec, "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else 0.0}
    del m, opt, fwd
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_bench")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bases = (16,) if a.smoke else (64, 96, 160, 224)
    modes = ("fp16", "fp16+cl") if a.smoke else ("fp16", "fp16+cl", "fp16+cl+compile", "fp16+ckpt")
    lat = (8, 3, 16, 16) if a.smoke else (a.batch, 3, 32, 32)
    res = {}
    for base in bases:
        for mults in ((1, 2, 4), (1, 2, 4, 4)):
            for mode in modes:
                key = f"base{base}_m{''.join(map(str, mults))}_{mode}"
                try:
                    res[key] = run(base, mults, lat, mode, dev, a.steps)
                except Exception as exc:  # noqa: BLE001
                    res[key] = {"error": ("oom" if "out of memory" in str(exc).lower() else str(exc)[:100])}
                print(key, res[key], flush=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    if not a.smoke:  # piksel 256 referansı
        for bsz in (8, 4):
            key = f"pixel256_base64_b{bsz}"
            try:
                res[key] = run(64, (1, 2, 4), (bsz, 3, 256, 256), "fp16", dev, 8)
            except Exception as exc:  # noqa: BLE001
                res[key] = {"error": ("oom" if "out of memory" in str(exc).lower() else str(exc)[:100])}
            print(key, res[key], flush=True)
    (out / "metrics.json").write_text(json.dumps({"latent_shape": list(lat), "results": res}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
