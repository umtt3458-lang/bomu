"""Layer 3: small pixel-space diffusion model conditioned through cross-attention.

Cost-saving choices: mixed precision, min-SNR loss weighting, attention only at
low resolutions, v-prediction and DDIM sampling.
"""
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .thinking import TOKEN_DIM

T = 1000


def alpha_bar(device):
    """Cosine noise schedule."""
    t = torch.arange(T, device=device, dtype=torch.float32)
    f = torch.cos(((t / T) + 0.008) / 1.008 * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-4, 0.9999)


def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, i, o, emb):
        super().__init__()
        self.n1 = nn.GroupNorm(8, i)
        self.c1 = nn.Conv2d(i, o, 3, padding=1)
        self.emb = nn.Linear(emb, o * 2)
        self.n2 = nn.GroupNorm(8, o)
        self.c2 = nn.Conv2d(o, o, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(e)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        return self.skip(x) + self.c2(F.silu(h))


class Attention(nn.Module):
    """Self-attention when ctx is None, otherwise cross-attention."""

    def __init__(self, ch, ctx_dim=None, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, ch)
        self.q = nn.Linear(ch, ch)
        self.kv = nn.Linear(ctx_dim or ch, ch * 2)
        self.out = nn.Linear(ch, ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, ctx=None):
        n, c, h, w = x.shape
        seq = self.norm(x).flatten(2).transpose(1, 2)
        src = seq if ctx is None else ctx
        k, v = self.kv(src).chunk(2, dim=2)
        split = lambda a: a.reshape(n, -1, self.heads, c // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(self.q(seq)), split(k), split(v))
        a = self.out(a.transpose(1, 2).reshape(n, h * w, c))
        return x + a.transpose(1, 2).reshape(n, c, h, w)


class Stage(nn.Module):
    def __init__(self, i, o, emb, ctx_dim, attend):
        super().__init__()
        self.res = ResBlock(i, o, emb)
        self.self_attn = Attention(o) if attend else None
        self.cross = Attention(o, ctx_dim) if attend else None

    def forward(self, x, e, ctx):
        x = self.res(x, e)
        if self.self_attn is not None:
            x = self.cross(self.self_attn(x), ctx)
        return x


class UNet(nn.Module):
    def __init__(self, ch=96, ctx_dim=256):
        super().__init__()
        self.ch = ch
        emb = ch * 4
        self.time = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.ctx = nn.Sequential(nn.Linear(TOKEN_DIM, ctx_dim), nn.LayerNorm(ctx_dim))
        self.null = nn.Parameter(torch.zeros(1, 1, TOKEN_DIM))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        widths, attend = [ch, ch * 2, ch * 2], [False, True, True]
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        prev = ch
        for level, (w, a) in enumerate(zip(widths, attend)):
            self.down.append(nn.ModuleList(
                [Stage(prev, w, emb, ctx_dim, a), Stage(w, w, emb, ctx_dim, a)]))
            prev = w
            self.pool.append(nn.Conv2d(w, w, 3, 2, 1) if level < 2 else nn.Identity())
        self.mid = Stage(prev, prev, emb, ctx_dim, True)
        self.up, self.upconv = nn.ModuleList(), nn.ModuleList()
        for level in (2, 1, 0):
            w, a = widths[level], attend[level]
            self.up.append(nn.ModuleList(
                [Stage(prev + w, w, emb, ctx_dim, a), Stage(w + w, w, emb, ctx_dim, a)]))
            prev = w
            self.upconv.append(nn.Conv2d(w, w, 3, padding=1) if level else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x, t, tokens, drop=None):
        if drop is not None:
            tokens = torch.where(drop[:, None, None], self.null.to(tokens.dtype), tokens)
        ctx = self.ctx(tokens)
        e = self.time(time_embedding(t, self.ch))
        h = self.inp(x)
        skips = []
        for stages, pool in zip(self.down, self.pool):
            for s in stages:
                h = s(h, e, ctx)
                skips.append(h)
            h = pool(h)
        h = self.mid(h, e, ctx)
        for i, (stages, conv) in enumerate(zip(self.up, self.upconv)):
            for s in stages:
                h = s(torch.cat([h, skips.pop()], dim=1), e, ctx)
            if i < 2:
                h = conv(F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return self.out(h)


def train(x, tokens, steps=30000, batch=128, lr=2e-4, minutes=150, gamma=5.0):
    """Train until `steps` or the time budget is reached. Returns the EMA model."""
    device = x.device
    model = UNet().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    abar = alpha_bar(device)
    start = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (batch,))
        x0 = x[idx.to(device)]
        flip = torch.rand(batch, device=device) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
        c = tokens[idx].to(device).float()
        # Mirror the 4x4 spatial tokens too, so they still match the flipped image.
        mirrored = torch.cat(
            [c[:, :1], c[:, 1:].reshape(batch, 4, 4, -1).flip(2).reshape(batch, 16, -1)], 1)
        c = torch.where(flip[:, None, None], mirrored, c)
        t = torch.randint(0, T, (batch,), device=device)
        noise = torch.randn_like(x0)
        a = abar[t][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        target = a.sqrt() * noise - (1 - a).sqrt() * x0
        drop = torch.rand(batch, device=device) < 0.1
        with torch.autocast(device.type, enabled=amp):
            pred = model(xt, t, c, drop)
            per_image = (pred - target).pow(2).mean((1, 2, 3))
            snr = abar[t] / (1 - abar[t])
            if gamma is None:  # baseline: unweighted v-prediction loss
                loss = per_image.mean()
            else:
                loss = (per_image * snr.clamp(max=gamma) / (snr + 1)).mean()
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / 1000)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        decay = min(0.999, step / (step + 10))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - decay)
        if step % 200 == 0 or step == 1:
            print(f"[diffusion] step {step}/{steps} loss {loss.item():.4f} "
                  f"t {time.time() - start:.0f}s", flush=True)
        if time.time() - start > minutes * 60:
            print(f"[diffusion] time budget reached at step {step}", flush=True)
            break
    return ema, step


@torch.no_grad()
def sample(model, tokens, steps=50, guidance=3.0):
    """Deterministic DDIM sampling with classifier-free guidance."""
    device = next(model.parameters()).device
    tokens = tokens.to(device).float()
    n = len(tokens)
    x = torch.randn(n, 3, 32, 32, device=device)
    abar = alpha_bar(device)
    times = torch.linspace(T - 1, 0, steps, device=device).long()
    yes = torch.zeros(n, dtype=torch.bool, device=device)
    for i, t in enumerate(times):
        tb = t.expand(n)
        v_c = model(x, tb, tokens, yes)
        v_u = model(x, tb, tokens, ~yes)
        v = v_u + guidance * (v_c - v_u)
        a = abar[t]
        x0 = (a.sqrt() * x - (1 - a).sqrt() * v).clamp(-1, 1)
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
        a_next = abar[times[i + 1]] if i + 1 < steps else a.new_tensor(1.0)
        x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
    return x.clamp(-1, 1)
