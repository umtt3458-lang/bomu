"""Uzay-zaman U-Net: kare başına paylaşılan 2B U-Net (TinyUNet) + darboğazda zamansal dikkat.

Kareler batch boyutuna katlanır (B*T), 2B U-Net her kareyi işler; darboğaz (mid_attn çıkışı) üzerinde her uzamsal
konum için kareler arası öz-dikkat uygulanır. Zamansal çıkış projeksiyonu sıfırla başlar: başlangıçta model kare
başına bağımsız görüntü modelidir (görüntü ağırlıklarıyla başlatmak mümkün), eğitimle zamansal bağ öğrenilir.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.diffusion.model import TinyUNet

NULL = 10  # koşulsuz sınıf (CFG)


class TemporalBlock(nn.Module):
    def __init__(self, ch, t_max=64, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(ch)
        self.qkv = nn.Linear(ch, ch * 3)
        self.proj = nn.Linear(ch, ch)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.pos = nn.Parameter(torch.zeros(1, t_max, ch))

    def forward(self, h, B, T):
        BT, C, H, W = h.shape
        x = h.view(B, T, C, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        y = self.norm(x) + self.pos[:, :T]
        q, k, v = self.qkv(y).view(B * H * W, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * H * W, T, C)
        x = x + self.proj(a)
        return x.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).reshape(BT, C, H, W)


class VideoUNet(nn.Module):
    def __init__(self, base=48, mults=(1, 2, 4), n_classes=NULL + 1, layers=2):
        super().__init__()
        self.spatial = TinyUNet(base=base, mults=mults, n_classes=n_classes)
        ch = base * mults[-1]
        self.temporal = nn.ModuleList([TemporalBlock(ch) for _ in range(layers)])
        self._bt = (1, 1)
        self.spatial.mid_attn.register_forward_hook(self._mix)

    def _mix(self, module, inp, out):
        B, T = self._bt
        for blk in self.temporal:
            out = blk(out, B, T)
        return out

    def forward(self, x, t, cond=None):
        """x (B, T, 3, H, W), t (B,), cond (B,) -> hız tahmini (B, T, 3, H, W)."""
        B, T = x.shape[:2]
        self._bt = (B, T)
        if t.dim() == 0:
            t = t.expand(B)
        c = None if cond is None else cond.repeat_interleave(T)
        out = self.spatial(x.flatten(0, 1), t.repeat_interleave(T), c)
        return out.view(B, T, *out.shape[1:])


class VideoCFG(nn.Module):
    """Sınıf koşulsuz karışımıyla yönlendirme (classifier-free guidance), video için."""

    def __init__(self, model, w):
        super().__init__()
        self.model, self.w = model, w

    def forward(self, x, t, c):
        both = self.model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([c, torch.full_like(c, NULL)]))
        cond, uncond = both.chunk(2)
        return uncond + self.w * (cond - uncond)
