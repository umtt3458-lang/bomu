import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


class SinusoidalTimeEmbedding(nn.Module):
    """Sinüs tabanlı zaman gömme katmanı."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        # t: (B,) veya skaler, [0, 1] aralığında
        if t.dim() == 0:
            t = t.unsqueeze(0)
        half_dim = self.dim // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=t.device) / (half_dim - 1)
        emb = torch.exp(exponent)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResBlock(nn.Module):
    """Kalıntı blok: GroupNorm + ReLU + Conv2d."""

    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = F.relu(self.norm1(x))
        h = self.conv1(h)
        # Zaman gömme katkısı
        t = self.time_mlp(t_emb)
        h = h + t[:, :, None, None]
        h = F.relu(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Dikkat bloğu: GroupNorm + self-attention."""

    def __init__(self, ch, use_sdpa=True):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.to_qkv = nn.Conv2d(ch, ch * 3, 1)
        self.to_out = nn.Conv2d(ch, ch, 1)
        self.use_sdpa = use_sdpa

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.to_qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        # (B, C, H, W) -> (B, H*W, C)
        q = q.reshape(B, C, H * W).permute(0, 2, 1)
        k = k.reshape(B, C, H * W).permute(0, 2, 1)
        v = v.reshape(B, C, H * W).permute(0, 2, 1)

        if self.use_sdpa:
            h = F.scaled_dot_product_attention(q, k, v)
        else:
            scale = math.sqrt(C)
            attn = torch.bmm(q, k.transpose(1, 2)) / scale
            attn = F.softmax(attn, dim=-1)
            h = torch.bmm(attn, v)

        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        h = self.to_out(h)
        return x + h


class TinyUNet(nn.Module):
    """Küçük U-Net mimarisi."""

    def __init__(self, base=32, mults=(1, 2, 4), n_classes=0, attn_res=8, use_sdpa=True, checkpoint=False, feat_dim=0):
        super().__init__()
        self.base = base
        self.mults = mults
        self.n_classes = n_classes
        self.attn_res = attn_res
        self.checkpoint = checkpoint

        # Zaman gömme
        time_dim = base * 4
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # Sınıf gömme (isteğe bağlı)
        if n_classes > 0:
            self.class_embed = nn.Embedding(n_classes, time_dim)
        else:
            self.class_embed = None
        # Anlam katmanı özellik koşulu (float vektör); sıfır vektör = koşulsuz
        self.feat_dim = feat_dim
        self.feat_proj = (nn.Sequential(nn.Linear(feat_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
                          if feat_dim > 0 else None)

        # Giriş
        self.input_conv = nn.Conv2d(3, base, 3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        channels = [base]
        for i, mult in enumerate(mults):
            out_ch = base * mult
            self.down_blocks.append(ResBlock(channels[-1], out_ch, time_dim))
            if i < len(mults) - 1:
                self.down_convs.append(nn.Conv2d(out_ch, out_ch, 2, stride=2))
            else:
                self.down_convs.append(nn.Identity())
            channels.append(out_ch)

        # Bottleneck
        self.mid_block = ResBlock(channels[-1], channels[-1], time_dim)
        # attention sadece belirli çözünürlükte uygulanır; basitçe her zaman ekliyoruz
        self.mid_attn = AttentionBlock(channels[-1], use_sdpa) if attn_res == 32 // (2 ** len(mults)) else None

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for i in reversed(range(len(mults))):
            out_ch = channels[i]
            # upsample from higher level (channels[i+1]) to out_ch
            self.up_convs.append(nn.ConvTranspose2d(channels[i + 1], out_ch, 2, stride=2) if i > 0 else nn.Identity())
            # after concatenation, channel count = out_ch (upsampled) + out_ch (skip)
            self.up_blocks.append(ResBlock(out_ch * 2, out_ch, time_dim))

        # Çıkış
        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, x, t, cond=None):
        # t: (B,) veya skaler
        if t.dim() == 0:
            t = t.unsqueeze(0)
        B = x.shape[0]
        if t.shape[0] == 1 and B > 1:
            t = t.expand(B)

        # Zaman gömme
        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)

        # Sınıf gömme
        if self.feat_proj is not None and cond is not None and cond.is_floating_point():
            t_emb = t_emb + self.feat_proj(cond.to(t_emb.dtype))
        elif self.class_embed is not None and cond is not None:
            cond_emb = self.class_embed(cond)
            t_emb = t_emb + cond_emb

        # Encoder
        h = self.input_conv(x)
        skips = [h]  # ilk katman (32x32)
        for i, block in enumerate(self.down_blocks):
            if self.checkpoint:
                h = torch_checkpoint(block, h, t_emb, use_reentrant=False)
            else:
                h = block(h, t_emb)
            # Skip bağlantılarını sadece son bloğun öncesine ekle (bottleneck için eklemeyiz)
            if i < len(self.down_blocks) - 1:
                skips.append(h)
            h = self.down_convs[i](h)

        # Bottleneck
        if self.checkpoint:
            h = torch_checkpoint(self.mid_block, h, t_emb, use_reentrant=False)
        else:
            h = self.mid_block(h, t_emb)
        if self.mid_attn is not None:
            if self.checkpoint:
                h = torch_checkpoint(self.mid_attn, h, use_reentrant=False)
            else:
                h = self.mid_attn(h)

        # Decoder
        for i, block in enumerate(self.up_blocks):
            skip = skips.pop()  # aynı uzamsal boyuta sahip skip
            h = self.up_convs[i](h)
            h = torch.cat([h, skip], dim=1)
            if self.checkpoint:
                h = torch_checkpoint(block, h, t_emb, use_reentrant=False)
            else:
                h = block(h, t_emb)

        h = F.relu(self.out_norm(h))
        h = self.out_conv(h)
        return h


def count_params(model):
    """Modeldeki eğitilebilir parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
