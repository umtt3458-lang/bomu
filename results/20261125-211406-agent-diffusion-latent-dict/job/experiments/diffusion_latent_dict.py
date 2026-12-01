#!/usr/bin/env python3
"""Latent code-space diffusion with frozen patch dictionary.

Plan (user + AGENTS.md compliant):
1. Frozen whitened k-means on non-overlapping 8x8 grid → 4x4 codes (k≈512).
2. PCA compress codes to d≈32 → latent (N, 4, 4, 32). Diffuse in this space.
3. Fixed atom decode + once-trained light conv refine head (L1 + Sobel).

No edits to src/*. Self-contained experiment. Use --smoke for fast gate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.understand.common import get_device, load_cifar10, set_seed
from src.understand.patch_dict import fit_whitening, kmeans, sample_patches
from src.diffusion.flow import flow_matching_loss, sample_heun


# ---------------------------------------------------------------------------
# Frozen grid dictionary (non-overlapping 8x8 → 4x4 positions)
# ---------------------------------------------------------------------------

class GridPatchDictionary:
    """Non-overlapping 8x8 patches on 32x32 → exactly 4x4 spatial codes."""

    def __init__(self, k: int = 512, patch: int = 8, seed: int = 0):
        assert patch == 8, "designed for 8x8 non-overlap on 32x32"
        self.k = int(k)
        self.patch = int(patch)
        self.seed = int(seed)
        self.mean_: Optional[torch.Tensor] = None
        self.W_: Optional[torch.Tensor] = None
        self.centroids_: Optional[torch.Tensor] = None  # (k, D)

    def fit(self, x_train: torch.Tensor, n_patches: int = 60000) -> "GridPatchDictionary":
        # sample random patches for dictionary learning (same as Coates & Ng)
        P = sample_patches(x_train.cpu(), n_patches, patch=self.patch, seed=self.seed)
        mean, W = fit_whitening(P, eps=0.1)
        self.mean_ = mean
        self.W_ = W
        Pw = (P - mean) @ W.t()
        self.centroids_ = kmeans(Pw, self.k, iters=25, seed=self.seed)
        return self

    def encode(self, x: torch.Tensor, soft: bool = True, alpha: float = 0.25) -> torch.Tensor:
        """Return spatial codes (B, 4, 4, k).

        soft=True → soft assignment weights; soft=False → one-hot nearest.
        """
        if self.centroids_ is None:
            raise RuntimeError("GridPatchDictionary not fitted")
        device = x.device
        B, C, H, W = x.shape
        P = self.patch
        # unfold non-overlapping → (B, C*P*P, 16)
        patches = F.unfold(x, kernel_size=P, stride=P)  # (B, D, 16)
        D = patches.shape[1]
        patches = patches.permute(0, 2, 1)  # (B, 16, D)

        # per-patch normalize
        mean = patches.mean(dim=2, keepdim=True)
        var = patches.var(dim=2, unbiased=False, keepdim=True)
        patches = (patches - mean) / torch.sqrt(var + 0.01)

        # whitening
        patches = (patches - self.mean_.to(device)) @ self.W_.to(device).t()

        # distances to atoms
        c = self.centroids_.to(device)  # (k, D)
        p_norm = (patches ** 2).sum(dim=2, keepdim=True)  # (B,16,1)
        c_norm = (c ** 2).sum(dim=1)  # (k,)
        cross = patches @ c.t()  # (B,16,k)
        dists = p_norm - 2 * cross + c_norm

        if soft:
            codes = torch.softmax(-alpha * dists, dim=2)  # (B,16,k)
        else:
            idx = dists.argmin(dim=2)
            codes = F.one_hot(idx, num_classes=self.k).float()

        return codes.view(B, 4, 4, self.k)

    def decode_atoms(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B,4,4,k) → reconstructed image (B,3,32,32) via atoms (no refine)."""
        device = codes.device
        B = codes.shape[0]
        c = self.centroids_.to(device)  # (k, D)  D = 3*8*8
        # inverse whitening later; first get whitened patches
        # codes @ centroids → (B,4,4,D)
        patches_w = torch.einsum("bhwk,kd->bhwd", codes, c)  # (B,4,4,D)
        # un-whiten: p = p_w @ W^{-1} + mean   (W is orthogonal-ish after ZCA)
        # W is the whitening matrix; inverse ≈ W.t() for ZCA when eigenvalues handled
        W_inv = self.W_.to(device).t()
        patches = patches_w @ W_inv + self.mean_.to(device)
        # reshape to spatial and fold
        P = self.patch
        patches = patches.view(B, 4, 4, 3, P, P).permute(0, 3, 1, 4, 2, 5)  # (B,3,4,P,4,P)
        img = patches.contiguous().view(B, 3, 32, 32)
        return img.clamp(-3.0, 3.0)  # safety; will be re-normalized later


# ---------------------------------------------------------------------------
# PCA for code compression
# ---------------------------------------------------------------------------

class CodePCA:
    def __init__(self, out_dim: int = 32):
        self.out_dim = out_dim
        self.mean_: Optional[torch.Tensor] = None
        self.components_: Optional[torch.Tensor] = None  # (out_dim, in_dim)

    def fit(self, codes: torch.Tensor) -> "CodePCA":
        # codes: (N, 4, 4, k) → flatten last
        X = codes.reshape(codes.shape[0], -1).float()
        self.mean_ = X.mean(dim=0)
        Xc = X - self.mean_
        # SVD for PCA (economy)
        try:
            _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
            self.components_ = Vh[: self.out_dim].clone()
        except Exception:
            # fallback random projection if SVD fails (rare)
            D = X.shape[1]
            torch.manual_seed(0)
            self.components_ = torch.randn(self.out_dim, D)
            self.components_ = self.components_ / self.components_.norm(dim=1, keepdim=True)
        return self

    def transform(self, codes: torch.Tensor) -> torch.Tensor:
        X = codes.reshape(codes.shape[0], -1)
        Xc = X - self.mean_.to(X.device)
        z = Xc @ self.components_.to(X.device).t()  # (N, out_dim)
        # reshape back to spatial if original was 4x4
        # we keep flat for MLP diffusion; caller can view as needed
        return z

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        # z (N, out_dim) → approx codes flat (N, 4*4*k)
        Xc = z @ self.components_.to(z.device)
        X = Xc + self.mean_.to(z.device)
        return X


# ---------------------------------------------------------------------------
# Tiny latent model (MLP on flattened 4x4xd)
# ---------------------------------------------------------------------------

class LatentMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.dim = dim
        self.time_emb = nn.Sequential(
            nn.Linear(64, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.net = nn.Sequential(
            nn.Linear(dim + hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, dim), t: (B,)
        half = 32
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        te = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, 64)
        te = self.time_emb(te)
        h = torch.cat([x, te], dim=-1)
        return self.net(h)


# ---------------------------------------------------------------------------
# Light refine head (trained once)
# ---------------------------------------------------------------------------

class RefineHead(nn.Module):
    def __init__(self, ch: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, 3, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def sobel_edge(img: torch.Tensor) -> torch.Tensor:
    """Simple Sobel magnitude (B,1,H,W)."""
    # img expected roughly [0,1] or [-1,1]; we use grayscale
    gray = img.mean(dim=1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=img.dtype, device=img.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=img.dtype, device=img.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)


def refine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    l1 = F.l1_loss(pred, target)
    e_pred = sobel_edge(pred)
    e_tgt = sobel_edge(target)
    edge = F.l1_loss(e_pred, e_tgt)
    return l1 + 0.5 * edge


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=4000, help="Latent diffusion training steps")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--k", type=int, default=512, help="Dictionary size")
    ap.add_argument("--pca-dim", type=int, default=32)
    ap.add_argument("--refine-steps", type=int, default=1500)
    ap.add_argument("--time-budget-min", type=float, default=None)
    ap.add_argument("--out", default="out_latent_dict")
    ap.add_argument("--smoke", action="store_true", help="Fast synthetic path for gate")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # -------------------- data --------------------
    if args.smoke:
        n = 256
        x = torch.rand(n, 3, 32, 32)
        print("[smoke] synthetic data", x.shape)
    else:
        data = load_cifar10(args.data_root, n_train=20000, n_val=1000, n_test=0, seed=args.seed, synthetic=False)
        x = data["x_train"]  # [0,1]
        print("[data] CIFAR train", x.shape)

    x = x.float()

    # -------------------- 1. frozen grid dictionary --------------------
    print("[1] fitting grid dictionary k=%d ..." % args.k)
    gdict = GridPatchDictionary(k=args.k if not args.smoke else 64, patch=8, seed=args.seed)
    fit_x = x[: min(8000, x.shape[0])]
    gdict.fit(fit_x, n_patches=20000 if not args.smoke else 4000)
    print("    centroids", gdict.centroids_.shape)

    # encode all (in batches)
    print("[1] encoding to spatial codes ...")
    codes_list = []
    bs = 256
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            batch = x[i : i + bs].to(device)
            c = gdict.encode(batch, soft=True, alpha=0.3)
            codes_list.append(c.cpu())
    codes = torch.cat(codes_list, dim=0)  # (N,4,4,k)
    print("    codes", codes.shape)

    # -------------------- 2. PCA compression --------------------
    print("[2] PCA to dim=%d ..." % args.pca_dim)
    pca = CodePCA(out_dim=args.pca_dim if not args.smoke else 16)
    pca.fit(codes[: min(10000, codes.shape[0])])
    z = pca.transform(codes)  # (N, pca_dim)
    print("    latent z", z.shape)

    # normalize latent for diffusion
    z_mean = z.mean(dim=0, keepdim=True)
    z_std = z.std(dim=0, keepdim=True).clamp_min(1e-5)
    z = (z - z_mean) / z_std

    # -------------------- 3. latent diffusion --------------------
    print("[3] training latent diffusion ...")
    model = LatentMLP(dim=z.shape[1], hidden=256 if args.smoke else 512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loader = DataLoader(TensorDataset(z), batch_size=args.batch, shuffle=True, drop_last=True)

    loss_hist = []
    steps_done = 0
    model.train()
    while steps_done < args.steps:
        for (zb,) in loader:
            if args.time_budget_min is not None and (time.time() - start) / 60.0 > args.time_budget_min:
                break
            zb = zb.to(device)
            opt.zero_grad()
            loss = flow_matching_loss(model, zb)
            loss.backward()
            opt.step()
            loss_hist.append(loss.item())
            steps_done += 1
            if steps_done >= args.steps:
                break
        if args.time_budget_min is not None and (time.time() - start) / 60.0 > args.time_budget_min:
            break
        if steps_done >= args.steps:
            break

    print("    diffusion steps", steps_done, "final loss", loss_hist[-1] if loss_hist else None)

    # -------------------- 4. once-trained refine head --------------------
    print("[4] training refine head ...")
    refine = RefineHead(ch=24 if args.smoke else 32).to(device)
    opt_r = torch.optim.AdamW(refine.parameters(), lr=1e-3)

    # use a subset of real images + their atom reconstructions as training pairs
    n_ref = min(4096, x.shape[0])
    with torch.no_grad():
        codes_ref = codes[:n_ref].to(device)
        recon = gdict.decode_atoms(codes_ref)  # roughly centered
        # map recon to [0,1] roughly
        recon = (recon - recon.amin(dim=(1, 2, 3), keepdim=True)) / (
            recon.amax(dim=(1, 2, 3), keepdim=True) - recon.amin(dim=(1, 2, 3), keepdim=True) + 1e-5
        )
        target = x[:n_ref].to(device)

    refine.train()
    for step in range(args.refine_steps if not args.smoke else 80):
        if args.time_budget_min is not None and (time.time() - start) / 60.0 > args.time_budget_min:
            break
        idx = torch.randint(0, n_ref, (min(64, n_ref),), device=device)
        pred = refine(recon[idx])
        loss_r = refine_loss(pred, target[idx])
        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()
        if step % 200 == 0:
            print(f"    refine step {step} loss {loss_r.item():.4f}")

    # -------------------- sample --------------------
    print("[sample] generating ...")
    model.eval()
    refine.eval()
    with torch.no_grad():
        z_samp = sample_heun(model, (8, z.shape[1]), steps=12 if not args.smoke else 4, device=str(device))
        z_samp = z_samp * z_std.to(device) + z_mean.to(device)
        codes_flat = pca.inverse(z_samp.cpu())
        # reshape to (8,4,4,k)
        k = gdict.k
        codes_samp = codes_flat.view(8, 4, 4, k).to(device)
        # soft renormalize for stability
        codes_samp = codes_samp.clamp_min(0)
        codes_samp = codes_samp / (codes_samp.sum(dim=-1, keepdim=True) + 1e-6)
        recon_s = gdict.decode_atoms(codes_samp)
        recon_s = (recon_s - recon_s.amin(dim=(1, 2, 3), keepdim=True)) / (
            recon_s.amax(dim=(1, 2, 3), keepdim=True) - recon_s.amin(dim=(1, 2, 3), keepdim=True) + 1e-5
        )
        final = refine(recon_s).clamp(0, 1)

    # save metrics + samples
    metrics = {
        "steps_diffusion": steps_done,
        "loss_final": loss_hist[-1] if loss_hist else None,
        "k": gdict.k,
        "pca_dim": pca.out_dim,
        "latent_shape": list(z.shape),
        "seconds": time.time() - start,
        "device": str(device),
        "smoke": bool(args.smoke),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"z_mean": z_mean, "z_std": z_std, "pca": pca.__dict__, "gdict_centroids": gdict.centroids_},
               out_dir / "state.pt")

    try:
        from PIL import Image
        img = (final.cpu() * 255).to(torch.uint8)
        canvas = Image.new("RGB", (4 * 32, 2 * 32))
        for i in range(min(8, img.shape[0])):
            arr = img[i].permute(1, 2, 0).numpy()
            pil = Image.fromarray(arr)
            canvas.paste(pil, ((i % 4) * 32, (i // 4) * 32))
        canvas.save(out_dir / "samples.png")
        print("saved", out_dir / "samples.png")
    except Exception as e:
        print("PIL save failed", e)
        torch.save(final.cpu(), out_dir / "samples.pt")

    print("done", metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
