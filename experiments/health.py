"""Deneyler için ortak sessiz-bozulma kontrolleri: NaN/inf'te koşu hemen ve nedeniyle durur."""
import torch


def finite(t):
    return bool(torch.isfinite(t.float()).all())


def ae_report(lat, rec):
    """Otokodlayıcı çıktısı için kısa sağlık özeti (JSON'a yazılabilir)."""
    return {"latent_finite": finite(lat), "recon_finite": finite(rec), "recon_mean": float(rec.float().mean()),
            "latent_absmax": float(lat.float().abs().max())}


def ensure_ae_ok(rep):
    if not (rep["latent_finite"] and rep["recon_finite"]):
        raise SystemExit("otokodlayici bozuk (NaN/inf): latent veya yeniden uretim sonlu degil")


def guard_loss(name, step, loss):
    if not finite(loss):
        raise SystemExit(f"{name}: kayip sonlu degil, adim {step}")
