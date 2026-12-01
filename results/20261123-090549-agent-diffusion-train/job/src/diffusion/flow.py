import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple


def flow_matching_loss(model: torch.nn.Module, x1: Tensor, cond: Optional[Tensor] = None) -> Tensor:
    """Flow matching loss.

    x0 ~ N(0, I) aynı boyutta x1 ile.
    t ~ U(0, 1) her örnek için skaler.
    xt = (1 - t) * x0 + t * x1
    hedef v = x1 - x0
    model(xt, t, cond) -> v̂
    MSE loss between v̂ ve v.
    """
    device = x1.device
    batch = x1.shape[0]
    # x0 rastgele normal dağılım
    x0 = torch.randn_like(x1, device=device)
    # t uniform [0,1] per batch, broadcastable
    t = torch.rand(batch, device=device).view(batch, *([1] * (x1.dim() - 1)))
    xt = (1.0 - t) * x0 + t * x1
    target = x1 - x0
    # model beklenen şekli (B, ...) ve t skaler ya da (B,)
    t_flat = t.view(batch)
    v_hat = model(xt, t_flat, cond)
    loss = F.mse_loss(v_hat, target, reduction="mean")
    return loss


def _time_tensor(step: int, steps: int, device: torch.device) -> Tensor:
    """Utility: returns a tensor of shape (batch,) filled with the normalized time for a given step."""
    return torch.full((step,), fill_value=step / steps, device=device)


def sample_euler(
    model: torch.nn.Module,
    shape: Tuple[int, ...],
    steps: int = 8,
    cond: Optional[Tensor] = None,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Euler integrasyonu ile örnekleme.

    Başlangıç x0 ~ N(0, I). dt = 1/steps.
    Her adımda: x_{k+1} = x_k + dt * model(x_k, t_k, cond)
    t_k = k / steps (0 <= k < steps).
    """
    device_obj = torch.device(device)
    x = torch.randn(shape, device=device_obj, generator=generator)
    dt = 1.0 / steps
    batch = shape[0]
    for k in range(steps):
        t = torch.full((batch,), fill_value=k / steps, device=device_obj)
        v = model(x, t, cond)
        x = x + dt * v
    return x


def sample_heun(
    model: torch.nn.Module,
    shape: Tuple[int, ...],
    steps: int = 8,
    cond: Optional[Tensor] = None,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Heun (2. derece Runge‑Kutta) integrasyonu.

    x_{k+1} = x_k + dt * 0.5 * (v_k + v_{k+1})
    v_k = model(x_k, t_k, cond)
    v_{k+1} = model(x_k + dt * v_k, t_{k+1}, cond)
    """
    device_obj = torch.device(device)
    x = torch.randn(shape, device=device_obj, generator=generator)
    dt = 1.0 / steps
    batch = shape[0]
    for k in range(steps):
        t_k = torch.full((batch,), fill_value=k / steps, device=device_obj)
        v_k = model(x, t_k, cond)
        x_temp = x + dt * v_k
        t_k1 = torch.full((batch,), fill_value=(k + 1) / steps, device=device_obj)
        v_k1 = model(x_temp, t_k1, cond)
        x = x + dt * 0.5 * (v_k + v_k1)
    return x


def time_schedule(steps: int, shift: float = 1.0) -> Tensor:
    """Monoton zaman çizelgesi.

    Basit lineer zamanları [0, 1] aralığında alır ve `shift` ile güçlendirilir.
    shift > 1 daha çok adımı gürültülü (t≈0) bölgeye verir.
    """
    if steps <= 1:
        return torch.tensor([0.0, 1.0]) if steps == 2 else torch.tensor([0.0])
    t = torch.linspace(0.0, 1.0, steps)
    if shift != 1.0:
        t = t ** shift
    return t
