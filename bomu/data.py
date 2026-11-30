"""CIFAR-10 loading and GPU-side augmentation."""
import torch
import torch.nn.functional as F
import torchvision

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def load_cifar10(root, device):
    """Return (x_train, y_train, x_test, y_test); images are floats in [-1, 1]."""
    out = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10(root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(127.5).sub(1)
        out += [x.to(device), torch.tensor(ds.targets, device=device)]
    return tuple(out)


def normalize(x):
    """Map [-1, 1] images to classifier input statistics."""
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return ((x + 1) / 2 - mean) / std


def augment(x, cutout=8):
    """Random shift (pad 4), horizontal flip and cutout, independently per image."""
    n, device = x.size(0), x.device
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (n,), device=device)
    dy = torch.randint(0, 9, (n,), device=device)
    base = torch.arange(32, device=device)
    rows = (dy[:, None] + base)[:, :, None]
    cols = (dx[:, None] + base)[:, None, :]
    idx = torch.arange(n, device=device)[:, None, None]
    x = padded[idx, :, rows, cols].permute(0, 3, 1, 2)
    if cutout:
        cx = torch.randint(0, 32, (n,), device=device)[:, None]
        cy = torch.randint(0, 32, (n,), device=device)[:, None]
        in_x = (base[None] >= cx - cutout // 2) & (base[None] < cx + cutout // 2)
        in_y = (base[None] >= cy - cutout // 2) & (base[None] < cy + cutout // 2)
        x = x * ~(in_y[:, None, :, None] & in_x[:, None, None, :])
    return x
