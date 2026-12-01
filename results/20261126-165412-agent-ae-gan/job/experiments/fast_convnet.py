import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.understand.patch_dict import PatchDictionary
from src.understand.common import load_cifar10, set_seed


def get_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def augment(x: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() > 0.5:
        x = torch.flip(x, dims=[3])
    x = F.pad(x, pad=(2, 2, 2, 2), value=0.0)
    top = torch.randint(0, 36 - 32 + 1, (1,)).item()
    left = torch.randint(0, 36 - 32 + 1, (1,)).item()
    x = x[..., top:top + 32, left:left + 32]
    return x


class FastConvNet(nn.Module):
    def __init__(self, width: float = 1.0):
        super().__init__()
        c = max(16, int(256 * width))
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, c, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.GELU()
        self.fc = nn.Linear(c * 4 * 4, 10)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m != self.conv1:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc(x)
        return x


def augment_strong(x: torch.Tensor, pad: int = 4, cutout: int = 8) -> torch.Tensor:
    """Örnek başına: yatay çevirme + [-pad,pad] kaydırma (yansıtmalı) + cutout. Tümü GPU'da."""
    b = x.shape[0]
    dev = x.device
    flip = torch.rand(b, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if pad:
        tx = torch.randint(-pad, pad + 1, (b,), device=dev).float() * 2.0 / x.shape[3]
        ty = torch.randint(-pad, pad + 1, (b,), device=dev).float() * 2.0 / x.shape[2]
        theta = torch.zeros(b, 2, 3, device=dev, dtype=x.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode='nearest', padding_mode='reflection', align_corners=False)
    if cutout:
        h, w = x.shape[2], x.shape[3]
        cy = torch.randint(0, h, (b,), device=dev)
        cx = torch.randint(0, w, (b,), device=dev)
        yy = torch.arange(h, device=dev)[None, :, None]
        xx = torch.arange(w, device=dev)[None, None, :]
        m = ((yy - cy[:, None, None]).abs() < cutout // 2) & ((xx - cx[:, None, None]).abs() < cutout // 2)
        x = x * (~m)[:, None].to(x.dtype)
    return x


def _cbr(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.GELU())


class _Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = _cbr(c, c)
        self.b = _cbr(c, c)

    def forward(self, x):
        return x + self.b(self.a(x))


class ResNet9(nn.Module):
    """Kalıntı bloklu küçük ağ. conv1 (3->64) yama sözlüğünden başlatılabilir."""

    def __init__(self, width: float = 1.0):
        super().__init__()
        w = lambda c: max(8, int(c * width))  # noqa: E731
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act = nn.GELU()
        self.l1 = nn.Sequential(_cbr(64, w(128)), nn.MaxPool2d(2), _Res(w(128)))
        self.l2 = nn.Sequential(_cbr(w(128), w(256)), nn.MaxPool2d(2))
        self.l3 = nn.Sequential(_cbr(w(256), w(512)), nn.MaxPool2d(2), _Res(w(512)))
        self.fc = nn.Linear(w(512), 10)

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.l3(self.l2(self.l1(x)))
        x = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.fc(x) * 0.125


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', type=str, default='dict', choices=['dict', 'random'])
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--n-train', type=int, default=45000)
    ap.add_argument('--width', type=float, default=1.0)
    ap.add_argument('--arch', type=str, default='fast', choices=['fast', 'resnet9'])
    ap.add_argument('--aug', type=str, default='batch', choices=['batch', 'strong'])
    ap.add_argument('--cutout', type=int, default=8)
    ap.add_argument('--ema', type=float, default=0.0)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--out', type=str, default='out_fast_convnet')
    ap.add_argument('--data-root', type=str, default='./data')
    ap.add_argument('--smoke', action='store_true')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(0)
    device = get_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        data = load_cifar10(args.data_root, n_train=300, n_val=100, n_test=100, seed=0, synthetic=True)
        args.epochs = 2
    else:
        data = load_cifar10(args.data_root, n_train=args.n_train, n_val=5000, n_test=10000, seed=0, synthetic=False)

    x_train = data['x_train']
    y_train = data['y_train']
    x_val = data['x_val']
    y_val = data['y_val']
    x_test = data['x_test']
    y_test = data['y_test']

    model = (ResNet9(width=args.width) if args.arch == 'resnet9' else FastConvNet(width=args.width)).to(device)

    if args.init == 'dict':
        print('Eğitim katmanı 1 yama sözlüğünden başlatılıyor...', flush=True)
        patch_dict = PatchDictionary(k=64, patch=3, stride=1, pool=3, n_patches=min(len(x_train), 5000), seed=0)
        patch_dict.fit(x_train)
        if patch_dict.centroids_ is not None:
            # ZCA beyazlatma ters/çarpım ile ilk katman ağırlığına dönüştürme
            # centroids_: (k=64, D=27), W_: (27, 27)
            # c @ W_ -> (64, 27)
            W_init = patch_dict.centroids_.to(device) @ patch_dict.W_.to(device)
            W_init = W_init.reshape(64, 3, 3, 3)
            with torch.no_grad():
                model.conv1.weight.copy_(W_init)
    else:
        print('Eğitim katmanı 1 rastgele başlatılıyor...', flush=True)
        with torch.no_grad():
            nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')

    bs = args.batch
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    total_steps = args.epochs * ((len(x_train) + bs - 1) // bs)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.2)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    ema_model = None
    if args.ema > 0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    def ema_update(step):
        d = min(args.ema, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(d).add_(p.detach(), alpha=1.0 - d)
            for be, b_ in zip(ema_model.buffers(), model.buffers()):
                be.copy_(b_)

    aug = (lambda t: augment_strong(t, cutout=args.cutout)) if args.aug == 'strong' else augment
    xg, yg = x_train.to(device), y_train.to(device)
    start_time = time.time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    step = 0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xg), device=device)

        for i in range(0, len(xg), bs):
            idx = perm[i:i + bs]
            xb = aug(xg[idx])
            yb = yg[idx]

            optimizer.zero_grad()
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    out = model(xb)
                    loss = criterion(out, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()
            step += 1
            if ema_model is not None:
                ema_update(step)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    train_seconds = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == 'cuda' else 0.0

    model.eval()
    eval_model = ema_model if ema_model is not None else model

    def evaluate(x_data, y_data):
        correct = 0
        total = 0
        with torch.no_grad():
            for i in range(0, len(x_data), 512):
                xb = x_data[i:i + 512].to(device)
                yb = y_data[i:i + 512].to(device)
                out = eval_model(xb)
                if args.tta:
                    out = out + eval_model(xb.flip(3))
                preds = out.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += len(yb)
        return correct / total

    val_acc = evaluate(x_val, y_val)
    test_acc = evaluate(x_test, y_test)

    metrics = {
        'val_acc': float(val_acc),
        'test_acc': float(test_acc),
        'train_seconds': float(train_seconds),
        'peak_memory_mb': float(peak_mem),
        'config': {k: getattr(args, k) for k in ('arch', 'aug', 'ema', 'tta', 'lr', 'width', 'epochs', 'init')},
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())