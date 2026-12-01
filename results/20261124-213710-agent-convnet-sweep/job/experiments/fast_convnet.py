import argparse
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', type=str, default='dict', choices=['dict', 'random'])
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--n-train', type=int, default=45000)
    ap.add_argument('--width', type=float, default=1.0)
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

    model = FastConvNet(width=args.width).to(device)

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

    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    total_steps = args.epochs * ((len(x_train) + 511) // 512)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, total_steps=total_steps, pct_start=0.2)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    start_time = time.time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(x_train))
        x_train = x_train[perm]
        y_train = y_train[perm]

        for i in range(0, len(x_train), 512):
            xb = x_train[i:i + 512].to(device)
            yb = y_train[i:i + 512].to(device)
            xb = augment(xb)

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

    if device.type == 'cuda':
        torch.cuda.synchronize()
    train_seconds = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == 'cuda' else 0.0

    model.eval()
    def evaluate(x_data, y_data):
        correct = 0
        total = 0
        with torch.no_grad():
            for i in range(0, len(x_data), 512):
                xb = x_data[i:i + 512].to(device)
                yb = y_data[i:i + 512].to(device)
                out = model(xb)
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
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())