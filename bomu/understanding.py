"""Layer 1: small trained ResNet9 (target: about 94% CIFAR-10 test accuracy)."""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import augment, normalize


def block(i, o, pool=False):
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.GELU()]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.stem = block(3, 64)
        self.down1 = block(64, 128, True)
        self.res1 = nn.Sequential(block(128, 128), block(128, 128))
        self.down2 = block(128, 256, True)
        self.down3 = block(256, 512, True)
        self.res2 = nn.Sequential(block(512, 512), block(512, 512))
        self.head = nn.Linear(512, classes, bias=False)

    def features(self, x):
        """Spatial feature map, shape (N, 512, 4, 4)."""
        x = self.down1(self.stem(x))
        x = x + self.res1(x)
        x = self.down3(self.down2(x))
        return x + self.res2(x)

    def forward(self, x):
        return self.head(self.features(x).amax((2, 3))) * 0.125


@torch.no_grad()
def accuracy(model, x, y, batch=1000):
    """Accuracy on [-1, 1] images with horizontal-flip test-time augmentation."""
    model.eval()
    hits = 0
    for i in range(0, len(x), batch):
        xb = normalize(x[i:i + batch])
        logits = model(xb) + model(xb.flip(-1))
        hits += (logits.argmax(1) == y[i:i + batch]).sum().item()
    return hits / len(x)


def train(x, y, x_test, y_test, epochs=24, batch=512, max_lr=0.4):
    device = x.device
    model = ResNet9().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=max_lr, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    steps = len(x) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr, total_steps=steps * epochs, pct_start=0.2)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    history, start = [], time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x), device=device)
        for s in range(steps):
            idx = perm[s * batch:(s + 1) * batch]
            xb = normalize(augment(x[idx]))
            with torch.autocast(device.type, enabled=amp):
                loss = F.cross_entropy(model(xb), y[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = accuracy(model, x_test, y_test)
        history.append(acc)
        print(f"[understanding] epoch {epoch + 1}/{epochs} loss {loss.item():.3f} "
              f"test {acc:.4f} t {time.time() - start:.0f}s", flush=True)
    return model.eval(), history
