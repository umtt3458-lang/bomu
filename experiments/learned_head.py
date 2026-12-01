import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.understand.common import get_device, load_cifar10, set_seed, Timer
from src.understand.probe import select_and_score
from experiments.plugins.pd_soft_flip import build, SMOKE_PARAMS


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=45000, help="Eğitim örnek sayısı")
    parser.add_argument("--epochs", type=int, default=40, help="Maksimum epoch sayısı (MLP)")
    parser.add_argument("--out", type=str, default="out_learned_head", help="Çıktı klasörü")
    parser.add_argument("--data-root", type=str, default="./data", help="CIFAR-10 veri kökü")
    parser.add_argument("--smoke", action="store_true", help="Küçük sentetik test")
    return parser.parse_args(argv)


def _prepare_data(args: argparse.Namespace, device: torch.device):
    """CIFAR‑10 verisini yükler, özellikleri çıkarır ve fp16'ye taşır.
    """
    # Smoke modunda sentetik veri, aksi halde gerçek veri (internet gerektirmez)
    synthetic = args.smoke
    # n_val ve n_test sabit; val 5000, test 5000 (kısa test için yeterli)
    n_val = 5000 if not synthetic else 200
    n_test = 5000 if not synthetic else 200
    data = load_cifar10(
        root=args.data_root,
        n_train=args.n_train,
        n_val=n_val,
        n_test=n_test,
        seed=0,
        synthetic=synthetic,
    )
    # Plugin parametreleri
    if args.smoke:
        plug_params = SMOKE_PARAMS.copy()
        plug_params.update({"k": 8, "alpha": 0.4})
    else:
        plug_params = {"k": 1000, "alpha": 0.4}
    plug = build(plug_params)
    plug.fit(data["x_train"].to(device))
    # Özellik çıkarımı (batch 512)
    batch_sz = 512
    with torch.no_grad():
        f_train = plug.transform(data["x_train"].to(device), batch_size=batch_sz)
        f_val = plug.transform(data["x_val"].to(device), batch_size=batch_sz)
        f_test = plug.transform(data["x_test"].to(device), batch_size=batch_sz)
    # fp16'ye dönüştür, cihazda tut
    f_train = f_train.half().to(device)
    f_val = f_val.half().to(device)
    f_test = f_test.half().to(device)
    return {
        "x_train": f_train,
        "y_train": data["y_train"].to(device),
        "x_val": f_val,
        "y_val": data["y_val"].to(device),
        "x_test": f_test,
        "y_test": data["y_test"].to(device),
    }


def _train_linear_head(x_train, y_train, x_val, y_val, x_test, y_test, epochs, device):
    D = x_train.shape[1]
    model = nn.Linear(D, 10).to(device).half()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    with Timer() as t:
        for epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=device.type == "cuda", dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
    # Değerlendirme
    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        test_logits = model(x_test)
    val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()
    test_acc = (test_logits.argmax(dim=1) == y_test).float().mean().item()
    return {
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_seconds": t.seconds,
    }


def _train_mlp_head(x_train, y_train, x_val, y_val, x_test, y_test, epochs, device):
    D = x_train.shape[1]
    model = nn.Sequential(
        nn.Linear(D, 1024),
        nn.BatchNorm1d(1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(1024, 10),
    ).to(device).half()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    with Timer() as t:
        for epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=device.type == "cuda", dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()
    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        test_logits = model(x_test)
    val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()
    test_acc = (test_logits.argmax(dim=1) == y_test).float().mean().item()
    return {
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_seconds": t.seconds,
    }


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(0)
    device = get_device()
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    # Veri ve özellik hazırlığı
    data = _prepare_data(args, device)
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_val = data["x_val"]
    y_val = data["y_val"]
    x_test = data["x_test"]
    y_test = data["y_test"]

    # Ridge probe (float32 üzerinde çalıştır, cihaz fark etmez)
    ridge_res = select_and_score(
        Xtr=x_train.float(),
        ytr=y_train,
        Xval=x_val.float(),
        yval=y_val,
        Xte=x_test.float(),
        yte=y_test,
        lams=[0.0, 0.1, 1.0, 10.0],
    )

    # Linear head (30 epoch veya args.epochs küçükse o kadar)
    lin_epochs = min(30, args.epochs)
    linear_res = _train_linear_head(x_train, y_train, x_val, y_val, x_test, y_test, lin_epochs, device)

    # MLP head (args.epochs)
    mlp_res = _train_mlp_head(x_train, y_train, x_val, y_val, x_test, y_test, args.epochs, device)

    metrics = {
        "ridge_probe": {
            "val_acc": ridge_res["val_acc"],
            "test_acc": ridge_res["test_acc"],
            "best_lam": ridge_res["best_lam"],
        },
        "linear_head": {
            "val_acc": linear_res["val_acc"],
            "test_acc": linear_res["test_acc"],
            "train_seconds": linear_res["train_seconds"],
        },
        "mlp_head": {
            "val_acc": mlp_res["val_acc"],
            "test_acc": mlp_res["test_acc"],
            "train_seconds": mlp_res["train_seconds"],
        },
    }

    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
