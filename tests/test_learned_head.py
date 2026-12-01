import json
import shutil
import tempfile
from pathlib import Path

import pytest

from experiments.learned_head import main


def test_learned_head_smoke():
    # Geçici çıktı klasörü
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        # Küçük veri seti ve kısa eğitim süresi
        args = [
            "--n-train", "200",
            "--epochs", "2",
            "--out", str(tmp_dir),
            "--data-root", "./data",
            "--smoke",
        ]
        exit_code = main(args)
        assert exit_code == 0
        metrics_path = tmp_dir / "metrics.json"
        assert metrics_path.is_file()
        metrics = json.loads(metrics_path.read_text())
        # Ridge probe sonuçları
        assert "ridge_probe" in metrics
        for key in ("val_acc", "test_acc", "best_lam"):
            assert key in metrics["ridge_probe"]
        # Linear head sonuçları
        assert "linear_head" in metrics
        for key in ("val_acc", "test_acc", "train_seconds"):
            assert key in metrics["linear_head"]
        # MLP head sonuçları
        assert "mlp_head" in metrics
        for key in ("val_acc", "test_acc", "train_seconds"):
            assert key in metrics["mlp_head"]
        # Doğrulukların 0-1 aralığında olduğunu kontrol et
        for head in ("linear_head", "mlp_head"):
            for acc_key in ("val_acc", "test_acc"):
                acc = metrics[head][acc_key]
                assert 0.0 <= acc <= 1.0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
