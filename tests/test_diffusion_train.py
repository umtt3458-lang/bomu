import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def run_train(tmp_path: Path):
    """`experiments/diffusion_train.py` betiğini smoke modunda çalıştırır.
    5 adım ve 2‑batch boyutu kullanır, çıktıları `tmp_path` içine yönlendirir.
    """
    cmd = [sys.executable,
           str(Path(__file__).parents[1] / "experiments" / "diffusion_train.py"),
           "--smoke",
           "--steps", "5",
           "--batch", "2",
           "--amp", "none",
           "--out", str(tmp_path)]
    # Çıktıyı yakala; test süresi 20 saniyeyi geçmemeli
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, f"non‑zero exit: {result.stdout}\n{result.stderr}"
    return tmp_path


def test_diffusion_train_smoke():
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        run_train(out_dir)
        # metrics.json var mı ve temel anahtarlar?
        metrics_path = out_dir / "metrics.json"
        assert metrics_path.is_file(), "metrics.json bulunamadı"
        data = json.loads(metrics_path.read_text())
        for key in ["loss_curve", "steps_per_sec", "peak_memory_mb", "num_parameters", "model_bytes_fp", "model_bytes_quantized"]:
            assert key in data, f"{key} metrics içinde eksik"
        # loss_curve uzunluğu 5 olmalı (steps=5)
        assert len(data["loss_curve"]) == 5, "loss_curve uzunluğu beklenen 5 değil"
        # samples.png var mı?
        samples_path = out_dir / "samples.png"
        assert samples_path.is_file(), "samples.png bulunamadı"
