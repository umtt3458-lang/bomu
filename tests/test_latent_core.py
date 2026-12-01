"""Ortak çekirdek: devam etme, tamamlanmış kolu atlama, AE önbelleği, değerlendirme güven aralığı, çıkarım, manifest."""
import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from experiments import evalkit, generate, latent_cond, shared_ae

ROOT = Path(__file__).resolve().parent.parent


def test_smoke_writes_ci_cache_and_stats(tmp_path):
    assert latent_cond.main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert "fd_r9_std" in m["summary"] and m["data_fingerprint"]
    assert list(tmp_path.glob("ae_cache_*.pt")) and (tmp_path / "latent_stats.pt").is_file()
    assert (tmp_path / "done_main.json").is_file() and not (tmp_path / "ckpt_main.pt").exists()


def test_resume_after_crash_and_reuse_cache(tmp_path, monkeypatch):
    calls = {"n": 0}
    real = latent_cond.save_grid

    def flaky(rows, path):
        calls["n"] += 1
        if calls["n"] == 3:                   # 1: yeniden üretim, 2: eval1, 3: eval2 -> çök
            raise RuntimeError("sahte çökme")
        return real(rows, path)

    monkeypatch.setattr(latent_cond, "save_grid", flaky)
    with pytest.raises(RuntimeError):
        latent_cond.main(["--smoke", "--out", str(tmp_path)])
    assert (tmp_path / "ckpt_main.pt").is_file()          # ilk değerlendirmeden sonra kaydedilmişti
    blob = torch.load(tmp_path / "ckpt_main.pt", weights_only=True)
    assert len(blob["curve"]) == 1
    monkeypatch.setattr(latent_cond, "save_grid", real)
    assert latent_cond.main(["--smoke", "--out", str(tmp_path)]) == 0   # devam eder + AE önbelleğini kullanır
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["curve"]) == 2 and m["curve"][0]["train_minutes"] == pytest.approx(blob["curve"][0]["train_minutes"])
    assert not (tmp_path / "ckpt_main.pt").exists()
    # Tamamlanmış kol: üçüncü koşu eğitmeden aynı eğriyi döndürür.
    assert latent_cond.main(["--smoke", "--out", str(tmp_path)]) == 0
    assert len(json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))["curve"]) == 2


def test_fd_ci_reports_spread():
    g = torch.Generator().manual_seed(0)
    real, fake = torch.randn(300, 8, generator=g), torch.randn(300, 8, generator=g) + 0.5
    fd, std = evalkit.fd_ci(fake, real, boots=8)
    assert fd > 0.5 and 0 < std < fd


def test_fingerprint_changes_with_data():
    a = (torch.rand(40, 3, 8, 8) * 255).to(torch.uint8)
    assert shared_ae.fingerprint(a) == shared_ae.fingerprint(a.clone())
    assert shared_ae.fingerprint(a) != shared_ae.fingerprint(a.flip(0))


def test_generate_from_run_outputs(tmp_path):
    latent_cond.main(["--smoke", "--out", str(tmp_path)])
    ae = next(tmp_path.glob("ae_cache_*.pt"))
    out = tmp_path / "g.png"
    assert generate.main(["--ema", str(tmp_path / "ckpt_ema_fp16.pt"), "--stats", str(tmp_path / "latent_stats.pt"),
                          "--ae", str(ae), "--classes", "0,1", "--n", "2", "--steps", "2", "--base", "16",
                          "--ae-w", "16", "--out", str(out)]) == 0
    assert out.is_file()


def test_wrapper_writes_manifest(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import kaggle_submit
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    payload = b64(json.dumps({"files": {"hello.py": b64(b"print(1)")}, "script": "hello.py", "args": [],
                              "meta": {"commit": "abc123", "request": "RUN_X.json", "slug": "s", "inputs": []}}).encode())
    (tmp_path / "main.py").write_text(kaggle_submit.WRAPPER.replace("__PAYLOAD__", payload), encoding="utf-8")
    subprocess.run([sys.executable, "main.py"], cwd=tmp_path, check=True, capture_output=True)
    man = json.loads((tmp_path / "working" / "manifest.json").read_text(encoding="utf-8"))
    assert man["commit"] == "abc123" and len(man["files"]["hello.py"]) == 16 and man["request"] == "RUN_X.json"
