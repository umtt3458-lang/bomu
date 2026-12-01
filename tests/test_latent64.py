import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_latent64_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "latent64.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1800:]
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert "autoencoder" in m and "bench" in m and "baseline" in m["curves"]
