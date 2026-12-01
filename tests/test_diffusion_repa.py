import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_diffusion_repa_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "diffusion_repa.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert "baseline@0" in m["curves"] and "repa_t40@0" in m["curves"] and "summary" in m
