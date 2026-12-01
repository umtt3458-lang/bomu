import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_diffusion_people_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "diffusion_people.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert "people" in m and (tmp_path / "grid_people_new.png").exists()
