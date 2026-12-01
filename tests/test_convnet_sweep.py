import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_convnet_sweep_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "convnet_sweep.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    res = json.loads((tmp_path / "sweep.json").read_text())
    assert "test_acc" in res[0], res
