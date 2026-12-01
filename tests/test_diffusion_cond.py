import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_diffusion_cond_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "diffusion_cond.py"), "--smoke", "--steps", "3",
                        "--batch", "8", "--sample-steps", "2", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["steps_done"] == 3 and "identity_top1" in m["val"]
