import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_bench_train_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "bench_train.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-1500:]
    assert json.loads((tmp_path / "metrics.json").read_text())["results"]
