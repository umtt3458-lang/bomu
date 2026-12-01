import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ideas_night_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "ideas_night.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=240)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1800:]
    m = json.loads((tmp_path / "metrics.json").read_text())
    for k in ("faz1_oz_denetim", "faz5_veri_secimi", "faz3_cok_katmanli_repa", "faz6_yerlesim"):
        assert k in m and "error" not in m[k], (k, m.get(k))
