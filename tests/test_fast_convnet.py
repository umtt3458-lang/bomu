import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fast_convnet import main


def test_smoke_fast_convnet(tmp_path):
    out_dir = tmp_path / 'out'
    ret = main(['--smoke', '--out', str(out_dir)])
    assert ret == 0
    metrics_file = out_dir / 'metrics.json'
    assert metrics_file.exists()


def test_fast_convnet_resnet9_flags_smoke(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, str(root / "experiments" / "fast_convnet.py"), "--smoke", "--arch", "resnet9",
                        "--width", "0.25", "--aug", "strong", "--ema", "0.99", "--tta", "--lr", "0.2", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=root, timeout=170)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert 0.0 <= m["test_acc"] <= 1.0 and m["config"]["arch"] == "resnet9"
