import json

from experiments.data30 import main


def test_smoke(tmp_path):
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["runs"]) == 4
    assert m["summary"]["random30"]["n_seeds"] == 2
