import json

from experiments.latent_tok import build_model, main
from src.diffusion.model import count_params


def test_model_builds():
    assert count_params(build_model(16)) > 100_000


def test_smoke(tmp_path):
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["curve"]) == 2
    s = m["summary"]
    assert "layout_mae" in s and "B_class_acc_teacher" in s
    assert (tmp_path / "grid_eval2.png").is_file()
