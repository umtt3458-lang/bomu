import json

from experiments.latent_cond import build_model, main
from src.diffusion.model import count_params


def test_model_size():
    assert 25_000_000 <= count_params(build_model(160)) <= 30_000_000


def test_smoke(tmp_path):
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["curve"]) == 2 and "fd_ruler" in m["summary"]
    assert (tmp_path / "grid_eval2.png").is_file()
