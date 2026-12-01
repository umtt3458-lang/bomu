import json

from experiments.latent_gan import main


def test_smoke(tmp_path):
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert m["summary"]["step"] == 6
    assert (tmp_path / "grid_latent_gan.png").is_file()
