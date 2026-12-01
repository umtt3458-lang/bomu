import json

import torch

from experiments.latent_label import clean_labels, main


def test_clean_labels():
    pred = torch.tensor([1, 6, 3])
    conf = torch.tensor([0.9, 0.9, 0.2])
    assert clean_labels(pred, conf, 0.6, [6]).tolist() == [1, 10, 10]


def test_smoke(tmp_path):
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert set(m["summary"]) == {"all", "clean"}
    assert (tmp_path / "grid_clean_eval1.png").is_file()
