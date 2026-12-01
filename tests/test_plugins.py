"""Her eklenti (experiments/plugins/*.py) otomatik olarak sözleşmeye karşı sınanır."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import harness  # noqa: E402
from src.understand.common import load_cifar10  # noqa: E402

NAMES = sorted(p.stem for p in (ROOT / "experiments" / "plugins").glob("*.py") if not p.name.startswith("_"))


def _data():
    d = load_cifar10("./unused", 96, 32, 32, seed=0, synthetic=True)
    x = {s: d[f"x_{s}"] for s in ("train", "val", "test")}
    y = {s: d[f"y_{s}"] for s in ("train", "val", "test")}
    return x, y


def test_there_are_plugins():
    assert {"mathfeat", "patchdict", "combo"} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_plugin_contract(name):
    mod = harness.load_plugin(name)
    params = dict(getattr(mod, "SMOKE_PARAMS", {}))
    x, y = _data()
    outs = []
    for _ in range(2):
        torch.manual_seed(0)
        p = mod.build(params)
        p.fit(x["train"])
        outs.append(p.transform(x["val"]).detach().float().cpu())
    f1, f2 = outs
    assert f1.ndim == 2 and f1.shape[0] == x["val"].shape[0]
    assert 1 <= f1.shape[1] <= harness.MAX_DIM
    assert torch.isfinite(f1).all()
    assert torch.allclose(f1, f2, atol=1e-4), "aynı tohumla aynı çıktı beklenir"
    assert f1.std(dim=0).max() > 0, "özellikler sabit olmamalı"
    torch.manual_seed(0)
    res = harness.evaluate(mod.build(params), x, y, torch.device("cpu"))
    assert 0.0 <= res["test_acc"] <= 1.0 and res["dim"] == f1.shape[1]


def test_run_batch_synthetic(tmp_path):
    from experiments import run_batch
    rc = run_batch.main(["--jobs", str(ROOT / "experiments" / "jobs" / "smoke.json"),
                         "--out-dir", str(tmp_path), "--synthetic"])
    assert rc == 0
    assert len(list(tmp_path.glob("exp_*.json"))) == 3
    assert (tmp_path / "batch_smoke.json").exists()
