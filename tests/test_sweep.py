import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from sweep import MAX_DIM, est_dim  # noqa: E402

BASE = {"k": 1200, "pool": 2}


def test_pool_grows_dim_quadratically():
    assert est_dim(9600, BASE, {"k": 1200, "pool": 3}) == 21600 > MAX_DIM


def test_k_grows_dim_linearly():
    assert est_dim(9600, BASE, {"k": 1500, "pool": 2}) == 12000 <= MAX_DIM


def test_unknown_dim_is_not_blocked():
    assert est_dim(0, BASE, BASE) == 0
