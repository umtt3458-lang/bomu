import pytest
import torch
from experiments.diffusion_compose import main

def test_smoke():
    # --smoke modunda küçük veriyle hızlı test
    argv = ["--smoke", "--time-budget-min", "0.5", "--out", "test_out"]
    assert main(argv) == 0


if __name__ == "__main__":
    pytest.main(["-v", "--durations=0", __file__])
