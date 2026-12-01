import pytest
import torch
from experiments.diffusion_hq import main, parse_args

def test_smoke():
    argv = ["--smoke", "--steps", "100", "--batch", "8", "--time-budget-min", "0.5"]
    args = parse_args(argv)
    assert args.smoke
    assert args.steps == 100
    assert args.batch == 8
    start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    if start_time:
        start_time.record()
    exit_code = main(argv)
    if start_time:
        end_time = torch.cuda.Event(enable_timing=True)
        end_time.record()
        torch.cuda.synchronize()
        elapsed_time = start_time.elapsed_time(end_time)
        assert elapsed_time < 120000  # 120 saniye
    else:
        import time
        start_cpu = time.time()
        exit_code = main(argv)
        end_cpu = time.time()
        assert (end_cpu - start_cpu) < 120  # 120 saniye
    assert exit_code == 0
