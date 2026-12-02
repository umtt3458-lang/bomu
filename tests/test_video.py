import json

import torch

from experiments.video_toy import main
from src.video.model import VideoCFG, VideoUNet
from src.video.synth import N_DIRS, make_clips, motion_metrics


def test_synthetic_clips_are_consistent():
    g = torch.Generator().manual_seed(0)
    clips, d, path = make_clips(64, 8, 32, g)
    assert clips.shape == (64, 8, 3, 32, 32) and -1.0 <= clips.min() and clips.max() <= 1.0
    assert d.min() >= 0 and d.max() < N_DIRS
    assert path.min() >= 0 and path.max() <= 31                       # disk içeride kalır
    m = motion_metrics(clips, d)
    assert m["direction_acc"] > 0.95 and m["visible_frac"] > 0.99 and m["jerk"] < 0.2   # gerçek klipler: ölçüt doğru


def test_metrics_catch_wrong_direction():
    clips, d, _ = make_clips(64, 8, 32, torch.Generator().manual_seed(1))
    assert motion_metrics(clips, (d + 4) % N_DIRS)["direction_acc"] < 0.1


def test_video_unet_temporal_mixing():
    torch.manual_seed(0)
    net = VideoUNet(base=16).eval()
    x = torch.randn(2, 4, 3, 16, 16)
    t, c = torch.rand(2), torch.tensor([1, 2])
    y = net(x, t, c)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, 0] += 1.0
    assert (net(x2, t, c)[:, 3] - y[:, 3]).abs().max() < 1e-6        # sıfır başlatma: başta kareler bağımsız
    for blk in net.temporal:
        torch.nn.init.normal_(blk.proj.weight, std=0.5)
    y = net(x, t, c)
    assert (net(x2, t, c)[:, 3] - y[:, 3]).abs().max() > 1e-4        # zamansal bağ var: kare 0 kare 3'ü etkiler
    net.train()
    net(x, t, c).sum().backward()
    assert all(p.grad is not None for p in net.temporal.parameters())
    assert VideoCFG(net.eval(), 2.0)(x, t, c).shape == x.shape


def test_smoke(tmp_path):
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["curve"]) == 2 and "direction_acc" in m["summary"] and m["real_clips"]["direction_acc"] > 0.9
    assert (tmp_path / "strips_eval2.png").is_file() and (tmp_path / "samples_eval1.gif").is_file()
