import json

import numpy as np
import pytest
import torch

from experiments.video_toy import main
from src.video.model import VideoCFG, VideoUNet
from src.video.synth import N_DIRS, load_photos, make_clips, motion_metrics


@pytest.mark.parametrize("bg", ["black", "smooth"])
def test_synthetic_clips_are_consistent(bg):
    g = torch.Generator().manual_seed(0)
    clips, d, path = make_clips(64, 8, 32, g, bg=bg)
    assert clips.shape == (64, 8, 3, 32, 32) and -1.0 <= clips.min() and clips.max() <= 1.0
    assert d.min() >= 0 and d.max() < N_DIRS
    assert path.min() >= 0 and path.max() <= 31                       # disk içeride kalır
    m = motion_metrics(clips, d)
    assert m["direction_acc"] > 0.95 and m["visible_frac"] > 0.95 and m["jerk"] < 0.5   # gerçek klipler: ölçüt doğru
    if bg == "smooth":                                                # arka plan kare boyunca sabit
        far = (clips[:, 0] - clips[:, -1]).abs().mean()
        assert far < 0.1


def test_metrics_catch_wrong_direction_and_flicker():
    clips, d, _ = make_clips(64, 8, 32, torch.Generator().manual_seed(1))
    assert motion_metrics(clips, (d + 4) % N_DIRS)["direction_acc"] < 0.1
    shuffled = clips[:, torch.randperm(8)]                            # kareler karışık: hareket akıcı değil
    assert motion_metrics(shuffled, d)["jerk"] > 5 * motion_metrics(clips, d)["jerk"]


def test_photo_backgrounds(tmp_path):
    arr = (np.random.rand(1200, 64, 64, 3) * 255).astype(np.uint8)
    np.save(tmp_path / "pd12m_1200.npy", arr)
    train, held = load_photos([str(tmp_path)], 32, "cpu")
    assert train.shape == (200, 3, 32, 32) and held.shape == (1000, 3, 32, 32)
    clips, d, _ = make_clips(16, 8, 32, torch.Generator().manual_seed(0), bg_images=train)
    assert clips.shape == (16, 8, 3, 32, 32)
    with pytest.raises(SystemExit):
        load_photos([str(tmp_path / "yok")], 32, "cpu")


@pytest.mark.parametrize("attn,tconv", [("mid", False), ("all", False), ("all", True), ("none", True)])
def test_video_unet_temporal_mixing(attn, tconv):
    torch.manual_seed(0)
    net = VideoUNet(base=16, attn=attn, tconv=tconv).eval()
    x = torch.randn(2, 4, 3, 16, 16)
    t, c = torch.rand(2), torch.tensor([1, 2])
    y = net(x, t, c)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, 0] += 1.0
    assert (net(x2, t, c)[:, 3] - y[:, 3]).abs().max() < 1e-6        # sıfır başlatma: başta kareler bağımsız
    for stage in net.temporal:
        if stage.attn is not None:
            torch.nn.init.normal_(stage.attn.proj.weight, std=0.5)
        if stage.tconv is not None:
            torch.nn.init.normal_(stage.tconv.conv.weight, std=0.1)
    y = net(x, t, c)
    assert (net(x2, t, c)[:, 3] - y[:, 3]).abs().max() > 1e-4        # zamansal bağ var: kare 0 kare 3'ü etkiler
    net.train()
    net(x, t, c).sum().backward()
    assert all(p.grad is not None for p in net.temporal.parameters())
    assert len(net.temporal) >= (1 if attn == "mid" else 4)
    assert VideoCFG(net.eval(), 2.0)(x, t, c).shape == x.shape


def test_single_frame_clips_work():                                    # görüntü ön eğitimi T=1 kullanır
    net = VideoUNet(base=16, attn="all", tconv=True).eval()
    assert net(torch.randn(3, 1, 3, 16, 16), torch.rand(3), torch.full((3,), 10)).shape == (3, 1, 3, 16, 16)


@pytest.mark.parametrize("extra", [[], ["--attn", "all", "--tconv", "--bg", "photo", "--image-frac", "0.5"]])
def test_smoke(tmp_path, extra):
    assert main(["--smoke", "--out", str(tmp_path), *extra]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["curve"]) == 2 and "direction_acc" in m["summary"] and m["real_clips"]["direction_acc"] > 0.9
    assert (tmp_path / "strips_eval2.png").is_file() and (tmp_path / "samples_eval1.gif").is_file()
    if extra:
        assert m["curve"][0]["image_phase"] is True and m["curve"][1]["image_phase"] is False


def test_load_body_copies_image_weights_and_keeps_temporal_zero():
    from src.video.model import load_body
    torch.manual_seed(0)
    a = VideoUNet(base=16, attn="none", tconv=True)
    b = VideoUNet(base=16, attn="none", tconv=True)
    n, tot = load_body(b, a.state_dict())                      # video ckpt (spatial. önekli)
    assert n == tot and all(torch.equal(p, q) for p, q in zip(a.spatial.parameters(), b.spatial.parameters()))
    c = VideoUNet(base=16, attn="none", tconv=True)
    assert load_body(c, a.spatial.state_dict())[0] == tot       # düz TinyUNet durum sözlüğü
    x, t, k = torch.randn(1, 3, 3, 16, 16), torch.rand(1), torch.tensor([1])
    assert (b.eval()(x, t, k) - a.eval()(x, t, k)).abs().max() < 1e-6   # zamansal katman sıfır: çıktı aynı
    d = VideoUNet(base=24, attn="none", tconv=True)
    assert load_body(d, a.state_dict())[0] < 0.1 * tot         # boyut uyuşmazsa neredeyse hiçbiri yüklenmez (video_toy %90 altını reddeder)


def test_init_from_and_freeze_body(tmp_path):
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    assert main(["--smoke", "--attn", "none", "--tconv", "--image-frac", "1.0", "--out", str(a_dir)]) == 0
    ck = a_dir / "ckpt_ema_fp16.pt"
    assert ck.is_file()
    assert main(["--smoke", "--attn", "none", "--tconv", "--init-from", str(ck), "--freeze-body", "0.5",
                 "--out", str(b_dir)]) == 0
    m = json.loads((b_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m["init"]["loaded"] == m["init"]["total"] > 0


def test_real_clips_loader_and_stats(tmp_path):
    from src.video.synth import load_real_clips, temporal_stats
    arr = (np.random.rand(30, 6, 16, 16, 3) * 255).astype(np.uint8)
    np.save(tmp_path / "pexels_30.npy", arr)
    train, held = load_real_clips(str(tmp_path), 4, 16, "cpu")
    assert train.dtype == torch.uint8 and train.shape[1:] == (4, 3, 16, 16) and len(train) + len(held) == 30
    assert -1.0 <= held.min() and held.max() <= 1.0
    s = temporal_stats(held)
    assert s["mean_change"] > 0 and s["flicker"] > 0
    still = torch.zeros(2, 5, 3, 8, 8)
    assert temporal_stats(still)["mean_change"] == 0
    with pytest.raises(SystemExit):
        load_real_clips(str(tmp_path), 4, 32, "cpu")                 # boyut uyuşmuyor
    with pytest.raises(SystemExit):
        load_real_clips(str(tmp_path / "yok"), 4, 16, "cpu")


def test_smoke_real_clips(tmp_path):
    arr = (np.random.rand(40, 4, 16, 16, 3) * 255).astype(np.uint8)
    np.save(tmp_path / "pexels_40.npy", arr)
    out = tmp_path / "o"
    assert main(["--smoke", "--attn", "none", "--tconv", "--real-dir", str(tmp_path), "--out", str(out)]) == 0
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "flicker" in m["summary"] and "mean_change" in m["real_clips"]
