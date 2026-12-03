import numpy as np
import pytest

from experiments import pexels_probe as p

cv2 = pytest.importorskip("cv2")


def make_video(path, n=40, w=96, h=64):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for i in range(n):
        fr = np.zeros((h, w, 3), np.uint8)
        fr[:, i:i + 8] = 255
        vw.write(fr)
    vw.release()


def test_clip_from_file_shape_and_motion(tmp_path):
    v = tmp_path / "a.avi"
    make_video(v)
    c = p.clip_from_file(v, frames=8, stride=2, size=32)
    assert c.shape == (8, 32, 32, 3) and c.dtype == np.uint8
    assert c[0].mean() != c[-1].mean() or not np.array_equal(c[0], c[-1])
    assert p.clip_from_file(v, frames=64, stride=2, size=32) is None       # çok kısa
    (tmp_path / "bad.mp4").write_bytes(b"x" * 100)
    assert p.clip_from_file(tmp_path / "bad.mp4") is None


def test_pick_rows_filters():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"video": list("abcd"), "title": list("wxyz"), "duration": [3, 10, 20, 100],
                       "sfw": [True, True, False, True]})
    assert list(p.pick_rows(df, 10)["video"]) == ["b"]
