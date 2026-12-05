import io
import tarfile

import numpy as np
import pytest

from experiments import videoufo_probe as p

cv2 = pytest.importorskip("cv2")


def avi_bytes(tmp_path, i, n=40):
    path = tmp_path / f"v{i}.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    for k in range(n):
        fr = np.zeros((64, 96, 3), np.uint8)
        fr[:, k:k + 8] = 255
        vw.write(fr)
    vw.release()
    return path.read_bytes()


def test_stream_clips_from_tar(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i, n in enumerate([40, 5, 40]):                      # ikinci video çok kısa -> çözülemez
            data = avi_bytes(tmp_path, i, n)
            ti = tarfile.TarInfo(f"clips/c{i}.avi")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        note = tarfile.TarInfo("readme.txt")
        note.size = 2
        tf.addfile(note, io.BytesIO(b"hi"))
    buf.seek(0)
    res = list(p.stream_clips(buf, frames=8, stride=2, size=32, workers=2))
    assert [r[0] for r in res] == ["clips/c0.avi", "clips/c1.avi", "clips/c2.avi"]
    assert res[0][1].shape == (8, 32, 32, 3) and res[1][1] is None and res[2][1] is not None
    assert all(r[2] > 0 for r in res)


def test_max_clips_stops_early(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i in range(5):
            data = avi_bytes(tmp_path, i)
            ti = tarfile.TarInfo(f"c{i}.avi")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    buf.seek(0)
    assert len(list(p.stream_clips(buf, 8, 2, 32, 2, max_clips=2))) == 2
