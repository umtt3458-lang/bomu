import io

import numpy as np
from PIL import Image

from experiments import pd12m_probe as p


def jpeg(w, h):
    buf = io.BytesIO()
    Image.fromarray((np.random.rand(h, w, 3) * 255).astype(np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def test_to_square_crops_and_resizes():
    out = p.to_square(jpeg(300, 200), 64)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert p.to_square(b"bozuk", 64) is None


def test_keyword_stats():
    s = p.keyword_stats(["A dog on a horse", "a portrait of a woman", "scatter"])
    assert s["köpek"] == round(1 / 3, 4) and s["at"] == round(1 / 3, 4) and s["insan"] == round(1 / 3, 4)
