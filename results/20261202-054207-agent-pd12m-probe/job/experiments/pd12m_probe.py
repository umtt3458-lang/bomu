#!/usr/bin/env python3
"""PD12M (kamu malı / CC0, Hugging Face + S3) deneme çekimi: hız, hata oranı, içerik özeti, örnek ızgara.

Metadata parquet dosyaları Hugging Face'ten (genel veri, token yok), görüntüler S3'ten çekilir; her görüntü hemen
64x64 merkez kırpımına küçültülüp bellekte tutulur. Diske yalnızca küçültülmüş dizi (pd12m_<n>.npy) yazılır.
"""
import argparse
import io
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HF = "https://huggingface.co/datasets/Spawning/PD12M/resolve/main/metadata/pd12m.{:03d}.parquet"
KEYWORDS = {"uçak": r"airplane|aircraft|plane|jet", "araba": r"\bcars?\b|automobile", "kuş": r"\bbirds?\b",
            "kedi": r"\bcats?\b", "geyik": r"\bdeer\b", "köpek": r"\bdogs?\b", "at": r"\bhorses?\b",
            "gemi": r"\bships?\b|\bboats?\b", "kamyon": r"\btrucks?\b", "kurbağa": r"\bfrogs?\b",
            "insan": r"\bpeople\b|\bman\b|\bwoman\b|\bportrait\b", "manzara": r"landscape|mountain|sea|lake|river"}


def to_square(data, size=64):
    """Bayt -> size x size x 3 uint8 (merkez kırpım, JPEG için hızlı küçük çözme); bozuksa None."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (size * 4, size * 4))
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return None


def keyword_stats(captions):
    low = [c.lower() for c in captions]
    return {k: round(sum(bool(re.search(p, c)) for c in low) / max(1, len(low)), 4) for k, p in KEYWORDS.items()}


def fetch(session, url, size):
    try:
        r = session.get(url, timeout=25)
        if r.status_code != 200:
            return None, f"http{r.status_code}", 0
        arr = to_square(r.content, size)
        return arr, ("" if arr is not None else "decode"), len(r.content)
    except Exception as exc:  # noqa: BLE001
        return None, type(exc).__name__, 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--shards", default="0,31,62,93")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--min-side", type=int, default=256)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", default="out_pd12m")
    ap.add_argument("--max-minutes", type=float, default=30.0)
    a = ap.parse_args(argv)
    import pandas as pd
    import requests
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shards = [int(s) for s in a.shards.split(",")]
    frames = []
    for sh in shards:
        r = requests.get(HF.format(sh), timeout=120)
        r.raise_for_status()
        df = pd.read_parquet(io.BytesIO(r.content), columns=["url", "caption", "width", "height", "mime_type", "source"])
        df = df[df.mime_type.isin(["image/jpeg", "image/png"]) & (df.width >= a.min_side) & (df.height >= a.min_side)]
        frames.append(df.sample(min(len(df), a.n // len(shards)), random_state=sh))
        print(f"shard {sh}: {len(df)} uygun satır", flush=True)
    meta = pd.concat(frames).reset_index(drop=True)
    t_meta = time.time() - t0
    sess = requests.Session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=a.threads, pool_maxsize=a.threads))
    imgs, errs, nbytes, done = [None] * len(meta), Counter(), 0, 0
    t1 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (arr, err, nb) in enumerate(ex.map(lambda u: fetch(sess, u, a.size), meta.url)):
            imgs[i], nbytes, done = arr, nbytes + nb, done + 1
            if err:
                errs[err] += 1
            if done % 2000 == 0:
                print(f"{done}/{len(meta)} {done / (time.time() - t1):.1f} görüntü/sn", flush=True)
            if (time.time() - t0) / 60 > a.max_minutes:
                print("süre sınırı, duruluyor", flush=True)
                break
    ok = [i for i, x in enumerate(imgs) if x is not None]
    arr = np.stack([imgs[i] for i in ok]) if ok else np.zeros((0, a.size, a.size, 3), np.uint8)
    np.save(out / f"pd12m_{len(arr)}.npy", arr)
    dt = time.time() - t1
    m = {"requested": len(meta), "attempted": done, "ok": len(ok), "fail_rate": round(1 - len(ok) / max(1, done), 4),
         "errors": dict(errs), "seconds_meta": round(t_meta, 1), "seconds_fetch": round(dt, 1),
         "images_per_sec": round(done / max(dt, 1e-9), 1), "mb_downloaded": round(nbytes / 1e6, 1),
         "sources": dict(Counter(meta.source.iloc[ok]).most_common(12)),
         "caption_keywords": keyword_stats(meta.caption.iloc[ok]),
         "mean_pixel": round(float(arr.mean()) if len(arr) else 0, 2)}
    if len(arr) >= 64:
        from PIL import Image
        g = arr[:64].reshape(8, 8, a.size, a.size, 3).transpose(0, 2, 1, 3, 4).reshape(8 * a.size, 8 * a.size, 3)
        Image.fromarray(g).resize((g.shape[1] * 2, g.shape[0] * 2), Image.NEAREST).save(out / "grid_first64.png")
        pick = np.random.default_rng(0).choice(len(arr), 64, replace=False)
        g = arr[pick].reshape(8, 8, a.size, a.size, 3).transpose(0, 2, 1, 3, 4).reshape(8 * a.size, 8 * a.size, 3)
        Image.fromarray(g).resize((g.shape[1] * 2, g.shape[0] * 2), Image.NEAREST).save(out / "grid_random64.png")
    (out / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(m, indent=1, ensure_ascii=False))
    return 0 if len(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
