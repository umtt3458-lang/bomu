#!/usr/bin/env python3
"""CIFAR-10 anlama katmanı deneyi (eğitimsiz özellikler + kapalı biçimli ridge probe).

Üç özellik kümesi karşılaştırılır:
  math  : renk + Haar dalgacık + Sobel kenar (src/understand/features_math.py)
  patch : beyazlatılmış k-means yama sözlüğü (src/understand/patch_dict.py)
  both  : ikisinin birleşimi
Seçimlerin hepsi doğrulama (val) kümesiyle yapılır; test yalnız seçilen lambda ile raporlanır.
Cihazdan bağımsız: cuda varsa cuda, yoksa cpu.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.understand.common import Timer, get_device, load_cifar10, set_seed  # noqa: E402
from src.understand.features_math import extract_math_features  # noqa: E402
from src.understand.patch_dict import PatchDictionary  # noqa: E402
from src.understand.probe import Standardizer, select_and_score, signed_sqrt  # noqa: E402

LAMS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--k", type=int, default=400)
    ap.add_argument("--patch", type=int, default=6)
    ap.add_argument("--pool", type=int, default=3)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--n-patches", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--data-root", default="./data")
    return ap.parse_args(argv)


def score(feats, y, dev):
    """feats: {'train','val','test'} -> signed_sqrt, standardize (yalnız train'de fit), ridge probe."""
    f = {s: signed_sqrt(feats[s].to(dev)) for s in ("train", "val", "test")}
    sc = Standardizer().fit(f["train"])
    f = {s: sc.transform(v) for s, v in f.items()}
    res = select_and_score(f["train"], y["train"], f["val"], y["val"], f["test"], y["test"], LAMS)
    return {"best_lam": float(res["best_lam"]),
            "val_acc": float(res["val_acc"]),
            "test_acc": float(res["test_acc"]),
            "val_acc_by_lam": {str(k): float(v) for k, v in res["val_acc_by_lam"].items()}}


def main(argv=None):
    a = parse_args(argv)
    set_seed(a.seed)
    dev = get_device()
    data = load_cifar10(a.data_root, a.n_train, a.n_val, a.n_test, seed=a.seed, synthetic=a.synthetic)
    x = {"train": data["x_train"], "val": data["x_val"], "test": data["x_test"]}
    y = {"train": data["y_train"], "val": data["y_val"], "test": data["y_test"]}
    n_all = sum(v.shape[0] for v in x.values())
    times, feats = {}, {"math": {}, "patch": {}}

    with Timer() as t:
        for s in x:
            feats["math"][s] = extract_math_features(x[s])
    times["math_extract_s"] = t.seconds
    times["math_ms_per_img"] = 1000 * t.seconds / n_all

    pd = PatchDictionary(k=a.k, patch=a.patch, stride=a.stride, pool=a.pool,
                         n_patches=a.n_patches, seed=a.seed)
    with Timer() as t:
        pd.fit(x["train"])
    times["patch_fit_s"] = t.seconds
    with Timer() as t:
        for s in x:
            feats["patch"][s] = pd.transform(x[s]).cpu()
    times["patch_extract_s"] = t.seconds
    times["patch_ms_per_img"] = 1000 * t.seconds / n_all

    sets = {
        "math": feats["math"],
        "patch": feats["patch"],
        "both": {s: torch.cat([feats["math"][s].cpu(), feats["patch"][s]], dim=1) for s in x},
    }
    results = {}
    for name, fs in sets.items():
        with Timer() as t:
            results[name] = score(fs, y, dev)
        results[name]["dim"] = int(fs["train"].shape[1])
        results[name]["probe_s"] = t.seconds

    out = {"args": vars(a), "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "times": times, "results": results}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"understand_{a.tag}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"cihaz: {out['device']} | n_train={a.n_train} n_val={a.n_val} n_test={a.n_test} k={a.k}")
    print(f"{'küme':<7}{'boyut':>7}{'val':>9}{'test':>9}{'lambda':>9}")
    for name, r in results.items():
        print(f"{name:<7}{r['dim']:>7}{r['val_acc']:>9.4f}{r['test_acc']:>9.4f}{r['best_lam']:>9g}")
    print("süre: math %.1f ms/img, patch %.1f ms/img (fit %.1f s)" %
          (times["math_ms_per_img"], times["patch_ms_per_img"], times["patch_fit_s"]))
    print("yazıldı:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
