#!/usr/bin/env python3
"""Tek Kaggle işinde birkaç FastConvNet ayarını sırayla koşturur (gece taraması). Çıktı: <out>/sweep.json."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import fast_convnet  # noqa: E402

CONFIGS = [
    {"name": "dict_e80_w1.0", "epochs": 80, "width": 1.0},
    {"name": "dict_e80_w1.5", "epochs": 80, "width": 1.5},
    {"name": "dict_e120_w1.0", "epochs": 120, "width": 1.0},
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_convnet_sweep")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--budget-min", type=float, default=38.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results, t0 = [], time.time()
    for cfg in (CONFIGS[:1] if a.smoke else CONFIGS):
        if (time.time() - t0) / 60 > a.budget_min:
            results.append({"name": cfg["name"], "skipped": "bütçe doldu"})
            continue
        sub = out / cfg["name"]
        args = ["--init", "dict", "--epochs", str(cfg["epochs"]), "--width", str(cfg["width"]),
                "--n-train", str(a.n_train), "--out", str(sub), "--data-root", a.data_root]
        if a.smoke:
            args.append("--smoke")
        try:
            fast_convnet.main(args)
            m = json.loads((sub / "metrics.json").read_text())
            results.append({**cfg, **m})
        except Exception as exc:  # noqa: BLE001
            results.append({**cfg, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        (out / "sweep.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
