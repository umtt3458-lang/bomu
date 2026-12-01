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

SETS = {
    "base": [
        {"name": "dict_e80_w1.0", "args": ["--epochs", "80", "--width", "1.0"]},
        {"name": "dict_e80_w1.5", "args": ["--epochs", "80", "--width", "1.5"]},
        {"name": "dict_e120_w1.0", "args": ["--epochs", "120", "--width", "1.0"]},
    ],
    # %93 hedefi: örnek başına artırma + cutout + EMA + çevirme oylaması + kalıntı bloklar
    "improve": [
        {"name": "r9_e30", "args": ["--arch", "resnet9", "--aug", "strong", "--ema", "0.999", "--tta", "--lr", "0.2", "--epochs", "30"]},
        {"name": "fast_w1.5_strong_e80", "args": ["--arch", "fast", "--width", "1.5", "--aug", "strong", "--ema", "0.999", "--tta", "--epochs", "80"]},
        {"name": "r9_e50", "args": ["--arch", "resnet9", "--aug", "strong", "--ema", "0.999", "--tta", "--lr", "0.2", "--epochs", "50"]},
    ],
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_convnet_sweep")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--n-train", type=int, default=45000)
    ap.add_argument("--budget-min", type=float, default=38.0)
    ap.add_argument("--set", default="base", choices=sorted(SETS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results, t0 = [], time.time()
    for cfg in (SETS[a.set][:1] if a.smoke else SETS[a.set]):
        if (time.time() - t0) / 60 > a.budget_min:
            results.append({"name": cfg["name"], "skipped": "bütçe doldu"})
            continue
        sub = out / cfg["name"]
        args = ["--init", "dict"] + cfg["args"] + ["--n-train", str(a.n_train), "--out", str(sub), "--data-root", a.data_root]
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
