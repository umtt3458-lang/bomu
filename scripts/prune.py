#!/usr/bin/env python3
"""results/ şişmesini azaltır: en yeni N koşu dışındakilerin checkpoint ve büyük dosyalarını siler.

Varsayılan kuru çalışmadır; --apply ile siler. Git geçmişi küçülmez (geçmişi yeniden yazmıyoruz),
yalnız çalışma ağacı ve sonraki klonlar hafifler.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEAVY = (".pt", ".pth", ".ckpt", ".npy", ".npz")


def candidates(results, keep, big_mb):
    runs = sorted(d for d in Path(results).iterdir() if d.is_dir() and d.name[:2] == "20")
    out = []
    for d in runs[:-keep] if keep else runs:
        for f in d.rglob("*"):
            if f.is_file() and (f.suffix in HEAVY or f.stat().st_size > big_mb * 1024 * 1024):
                out.append(f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--big-mb", type=float, default=5.0)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    files = candidates(a.results, a.keep, a.big_mb)
    total = sum(f.stat().st_size for f in files) / 1e6
    for f in files:
        print(("sil " if a.apply else "silinecek ") + str(f.relative_to(a.results)))
        if a.apply:
            f.unlink()
    print(f"{len(files)} dosya, {total:.1f} MB " + ("silindi" if a.apply else "(kuru çalışma)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
