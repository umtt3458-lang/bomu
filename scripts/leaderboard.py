#!/usr/bin/env python3
"""results/ altındaki exp_*.json dosyalarından sıralı tablo üretir (results/LEADERBOARD.md).

Sıralama doğrulama (val) doğruluğuna göredir; test yalnız bilgi içindir. Sentetik koşular dahil edilmez.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def collect(results_dir):
    rows = []
    for p in sorted(Path(results_dir).rglob("exp_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("synthetic") or "val_acc" not in d:
            continue
        d["_path"] = str(p.relative_to(results_dir))
        rows.append(d)
    rows.sort(key=lambda d: d["val_acc"], reverse=True)
    return rows


def render(rows):
    lines = ["# Liderlik tablosu (CIFAR-10 linear probe)", "",
             "| # | eklenti | parametreler | eğitim n | boyut | val | test | ms/img | cihaz |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, d in enumerate(rows, 1):
        prm = json.dumps(d.get("params", {}), ensure_ascii=False, separators=(",", ":"))[:60]
        lines.append(f"| {i} | {d['plugin']} | `{prm}` | {d.get('n_train','?')} | {d.get('dim','?')} | "
                     f"{d['val_acc']:.4f} | {d['test_acc']:.4f} | {d.get('times',{}).get('ms_per_img',0):.2f} | "
                     f"{d.get('device','?')} |")
    if not rows:
        lines.append("| - | henüz gerçek koşu yok | | | | | | | |")
    return "\n".join(lines) + "\n"


def main():
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    rows = collect(res)
    (res / "LEADERBOARD.md").write_text(render(rows), encoding="utf-8")
    print(f"{len(rows)} koşu -> results/LEADERBOARD.md")


if __name__ == "__main__":
    main()
