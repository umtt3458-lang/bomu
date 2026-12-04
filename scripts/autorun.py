#!/usr/bin/env python3
"""Otomatik devam: deney birikimi (backlog) kuyruğu azar azar doldurur, zaman aşımına düşen ama biten işleri toplatır.

kaggle/BACKLOG.json: {"items": [{"id": "bl001", "args": [...], "minutes": 20, "added": false}, ...]}
  backlog-init : parametre ızgarasından birikimi üretir (yalnız dosya yoksa).
  tick         : bekleyen iş sayısı < --min-pending ise sıradaki --add kadar deneyi RUN_BL_<id>.json olarak üretip kuyruğa ekler;
                 'timeout' ile kapanmış, çıktısı henüz toplanmamış koşuları --collect-out dosyasına "slug hesap" satırlarıyla yazar.
Yalnızca sabit şablon (RUN_VIDEO_V3) ve ızgara bayrakları kullanılır; kod yazılmaz, risk düşüktür.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobqueue  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BACKLOG = ROOT / "kaggle" / "BACKLOG.json"
TEMPLATE = "RUN_VIDEO_V3.json"
DEFAULTS = {"bg": "black", "base": 48, "lr": 4e-4, "image_frac": 0.0, "frames": 8, "size": 32, "cfg": 2.0, "steps": 20}
GRID = {"bg": ["black", "smooth"], "base": [24, 32, 48, 64], "lr": [2e-4, 4e-4, 8e-4], "image_frac": [0.0, 0.2, 0.4],
        "frames": [8, 12, 16], "cfg": [1.0, 2.0, 3.0, 5.0], "steps": [10, 20, 40]}


def build_items(limit=150):
    """Izgara noktaları; varsayılandan en az sapan (en bilgilendirici) önce gelir."""
    keys = list(GRID)
    pts = []
    for combo in itertools.product(*(GRID[k] for k in keys)):
        p = dict(zip(keys, combo))
        dev = sum(p[k] != DEFAULTS[k] for k in keys)
        if dev <= 3:
            pts.append((dev, p))
    pts.sort(key=lambda t: (t[0], json.dumps(t[1], sort_keys=True)))
    items = []
    for i, (_, p) in enumerate(pts[:limit]):
        minutes = 20 + (8 if p["frames"] > 8 else 0) + (6 if p["base"] > 48 else 0)
        args = ["--attn", "none", "--tconv", "--bg", p["bg"], "--base", str(p["base"]), "--lr", str(p["lr"]),
                "--image-frac", str(p["image_frac"]), "--frames", str(p["frames"]), "--cfg", str(p["cfg"]),
                "--sample-steps", str(p["steps"]), "--evals", "3"]
        items.append({"id": f"bl{i + 1:03d}", "args": args, "minutes": minutes, "added": False})
    return items


def materialize(item, root=ROOT):
    r = json.loads((root / "kaggle" / TEMPLATE).read_text(encoding="utf-8"))
    r["args"] = ["--out", f"/kaggle/working/results/video_{item['id']}", "--train-min", str(item["minutes"]), *item["args"]]
    r["timeout_minutes"] = item["minutes"] + 30
    r["slug"] = f"agent-video-{item['id']}"
    r["note"] = f"birikim {item['id']}: {' '.join(item['args'])}"
    name = f"RUN_BL_{item['id'].upper()}.json"
    (root / "kaggle" / name).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return name


def uncollected(q, root=ROOT):
    """Zaman aşımıyla kapanmış ve çıktısı results/ altında toplanmamış koşular: [(slug, hesap)]."""
    out = []
    for it in q["items"]:
        if it["status"] != "failed" or it.get("note") != "timeout" or it.get("collected"):
            continue
        slug = json.loads((root / "kaggle" / it["request"]).read_text(encoding="utf-8")).get("slug")
        if slug and not list((root / "results").glob(f"*collect-{slug}")):
            out.append((slug, it.get("account", 1)))
    return out


def tick(q, backlog, min_pending=4, add=6, root=ROOT):
    """(eklenen istek adları, toplanacaklar). q ve backlog yerinde güncellenir."""
    pending = sum(1 for i in q["items"] if i["status"] == "pending")
    added = []
    if pending < min_pending:
        for it in backlog["items"]:
            if len(added) >= add:
                break
            if not it["added"]:
                name = materialize(it, root)
                jobqueue.add(q, name)
                it["added"] = True
                added.append(name)
    return added, uncollected(q, root)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["backlog-init", "tick"])
    ap.add_argument("--min-pending", type=int, default=4)
    ap.add_argument("--add", type=int, default=6)
    ap.add_argument("--collect-out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "backlog-init":
        if BACKLOG.exists():
            print("birikim zaten var")
            return 0
        BACKLOG.write_text(json.dumps({"items": build_items()}, indent=1), encoding="utf-8")
        print(f"birikim üretildi: {len(build_items())} deney")
        return 0
    q = jobqueue.load()
    backlog = json.loads(BACKLOG.read_text(encoding="utf-8"))
    added, coll = tick(q, backlog, a.min_pending, a.add)
    jobqueue.save(q)
    BACKLOG.write_text(json.dumps(backlog, indent=1), encoding="utf-8")
    if a.collect_out:
        Path(a.collect_out).write_text("".join(f"{s} {acc}\n" for s, acc in coll), encoding="utf-8")
    left = sum(1 for i in backlog["items"] if not i["added"])
    print(f"eklenen: {added}; toplanacak: {coll}; birikimde kalan: {left}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
