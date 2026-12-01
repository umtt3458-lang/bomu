#!/usr/bin/env python3
"""results/ altındaki metrics.json dosyalarından rapor üretir (yalnız standart kütüphane, sayıları şablonla yazar).

  report.py all  [--run-id ID]   results/REPORT.md, docs/report.html ve (run-id verilirse) results/REPORT_last.md
  report.py last --run-id ID     o koşunun son metriklerini JSON olarak yazar (kuyruk hedef kontrolü için)
"""
import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["fd_r9", "fd_ruler", "class_acc_ruler", "class_acc_teacher", "sharpness_ratio"]
MEAN_KEYS = {"fd_r9": "fd_r9_mean", "fd_ruler": "fd_ruler_mean"}


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find_runs(results):
    out = []
    for d in sorted(p for p in Path(results).iterdir() if p.is_dir() and p.name[:2] == "20"):
        for mp in sorted(d.rglob("metrics.json")):
            data = read(mp)
            if isinstance(data, dict):
                out.append({"run_id": d.name, "name": d.name.split("-", 2)[-1], "path": mp, "data": data})
    return out


def series(data):
    """{etiket: [(x, fd_r9), ...]} - eğri (curve) ya da kol (arms) biçimlerinden."""
    groups = {}
    if isinstance(data.get("curve"), list):
        groups[""] = data["curve"]
    if isinstance(data.get("arms"), dict):
        groups.update({k: v for k, v in data["arms"].items() if isinstance(v, list)})
    out = {}
    for label, pts in groups.items():
        xy = [(p.get("train_minutes", i + 1), p["fd_r9"]) for i, p in enumerate(pts) if isinstance(p, dict) and "fd_r9" in p]
        if xy:
            out[label] = xy
    return out


def finals(data):
    """{etiket: {metrik: değer}} - son değerlendirme ya da özet."""
    out = {}
    for label, pts in series_full(data).items():
        out[label] = {k: pts[-1][k] for k in KEYS if k in pts[-1]}
    summ = data.get("summary")
    if isinstance(summ, dict):
        for label, v in summ.items():
            if isinstance(v, dict):
                row = {k: v[MEAN_KEYS.get(k, k)] for k in KEYS if MEAN_KEYS.get(k, k) in v}
                if row:
                    out.setdefault(label, row)
    return {k: v for k, v in out.items() if v}


def series_full(data):
    groups = {}
    if isinstance(data.get("curve"), list):
        groups[""] = data["curve"]
    if isinstance(data.get("arms"), dict):
        groups.update({k: v for k, v in data["arms"].items() if isinstance(v, list)})
    return {k: [p for p in v if isinstance(p, dict)] for k, v in groups.items() if v}


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")


def markdown(runs, title="BOMU sonuç raporu"):
    lines = [f"# {title}", "", "| koşu | kol | FD (R9) | FD (cetvel) | sınıf doğr. (cetvel) | keskinlik |", "|---|---|---|---|---|---|"]
    for r in runs:
        for label, row in finals(r["data"]).items():
            lines.append(f"| {r['name']} | {label or '-'} | {fmt(row.get('fd_r9'))} | {fmt(row.get('fd_ruler'))} | "
                         f"{fmt(row.get('class_acc_ruler'))} | {fmt(row.get('sharpness_ratio'))} |")
    lines += ["", "FD düşük = daha iyi. Rakamlar metrics.json dosyalarından olduğu gibi alınmıştır."]
    return "\n".join(lines) + "\n"


def svg_chart(sers, w=420, h=170):
    pts = [p for s in sers.values() for p in s]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    x1, y1 = (x1 if x1 > x0 else x0 + 1), (y1 if y1 > y0 else y0 + 1)
    sx, sy = (lambda x: 36 + (x - x0) / (x1 - x0) * (w - 52)), (lambda y: h - 24 - (y - y0) / (y1 - y0) * (h - 44))
    cols = ["var(--c1)", "var(--c2)", "var(--c3)"]
    body = [f'<text x="4" y="14" class="t">{y1:.1f}</text><text x="4" y="{h - 26}" class="t">{y0:.1f}</text>']
    for i, (label, s) in enumerate(sers.items()):
        pl = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s)
        body.append(f'<polyline points="{pl}" fill="none" stroke="{cols[i % 3]}" stroke-width="2"/>')
        body.append(f'<text x="{40 + 90 * i}" y="{h - 6}" class="t" fill="{cols[i % 3]}">{html.escape(label or "FD")}</text>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="FD eğrisi">{"".join(body)}</svg>'


def page(runs):
    cards = []
    for r in runs[::-1][:24]:
        ch = svg_chart(series(r["data"]))
        if ch:
            cards.append(f'<section><h2>{html.escape(r["name"])}</h2><p class="d">{html.escape(r["run_id"][:15])}</p>{ch}</section>')
    return ("<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>BOMU Rapor</title><style>:root{--bg:#fafafa;--fg:#1a1a1a;--card:#fff;--c1:#2563eb;--c2:#dc2626;--c3:#16a34a}"
            "@media(prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--card:#1c1c1c;--c1:#60a5fa;--c2:#f87171;--c3:#4ade80}}"
            "body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px system-ui}h1{font-size:20px}"
            "main{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))}"
            "section{background:var(--card);padding:12px;border-radius:10px}h2{font-size:15px;margin:0}.d,.t{font-size:11px;opacity:.7;fill:currentColor}"
            "svg{width:100%;height:auto}</style><h1>BOMU: FD eğrileri (düşük = iyi)</h1><main>" + "".join(cards) + "</main></html>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["all", "last"])
    ap.add_argument("--run-id", default="")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    runs = find_runs(root / "results")
    if a.cmd == "last":
        mine = [r for r in runs if r["run_id"] == a.run_id]
        f = finals(mine[-1]["data"]) if mine else {}
        best = min(f.values(), key=lambda r: r.get("fd_r9", 1e9)) if f else {}
        print(json.dumps(best))
        return 0
    (root / "results" / "REPORT.md").write_text(markdown(runs), encoding="utf-8")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "report.html").write_text(page(runs), encoding="utf-8")
    if a.run_id:
        mine = [r for r in runs if r["run_id"] == a.run_id]
        last = read(root / "results" / "last_run.json") or {}
        head = f"Koşu: `{a.run_id}`, durum: `{last.get('status', '?')}`, süre: {last.get('duration_min', '?')} dk\n\n"
        body = markdown(mine, "Son koşu") if mine else "Bu koşuda metrics.json yok (hata ya da erken durma).\n"
        (root / "results" / "REPORT_last.md").write_text(head + body, encoding="utf-8")
    print(f"{len(runs)} metrik dosyası raporlandı")
    return 0


if __name__ == "__main__":
    sys.exit(main())
