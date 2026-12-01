#!/usr/bin/env python3
"""Gizli anahtar taraması ve Kaggle kullanıcı adı temizliği. Bulunan değeri ASLA yazdırmaz.

  secret_scan.py scan [yol ...]     anahtar deseni bulursa çıkış kodu 1 (dosya:satır ve desen adı yazar)
  secret_scan.py scrub <klasör>     KAGGLE_USERNAME değerini 'kaggle-user' ile değiştirir
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = {
    "kaggle-token": r"KGAT_[A-Za-z0-9]{10,}",
    "groq-key": r"gsk_[A-Za-z0-9]{20,}",
    "github-token": r"(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "kaggle-json": r'"key"\s*:\s*"[0-9a-f]{32}"',
}
TEXT = {".py", ".json", ".md", ".txt", ".log", ".yml", ".yaml", ".csv", ".html", ""}
MAX_BYTES = 5 * 1024 * 1024


def files(paths):
    for p in paths:
        p = Path(p)
        if p.is_file():
            yield p
        elif p.is_dir():
            yield from (f for f in p.rglob("*") if f.is_file() and ".git" not in f.parts)


def scan(paths):
    hits = []
    for f in files(paths):
        if f.suffix.lower() not in TEXT or f.stat().st_size > MAX_BYTES:
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for name, pat in PATTERNS.items():
                if re.search(pat, line):
                    hits.append((str(f), n, name))
    return hits


def scrub(folder, username):
    if not username or len(username) < 3:
        return 0
    changed = 0
    for f in files([folder]):
        if f.suffix.lower() not in TEXT or f.stat().st_size > MAX_BYTES:
            continue
        text = f.read_text(encoding="utf-8", errors="ignore")
        if username in text:
            f.write_text(text.replace(username, "kaggle-user"), encoding="utf-8")
            changed += 1
    return changed


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] not in ("scan", "scrub"):
        print(__doc__)
        return 2
    if argv[0] == "scrub":
        n = scrub(argv[1] if len(argv) > 1 else "results", os.environ.get("KAGGLE_USERNAME", ""))
        print(f"{n} dosyada kullanıcı adı temizlendi")
        return 0
    paths = argv[1:]
    if not paths:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
        paths = [ROOT / p for p in out]
    hits = scan(paths)
    for f, n, name in hits:
        print(f"{f}:{n}: {name}")
    print("TEMİZ" if not hits else f"{len(hits)} olası sır bulundu")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
