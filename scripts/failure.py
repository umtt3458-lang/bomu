#!/usr/bin/env python3
"""Bir Kaggle koşusunun sonucunu sınıflandırır: ok | code_error | quota | timeout | push_failed | other.

Yalnız code_error Groq düzelticiye gider; kota ve zaman aşımı kod değiştirmekle düzelmez.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_fix import FRAME, extract_traceback  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
QUOTA = ("quota", "maximum weekly", "gpu hours", "too many requests", "429")


def classify(last, log=""):
    last = last or {}
    if last.get("status") == "complete":
        return "ok"
    tb = extract_traceback(log)
    if tb and FRAME.search(tb):
        return "code_error"
    text = (str(last.get("note", "")) + "\n" + log[-6000:]).lower()
    if any(k in text for k in QUOTA):
        return "quota"
    if last.get("status") == "timeout":
        return "timeout"
    if last.get("status") == "push_failed":
        return "push_failed"
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--last", default=str(ROOT / "results" / "last_run.json"))
    a = ap.parse_args(argv)
    p = Path(a.last)
    last = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    log = ""
    logs = sorted((ROOT / last.get("output_dir", "yok")).rglob("run.log")) if last.get("output_dir") else []
    if logs:
        log = logs[0].read_text(encoding="utf-8", errors="replace")
    label = classify(last, log)
    print(label)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"label={label}\nrun_id={last.get('run_id', '')}\n")
            f.write(f"minutes={last.get('duration_min', 0) if last.get('gpu') else 0}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
