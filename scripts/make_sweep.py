#!/usr/bin/env python3
"""Parametre taraması: temel isteği ızgaradaki her kombinasyon için çoğaltır ve kuyruğa ekler.

kaggle/SWEEP_<ad>.json:
  {"base": "RUN_LATENT_LABEL.json", "name": "cfg",
   "grid": {"--cfg": [2.0, 3.5], "--conf": [0.4, 0.5]},
   "goal": {"metric": "fd_r9", "max": 45}}          (goal isteğe bağlı)
Çıktı: kaggle/RUN_<AD>_<i>.json + kuyruğa 'pending'. Tarama en fazla 12 koşu üretir.
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobqueue  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_RUNS = 12


def set_arg(args, flag, value):
    args = list(args)
    if flag in args:
        args[args.index(flag) + 1] = str(value)
    else:
        args += [flag, str(value)]
    return args


def expand(spec, root=ROOT):
    base = json.loads((Path(root) / "kaggle" / spec["base"]).read_text(encoding="utf-8"))
    name = re.sub(r"[^a-z0-9]+", "-", spec["name"].lower()).strip("-")
    flags = list(spec["grid"])
    combos = list(itertools.product(*[spec["grid"][f] for f in flags]))
    if not 0 < len(combos) <= MAX_RUNS:
        raise SystemExit(f"tarama {len(combos)} koşu üretiyor; sınır {MAX_RUNS}")
    out = []
    for i, combo in enumerate(combos):
        req = json.loads(json.dumps(base))
        for f, v in zip(flags, combo):
            req["args"] = set_arg(req["args"], f, v)
        req["slug"] = f"agent-sw-{name}-{i}"
        req["note"] = f"tarama {name}: " + ", ".join(f"{f}={v}" for f, v in zip(flags, combo))
        out.append((f"RUN_SW_{name.upper().replace('-', '_')}_{i}.json", req))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sweep")
    ap.add_argument("--no-queue", action="store_true")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.sweep).read_text(encoding="utf-8"))
    q = jobqueue.load()
    for fname, req in expand(spec):
        (ROOT / "kaggle" / fname).write_text(json.dumps(req, indent=1) + "\n", encoding="utf-8")
        if not a.no_queue:
            jobqueue.add(q, fname, spec.get("goal"))
        print(fname, req["note"])
    jobqueue.save(q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
