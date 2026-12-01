#!/usr/bin/env python3
"""Otomatik parametre taraması (yapay zekâ yok): liderin parametrelerini tek tek değiştirip
henüz denenmemiş komşuları iş listesine koyar. RUN_REQUEST.json'u hazırlar."""
import ast
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from leaderboard import collect  # noqa: E402

GRID = {"alpha": [0.1, 0.25, 0.4, 0.5, 0.6, 0.8], "k": [500, 800, 1000, 1500, 2000], "pool": [2, 3],
        "patch": [5, 6, 7, 8], "n_patches": [50000, 100000, 200000]}
MAX_DIM = 12000     # 16000 boyutta probe GPU belleği taştı
MAX_JOBS = 6
BASE_EXTRA = ["experiments/harness.py", "src/understand/__init__.py", "src/understand/common.py",
              "src/understand/features_math.py", "src/understand/patch_dict.py", "src/understand/probe.py"]


def defaults(plugin):
    f = ROOT / "experiments" / "plugins" / f"{plugin}.py"
    try:
        for node in ast.parse(f.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_DEFAULTS" for t in node.targets):
                return dict(ast.literal_eval(node.value))
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_DEFAULTS" and node.value:
                return dict(ast.literal_eval(node.value))
    except (OSError, SyntaxError, ValueError):
        pass
    return {}


def est_dim(dim0, base, params):
    """Özellik boyutu k ile doğrusal, pool ile karesel büyür (liderin ölçülen boyutundan tahmin)."""
    k0, pool0 = base.get("k", 0), base.get("pool", 2)
    if not (dim0 and k0 and pool0):
        return 0
    return dim0 * params.get("k", k0) / k0 * (params.get("pool", pool0) / pool0) ** 2


def key(plugin, params):
    return plugin + json.dumps(params, sort_keys=True)


def main():
    rows = [r for r in collect(ROOT / "results") if r.get("n_train") == 15000]
    if not rows:
        print("tablo boş")
        return 0
    lead = rows[0]
    plugin = lead["plugin"]
    base = defaults(plugin)
    base.update(lead.get("params", {}))
    tried = set()
    for r in rows:
        eff = defaults(r["plugin"])
        eff.update(r.get("params", {}))
        tried.add(key(r["plugin"], eff))
    dim0 = lead.get("dim", 0)
    jobs = []
    for name, values in GRID.items():
        if name not in base:
            continue
        for v in values:
            if v == base[name]:
                continue
            p = dict(base)
            p[name] = v
            if est_dim(dim0, base, p) > MAX_DIM:
                continue
            if key(plugin, p) in tried:
                continue
            tried.add(key(plugin, p))
            jobs.append({"plugin": plugin, "params": p, "tag": f"sweep_{name}{v}",
                         "n_train": 15000, "n_val": 2000, "n_test": 10000})
    jobs = jobs[:MAX_JOBS]
    if not jobs:
        print("denenmemiş komşu kalmadı")
        return 0
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
    jobfile = f"experiments/jobs/sweep_{stamp}.json"
    (ROOT / jobfile).write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    reqfile = "kaggle/RUN_REQUEST.json"
    req = json.loads((ROOT / "kaggle/RUN_TEMPLATE.json").read_text())
    plugins = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "experiments/plugins").glob("*.py"))
    req["args"][1] = jobfile
    req["timeout_minutes"] = 50
    req["extra_files"] = BASE_EXTRA + [jobfile] + plugins
    req["note"] = f"sweep: lider {plugin} {lead['val_acc']:.4f}, {len(jobs)} iş"
    (ROOT / reqfile).write_text(json.dumps(req, indent=1, ensure_ascii=False), encoding="utf-8")
    print(req["note"], [j["tag"] for j in jobs])
    return 0


if __name__ == "__main__":
    sys.exit(main())
