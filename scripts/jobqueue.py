#!/usr/bin/env python3
"""Kaggle iş kuyruğu ve GPU kota defteri.

  jobqueue.py start --running N          boş yuva ve kota yettiği kadar bekleyen isteği 'running' yapıp adlarını yazar
  jobqueue.py finish --request X --label ok|quota|timeout|code_error|retry|... [--metrics dosya.json]
  jobqueue.py add RUN_X.json [--goal-metric fd_r9 --goal-max 45]
  jobqueue.py record --run-id ID --minutes M     GPU süresini deftere yazar
  jobqueue.py resume | status | calibrate --left-hours X

Kota defteri kendi kaydımızdır (Kaggle'dan kalan süre okunamıyor); haftalık sınır QUEUE.json'daki
weekly_cap_hours değeridir ve son 7 günün toplamıyla karşılaştırılır. Bir kayıt eksikse kota fazla görünür.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "kaggle" / "QUEUE.json"
LEDGER = ROOT / "logs" / "gpu_ledger.json"
MAX_MIN = 330
HOLD = ("running", "fixing")      # yuva ve kota tutan durumlar


def now():
    return datetime.now(timezone.utc)


def load(path=QUEUE):
    d = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
    d.setdefault("weekly_cap_hours", 30)
    d.setdefault("slots", 2)
    d.setdefault("paused", False)
    d.setdefault("items", [])
    return d


def save(d, path=QUEUE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_ledger(path=LEDGER):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else []


def record(minutes, run_id, path=LEDGER, at=None):
    led = load_ledger(path)
    if any(e["run_id"] == run_id for e in led):
        return led
    led.append({"run_id": run_id, "ts": (at or now()).isoformat(), "hours": round(minutes / 60, 2)})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8")
    return led


def calibrate(left_hours, cap, path=LEDGER, at=None):
    """Defter gerçek kalan kotayla uyuşmuyorsa düzeltme kaydı ekler: sonrasında kullanılan = cap - left."""
    led = load_ledger(path)
    delta = round(cap - left_hours - used_hours(led, at), 2)
    if delta:
        t = at or now()
        led.append({"run_id": f"kalibre-{t:%Y%m%d-%H%M%S}", "ts": t.isoformat(), "hours": delta, "kalibre": True})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8")
    return led


def used_hours(ledger, at=None, days=7):
    start = (at or now()) - timedelta(days=days)
    return sum(e["hours"] for e in ledger if datetime.fromisoformat(e["ts"]) >= start)


def timeout_hours(request, root=ROOT):
    try:
        req = json.loads((Path(root) / "kaggle" / request).read_text(encoding="utf-8"))
        return min(int(req.get("timeout_minutes", MAX_MIN)), MAX_MIN) / 60
    except (OSError, ValueError):
        return MAX_MIN / 60


def pick(q, ledger, running, root=ROOT, at=None):
    """(seçilen istekler, neden) döndürür; seçilenler 'running' olarak işaretlenir."""
    if q["paused"]:
        return [], "kuyruk duraklatıldı (kota); 'resume' ile açılır"
    free = q["slots"] - running
    if free <= 0:
        return [], "boş GPU yuvası yok"
    budget = q["weekly_cap_hours"] - used_hours(ledger, at) - sum(
        timeout_hours(i["request"], root) for i in q["items"] if i["status"] in HOLD)
    chosen, why = [], ""
    for it in q["items"]:
        if it["status"] != "pending" or len(chosen) >= free:
            continue
        h = timeout_hours(it["request"], root)
        if h > budget:
            why = f"kota yetmiyor ({it['request']} için {h:.1f} sa gerekli, {max(budget, 0):.1f} sa kaldı)"
            break
        budget -= h
        it["status"] = "running"
        chosen.append(it["request"])
    return [c for c in chosen], why or ("bekleyen iş yok" if not chosen else "")


def _get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def goal_met(item, metrics):
    g = item.get("goal")
    if not g or not metrics:
        return None
    v = metrics.get(g["metric"])
    if v is None:
        return None
    return (v <= g["max"]) if "max" in g else (v >= g["min"])


def finish(q, request, label, metrics=None):
    for it in q["items"]:
        if it["request"] == request and it["status"] in HOLD:
            if label == "ok":
                it["status"] = "done"
            elif label == "retry":
                it["status"] = "fixing"
            elif label == "quota":
                it.update(status="paused_quota", note="kota")
                q["paused"] = True
            else:
                it.update(status="failed", note=label)
            met = goal_met(it, metrics)
            if met is not None:
                it["goal_met"] = met
            return it
    return None


def add(q, request, goal=None):
    if any(i["request"] == request and i["status"] in ("pending",) + HOLD for i in q["items"]):
        return None
    it = {"request": request, "status": "pending"}
    if goal:
        it["goal"] = goal
    q["items"].append(it)
    return it


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["start", "finish", "add", "record", "resume", "status", "calibrate"])
    ap.add_argument("request", nargs="?", default="")
    ap.add_argument("--request", dest="req2", default="")
    ap.add_argument("--running", type=int, default=0)
    ap.add_argument("--label", default="ok")
    ap.add_argument("--metrics", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--left-hours", type=float, default=0.0, help="calibrate: Kaggle'da gerçek kalan GPU saati")
    ap.add_argument("--goal-metric", default="")
    ap.add_argument("--goal-max", type=float, default=None)
    ap.add_argument("--goal-min", type=float, default=None)
    a = ap.parse_args(argv)
    req = a.req2 or a.request
    q = load()
    if a.cmd == "record":
        record(a.minutes, a.run_id)
        return 0
    if a.cmd == "start":
        names, why = pick(q, load_ledger(), a.running)
        save(q)
        print("\n".join(names))
        print(why, file=sys.stderr)
        return 0
    if a.cmd == "finish":
        m = json.loads(Path(a.metrics).read_text(encoding="utf-8")) if a.metrics and Path(a.metrics).exists() else None
        print(finish(q, req, a.label, m) or "kuyrukta yok")
        if a.label == "quota":                 # Kaggle kota hatası verdi: defter fazla iyimserdi, kalan 0 kabul edilir
            calibrate(0.0, q["weekly_cap_hours"])
    elif a.cmd == "add":
        goal = None
        if a.goal_metric:
            goal = {"metric": a.goal_metric, **({"max": a.goal_max} if a.goal_max is not None else {"min": a.goal_min})}
        print(add(q, req, goal) or "zaten kuyrukta")
    elif a.cmd == "calibrate":
        calibrate(a.left_hours, q["weekly_cap_hours"])
        print(f"defter düzeltildi: kalan {a.left_hours:g} sa")
    elif a.cmd == "resume":
        q["paused"] = False
        for it in q["items"]:
            if it["status"] == "paused_quota":
                it["status"] = "pending"
    else:
        led = load_ledger()
        print(json.dumps({"duraklatıldı": q["paused"], "son_7_gün_saat": round(used_hours(led), 1),
                          "haftalık_sınır": q["weekly_cap_hours"],
                          "işler": [(i["request"], i["status"]) for i in q["items"]]}, ensure_ascii=False, indent=1))
        return 0
    save(q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
