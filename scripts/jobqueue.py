#!/usr/bin/env python3
"""Kaggle iş kuyruğu ve GPU kota defteri.

  jobqueue.py start --running N          boş yuva ve kota yettiği kadar bekleyen isteği 'running' yapıp adlarını yazar
  jobqueue.py finish --request X --label ok|quota|timeout|code_error|retry|... [--metrics dosya.json]
  jobqueue.py add RUN_X.json [--goal-metric fd_r9 --goal-max 45]
  jobqueue.py record --run-id ID --minutes M     GPU süresini deftere yazar
  jobqueue.py resume [--account N] | status | calibrate --left-hours X [--account N] | accounts 1,3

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
    d.setdefault("accounts", [1])           # kullanılabilir Kaggle hesapları (secrets: KAAGLE_USERNAME_<n>, KAAGLE_API_<n>)
    d.setdefault("paused_accounts", [])     # kotası biten hesaplar
    d.setdefault("items", [])
    return d


def save(d, path=QUEUE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_ledger(path=LEDGER):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else []


def record(minutes, run_id, path=LEDGER, at=None, account=1):
    led = load_ledger(path)
    if any(e["run_id"] == run_id for e in led):
        return led
    led.append({"run_id": run_id, "ts": (at or now()).isoformat(), "hours": round(minutes / 60, 2), "account": account})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8")
    return led


def calibrate(left_hours, cap, path=LEDGER, at=None, account=1):
    """Defter gerçek kalan kotayla uyuşmuyorsa düzeltme kaydı ekler: sonrasında kullanılan = cap - left."""
    led = load_ledger(path)
    delta = round(cap - left_hours - used_hours(led, at, account=account), 2)
    if delta:
        t = at or now()
        led.append({"run_id": f"kalibre-{account}-{t:%Y%m%d-%H%M%S}", "ts": t.isoformat(), "hours": delta,
                    "kalibre": True, "account": account})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8")
    return led


def used_hours(ledger, at=None, days=7, account=None):
    """Son `days` günün GPU saati; account verilirse yalnız o hesabın (eski kayıtlar hesap 1 sayılır)."""
    start = (at or now()) - timedelta(days=days)
    return sum(e["hours"] for e in ledger if datetime.fromisoformat(e["ts"]) >= start
               and (account is None or e.get("account", 1) == account))


def timeout_hours(request, root=ROOT):
    try:
        req = json.loads((Path(root) / "kaggle" / request).read_text(encoding="utf-8"))
        return min(int(req.get("timeout_minutes", MAX_MIN)), MAX_MIN) / 60
    except (OSError, ValueError):
        return MAX_MIN / 60


def _norm(q):
    q.setdefault("accounts", [1])
    q.setdefault("paused_accounts", [])
    return q


def pick(q, ledger, running, root=ROOT, at=None):
    """(seçilen istekler, neden) döndürür; seçilenler 'running' olarak işaretlenir ve bir hesaba atanır."""
    _norm(q)
    if q["paused"]:
        return [], "kuyruk duraklatıldı (kota); 'resume' ile açılır"
    free = q["slots"] - running
    if free <= 0:
        return [], "boş GPU yuvası yok"
    live = [a for a in q["accounts"] if a not in q["paused_accounts"]]
    if not live:
        return [], "tüm hesapların kotası bitti"
    cap = q["weekly_cap_hours"]
    budget = {a: cap - used_hours(ledger, at, account=a) - sum(
        timeout_hours(i["request"], root) for i in q["items"] if i["status"] in HOLD and i.get("account", 1) == a)
        for a in live}
    per = q.get("slots_per_account", 2)
    busy = {a: sum(1 for i in q["items"] if i["status"] in HOLD and i.get("account", 1) == a) for a in live}
    done = {i["request"] for i in q["items"] if i["status"] == "done"}
    chosen, why = [], ""
    for it in q["items"]:
        if it["status"] != "pending" or len(chosen) >= free:
            continue
        if not set(it.get("after", [])) <= done:      # önkoşul işler (ör. önceki kernel'in çıktısı) bitmeden başlamaz
            continue
        h = timeout_hours(it["request"], root)
        pin = next((i.get("account") for i in q["items"] if i["request"] in it.get("after", []) and i.get("account")), None)
        cands = [pin] if pin in live else ([] if pin else live)   # önkoşulun hesabı: çıktısı yalnız o hesapta görünür
        acc = next((a for a in cands if budget[a] >= h and busy[a] < per), None)
        if acc is None and any(budget[a] >= h for a in cands):
            continue                                   # kota var ama hesabın oturumları dolu: sıradakine bak
        if acc is None:
            best = max(budget.values())
            why = f"kota yetmiyor ({it['request']} için {h:.1f} sa gerekli, en çok {max(best, 0):.1f} sa kaldı)"
            break
        budget[acc] -= h
        busy[acc] += 1
        it["status"] = "running"
        it["account"] = acc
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
    _norm(q)
    for it in q["items"]:
        if it["request"] == request and it["status"] in HOLD:
            if label == "ok":
                it["status"] = "done"
            elif label == "retry":
                it["status"] = "fixing"
            elif label == "quota":
                it.update(status="paused_quota", note="kota")
                acc = it.get("account", 1)
                if acc not in q["paused_accounts"]:
                    q["paused_accounts"].append(acc)
                if set(q["accounts"]) <= set(q["paused_accounts"]):
                    q["paused"] = True
            else:
                it.update(status="failed", note=label)
            met = goal_met(it, metrics)
            if met is not None:
                it["goal_met"] = met
            return it
    return None


def add(q, request, goal=None, after=None):
    if any(i["request"] == request and i["status"] in ("pending",) + HOLD for i in q["items"]):
        return None
    it = {"request": request, "status": "pending"}
    if goal:
        it["goal"] = goal
    if after:
        it["after"] = after
    q["items"].append(it)
    return it


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["start", "finish", "add", "record", "resume", "status", "calibrate", "accounts"])
    ap.add_argument("request", nargs="?", default="")
    ap.add_argument("--request", dest="req2", default="")
    ap.add_argument("--running", type=int, default=0)
    ap.add_argument("--label", default="ok")
    ap.add_argument("--metrics", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--left-hours", type=float, default=0.0, help="calibrate: Kaggle'da gerçek kalan GPU saati")
    ap.add_argument("--account", type=int, default=0, help="Kaggle hesap numarası (secrets ..._<n>); 0 = hepsi/varsayılan")
    ap.add_argument("--after", default="", help="add: virgülle ayrılmış önkoşul istekleri (hesap ve çıktı aynı olur)")
    ap.add_argument("--goal-metric", default="")
    ap.add_argument("--goal-max", type=float, default=None)
    ap.add_argument("--goal-min", type=float, default=None)
    a = ap.parse_args(argv)
    req = a.req2 or a.request
    q = load()
    if a.cmd == "record":
        record(a.minutes, a.run_id, account=a.account or 1)
        return 0
    if a.cmd == "start":
        names, why = pick(q, load_ledger(), a.running)
        save(q)
        by = {i["request"]: i.get("account", 1) for i in q["items"]}
        print("\n".join(f"{n} {by[n]}" for n in names))
        print(why, file=sys.stderr)
        return 0
    if a.cmd == "finish":
        m = json.loads(Path(a.metrics).read_text(encoding="utf-8")) if a.metrics and Path(a.metrics).exists() else None
        it = finish(q, req, a.label, m)
        print(it or "kuyrukta yok")
        if it and a.label == "quota":          # Kaggle kota hatası verdi: defter fazla iyimserdi, o hesapta kalan 0 kabul edilir
            calibrate(0.0, q["weekly_cap_hours"], account=it.get("account", 1))
    elif a.cmd == "add":
        goal = None
        if a.goal_metric:
            goal = {"metric": a.goal_metric, **({"max": a.goal_max} if a.goal_max is not None else {"min": a.goal_min})}
        print(add(q, req, goal, [x for x in a.after.split(",") if x]) or "zaten kuyrukta")
    elif a.cmd == "calibrate":
        calibrate(a.left_hours, q["weekly_cap_hours"], account=a.account or 1)
        print(f"defter düzeltildi: hesap {a.account or 1}, kalan {a.left_hours:g} sa")
    elif a.cmd == "accounts":
        q["accounts"] = [int(x) for x in (req or "1").split(",")]
        print("hesaplar:", q["accounts"])
    elif a.cmd == "resume":
        q["paused"] = False
        q["paused_accounts"] = [x for x in q["paused_accounts"] if a.account and x != a.account]
        for it in q["items"]:
            if it["status"] == "paused_quota":
                it["status"] = "pending"
    else:
        led = load_ledger()
        print(json.dumps({"duraklatıldı": q["paused"], "son_7_gün_saat": round(used_hours(led), 1),
                          "hesap_başına_saat": {x: round(used_hours(led, account=x), 1) for x in q["accounts"]},
                          "hesaplar": q["accounts"], "kotası_biten_hesaplar": q["paused_accounts"],
                          "haftalık_sınır": q["weekly_cap_hours"],
                          "işler": [(i["request"], i["status"]) for i in q["items"]]}, ensure_ascii=False, indent=1))
        return 0
    save(q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
