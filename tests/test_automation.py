"""Otomasyon araçları: kuyruk/kota, hata sınıflandırma, rapor, sır taraması, temizlik, tarama."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import failure  # noqa: E402
import jobqueue as jq  # noqa: E402
import make_sweep  # noqa: E402
import prune  # noqa: E402
import report  # noqa: E402
import secret_scan  # noqa: E402

NOW = datetime(2026, 12, 2, tzinfo=timezone.utc)


def req(root, name, minutes):
    (root / "kaggle").mkdir(exist_ok=True)
    (root / "kaggle" / name).write_text(json.dumps({"script": "x.py", "args": ["--a", "1"], "timeout_minutes": minutes,
                                                   "slug": "s"}), encoding="utf-8")


def q(*names, cap=30):
    return {"weekly_cap_hours": cap, "slots": 2, "paused": False,
            "items": [{"request": n, "status": "pending"} for n in names]}


def test_pick_respects_slots_and_quota(tmp_path):
    for n in ("A.json", "B.json", "C.json"):
        req(tmp_path, n, 300)                                       # 5 saat
    ledger = [{"run_id": "x", "ts": (NOW - timedelta(days=1)).isoformat(), "hours": 12}]
    qq = q("A.json", "B.json", "C.json")
    names, _ = jq.pick(qq, ledger, running=1, root=tmp_path, at=NOW)
    assert names == ["A.json"] and qq["items"][0]["status"] == "running"   # tek boş yuva
    names, _ = jq.pick(qq, ledger, running=0, root=tmp_path, at=NOW)
    assert names == ["B.json"]                                        # kota yeter (12+5+5+5=27), ama hesap başına 2 oturum: A çalışıyor


def test_pick_blocks_when_quota_short_or_paused(tmp_path):
    req(tmp_path, "A.json", 300)
    ledger = [{"run_id": "x", "ts": NOW.isoformat(), "hours": 28}]
    names, why = jq.pick(q("A.json"), ledger, 0, root=tmp_path, at=NOW)
    assert names == [] and "kota" in why
    paused = q("A.json")
    paused["paused"] = True
    assert jq.pick(paused, [], 0, root=tmp_path, at=NOW)[0] == []


def test_old_ledger_entries_expire():
    ledger = [{"run_id": "o", "ts": (NOW - timedelta(days=8)).isoformat(), "hours": 20},
              {"run_id": "n", "ts": (NOW - timedelta(days=2)).isoformat(), "hours": 3}]
    assert jq.used_hours(ledger, NOW) == 3


def test_record_is_idempotent(tmp_path):
    path = tmp_path / "led.json"
    jq.record(60, "r1", path, NOW)
    jq.record(60, "r1", path, NOW)
    assert len(jq.load_ledger(path)) == 1 and jq.load_ledger(path)[0]["hours"] == 1.0


def test_finish_labels_and_goal():
    qq = q("A.json", "B.json", "C.json", "D.json")
    for it in qq["items"]:
        it["status"] = "running"
    qq["items"][0]["goal"] = {"metric": "fd_r9", "max": 45}
    assert jq.finish(qq, "A.json", "ok", {"fd_r9": 40})["goal_met"] is True
    assert jq.finish(qq, "B.json", "retry")["status"] == "fixing"
    assert jq.finish(qq, "C.json", "code_error")["status"] == "failed"
    assert jq.finish(qq, "D.json", "quota")["status"] == "paused_quota" and qq["paused"]
    assert jq.finish(qq, "yok.json", "ok") is None


TB = 'Traceback (most recent call last):\n  File "/kaggle/working/job/experiments/a.py", line 3, in <module>\nValueError: x\n'


@pytest.mark.parametrize("last,log,label", [
    ({"status": "complete"}, "", "ok"),
    ({"status": "error"}, TB, "code_error"),
    ({"status": "error", "note": "GPU quota exceeded"}, "", "quota"),
    ({"status": "timeout"}, "", "timeout"),
    ({"status": "push_failed", "note": "push error"}, "", "push_failed"),
    ({"status": "error"}, "bir şey", "other"),
])
def test_classify(last, log, label):
    assert failure.classify(last, log) == label


def test_report_from_metrics(tmp_path):
    d = tmp_path / "results" / "20261201-000000-agent-x" / "m"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"curve": [
        {"fd_r9": 50.0, "fd_ruler": 0.5, "train_minutes": 10}, {"fd_r9": 40.0, "fd_ruler": 0.4, "train_minutes": 20}]}))
    (tmp_path / "results" / "last_run.json").write_text(json.dumps({"status": "complete", "duration_min": 20}))
    assert report.main(["all", "--root", str(tmp_path), "--run-id", "20261201-000000-agent-x"]) == 0
    assert "40.0" in (tmp_path / "results" / "REPORT.md").read_text(encoding="utf-8")
    assert "<polyline" in (tmp_path / "docs" / "report.html").read_text(encoding="utf-8")
    assert "complete" in (tmp_path / "results" / "REPORT_last.md").read_text(encoding="utf-8")
    runs = report.find_runs(tmp_path / "results")
    assert report.finals(runs[0]["data"])[""]["fd_r9"] == 40.0


def test_secret_scan_and_scrub(tmp_path, monkeypatch, capsys):
    f = tmp_path / "a.log"
    f.write_text("anahtar " + "KGAT_" + "A1b2C3d4E5f6G7" + "\nuser my-kaggle-name ok\n", encoding="utf-8")
    assert secret_scan.main(["scan", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "kaggle-token" in out and "A1b2C3d4E5f6G7" not in out        # değeri yazdırmaz
    f.write_text("user my-kaggle-name ok\n", encoding="utf-8")
    monkeypatch.setenv("KAGGLE_USERNAME", "my-kaggle-name")
    assert secret_scan.main(["scrub", str(tmp_path)]) == 0
    assert "my-kaggle-name" not in f.read_text(encoding="utf-8")


def test_prune_keeps_newest(tmp_path):
    for n in ("20261201-000001-a", "20261201-000002-b", "20261201-000003-c"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "ckpt.pt").write_bytes(b"x")
        (tmp_path / n / "metrics.json").write_text("{}")
    assert prune.main(["--results", str(tmp_path), "--keep", "1", "--apply"]) == 0
    assert not (tmp_path / "20261201-000001-a" / "ckpt.pt").exists()
    assert (tmp_path / "20261201-000003-c" / "ckpt.pt").exists()
    assert (tmp_path / "20261201-000001-a" / "metrics.json").exists()


def test_sweep_expands(tmp_path):
    req(tmp_path, "BASE.json", 60)
    spec = {"base": "BASE.json", "name": "cfg", "grid": {"--a": [2, 3], "--b": [9]}}
    out = make_sweep.expand(spec, root=tmp_path)
    assert len(out) == 2 and out[0][1]["args"] == ["--a", "2", "--b", "9"] and out[1][1]["slug"] == "agent-sw-cfg-1"
    with pytest.raises(SystemExit):
        make_sweep.expand({"base": "BASE.json", "name": "x", "grid": {"--a": list(range(13))}}, root=tmp_path)


def test_calibrate_zeroes_budget_after_quota_error(tmp_path):
    led = tmp_path / "l.json"
    jq.record(60, "a", led)
    jq.calibrate(0.0, 30, led)
    assert abs(jq.used_hours(jq.load_ledger(led)) - 30) < 0.01
    jq.calibrate(10.0, 30, led)                      # kullanıcı gerçek kalanı bildirir
    assert abs(jq.used_hours(jq.load_ledger(led)) - 20) < 0.01


def test_two_accounts_split_quota_and_pause_independently(tmp_path):
    (tmp_path / "kaggle").mkdir()
    for n in "AB":
        (tmp_path / "kaggle" / f"{n}.json").write_text('{"timeout_minutes": 60}')
    q = {"weekly_cap_hours": 1.5, "slots": 4, "paused": False, "accounts": [1, 2], "paused_accounts": [],
         "items": [{"request": "A.json", "status": "pending"}, {"request": "B.json", "status": "pending"}]}
    names, _ = jq.pick(q, [], 0, root=tmp_path, at=NOW)
    assert names == ["A.json", "B.json"] and [i["account"] for i in q["items"]] == [1, 2]     # 1,5 sa: ikisi tek hesaba sığmaz
    jq.finish(q, "A.json", "quota")
    assert q["paused_accounts"] == [1] and q["paused"] is False                            # hesap 2 hâlâ açık
    jq.finish(q, "B.json", "quota")
    assert q["paused"] is True
    led = jq.record(30, "r1", tmp_path / "l.json", at=NOW, account=2)
    assert jq.used_hours(led, NOW, account=2) == 0.5 and jq.used_hours(led, NOW, account=1) == 0


def test_after_waits_and_pins_account(tmp_path):
    (tmp_path / "kaggle").mkdir()
    for n in ("A", "B"):
        (tmp_path / "kaggle" / f"{n}.json").write_text('{"timeout_minutes": 30}')
    q = {"weekly_cap_hours": 30, "slots": 4, "paused": False, "accounts": [3, 2], "paused_accounts": [],
         "items": [{"request": "A.json", "status": "pending"}, {"request": "B.json", "status": "pending", "after": ["A.json"]}]}
    names, _ = jq.pick(q, [], 0, root=tmp_path, at=NOW)
    assert names == ["A.json"] and q["items"][0]["account"] == 3
    jq.finish(q, "A.json", "ok")
    names, _ = jq.pick(q, [], 0, root=tmp_path, at=NOW)
    assert names == ["B.json"] and q["items"][1]["account"] == 3                # önkoşulla aynı hesap


def test_per_account_slot_limit(tmp_path):
    (tmp_path / "kaggle").mkdir()
    for n in "ABC":
        (tmp_path / "kaggle" / f"{n}.json").write_text('{"timeout_minutes": 30}')
    q = {"weekly_cap_hours": 30, "slots": 4, "paused": False, "accounts": [3, 2], "paused_accounts": [],
         "items": [{"request": f"{n}.json", "status": "pending"} for n in "ABC"]}
    jq.pick(q, [], 0, root=tmp_path, at=NOW)
    assert [i["account"] for i in q["items"]] == [3, 3, 2]                     # hesap başına en çok 2 eşzamanlı oturum


def test_full_pinned_account_does_not_block_queue(tmp_path):
    (tmp_path / "kaggle").mkdir()
    for n in "ABCD":
        (tmp_path / "kaggle" / f"{n}.json").write_text('{"timeout_minutes": 30}')
    q = {"weekly_cap_hours": 30, "slots": 4, "paused": False, "accounts": [3, 2], "paused_accounts": [],
         "items": [{"request": "A.json", "status": "running", "account": 3}, {"request": "B.json", "status": "running", "account": 3},
                   {"request": "C.json", "status": "done", "account": 3},
                   {"request": "D.json", "status": "pending", "after": ["C.json"]}, {"request": "E.json", "status": "pending"}]}
    (tmp_path / "kaggle" / "E.json").write_text('{"timeout_minutes": 30}')
    names, _ = jq.pick(q, [], 2, root=tmp_path, at=NOW)
    assert names == ["E.json"] and q["items"][-1]["account"] == 2             # D (hesap 3 dolu) E'yi engellemez
