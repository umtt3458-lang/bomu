import json
from pathlib import Path

import pytest
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from scripts import autorun

ROOT = Path(__file__).resolve().parent.parent


def test_backlog_is_ordered_and_large():
    items = autorun.build_items()
    assert len(items) >= 100 and len({i["id"] for i in items}) == len(items)
    assert items[0]["args"].count("--bg") == 1 and "--tconv" in items[0]["args"]
    a0 = items[0]["args"]
    assert a0[a0.index("--bg") + 1] == "black" and a0[a0.index("--base") + 1] == "48"          # ilk deney varsayılan ayar (kıyas noktası)


def test_tick_adds_only_when_queue_low_and_materializes(tmp_path):
    (tmp_path / "kaggle").mkdir()
    (tmp_path / "kaggle" / autorun.TEMPLATE).write_text((ROOT / "kaggle" / autorun.TEMPLATE).read_text(encoding="utf-8"))
    bl = {"items": autorun.build_items(8)}
    q = {"weekly_cap_hours": 30, "slots": 2, "paused": False, "accounts": [1], "paused_accounts": [],
         "items": [{"request": f"R{i}.json", "status": "pending"} for i in range(4)]}
    added, _ = autorun.tick(q, bl, 4, 6, root=tmp_path)
    assert added == []                                                    # yeterince bekleyen iş var
    q["items"].pop()
    added, _ = autorun.tick(q, bl, 4, 3, root=tmp_path)
    assert len(added) == 3 and all((tmp_path / "kaggle" / n).is_file() for n in added)
    r = json.loads((tmp_path / "kaggle" / added[0]).read_text(encoding="utf-8"))
    assert r["slug"].startswith("agent-video-bl") and r["timeout_minutes"] >= 50
    assert sum(i["added"] for i in bl["items"]) == 3


def test_uncollected_lists_timeouts_without_results(tmp_path):
    (tmp_path / "kaggle").mkdir()
    (tmp_path / "results").mkdir()
    for n in "AB":
        (tmp_path / "kaggle" / f"{n}.json").write_text(json.dumps({"slug": f"agent-{n.lower()}"}))
    (tmp_path / "results" / "20261204-1-collect-agent-b").mkdir()
    q = {"items": [{"request": "A.json", "status": "failed", "note": "timeout", "account": 3},
                   {"request": "B.json", "status": "failed", "note": "timeout", "account": 2},
                   {"request": "C.json", "status": "failed", "note": "code_error"}]}
    assert autorun.uncollected(q, tmp_path) == [("agent-a", 3)]


def test_workflow_yaml_is_valid():
    d = yaml.safe_load((ROOT / ".github/workflows/kaggle-auto.yml").read_text(encoding="utf-8"))
    assert "schedule" in d[True] and "tick" in d["jobs"]


@pytest.mark.parametrize("i", [0, 40, 99])
def test_backlog_args_run_in_smoke(tmp_path, i):
    from experiments.video_toy import main as video_main
    item = autorun.build_items()[i]
    args = [a for a in item["args"]]
    assert video_main(["--smoke", *args, "--out", str(tmp_path)]) == 0
