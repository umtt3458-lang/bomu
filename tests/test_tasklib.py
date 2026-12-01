import tasklib

SAMPLE = """# Başlık
## T-001 | pending | İlk görev
Açıklama
Dosyalar: `src/a.py`, tests/test_a.py
Kabul: testler geçer
Ölçüm: python experiments/m.py
## T-002 | done | İkinci
"""


def test_parse_tasks():
    tasks = tasklib.parse_tasks(SAMPLE)
    assert [t["id"] for t in tasks] == ["T-001", "T-002"]
    assert tasks[0]["files"] == ["src/a.py", "tests/test_a.py"]
    assert tasks[0]["measure"] == "python experiments/m.py"
    assert tasks[1]["status"] == "done"


def test_set_status(tmp_path):
    p = tmp_path / "TASKS.md"
    p.write_text(SAMPLE, encoding="utf-8")
    tasklib.set_status("T-001", "review", p)
    assert tasklib.read_tasks(p)[0]["status"] == "review"


def test_validate_path():
    assert tasklib.validate_path("src/a.py") == (True, "src/a.py")
    for bad in ("/etc/passwd", "../x", "a/../../x", "C:\\x", "", "a\\..\\b"):
        assert tasklib.validate_path(bad)[0] is False


def test_provider_and_context_fields():
    t = tasklib.parse_tasks("## T-100 | pending | x\nSağlayıcı: deepseek\nBağlam: a.py, b.py\nDosyalar: c.py\n")[0]
    assert t["provider"] == "deepseek" and t["context"] == ["a.py", "b.py"] and t["files"] == ["c.py"]
