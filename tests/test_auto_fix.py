"""Groq otomatik düzelticinin güvenlik sınırları (ağ çağrısı yok)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import auto_fix  # noqa: E402

LOG = '''10%|# | 1/10
Traceback (most recent call last):
  File "/kaggle/working/job/experiments/a.py", line 2, in <module>
    f()
NameError: name 'f' is not defined
'''


def repo(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "a.py").write_text("x = 1\nf()\n", encoding="utf-8")
    return tmp_path


def test_trace_and_sources(tmp_path):
    tb = auto_fix.extract_traceback(LOG)
    assert tb.startswith("Traceback") and "%|" not in tb
    src, paths = auto_fix.trace_sources(tb, root=repo(tmp_path))
    assert paths == ["experiments/a.py"] and "f()" in src
    assert auto_fix.extract_traceback("temiz log") == ""


def test_good_edit_applies(tmp_path):
    r = repo(tmp_path)
    edit = {"path": "experiments/a.py", "old": "f()", "new": "print(x)"}
    assert auto_fix.apply_edits([edit], ["experiments/a.py"], root=r) == ["experiments/a.py"]
    assert "print(x)" in (r / "experiments" / "a.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("edit", [
    {"path": "scripts/mask.py", "old": "f()", "new": "g()"},
    {"path": "experiments/../a.py", "old": "f()", "new": "g()"},
    {"path": "experiments/a.py", "old": "yok", "new": "g()"},
    {"path": "experiments/a.py", "old": "f()", "new": "import os; os.environ"},
    {"path": "experiments/a.py", "old": "f()", "new": "torch.nan_to_num(x)"},
    {"path": "experiments/a.py", "old": "f()", "new": "try:\n    f()\nexcept Exception:\n    pass"},
    {"path": "experiments/a.py", "old": "f()", "new": "f("},
    {"path": "experiments/a.py", "old": "f()", "new": "\n".join(["y = 1"] * 80)},
])
def test_bad_edits_rejected(tmp_path, edit):
    r = repo(tmp_path)
    with pytest.raises((ValueError, SyntaxError)):
        auto_fix.apply_edits([edit], ["experiments/a.py", "scripts/mask.py", "experiments/../a.py"], root=r)
    assert (r / "experiments" / "a.py").read_text(encoding="utf-8") == "x = 1\nf()\n"


def test_keys_masked():
    assert "gsk_abc123" not in auto_fix.clean("key gsk_abc123")
