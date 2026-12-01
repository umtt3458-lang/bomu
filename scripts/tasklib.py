"""TASKS.md ayrıştırma ve yol doğrulama yardımcıları."""
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_FILE = ROOT / "TASKS.md"

HEADER_RE = re.compile(r"^##\s+(T-\d+)\s*\|\s*([A-Za-z_]+)\s*\|\s*(.+?)\s*$")
FIELD_RE = re.compile(
    r"^[\s>*\-]*\**\s*(beklenen dosyalar|dosyalar|kabul ölçütü|kabul|ölçüm betiği|ölçüm|sağlayıcı|bağlam)\s*\**\s*:\s*\**\s*(.*)$",
    re.IGNORECASE,
)
FIELD_KEYS = {
    "beklenen dosyalar": "files", "dosyalar": "files",
    "kabul ölçütü": "accept", "kabul": "accept",
    "ölçüm betiği": "measure", "ölçüm": "measure",
    "sağlayıcı": "provider", "bağlam": "context",
}

def validate_path(path):
    """Yolu doğrular. (True, normalleşmiş_yol) veya (False, neden) döner."""
    if not isinstance(path, str) or not path.strip():
        return False, "boş yol"
    p = path.strip().replace("\\", "/")
    if "\x00" in p:
        return False, "geçersiz karakter"
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        return False, "mutlak yol yasak"
    if ".." in p.split("/"):
        return False, "'..' yasak"
    norm = posixpath.normpath(p)
    if norm in (".", "") or norm.startswith("../") or norm.startswith("/"):
        return False, "geçersiz yol"
    return True, norm


def parse_tasks(text):
    tasks, cur = [], None
    for i, line in enumerate(text.split("\n")):
        m = HEADER_RE.match(line)
        if m:
            cur = {"id": m.group(1), "status": m.group(2).lower(), "title": m.group(3),
                   "line": i, "body_lines": [], "files": [], "accept": "", "measure": "", "provider": "", "context": []}
            tasks.append(cur)
            continue
        if cur is not None:
            cur["body_lines"].append(line)
            fm = FIELD_RE.match(line)
            if fm:
                key = FIELD_KEYS[fm.group(1).lower()]
                val = fm.group(2).strip().strip("`*").strip()
                if key == "files" and not cur["files"]:
                    cur["files"] = [x.strip("`*") for x in re.split(r"[,\s]+", val) if x.strip("`*")]
                elif key == "context" and not cur["context"]:
                    cur["context"] = [x.strip("`*") for x in re.split(r"[,\s]+", val) if x.strip("`*")]
                elif key in ("accept", "measure", "provider") and not cur[key]:
                    cur[key] = val
    for t in tasks:
        t["body"] = "\n".join(t["body_lines"]).strip()
    return tasks


def read_tasks(path=None):
    p = Path(path) if path else TASKS_FILE
    if not p.exists():
        return []
    return parse_tasks(p.read_text(encoding="utf-8"))


def set_status(task_id, new_status, path=None):
    p = Path(path) if path else TASKS_FILE
    lines = p.read_text(encoding="utf-8").split("\n")
    for i, line in enumerate(lines):
        m = HEADER_RE.match(line)
        if m and m.group(1) == task_id:
            lines[i] = f"## {task_id} | {new_status} | {m.group(3)}"
            p.write_text("\n".join(lines), encoding="utf-8")
            return
    raise KeyError(task_id)
