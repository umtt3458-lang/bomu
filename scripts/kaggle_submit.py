"""kaggle/RUN_REQUEST.json'u okur, kernel'i hazırlar, push eder, bitene kadar yoklar, çıktıyı indirir."""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasklib  # noqa: E402
from mask import mask  # noqa: E402

ROOT = tasklib.ROOT
BUILD = ROOT / "build" / "kaggle_kernel"
POLL_SEC = 60
MAX_TIMEOUT_MIN = 330          # GitHub Actions iş sınırı 360 dk; pay bırakıldı
MAX_FILE_BYTES = 50 * 1024 * 1024  # GitHub 100 MB sınırına karşı güvenlik payı
TERMINAL = {"complete", "error", "cancelacknowledged"}

# Kaggle script kernel'i yalnızca tek kod dosyası yükler; bu yüzden betikler
# base64 olarak bu sarmalayıcıya gömülür ve çalışma anında diske açılır.
WRAPPER = '''# Otomatik üretildi (kaggle_submit.py). Elle düzenleme.
import base64, json, os, subprocess, sys
from pathlib import Path

PAYLOAD = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
work = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
work.mkdir(parents=True, exist_ok=True)
job = work / "job"
for rel, b64 in PAYLOAD["files"].items():
    target = job / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(b64))
import hashlib, platform, time
man = {"commit": PAYLOAD.get("meta", {}).get("commit", ""), "request": PAYLOAD.get("meta", {}).get("request", ""),
       "slug": PAYLOAD.get("meta", {}).get("slug", ""), "script": PAYLOAD["script"], "args": PAYLOAD["args"],
       "inputs": PAYLOAD.get("meta", {}).get("inputs", []), "python": platform.python_version(),
       "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "files": {rel: hashlib.sha256(base64.b64decode(b64)).hexdigest()[:16] for rel, b64 in PAYLOAD["files"].items()}}
try:
    import torch
    man["torch"] = torch.__version__
except Exception:
    pass
(work / "manifest.json").write_text(json.dumps(man, indent=1))
env = dict(os.environ, CHECKPOINT_DIR=str(work / "checkpoints"), OUTPUT_DIR=str(work))
cmd = [sys.executable, PAYLOAD["script"]] + PAYLOAD["args"]
with open(work / "run.log", "w", encoding="utf-8") as log:
    proc = subprocess.Popen(cmd, cwd=job, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    rc = proc.wait()
(work / "exit_code.txt").write_text(str(rc))
sys.exit(rc)
'''


def kaggle(*args, timeout=300):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, mask((r.stdout or "") + (r.stderr or ""))


def load_request():
    req = json.loads((ROOT / "kaggle" / os.environ.get("RUN_REQUEST_FILE", "RUN_REQUEST.json")).read_text(encoding="utf-8"))
    ok, norm = tasklib.validate_path(req.get("script"))
    if not ok or not (ROOT / norm).is_file():
        raise SystemExit(f"script geçersiz veya yok: {req.get('script')!r}")
    extras = []
    for e in req.get("extra_files", []):
        ok2, n2 = tasklib.validate_path(e)
        if not ok2 or not (ROOT / n2).is_file():
            raise SystemExit(f"extra_files geçersiz veya yok: {e!r}")
        extras.append(n2)
    return {"script": norm, "args": [str(a) for a in req.get("args", [])], "gpu": bool(req.get("gpu", True)),
            "internet": bool(req.get("internet", False)), "extra_files": extras, "slug": req.get("slug"),
            "inputs": [str(i) for i in req.get("inputs", []) if re.fullmatch(r"[a-z0-9-]+", str(i))],
            "timeout_min": min(int(req.get("timeout_minutes", MAX_TIMEOUT_MIN)), MAX_TIMEOUT_MIN)}


def prepare(req, kernel_ref, slug):
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    files = {p: base64.b64encode((ROOT / p).read_bytes()).decode() for p in [req["script"], *req["extra_files"]]}
    meta_run = {"commit": os.environ.get("GITHUB_SHA", "")[:12], "request": os.environ.get("RUN_REQUEST_FILE", ""),
                "slug": slug, "inputs": req.get("inputs", [])}
    payload = base64.b64encode(json.dumps({"files": files, "script": req["script"], "args": req["args"],
                                           "meta": meta_run}).encode()).decode()
    (BUILD / "main.py").write_text(WRAPPER.replace("__PAYLOAD__", payload), encoding="utf-8")
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({"id": kernel_ref, "title": slug, "code_file": "main.py", "language": "python",
                 "kernel_type": "script", "is_private": "true",
                 "enable_gpu": "true" if req["gpu"] else "false",
                 "enable_internet": "true" if req["internet"] else "false"})
    if req.get("inputs"):  # önceki kernel çıktıları /kaggle/input altına bağlanır (AE önbelleği, ckpt devam)
        user = kernel_ref.split("/")[0]
        meta["kernel_sources"] = [f"{user}/{i}" for i in req["inputs"]]
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def parse_status(text):
    m = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)"?', text)
    return m.group(1).lower().replace("_", "") if m else ""


def main():
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not user or not (key or os.environ.get("KAGGLE_API_TOKEN")):
        raise SystemExit("Kaggle kimlik bilgisi yok (GitHub Secrets: KAAGLE_USERNAME_1, KAAGLE_API_1).")
    req = load_request()
    slug = req.get("slug") or ("agent-" + re.sub(r"[^a-z0-9]+", "-", Path(req["script"]).stem.lower()).strip("-"))
    kernel_ref = f"{user}/{slug}"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + slug
    out_dir = ROOT / "results" / run_id
    result = {"run_id": run_id, "kernel": slug, "script": req["script"], "gpu": req["gpu"],
              "status": "push_failed", "output_dir": f"results/{run_id}", "note": ""}
    start = time.time()

    prepare(req, kernel_ref, slug)
    push_cmd = ["kernels", "push", "-p", str(BUILD)]
    if os.environ.get("KAGGLE_ACCELERATOR") and req["gpu"]:  # CPU işi GPU kotası harcamasın  # isteğe bağlı, test edilmedi (README'ye bak)
        push_cmd += ["--accelerator", os.environ["KAGGLE_ACCELERATOR"]]
    code, out = kaggle(*push_cmd)
    print(out)
    if code != 0 or "push error" in out.lower():
        result["note"] = out.strip().splitlines()[-1] if out.strip() else "push başarısız"
        finalize(result, start)
        return 1

    result["status"] = "timeout"
    deadline = start + req["timeout_min"] * 60
    fails = 0
    while time.time() < deadline:
        time.sleep(POLL_SEC)
        code, out = kaggle("kernels", "status", kernel_ref, timeout=120)
        if code != 0:
            fails += 1
            print(f"status hatası ({fails}): {out[-200:]}")
            if fails >= 5:
                result.update(status="status_failed", note=out.strip()[-150:])
                break
            continue
        fails = 0
        st = parse_status(out)
        print(f"[{int((time.time() - start) / 60)} dk] durum: {st or out.strip()[:80]}")
        if st in TERMINAL:
            result["status"] = st
            break
    else:
        result["note"] = f"{req['timeout_min']} dk üst sınır doldu; Kaggle'da kernel hâlâ çalışıyor olabilir"

    out_dir.mkdir(parents=True, exist_ok=True)
    code, out = kaggle("kernels", "output", kernel_ref, "-p", str(out_dir), timeout=900)
    if code != 0:
        result["note"] = (result["note"] + " | " if result["note"] else "") + "çıktı indirilemedi: " + out.strip()[-100:]
    removed = [p.name for p in out_dir.rglob("*") if p.is_file() and p.stat().st_size > MAX_FILE_BYTES]
    for p in list(out_dir.rglob("*")):
        if p.is_file() and p.stat().st_size > MAX_FILE_BYTES:
            p.unlink()
    if removed:
        result["note"] += f" | 50MB üstü silindi: {', '.join(removed)[:80]}"
    finalize(result, start)
    return 0 if result["status"] == "complete" else 1


def finalize(result, start):
    result["duration_min"] = round((time.time() - start) / 60, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "last_run.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
