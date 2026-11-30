"""Pack the bomu package into one Kaggle script and write kernel metadata."""
import argparse
import json
import os
import pathlib

root = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["smoke", "full", "trainfree", "ablation"], default="smoke")
ap.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME"))
args = ap.parse_args()
if not args.user:
    raise SystemExit("Kaggle username is missing.")

files = {p.name: p.read_text() for p in sorted((root / "bomu").glob("*.py"))}
script = f"""import os, sys
files = {files!r}
os.makedirs("/tmp/src/bomu", exist_ok=True)
for name, text in files.items():
    with open("/tmp/src/bomu/" + name, "w") as f:
        f.write(text)
sys.path.insert(0, "/tmp/src")
from bomu.run import main
main(mode={args.mode!r}, out="/kaggle/working")
"""
build = root / "build"
build.mkdir(exist_ok=True)
(build / "main.py").write_text(script)
meta = {
    "id": f"{args.user}/bomu-{args.mode}",
    "title": f"bomu-{args.mode}",
    "code_file": "main.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}
(build / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("built", meta["id"])
