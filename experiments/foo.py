"""Örnek deney: ortam bilgisini (varsa GPU) bir JSON dosyasına yazar."""
import json
import os
import platform
import time
from pathlib import Path

out_dir = Path(os.environ.get("OUTPUT_DIR", "."))
info = {"python": platform.python_version(), "time": time.time()}
try:
    import torch  # Kaggle'da hazır gelir; yerelde olmayabilir
    info["cuda"] = bool(torch.cuda.is_available())
    info["device"] = torch.cuda.get_device_name(0) if info["cuda"] else None
except Exception as exc:  # torch yoksa sorun değil
    info["torch"] = f"yok ({exc.__class__.__name__})"
(out_dir / "foo_result.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(info)
