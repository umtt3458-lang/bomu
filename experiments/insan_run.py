#!/usr/bin/env python3
"""Kaggle için ince sarmalayıcı: kernel adı 'agent-insan-run' olur (diffusion_people.main'i çağırır)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.diffusion_people import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
