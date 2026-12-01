import sys
from pathlib import Path

# scripts/ klasörünü içe aktarma yoluna ekle
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
