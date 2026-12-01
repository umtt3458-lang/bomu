"""Günlüklerde Kaggle anahtarlarını gizler."""
import os
import re

SECRET_ENV_NAMES = ("KAGGLE_KEY", "KAGGLE_API_TOKEN")


def mask(text):
    text = str(text)
    for name in SECRET_ENV_NAMES:
        val = os.environ.get(name)
        if val and len(val) >= 6:
            text = text.replace(val, "***")
    return re.sub(r"KGAT_[A-Za-z0-9]+", "KGAT_***", text)
