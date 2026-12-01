# BOMU: anlama katmanı → düşünme → difüzyon

| Klasör | İçerik |
|---|---|
| `src/understand/` | Veri, matematik özellikleri, yama sözlüğü, ridge probe |
| `src/diffusion/` | U-Net, cross-attention U-Net, flow matching, bellek/quant/az adım araçları |
| `experiments/` | Deney betikleri; `plugins/` eğitimsiz anlama katmanı yöntemleri |
| `kaggle/` | Kaggle istek dosyaları |
| `results/` | Eski koşuların çıktıları ve `LEADERBOARD.md` |
| `docs/`, `TASKS.md`, `STATUS.md` | Plan, geçmiş notları, görevler |

## Kaggle'da çalıştırma
GitHub → **Actions** → **kaggle-run** → **Run workflow** (`request`: `RUN_REQUEST.json` ya da başka bir `RUN_*.json`).
Süre sınırına takılırsa **kaggle-collect** ile çıktıyı al.

Secret'lar: `KAAGLE_USERNAME_1`, `KAAGLE_API_1`. Hesap telefonla doğrulanmış olmalı.

## Testler
Her push'ta **ci** iş akışı testleri CPU'da çalıştırır. Yerelde: `python -m pytest -q`.

## Notlar
- `docs/` içindeki eski notlar LLM ajan hattından ve ikinci hesaptan söz eder; ikisi de artık kullanılmıyor.
- `main` tek çalışma dalıdır.
