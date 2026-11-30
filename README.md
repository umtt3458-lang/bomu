# BOMU

Küçük ve ucuz bir görsel anlama → düşünme → üretim araştırma hattı (CIFAR-10).

| Katman | Dosya | Ne yapar |
|---|---|---|
| 0. Eğitimsiz anlama | `bomu/training_free.py` | Patch sözlüğü + kapalı form ridge (karşılaştırma tabanı) |
| 1. Anlama | `bomu/understanding.py` | Küçük eğitimli ResNet9, hedef ~%94 |
| 2. Düşünme | `bomu/thinking.py` | Özellikleri 17 kavram tokenına çevirir |
| 3. Üretim | `bomu/diffusion.py` | Cross-attention ile koşullanan küçük diffusion |

## Çalıştırma

GitHub → **Actions** → **Kaggle** → **Run workflow** → önce `smoke`, sonra `full`.

Diğer modlar: `trainfree` (eğitimsiz anlama katmanı), `ablation` (min-SNR ve düz kayıp karşılaştırması).

Gereken repo secret'ları: `KAAGLE_USERNAME_1`, `KAAGLE_API_1`.
Kaggle hesabı telefonla doğrulanmış olmalı (GPU ve internet için).

Sonuçlar iş akışının artifact'ında: `results.json`, `samples_*.png`, model ağırlıkları.
