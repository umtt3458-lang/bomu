# Video altyapısı (kendi altyapımız)

Amaç: görüntü hattındaki parçaları (akış eşleştirme, EMA, CFG, süre bütçeli eğitim, devam etme, ortak değerlendirme)
zamana genişletip, gerçek videoya geçmeden önce her katmanı ucuz ve ölçülebilir biçimde sınamak.

## Aşamalar
| Aşama | İçerik | Durum |
|---|---|---|
| S0 | Sentetik hareket (8 yön) + uzay-zaman U-Net + hareket metrikleri (`src/video`, `experiments/video_toy.py`) | kod yazıldı, CI'da; Kaggle koşusu `RUN_VIDEO_TOY` |
| S1 | Gerçek görüntü kareleri: kare başına AE (mevcut GAN'lı AE) + latent uzay-zaman modeli; ortak kareler görüntü verisiyle | planlı |
| S2 | Koşul: anlama katmanından token/yerleşim yolu (nesne yörüngesi) ile hareket kontrolü | planlı |
| S3 | Gerçek, telifsiz video verisi (kaynak henüz seçilmedi) | planlı |

## Tasarım kararları
- **Paylaşılan 2B omurga.** Her kare aynı `TinyUNet`'ten geçer (B*T batch). Zamansal bilgi yalnız darboğazda, her uzamsal konum için kareler arası öz-dikkatle karışır. Zamansal çıkış projeksiyonu sıfırla başlar, yani başlangıçta model görüntü modelidir; görüntü ağırlıklarıyla başlatma ve görüntü+video birlikte eğitimi (ucuz eğitim araştırmasına katkı) mümkün kalır.
- **Önce ölçüt.** Hareket metrikleri (`direction_acc`, `jerk`, `visible_frac`, `mean_speed`) gerçek sentetik kliplerde doğrulanır (testlerde), sonra üretilenlere uygulanır.
- **Sınırsız veri.** Sentetik klipler her adımda taze üretilir; veri darboğazı yok, yalnız altyapıyı sınar.

## Bilinen sınırlar
- Tek nesne, sabit hız, siyah zemin: gerçek videonun zorluğunu (arka plan, çoklu nesne, kamera) temsil etmez.
- Zamansal dikkat yalnız darboğazda; yüksek çözünürlükte hareket ayrıntısı için yetersiz olabilir. S1'de ölçülecek.
- FVD gibi gerçek video metrikleri yok; S1'de eklenecek.
