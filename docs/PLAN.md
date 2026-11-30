# Plan

1. Anlama katmanı: eğitimsiz yöntem yaklaşık %78'de tavan yaptı; küçük eğitimli ResNet9'a geçildi (~%94 hedef).
2. Düşünme katmanı: kavram tokenları.
3. Üretim: cross-attention ile koşullu diffusion; eğitim maliyetini düşürmek araştırma hedefi.
4. Sonrası: daha büyük veri seti, zengin metin istemleri, bölge/parça etiketleme.

Bu depo eski koddan kopyalanmadı, plana göre yeniden yazıldı. Eski sonuçlar burada doğrulanmış sayılmaz.

## Yapılacaklar
- [ ] smoke koşusu
- [ ] full koşusu, anlama katmanı doğruluğunu ölç
- [ ] üretilen görsellerin kavram doğruluğunu ölç
- [ ] `trainfree` koşusu
- [ ] `ablation` koşusu (diffusion maliyeti)
