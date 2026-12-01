# BOMU mimari özeti

**Komuta:** proje sahibi -> Claude (yönetici) -> ajanlar. Görevler yalnız `TASKS.md`'den gelir.

**Hat:** `TASKS.md` -> ajan (agent.yml, 10 dk'da bir) kod yazar -> kapı (derleme+pytest) -> `auto/T-xxx` dalı -> Claude inceler, yalnız ilgili dosyaları dev'e alır -> CI.

**Katmanlar**
1. Anlama: `src/understand/` (yama sözlüğü, eklentiler `experiments/plugins/`), hızlı öğrenme katmanı `experiments/fast_convnet.py` (ResNet9, CIFAR-10 %94).
2. Düşünme/koşul: kavram tokenları (nesne, renk, bölge) -> `experiments/diffusion_attr.py`, `diffusion_tokens.py`.
3. Çizim: `src/diffusion/` (flow matching, Heun, TinyUNet, XAttnUNet, EMA, nicemleme, few-step araçları).
4. Hız/eğitim maliyeti: `experiments/diffusion_repa.py` (anlama katmanı hizalaması).

**GPU:** Kaggle iki hesap (`kaggle-run.yml`, `request` girdisi ile özel istek dosyası: `kaggle/RUN_*.json`). Otomatik şeritler yalnız `RUN_TEMPLATE.json` kullanır.
**Sonuç:** `results/`, `results/LEADERBOARD.md`, devir notu `docs/ILERLEME.md`.
**Kurallar:** insan resimleri repoya girmez; sırlar yalnız GitHub Secrets; bot commit'leri yeniden yazılmaz.
