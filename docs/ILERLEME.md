# Proje ilerleme özeti (BOMU anlama katmanı)

Bu dosya, depoya taşınmadan önce ev bilgisayarında (CPU) yapılan işlerin özetidir. Ajanlar ve ben (Claude) bağlam için buradan okuruz. Kod dosyaları henüz bu depoda değil; görevlerle yeniden yazdırılıyor.

## Amaç
Görüntü/video için **eğitimsiz (training-free) bir "anlama katmanı"**: sabit matematik dönüşümleri + kapalı biçimli (closed-form) ridge regresyon ile görüntüyü sayılara çevirmek. Ölçüt: CIFAR-10 üzerinde linear probe doğruluğu. Uzun vadeli hedef: üstüne kendi video üretim modelini (difüzyon) eklemek. Üretim kısmı yaza bırakıldı; şimdilik sadece anlama katmanı.

## Şimdiye kadar elde edilenler (CIFAR-10, ev CPU'su, tohum 0)
- Öğretmen (referans): DINOv2-small CLS özelliği ile linear probe ≈ %97.2.
- Hızlı matematik özellikleri (wavelet + kenar + renk, ~320 boyut, ~11 ms/görüntü): ≈ %55-57; 5000-10000 eğitim görüntüsünde doyuyor. Scattering özelliği süreyi %97 artırıp sadece ~2-3 puan kazandırdı, bırakıldı.
- Eğitimsiz yama sözlüğü (beyazlatılmış k-means, K=400, 3x3 pooling, ~16 ms/görüntü): tek başına ≈ %60, hızlı özelliklerle birlikte ≈ %63.
- Etiketli veri 15000'e çıkarılıp signed-sqrt + ridge tarzı özelliklerle: ≈ **%66-67** (5000'de %63.2'ydi). Piramit pooling belirgin kazanç vermedi, SGD çözücü lbfgs'ten zayıftı.
- Adil karşılaştırma notu: DINOv2 56 px çözünürlükte sadece ~32 ms/görüntü, yani hız avantajı adil çözünürlükte büyük ölçüde kayboluyor.
- Üretim denemeleri (yama-GMM denoiser, dalgacık kaskadı) şimdilik ertelendi; kaskad düşük frekansı iyileştirdi ama görüntüler hâlâ bulanık lekeydi.

## Şimdiki hedef
Anlama katmanını CIFAR-10 linear probe'da **%80**'e çıkarmak ve kodu CPU yerine **GPU'ya taşınabilir** (torch, cihazdan bağımsız) yazmak ki büyük veriyle hızlı "öğretilebilsin".

## Sistem
GitHub depo + Actions: ücretsiz LLM API'leri (Groq, Gemini, NVIDIA) `TASKS.md` görevlerini kodlar, test kapısından geçerse `dev`'e PR açılır. GPU işleri Kaggle T4'te (`kaggle/RUN_REQUEST.json` ile Actions üzerinden). Claude günlük denetler, görev yazar, PR'ları inceler.

## Kurallar (deneylerde)
- Seçimlerin hepsi doğrulama (val) kümesiyle yapılır; test sadece son raporda kullanılır.
- Test kapısı sentetik küçük verilerle CPU'da çalışır; gerçek CIFAR-10 sadece Kaggle'da.

## Devir notu (2026-11-22 akşam)
- İlk gerçek sonuçlar (CIFAR-10, n_train=15k, T4): Groq pd_softthresh k1000 alpha0.25 = %73.6 (lider), Cohere pd_flip k1600 = %68.0, DeepSeek pd_multiscale = %64.9.
- batch1 (ağır işler, 45k) 120 dk zaman aşımı: ağır işleri bölüp ≤60 dk tut. pd_randproj cihaz hatası düzeltildi.
- Sırada: batch3 (softthresh taraması + taban + randproj) Kaggle'da; bitince results/LEADERBOARD.md oku.
- Sonraki adım: en iyi yöntemi büyüt (k↑, n_train 45k, flip + softthresh birleşimi), docs/IDEAS.md'den yeni görevler aç, Modal'ı sıralı GPU olarak ekle (sert süre sınırı), telifsiz veri görevi.
- İkinci Kaggle hesabı yedek: secret adları KAAGLE_USERNAME_2 / KAAGLE_KEY_2 (yazım hatalı, workflow öyle okuyor).
- Drive: BOMU-VERİ-SETİ (Flickr30k, ~25.6k jpg) yalnız iç deneme; ürüne girmez.

## Devir notu 2 (2026-11-22 21:20 TR)
- Liderlik: Groq pd_softthresh k1000 alpha0.25 = %73.6 (hesap 1 ve 2'de aynı sonuç, tekrarlanabilir). Yeni sayı YOK.
- Sorun: Kaggle GPU kuyruğu (KernelWorkerStatus.QUEUED) her iki hesapta batch3 için saatlerdir takılı. Hesap 2'ye küçük batch3a (2 iş) gönderildi (RUN_REQUEST_2.json). Takılırsa: Kaggle'da eski kernel'i iptal edip tekrar dene ya da bir süre bekle (yoğun saat).
- Topla aracı: Actions > kaggle-collect (account 1/2) tamamlanan kernel çıktısını geri alır, tabloyu günceller.
- Görevler: T-014, T-015 kapıdan geçti (auto/T-0xx dalları); T-016..T-021 sırada. auto-lane 3 saatte bir Kaggle'a yollar. Ajan cron'u GitHub tarafından gecikiyor; gerekirse Actions > agent > Run workflow ile task_id ver.
- Sıradaki: batch3/3a sonuçlarını oku, en iyiyi büyüt; IDEAS.md'deki 'Kernel-Cluster Graph' fikri uygulanamaz (atla).

## Hafta planı (2026-11-23): anlam katmanı + difüzyon -> ilk gerçek resim
- Lider anlam katmanı: pd_soft_flip ~%78 (15k eğitim); batch5 (k x alpha, 45k ölçek) sırada. Parametre taraması ve auto-lane kendiliğinden çalışır.
- Difüzyon modülleri dev'de: flow, TinyUNet, quant, memory, fewstep, diffusion_train.py. İlk Kaggle eğitimi: hesap 2, results/diff_run1/samples.png (CIFAR-10, 20 dk).
- Kullanıcı niyeti: ~200 insan resmiyle "çizdirmek". Uyarı: 200 resimle sıfırdan eğitim ezberler; önce genel veriyle (CIFAR/telifsiz set) ön eğitim, sonra 200'le ince ayar; ya da anlam-katmanı koşullu üretim. Gizlilik/lisans: gerçek kişi resimleri için izin gerekir.
- Sıradaki: samples.png'yi oku; anlam katmanı özelliğiyle koşullama (cond) ekle; RAM/VRAM ölçümü (peak_memory_mb) raporla; quant 8/4 bit ile boyut/hız ölç; reflow ile 1-4 adım.

## Devir notu (23 Kas gece)
- Konsey: .github/workflows/council.yml her 2 saatte; scripts/council.py 4 model paralel fikir -> eleştiri -> hakem -> TASKS.md (anlama) / docs/COUNCIL.md (difüzyon). Bekleyen tavanı 10.
- Kaggle hesap 2: diffusion_hq (35 dk) koşuyor (kaggle-run). Sonuç: results/*/results/hq/ (grid_prototype.png, metrics.json). Sonra diffusion_compose (nesne+sahne) gönder.
- Hesap 1: "Maximum batch GPU session count of 2" ile düşüyor; kaggle-collect account=1 ile takılı oturumları topla.
- GPT-4.1 (github-gpt41) kapalı: GITHUB_TOKEN çalışmadı; kullanıcı Models izinli kişisel token'ı GITHUB_MODELS_KEY olarak eklerse aç.
- Stop hook "unpushed/Unverified agent-bot" uyarıları yanlış alarm; force push yok.
- Sabah: lider tablo + konsey görevleri + hq/compose görüntüleri; kullanıcıya kısa Türkçe durum ver.

## Karar (24 Kas öğlen)
- Eğitimsiz anlama katmanı tavana geldi (%77-78.5). Karar: küçük HIZLI eğitim katmanı eklenecek (T-051 dondurulmuş özellik + baş, T-052 hızlı evrişimli ağ, ilk katman sözlükten). Hedef %94-95; ulaşınca sırayla: difüzyon optimizasyonu (hız/kalite) -> bağlama -> büyük veri seti (1M, 24 saat içinde, telifsiz).
- Difüzyon şimdilik önde değil. Kullanıcı ürünü başkaları kullansın diye yapıyor.

## Devir notu (25 Kas gece)
- Konsey KALDIRILDI (council.yml, council.py silindi; docs/COUNCIL.md geçmiş olarak durur).
- AGENTS.md: dışarıdan gelen yapay zekalar (Grok vb.) için kurallar; çekirdek dosyalara dokunmak yasak. Bu gece flow.time_schedule bozulmuştu (commit 2862a66), düzeltildi.
- Stop hook "unpushed" yanlış alarmının kökü: remote.origin.fetch yalnız main'i izliyordu; '+refs/heads/*:refs/remotes/origin/*' yapıldı, dev upstream'i ayarlı.
- Öğrenen katman: fast_convnet (ilk katman yama sözlüğünden) 40 epoch test %87.53 (rastgele başlatma %86.65). Tarama: experiments/convnet_sweep.py (80/120 epoch, genişlik 1.0/1.5) hesap 2'de koşuyor -> results/*convnet-sweep*/ (sweep.json).
- İnsan deneyi: experiments/diffusion_people.py (ConvNet özelliği -> difüzyon -> 200 Drive insan resmiyle ince ayar -> 5 yeni resim). Resimler repoya girmez; kaggle-run/collect 'people-grids' artifact'ı (1 gün) yükler. İnsan resimleri JPEG paketi (data/people200_jpeg.npz) çünkü kod paketi 1 MB'ı aşınca SaveKernel 400 veriyor.
- Bekleyen: T-051 öğrenen baş sonucu (Kaggle kuyruğunda takılmıştı), c_pd_dct_patch_dict gerçek DCT değil (fft.real), c_pd_multi_dilation k-means python döngüsü yavaş.
- Kapalı: github-gpt41 (GITHUB_TOKEN çalışmadı).
- Repo public: insan türevi resimler için repo'yu private yapmayı kullanıcıya öner.

## Devir notu — 26 Kas (gece)
- Komuta zinciri: proje sahibi -> Claude -> ajanlar/dış yapay zekalar (AGENTS.md, docs/MIMARI.md). Grok dalları GitHub'da duruyor (proxy silmeye izin vermiyor; sahibi Branches sayfasından silecek), dev/main'e girmedi.
- Sonuçlar: nesne+renk (tek vektör) sınıf %46,7 renk %100; çok tokenlı XAttn sınıf %52,8; REPA tarzı hizalama tek tohumda FD_r9 100,7 -> 82,6 (%18 iyi), ~1,5x hızlanma (tekrar doğrulanacak).
- GECE İŞLERİ (26 Kas ~01:20'de başlatıldı):
  1. Hesap 1, `kaggle/RUN_NIGHT_REPA.json` (330 dk): experiments/diffusion_repa.py, 3 tohum x kollar baseline/repa/repa_logit_edge/repa_t40 (güçlü öğretmen), 8000 adım. Sonuç: results/*agent-repa-night*/results/repa_night/metrics.json (summary alanı: fd_mean, fd_std, fd_gain_pct_vs_baseline). Bütçe dolarsa kalan kollar `skipped`.
  2. Hesap 2, `kaggle/RUN_NIGHT_TOKENS.json` (150 dk): experiments/diffusion_tokens.py, 75 dk eğitim, --sweep ile 6 (w_obj,w_col) çifti. Sonuç: results/*agent-tokens-night*.
- Zaman aşımında kaggle-collect (slug: agent-repa-night / agent-tokens-night) ile çıktı alınır.
- Sıra: sonuçlara bak -> REPA doğrulandıysa güçlü özellikle büyük ölçeğe taşı; renk/nesne dengesi için en iyi ağırlığı seç; T-055 (kenar kaybı, logit-normal) artık REPA ablasyonunda ölçülüyor.
