# Görev kuyruğu

Biçim (ajan bunu ayrıştırır; başlık satırı tam olarak böyle olmalı):

    ## T-001 | pending | Kısa başlık
    Açıklama (serbest metin).
    Dosyalar: src/foo.py, tests/test_foo.py
    Kabul: pytest geçer ve ölçüm betiği 0 ile çıkar
    Ölçüm: python experiments/measure_foo.py      (isteğe bağlı)

Durumlar: `pending` (bekliyor), `review` (kapıyı geçti, PR bekliyor), `failed` (kapıdan kaldı/reddedildi), `done` (birleştirildi; elle yazılır).

## T-000 | done | Örnek görev (şablon, çalıştırılmaz)
Bu satır yalnızca biçimi göstermek içindir.
Dosyalar: src/example.py
Kabul: -

## T-001 | done | Haar dalgacık dönüşümü (deneme görevi)
Saf numpy ile 2B Haar dalgacık dönüşümü yaz: `haar2d(img)` tek seviye (LL, LH, HL, HH döndürür) ve `ihaar2d(ll, lh, hl, hh)` ters dönüşüm. Girdi (H, W) ya da (H, W, C) float dizisi, H ve W çift olmalı; değilse ValueError fırlat. Testler: rastgele 32x32x3 görüntüde ters dönüşüm orijinali 1e-9 hata ile geri vermeli, enerji korunmalı, tek sayılı boyutta ValueError.
Dosyalar: src/haar.py, tests/test_haar.py
Kabul: pytest geçer

## T-002 | review | Ortak yardımcılar: veri yükleme, cihaz, süre ölçümü
Anlama katmanı (CIFAR-10 görüntü sınıflandırma için eğitimsiz özellik çıkarımı) paketinin temelini yaz. torch kullan, cihazdan bağımsız olsun.
Gerekenler (src/understand/common.py):
- `get_device()`: cuda varsa cuda, yoksa cpu döndürür.
- `set_seed(seed)`: random, numpy, torch tohumlarını ayarlar.
- `Timer`: bağlam yöneticisi (`with Timer() as t: ...; t.seconds`); cuda varsa ölçüm öncesi/sonrası `torch.cuda.synchronize()` çağırır.
- `load_cifar10(root, n_train, n_val, n_test, seed=0, synthetic=False)`: sözlük döndürür: `x_train, y_train, x_val, y_val, x_test, y_test`. Görüntüler float32, değer aralığı [0,1], şekil (N,3,32,32); etiketler int64 (N,). Gerçek modda `torchvision.datasets.CIFAR10(root, train=..., download=True)` kullan (torchvision importu fonksiyonun içinde, tembel). Eğitim kümesini tohumlu rastgele permütasyonla karıştır: ilk n_train görüntü eğitim, sonraki n_val görüntü doğrulama (ayrık olmalı); test kümesinden ilk n_test görüntü alınır. `synthetic=True` iken internet/torchvision gerekmeden, tohuma bağlı deterministik sahte veri üret: 10 sınıf, her sınıfın kendine özgü ortalama rengi ve ofset deseni olsun ve gürültü eklensin ki sınıflar öğrenilebilir olsun.
- src/understand/__init__.py boş olabilir.
Testler (tests/test_understand_common.py): şekiller/dtype/aralık, boyutların n_train/n_val/n_test ile uyuşması, etiketlerin 0..9 aralığında olması, aynı tohumla aynı çıktı, Timer saniyesi >= 0.
Dosyalar: src/understand/__init__.py, src/understand/common.py, tests/test_understand_common.py
Kabul: pytest geçer

## T-003 | failed | Hızlı matematik özellikleri (wavelet + kenar + renk), torch ve toplu işlem
src/understand/features_math.py yaz. `extract_math_features(x, batch_size=512)`: x float32 (N,3,32,32) [0,1]; çıktı (N,D) float32 CPU tensör (içte cihazı `get_device()` ile seç, `from src.understand.common import get_device`). Parçalar:
1) Renk: her kanalın 4x4 ızgara hücre ortalaması (48), her kanal için global std (3), ve opponent renk (R-G, (R+G)/2-B) global ortalama/std (4).
2) Haar dalgacık: gri görüntü (0.299R+0.587G+0.114B) üzerinde 3 seviye tek-seviyeli 2B Haar (LL, LH, HL, HH; ortonormal, 1/sqrt2 katsayılı), her seviyede LH/HL/HH alt bantlarının mutlak değerini 2x2 ızgarada ortala (3 alt bant x 4 hücre x 3 seviye = 36) + her seviyenin alt bant enerjisi (mutlak karelerin ortalaması, 9). Seviye girdisi bir önceki LL.
3) Kenar: gri görüntüde Sobel gx, gy (padding=1); büyüklük ve yön; yönü 8 kutuya böl (0..pi aralığı, işaretsiz) ve büyüklük ağırlıklı histogramı 4x4 ızgara hücrelerinde hesapla (8*16=128) + hücre başına ortalama büyüklük (16).
DİKKAT boyutlar: dalgacıkta her alt bant için 2x2 ızgara = 4 değer (16 DEĞİL); toplam renk 55 + dalgacık 45 + kenar 144 = 244 sütun. `feature_dim()` sabit yazılmasın, mümkünse parçaların gerçek genişliğinden hesaplansın ve her zaman çıktının gerçek genişliğine eşit olsun.
Hepsini birleştirip boyut D'yi `feature_dim()` fonksiyonuyla ver. Hepsi vektörleştirilmiş torch işlemleri olsun (Python döngüsü yalnız batch üzerinde).
Testler (tests/test_understand_features_math.py): çıktı şekli (N, feature_dim()), sonlu değerler, aynı girdi aynı çıktı, batch_size 3 ile 100'ün sonuçları aynı (atol 1e-5), sabit renkli görüntüde kenar ve dalgacık özellikleri sıfır, yatay çizgili görüntüde dikey yön kutusunun baskın olması.
Dosyalar: src/understand/features_math.py, tests/test_understand_features_math.py
Kabul: pytest geçer

## T-004 | review | Eğitimsiz yama sözlüğü (beyazlatılmış k-means), torch
src/understand/patch_dict.py yaz (Coates & Ng tarzı). Gerekenler:
- `sample_patches(x, n_patches, patch=6, seed=0)`: x (N,3,32,32); rastgele konumlardan yama al, (M, 3*patch*patch) döndür; her yamayı kendi içinde normalize et: `(p - p.mean()) / sqrt(p.var() + 0.01)`.
- `fit_whitening(P, eps=0.1)`: ZCA beyazlatma; (mean, W) döndür (özdeğer ayrışımı, float64 hesapla, float32 döndür).
- `kmeans(P, k, iters=20, seed=0)`: Lloyd, cihazda (`get_device()`), rastgele yama ile başlat, boş kümeleri rastgele yamayla yeniden başlat; (k, D) merkez döndür.
- `class PatchDictionary(k=400, patch=6, stride=1, pool=3, n_patches=50000, seed=0)` metotları: `fit(x_train)` (yama örnekle, beyazlat, kmeans), `transform(x, batch_size=256)` → (N, k*pool*pool) float32 CPU. Kodlama: görüntüdeki her konumdaki yamayı (F.unfold ile) normalize et, beyazlat, merkezlere uzaklık z_k hesapla (||x||^2 - 2 x.c + ||c||^2 kökü), "üçgen" aktivasyon f_k = max(0, mean_k(z) - z_k); sonra uzamsal olarak pool x pool bölgeye ortalama havuzla (adaptive_avg_pool2d).
Testler (tests/test_understand_patch_dict.py), çok küçük veriyle (ör. 64 görüntü, k=8, n_patches=500): şekiller, aynı tohum aynı sözlük, transform çıktısı sonlu ve negatif olmayan, fit_whitening testi: eps=1e-3 ile beyazlatılmış yamaların kovaryansı birim matrise atol=0.1 içinde yakın olmalı (eps=0.1 gibi büyük eps köşegeni 1'in altına çeker, test için kullanma; kovaryansı (Pw.T @ Pw)/M ile hesapla, Pw ortalaması çıkarılmış beyazlatılmış yamalar).
Dosyalar: src/understand/patch_dict.py, tests/test_understand_patch_dict.py
Kabul: pytest geçer

## T-005 | review | Kapalı biçimli ridge sınıflandırıcı ve özellik yardımcıları
src/understand/probe.py yaz (torch, cihazdan bağımsız). Gerekenler:
- `signed_sqrt(X)`: sign(X)*sqrt(|X|).
- `Standardizer`: `fit(X)` ortalama/std (std+1e-6) saklar, `transform(X)`.
- `class RidgeProbe`: `fit(X, y, lams)`: X (N,D) float32, y int64 (N,), 10 sınıf için one-hot hedef (-1/+1 veya 0/1, seç ve dokümante et). Özellikleri ortala (bias için). XtX ve XtY'yi float64 ile hesapla, `torch.linalg.eigh` ile XtX'i bir kez ayrıştır ve verilen her lambda için W'yi bu ayrışımdan ucuzca hesapla (lams listesi; her biri için W sakla). Verimlilik için W = (eigvecs * (1/(eigvals+lam))) @ (eigvecs.T @ XtY) hesapla, `torch.diag` ile DxD matris kurma. DTYPE: ağırlıkları ve bias'ı float64 çözümden sonra `.float()` ile float32'ye çevirip sakla; predict içinde X'i de float32 al ve cihaza taşı (X.to(device=..., dtype=torch.float32)). Tahminde bias olarak Y ortalamasını (sınıf önsel oranını) logit'lere ekle. `predict(X, lam)` ve `accuracy(X, y, lam)` metotları.
- `select_and_score(Xtr, ytr, Xval, yval, Xte, yte, lams)`: tüm lambdaları doğrulama kümesinde dene, en iyisini seç, SADECE o lambda ile test doğruluğunu hesapla; sözlük döndür: `best_lam, val_acc_by_lam, val_acc, test_acc`.
Testler (tests/test_understand_probe.py): signed_sqrt işareti korur ve sqrt(|x|) verir; ayrılabilir sentetik veride doğruluk > 0.95. Sentetik veri: 4 sınıf, 20 boyut, sınıf ortalamaları `torch.randn(4, 20, generator=g) * 3` (ortalamalar ASLA tek bir doğru üzerinde sıralı olmasın: tek doğru üstünde 3+ sınıf varsa one-hot ridge regresyonunda ortadaki sınıf 'maskelenir' ve doğruluk düşer), her örnek = ortalama + `torch.randn` gürültü (std 1), sabit tohumlu `torch.Generator`; testlerde lambda olarak 0.0 KULLANMA, [0.1, 1.0, 10.0] kullan; select_and_score'un best_lam'ı lams içinden gelir; büyük lambda ile ağırlıklar küçülür (norm azalır).
Dosyalar: src/understand/probe.py, tests/test_understand_probe.py
Kabul: pytest geçer

## T-006 | done | CIFAR-10 anlama katmanı deney betiği (elle yazıldı; ajan sürümü sahteydi, PR #5 kapatıldı)
experiments/run_cifar_understand.py yaz. En başta repo kökünü `sys.path`'e ekle (`Path(__file__).resolve().parent.parent`) ki `from src.understand...` içe aktarmaları Kaggle'da da çalışsın. argparse: `--n-train 5000 --n-val 1000 --n-test 2000 --k 400 --patch 6 --pool 3 --stride 1 --seed 0 --synthetic --tag run --out-dir results --data-root ./data`. Akış: `load_cifar10` -> üç özellik kümesi için doğruluk hesapla: `math` (extract_math_features), `patch` (PatchDictionary; fit yalnız eğitimde), `both` (ikisi birleşik) -> her küme için signed_sqrt, Standardizer (yalnız eğitimde fit), lams = [1e-2,1e-1,1,10,100,1000,1e4] ile `select_and_score`. Her aşamanın süresini `Timer` ile ölç (özellik çıkarma ms/görüntü olarak da). Sonucu `results/understand_<tag>.json` (n'ler, k, cihaz adı, kümeye göre val/test doğruluk, best_lam, süreler) olarak yaz ve ekrana okunur bir tablo yazdır. Test kümesini sadece select_and_score içinde son rapor için kullan.
Dosyalar: experiments/run_cifar_understand.py
Ölçüm: python experiments/run_cifar_understand.py --synthetic --n-train 300 --n-val 100 --n-test 100 --k 16 --patch 6 --pool 2 --tag smoke --out-dir /tmp/smoke_results
Kabul: ölçüm betiği 0 ile çıkar

## T-007 | done | Hızlı matematik özellikleri (wavelet + kenar + renk), torch ve toplu işlem
src/understand/features_math.py yaz. `extract_math_features(x, batch_size=512)`: x float32 (N,3,32,32) [0,1]; çıktı (N,D) float32 CPU tensör (içte cihazı `get_device()` ile seç, `from src.understand.common import get_device`). Parçalar:
1) Renk: her kanalın 4x4 ızgara hücre ortalaması (48), her kanal için global std (3), ve opponent renk (R-G, (R+G)/2-B) global ortalama/std (4).
2) Haar dalgacık: gri görüntü (0.299R+0.587G+0.114B) üzerinde 3 seviye tek-seviyeli 2B Haar (LL, LH, HL, HH; ortonormal, 1/sqrt2 katsayılı), her seviyede LH/HL/HH alt bantlarının mutlak değerini 2x2 ızgarada ortala (3 alt bant x 4 hücre x 3 seviye = 36) + her seviyenin alt bant enerjisi (mutlak karelerin ortalaması, 9). Seviye girdisi bir önceki LL.
3) Kenar: gri görüntüde Sobel gx, gy (padding=1); büyüklük ve yön; yönü 8 kutuya böl (0..pi aralığı, işaretsiz) ve büyüklük ağırlıklı histogramı 4x4 ızgara hücrelerinde hesapla (8*16=128) + hücre başına ortalama büyüklük (16).
DİKKAT boyutlar: dalgacıkta her alt bant için 2x2 ızgara = 4 değer (16 DEĞİL); toplam renk 55 + dalgacık 45 + kenar 144 = 244 sütun. SINIR İPUCU: Sobel'de sıfır dolgu (zero padding) sabit görüntüde sınırda sahte kenar üretir; `F.pad(gray, (1,1,1,1), mode='replicate')` ile dolgula, conv2d'yi padding=0 ile çağır ki sabit görüntüde kenar özellikleri tam sıfır çıksın. Sabit görüntü testi YALNIZ ilk 55 sütundan (renk) sonraki sütunları (dalgacık+kenar, 55:) sıfır kabul etmeli; renk sütunları sıfır olmaz. Dalgacık enerjileri ve mutlak değer ortalamaları da sabit girdide sıfırdır (LL hariç; LL özelliklere girmiyor).
TENSÖR İPUCU: ızgara ortalaması için x.view(N,3,4,8,4,8) yap ve ortalamayı eksen (3,5) üzerinden al (eksen numaralarını 6 boyutlu tensöre göre say; en büyük eksen 5'tir). Dalgacıkta bir seviye çıktısı (N,1,h,w) ise 2x2 hücre için view(N,2,h//2,2,w//2) ve ortalama eksen (2,4). Her parçayı yazdıktan sonra şeklini kafanda doğrula; testler şekilleri sıkı kontrol eder.
`feature_dim()` sabit yazılmasın, mümkünse parçaların gerçek genişliğinden hesaplansın ve her zaman çıktının gerçek genişliğine eşit olsun.
Hepsini birleştirip boyut D'yi `feature_dim()` fonksiyonuyla ver. Hepsi vektörleştirilmiş torch işlemleri olsun (Python döngüsü yalnız batch üzerinde).
Testler (tests/test_understand_features_math.py): çıktı şekli (N, feature_dim()), sonlu değerler, aynı girdi aynı çıktı, batch_size 3 ile 100'ün sonuçları aynı (atol 1e-5), sabit renkli görüntüde kenar ve dalgacık özellikleri sıfır, yatay çizgili görüntüde dikey yön kutusunun baskın olması.
Dosyalar: src/understand/features_math.py, tests/test_understand_features_math.py
Kabul: pytest geçer

## T-010 | done | Çok ölçekli yama sözlüğü (şerit: deepseek)
experiments/plugins/pd_multiscale.py yaz. Eklenti sözleşmesi: modül `build(params)` döndürür; dönen nesnede `fit(x_train)` (etiket YOK, self döndür) ve `transform(x)->(N,D) float32 CPU tensör` olsun; x float32 (N,3,32,32) [0,1]. D <= 16384. Modül düzeyinde `SMOKE_PARAMS` sözlüğü ver (küçük, CPU'da saniyeler içinde biten parametreler). Cihazdan bağımsız (cuda varsa cuda), torchvision içe aktarma YOK, `from src.understand.patch_dict import ...` ve `from src.understand.common import get_device` serbest. Referans için patchdict.py'ye bak (bağlam dosyaları). Yalnız bu tek dosyayı yaz; test dosyası yazma (tests/test_plugins.py her eklentiyi otomatik dener). YÖNTEM: iki PatchDictionary kullan: patch=5 (k=800) ve patch=8 (k=800), pool=2; ikisinin çıktısını yan yana birleştir (torch.cat dim=1). fit'te ikisini de x_train üzerinde fit et. params: k, patch_small, patch_large, pool, n_patches, seed okunabilsin.
Sağlayıcı: deepseek
Bağlam: experiments/plugins/patchdict.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_multiscale.py
Kabul: pytest geçer

## T-011 | done | Yumuşak eşikli kodlayıcı (relu(Wx-alpha)) (şerit: groq)
experiments/plugins/pd_softthresh.py yaz. Eklenti sözleşmesi: modül `build(params)` döndürür; dönen nesnede `fit(x_train)` (etiket YOK, self döndür) ve `transform(x)->(N,D) float32 CPU tensör` olsun; x float32 (N,3,32,32) [0,1]. D <= 16384. Modül düzeyinde `SMOKE_PARAMS` sözlüğü ver (küçük, CPU'da saniyeler içinde biten parametreler). Cihazdan bağımsız (cuda varsa cuda), torchvision içe aktarma YOK, `from src.understand.patch_dict import ...` ve `from src.understand.common import get_device` serbest. Referans için patchdict.py'ye bak (bağlam dosyaları). Yalnız bu tek dosyayı yaz; test dosyası yazma (tests/test_plugins.py her eklentiyi otomatik dener). YÖNTEM: PatchDictionary'nin centroids_/mean_/W_ özelliklerini fit sonrası kullan. Kendi transform'unu yaz: unfold ile yamaları çıkar, yama başına normalize et ((p-mean)/sqrt(var+0.01)), beyazlat ((p-mean_)@W_.T), `a = patches @ centroids.T`, `f = relu(a - alpha)` (alpha=0.25 varsayılan, parametre), sonra 2x2 ortalama havuz (adaptive_avg_pool2d) -> (N, k*4). Pozitif ve negatif kodlar için ayrı iki kanal kullan: cat([relu(a-alpha), relu(-a-alpha)]) -> boyut 2*k*4 (k=1000 varsayılan ise 8000). Batch'li çalış (256).
Sağlayıcı: groq
Bağlam: experiments/plugins/patchdict.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_softthresh.py
Kabul: pytest geçer

## T-012 | done | Çevirme ile genişletilmiş yama sözlüğü (şerit: cohere)
experiments/plugins/pd_flip.py yaz. Eklenti sözleşmesi: modül `build(params)` döndürür; dönen nesnede `fit(x_train)` (etiket YOK, self döndür) ve `transform(x)->(N,D) float32 CPU tensör` olsun; x float32 (N,3,32,32) [0,1]. D <= 16384. Modül düzeyinde `SMOKE_PARAMS` sözlüğü ver (küçük, CPU'da saniyeler içinde biten parametreler). Cihazdan bağımsız (cuda varsa cuda), torchvision içe aktarma YOK, `from src.understand.patch_dict import ...` ve `from src.understand.common import get_device` serbest. Referans için patchdict.py'ye bak (bağlam dosyaları). Yalnız bu tek dosyayı yaz; test dosyası yazma (tests/test_plugins.py her eklentiyi otomatik dener). YÖNTEM: PatchDictionary(k=1600, pool=2) kur. fit'te eğitim görüntülerini yatay çevirmeyle ikiye katlayıp (torch.cat([x, x.flip(3)])) sözlüğü bunun üzerinde öğren. transform'da orijinal ve yatay çevrilmiş görüntünün özelliklerini ortalayarak (ya da elementwise max) döndür (boyut k*pool*pool). params: k, pool, n_patches, seed, mode ('mean' veya 'max').
Sağlayıcı: cohere
Bağlam: experiments/plugins/patchdict.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_flip.py
Kabul: pytest geçer

## T-013 | done | Yama özellikleri + rastgele ReLU projeksiyonu (şerit: nvidia)
experiments/plugins/pd_randproj.py yaz. Eklenti sözleşmesi: modül `build(params)` döndürür; dönen nesnede `fit(x_train)` (etiket YOK, self döndür) ve `transform(x)->(N,D) float32 CPU tensör` olsun; x float32 (N,3,32,32) [0,1]. D <= 16384. Modül düzeyinde `SMOKE_PARAMS` sözlüğü ver (küçük, CPU'da saniyeler içinde biten parametreler). Cihazdan bağımsız (cuda varsa cuda), torchvision içe aktarma YOK, `from src.understand.patch_dict import ...` ve `from src.understand.common import get_device` serbest. Referans için patchdict.py'ye bak (bağlam dosyaları). Yalnız bu tek dosyayı yaz; test dosyası yazma (tests/test_plugins.py her eklentiyi otomatik dener). YÖNTEM: PatchDictionary(k=800, pool=2) özelliklerini al (D=3200), signed_sqrt uygula, sonra sabit tohumlu rastgele Gauss matris R (D x 6000)/sqrt(D) ile projekte edip relu uygula, çıktıyı orijinal özelliklerle cat et (toplam 9200). R'yi fit'te üret (torch.Generator tohumlu, CPU'da üret sonra cihaza taşı). params: k, pool, n_random, seed.
Sağlayıcı: nvidia
Bağlam: experiments/plugins/patchdict.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_randproj.py
Kabul: pytest geçer

## T-014 | done | Yumuşak eşik + çok ölçekli (şerit: deepseek)
experiments/plugins/pd_soft_multiscale.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm cihaz/dtype uyumunu kendin sağla (tensörleri aynı cihaza taşı). Şu an LİDER yöntem bağlamdaki pd_softthresh.py (%73.6): onu içe aktarıp/uzatıp aşağıdaki değişikliği yap. Yalnız bu dosyayı yaz. YÖNTEM: SoftThreshFeatures (pd_softthresh) iki örnek: patch=5 ve patch=8 (k=1000, alpha=0.25, pool=2); çıktıları cat et. params: k, alpha, patch_small, patch_large, pool, n_patches, seed.
Sağlayıcı: deepseek
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_soft_multiscale.py
Kabul: pytest geçer

## T-015 | done | Yumuşak eşik + yatay çevirme (şerit: cohere)
experiments/plugins/pd_soft_flip.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm cihaz/dtype uyumunu kendin sağla (tensörleri aynı cihaza taşı). Şu an LİDER yöntem bağlamdaki pd_softthresh.py (%73.6): onu içe aktarıp/uzatıp aşağıdaki değişikliği yap. Yalnız bu dosyayı yaz. YÖNTEM: SoftThreshFeatures sözlüğünü x_train ve x_train.flip(3) birleşimi üzerinde fit et; transform'da orijinal ve çevrilmiş görüntü özelliklerini ortala. params: k=1000, alpha, pool, n_patches, seed.
Sağlayıcı: cohere
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_soft_flip.py
Kabul: pytest geçer

## T-016 | review | Yumuşak eşik + uzamsal piramit havuzlama (şerit: nvidia)
experiments/plugins/pd_soft_pyramid.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm cihaz/dtype uyumunu kendin sağla (tensörleri aynı cihaza taşı). Şu an LİDER yöntem bağlamdaki pd_softthresh.py (%73.6): onu içe aktarıp/uzatıp aşağıdaki değişikliği yap. Yalnız bu dosyayı yaz. YÖNTEM: yumuşak eşik kodlarını (pos ve neg kanal, (B,2k,H,W)) hem 2x2 hem 4x4 adaptive_avg_pool2d ile havuzla ve cat et (boyut 2k*(4+16); k=500 ise 10000). params: k=500, alpha, n_patches, seed. D<=16384 kuralına dikkat.
Sağlayıcı: nvidia
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_soft_pyramid.py
Kabul: pytest geçer

## T-017 | done | Yumuşak eşik + daha iyi k-means ve beyazlatma ayarı (şerit: groq)
experiments/plugins/pd_soft_tuned.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm cihaz/dtype uyumunu kendin sağla (tensörleri aynı cihaza taşı). Şu an LİDER yöntem bağlamdaki pd_softthresh.py (%73.6): onu içe aktarıp/uzatıp aşağıdaki değişikliği yap. Yalnız bu dosyayı yaz. YÖNTEM: SoftThreshFeatures'ı uzat ama sözlüğü kendin kur: yama örneklemesi için src.understand.patch_dict.sample_patches, beyazlatma eps parametresi (fit_whitening eps: 0.05/0.1/0.3 denenebilsin, varsayılan 0.1), k-means iterasyonu 40 (kmeans iters parametresi). Kodlayıcı pd_softthresh ile aynı (pos/neg, alpha=0.25). params: k=1000, eps, iters, alpha, n_patches, seed.
Sağlayıcı: groq
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_soft_tuned.py
Kabul: pytest geçer

## T-018 | done | İki katmanlı eğitimsiz sözlük (şerit: gemini)
experiments/plugins/pd_twolayer.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; cihaz/dtype uyumunu kendin sağla. Eğitim YOK (sinir ağı eğitme, gradyan yok): yalnız sabit matematik + etiketsiz k-means sözlüğü. Mevcut lider yöntem bağlamdaki pd_softthresh.py (%73.6, pos/neg yumuşak eşik, 2x2 havuz); onu yeniden kullan/uzat. Yalnız bu dosyayı yaz. YÖNTEM: 1. katman: SoftThreshFeatures benzeri kodlama ama havuzlamadan önce (B,2k1,H,W) harita; 2x2 stride-2 ortalama havuzla (boyut yarıya). 2. katman: bu haritadan 3x3 komşuluk yamaları (kanal boyunca birleşik) çıkar, etiketsiz k-means sözlüğü (k2=400) kur (örnekleme + basit beyazlatma/normalizasyon), yumuşak eşik kodla, 2x2 havuzla ve nihai özellik olarak yalnız 2. katman ile 1. katmanın 2x2 havuzlu halini cat et. params: k1=400, k2=400, alpha, n_patches, seed. D<=16384 kuralı.
Sağlayıcı: gemini
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_twolayer.py
Kabul: pytest geçer

## T-019 | done | Seyrek kodlama: yama başına en iyi t kod (şerit: openrouter)
experiments/plugins/pd_topt.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; cihaz/dtype uyumunu kendin sağla. Eğitim YOK (sinir ağı eğitme, gradyan yok): yalnız sabit matematik + etiketsiz k-means sözlüğü. Mevcut lider yöntem bağlamdaki pd_softthresh.py (%73.6, pos/neg yumuşak eşik, 2x2 havuz); onu yeniden kullan/uzat. Yalnız bu dosyayı yaz. YÖNTEM: soft threshold yerine yama başına yalnız en büyük t (varsayılan 8) pozitif ve negatif aktivasyonu tut (torch.topk), geri kalanı 0 yap (|a| üzerinden). Sonra 2x2 ortalama havuz. params: k=1000, t, patch, pool, n_patches, seed.
Sağlayıcı: openrouter
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_topt.py
Kabul: pytest geçer

## T-020 | done | Ortalama + maksimum havuzlama ve güç normalizasyonu (şerit: groq-qwen)
experiments/plugins/pd_maxmean.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; cihaz/dtype uyumunu kendin sağla. Eğitim YOK (sinir ağı eğitme, gradyan yok): yalnız sabit matematik + etiketsiz k-means sözlüğü. Mevcut lider yöntem bağlamdaki pd_softthresh.py (%73.6, pos/neg yumuşak eşik, 2x2 havuz); onu yeniden kullan/uzat. Yalnız bu dosyayı yaz. YÖNTEM: yumuşak eşik kodlarını (pos/neg) 2x2 ortalama havuz VE 2x2 maksimum havuz ile al, ikisini cat et (boyut 2*k*4*2; k=500 -> 8000 tutacak şekilde ayarla). Havuzlamadan sonra sqrt (güç normalizasyonu) uygula. params: k=500, alpha, n_patches, seed.
Sağlayıcı: groq-qwen
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_maxmean.py
Kabul: pytest geçer

## T-021 | review | Çok tohumlu/ölçekli sözlük topluluğu (şerit: nvidia-nemotron-nano)
experiments/plugins/pd_ensemble.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; cihaz/dtype uyumunu kendin sağla. Eğitim YOK (sinir ağı eğitme, gradyan yok): yalnız sabit matematik + etiketsiz k-means sözlüğü. Mevcut lider yöntem bağlamdaki pd_softthresh.py (%73.6, pos/neg yumuşak eşik, 2x2 havuz); onu yeniden kullan/uzat. Yalnız bu dosyayı yaz. YÖNTEM: 3 bağımsız SoftThreshFeatures (farklı seed ve patch=5,6,7; her biri k=400, pool=2) kur, fit'te her birini x_train'de fit et, transform çıktılarını cat et (3*2*400*4=9600). params: k, alpha, n_patches, seed.
Sağlayıcı: nvidia-nemotron-nano
Bağlam: experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_ensemble.py
Kabul: pytest geçer

## T-022 | done | Difüzyon: flow matching kaybı ve örnekleyiciler (şerit: groq)
Önce docs/DIFFUSION_SPEC.md'yi oku ve imzalara BİREBİR uy. Cihazdan bağımsız (CPU smoke testi <20 sn), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK. Yalnız aşağıdaki Dosyalar'daki dosyaları yaz (başka modülü yeniden yazma, imzaya göre içe aktar). src/diffusion/flow.py: flow_matching_loss, sample_euler, sample_heun, time_schedule (SPEC'teki imzalar). x0~N(0,I), t~U(0,1), xt=(1-t)x0+t x1, hedef x1-x0. Örnekleyiciler t=0'dan 1'e entegre eder, generator ile tekrarlanabilir. Test: sabit hız alanı (model her yerde x1-x0 sabitini döndüren sahte model) ile 1 adımda doğru sonuç; kayıp skaler ve türevlenebilir; schedule monoton ve uçları 0 ve 1.
Sağlayıcı: groq-gpt
Bağlam: docs/DIFFUSION_SPEC.md
Dosyalar: src/diffusion/flow.py, tests/test_diffusion_flow.py
Kabul: pytest geçer

## T-023 | done | Difüzyon: küçük, VRAM dostu U-Net (şerit: nvidia)
Önce docs/DIFFUSION_SPEC.md'yi oku ve imzalara BİREBİR uy. Cihazdan bağımsız (CPU smoke testi <20 sn), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK. Yalnız aşağıdaki Dosyalar'daki dosyaları yaz (başka modülü yeniden yazma, imzaya göre içe aktar). src/diffusion/model.py: TinyUNet ve count_params (SPEC'teki imzalar). 3 seviye (32/64/128 kanal varsayılan), GroupNorm, sinüs zaman gömmesi, attention yalnız attn_res çözünürlüğünde ve F.scaled_dot_product_attention ile, checkpoint=True ise torch.utils.checkpoint, isteğe bağlı sınıf gömmesi (n_classes>0). Parametre < 8M. Test: çıktı şekli girdiyle aynı, geri yayılım çalışır, checkpoint=True ve False aynı çıktıyı verir (aynı tohum), n_classes>0 ile cond kabul eder.
Sağlayıcı: groq-qwen
Bağlam: docs/DIFFUSION_SPEC.md
Dosyalar: src/diffusion/model.py, tests/test_diffusion_model.py
Kabul: pytest geçer

## T-024 | done | Difüzyon: eğitim sonrası 8/4-bit ağırlık nicemleme (VRAM düşürücü) (şerit: groq)
Önce docs/DIFFUSION_SPEC.md'yi oku ve imzalara BİREBİR uy. Cihazdan bağımsız (CPU smoke testi <20 sn), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK. Yalnız aşağıdaki Dosyalar'daki dosyaları yaz (başka modülü yeniden yazma, imzaya göre içe aktar). src/diffusion/quant.py: quantize_weights, model_bytes, max_error (SPEC'teki imzalar). Linear ve Conv2d ağırlıklarını simetrik, kanal başına ölçekli 8 veya 4 bit nicemle; 4 bit değerleri int8 içinde iki-bir-arada paketle (gerçek bellek kazancı için); forward'da anında dequant (cihaz ve dtype uyumlu). skip listesindeki isimli katmanlar atlanır. Test: küçük bir nn.Sequential (Conv2d+Linear) ile 8 bit hata < 0.02, 4 bit hata < 0.2 (göreli), model_bytes 8 bitte fp32'nin ~%27'si altında, 4 bitte ~%15'i altında.
Sağlayıcı: groq-gpt
Bağlam: docs/DIFFUSION_SPEC.md
Dosyalar: src/diffusion/quant.py, tests/test_diffusion_quant.py
Kabul: pytest geçer

## T-025 | done | Difüzyon: bellek/hız yardımcıları (autocast, EMA, tepe bellek) (şerit: groq)
Önce docs/DIFFUSION_SPEC.md'yi oku ve imzalara BİREBİR uy. Cihazdan bağımsız (CPU smoke testi <20 sn), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK. Yalnız aşağıdaki Dosyalar'daki dosyaları yaz (başka modülü yeniden yazma, imzaya göre içe aktar). src/diffusion/memory.py: autocast_ctx, EMA, peak_memory_mb, enable_channels_last (SPEC'teki imzalar). autocast_ctx cuda'da bf16 destekliyse bf16 yoksa fp16, cpu'da nullcontext. EMA: parametre ve buffer kopyalar, update ve copy_to. Test: EMA decay=0 iken hedef modele eşitlenir, decay=1 iken değişmez; autocast_ctx('cpu') hata vermez; enable_channels_last Conv2d modelini bozmaz.
Sağlayıcı: groq-qwen
Bağlam: docs/DIFFUSION_SPEC.md
Dosyalar: src/diffusion/memory.py, tests/test_diffusion_memory.py
Kabul: pytest geçer

## T-026 | done | Difüzyon: az adımlı örnekleme için reflow ve tutarlılık damıtması (şerit: cohere)
Önce docs/DIFFUSION_SPEC.md'yi oku ve imzalara BİREBİR uy. Cihazdan bağımsız (CPU smoke testi <20 sn), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK. Yalnız aşağıdaki Dosyalar'daki dosyaları yaz (başka modülü yeniden yazma, imzaya göre içe aktar). src/diffusion/fewstep.py: reflow_pairs, reflow_loss, consistency_distill_loss (SPEC'teki imzalar; flow.py'den sample_euler içe aktar). Amaç: öğretmen 8-16 adımlı, öğrenci 1-4 adımda iyi örnek versin. Test: sahte öğretmenle reflow_pairs şekilleri doğru, reflow_loss skaler ve türevlenebilir, consistency_distill_loss skaler ve ema_student'a gradyan akmaz.
Sağlayıcı: cohere
Bağlam: docs/DIFFUSION_SPEC.md
Dosyalar: src/diffusion/fewstep.py, tests/test_diffusion_fewstep.py
Kabul: pytest geçer

## T-027 | done | Difüzyon: eğitim betiği (AMP, checkpoint, EMA, süre bütçesi, ölçümler) (şerit: groq)
Önce docs/DIFFUSION_SPEC.md'yi oku ve imzalara BİREBİR uy. Cihazdan bağımsız (CPU smoke testi <20 sn), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK. Yalnız aşağıdaki Dosyalar'daki dosyaları yaz (başka modülü yeniden yazma, imzaya göre içe aktar). experiments/diffusion_train.py: main(argv=None) (SPEC'te tarif edilen argümanlar). CIFAR-10'u torchvision'sız yükleme için experiments/ içindeki mevcut yükleyicilere (run_cifar_understand.py) bak ve aynı yolu kullan; --smoke ise sentetik rastgele veri. TinyUNet + flow_matching_loss + EMA + autocast_ctx + isteğe bağlı gradient checkpoint. metrics.json: kayıp eğrisi, adım/sn, peak_memory_mb, param sayısı, model_bytes (quantize öncesi ve sonrası), samples.png (8 adım Heun örneği). --time-budget-min dolunca temiz bitir. Test: --smoke ile 5 adım koşar ve metrics.json'u üretir.
Sağlayıcı: groq-gpt
Bağlam: docs/DIFFUSION_SPEC.md, experiments/run_cifar_understand.py
Dosyalar: experiments/diffusion_train.py, tests/test_diffusion_train.py
Kabul: pytest geçer

## T-028 | done | Difüzyon fikir listesi: VRAM düşürme ve hızlandırma (ajanın kendi düşüncesi) (şerit: openrouter)
docs/DIFFUSION_SPEC.md'yi ve docs/IDEAS.md'nin biçimini oku. Yalnız docs/IDEAS_DIFFUSION.md yaz: CIFAR-10 ölçeğinde, T4'te doğrulanabilir, KENDİN düşündüğün en fazla 6 özgün fikir (VRAM düşürme, daha az adım, daha hızlı eğitim, anlama katmanını (pd_soft_flip özellikleri) koşullandırmada kullanma). Her fikir: 1) gerekçe 2) hangi dosyada nasıl uygulanır (SPEC'teki modüllere göre) 3) nasıl ölçülür (hangi metrik). Hazır, bilinen teknikleri (SDPA, bf16, int8, reflow) tekrar listeleme; yeni birleşimlere odaklan.
Sağlayıcı: openrouter
Bağlam: docs/DIFFUSION_SPEC.md
Dosyalar: docs/IDEAS_DIFFUSION.md
Kabul: pytest geçer

## T-029 | review | Lider pd_soft_flip + uzamsal piramit + çok ölçek birleşimi (şerit: gemini)
experiments/plugins/pd_flip_pyramid.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=16384; modül düzeyinde küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; cihaz/dtype uyumunu kendin sağla. Eğitim YOK (sinir ağı eğitme, gradyan yok). Şu an LİDER yöntem bağlamdaki pd_soft_flip.py (test %77.06). Onu içe aktar/uzat. Yalnız bu dosyayı yaz. YÖNTEM: pd_soft_flip özellik haritasını (pos/neg kodlar, havuzlamadan önce) hem 2x2 hem 3x3 adaptive_avg_pool2d ile havuzla ve cat et; D<=16384 olacak şekilde k'yı ayarla (örn. k=600, 2*k*(4+9)=15600). params: k, alpha, n_patches, seed.
Sağlayıcı: gemini
Bağlam: experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_flip_pyramid.py
Kabul: pytest geçer

## T-030 | cancelled | Token tasarrufu: ajan hattını daha az token ile çalıştırma önerileri (şerit: groq)
Yalnız docs/TOKEN_TASARRUFU.md yaz. scripts/run_task.py, scripts/llm_router.py ve config/providers.yaml'ı oku (değiştirme). Bu hattın günlük token/istek limitleri düşük ve ücretsiz. Kendi düşünceninle EN FAZLA 8 somut, uygulanabilir öneri yaz: bağlam dosyalarını kırpma/özetleme, yalnız ilgili fonksiyonları gönderme, çıktıyı diff olarak isteme, kısa sistem istemi, başarısız denemede tüm bağlamı tekrar göndermeme, ucuz/küçük modeli önce deneyip büyüğe geçme (groq2-gpt-oss-20b gibi), görev başına token bütçesi, sonuç önbelleği. Her öneri: 1) tahmini tasarruf yüzdesi ve neden 2) hangi dosyada/nasıl uygulanır 3) riski. Sonda öncelik sırasına dizilmiş kısa liste ver.
Sağlayıcı: groq
Bağlam: scripts/run_task.py, scripts/llm_router.py, config/providers.yaml
Dosyalar: docs/TOKEN_TASARRUFU.md
Kabul: pytest geçer

## T-031 | done | Anlama katmanı fikir turu: gpt-oss-120b (şerit: groq)
Yalnız KENDİ dosyanı yaz (başka dosyaya dokunma). Bağlam: BOMU anlama katmanı, eğitimsiz (sinir ağı eğitimi YOK, gradyan YOK; yalnız sabit matematik, etiketsiz k-means/GMM, kapalı biçimli ridge/lojistik probe). CIFAR-10 linear probe: lider pd_soft_flip test %77.06, hedef %80+ (sonra %90). results/LEADERBOARD.md ve docs/ILERLEME.md'yi oku. Görev: anlama katmanını GÜÇLENDİRMEK için KENDİN düşündüğün EN FAZLA 5 özgün, henüz denenmemiş fikir yaz (docs/IDEAS.md ve mevcut eklentilerde olanları TEKRARLAMA). Her fikir: 1) neden işe yarar (kısa) 2) tam uygulama tarifi (hangi dosya, hangi sınıf, parametreler, D<=16384) 3) beklenen kazanç ve risk 4) nasıl ölçülür. Sonda en umut verici 2 fikri 'ÖNCELİK' diye işaretle. Bakış açın: Görüntü istatistikleri ve klasik bilgisayarlı görü (HOG/LBP/Fisher vektörü, renk uzayları, doku).
Sağlayıcı: groq-gpt
Bağlam: docs/IDEAS.md, docs/ILERLEME.md, results/LEADERBOARD.md, experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py
Dosyalar: docs/IDEAS_ANLAMA_groq.md
Kabul: pytest geçer

## T-032 | done | Anlama katmanı fikir turu: Nemotron Ultra (şerit: openrouter)
Yalnız KENDİ dosyanı yaz (başka dosyaya dokunma). Bağlam: BOMU anlama katmanı, eğitimsiz (sinir ağı eğitimi YOK, gradyan YOK; yalnız sabit matematik, etiketsiz k-means/GMM, kapalı biçimli ridge/lojistik probe). CIFAR-10 linear probe: lider pd_soft_flip test %77.06, hedef %80+ (sonra %90). results/LEADERBOARD.md ve docs/ILERLEME.md'yi oku. Görev: anlama katmanını GÜÇLENDİRMEK için KENDİN düşündüğün EN FAZLA 5 özgün, henüz denenmemiş fikir yaz (docs/IDEAS.md ve mevcut eklentilerde olanları TEKRARLAMA). Her fikir: 1) neden işe yarar (kısa) 2) tam uygulama tarifi (hangi dosya, hangi sınıf, parametreler, D<=16384) 3) beklenen kazanç ve risk 4) nasıl ölçülür. Sonda en umut verici 2 fikri 'ÖNCELİK' diye işaretle. Bakış açın: Matematiksel/kuramsal: kernel yöntemleri, rastgele özellikler, ortogonal dönüşümler, whitening/PCA, topluluk (ensemble) kuramı.
Sağlayıcı: openrouter-nemotron-ultra
Bağlam: docs/IDEAS.md, docs/ILERLEME.md, results/LEADERBOARD.md, experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py
Dosyalar: docs/IDEAS_ANLAMA_ultra.md
Kabul: pytest geçer

## T-033 | done | Anlama katmanı fikir turu: Nemotron Super (şerit: nvidia)
Yalnız KENDİ dosyanı yaz (başka dosyaya dokunma). Bağlam: BOMU anlama katmanı, eğitimsiz (sinir ağı eğitimi YOK, gradyan YOK; yalnız sabit matematik, etiketsiz k-means/GMM, kapalı biçimli ridge/lojistik probe). CIFAR-10 linear probe: lider pd_soft_flip test %77.06, hedef %80+ (sonra %90). results/LEADERBOARD.md ve docs/ILERLEME.md'yi oku. Görev: anlama katmanını GÜÇLENDİRMEK için KENDİN düşündüğün EN FAZLA 5 özgün, henüz denenmemiş fikir yaz (docs/IDEAS.md ve mevcut eklentilerde olanları TEKRARLAMA). Her fikir: 1) neden işe yarar (kısa) 2) tam uygulama tarifi (hangi dosya, hangi sınıf, parametreler, D<=16384) 3) beklenen kazanç ve risk 4) nasıl ölçülür. Sonda en umut verici 2 fikri 'ÖNCELİK' diye işaretle. Bakış açın: Mühendislik: veri artırma (flip dışında), çok ölçek, havuzlama, normalizasyon, ridge ayarı (alpha, kanal ağırlıkları), özellik seçimi.
Sağlayıcı: nvidia-nemotron
Bağlam: docs/IDEAS.md, docs/ILERLEME.md, results/LEADERBOARD.md, experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py
Dosyalar: docs/IDEAS_ANLAMA_nvidia.md
Kabul: pytest geçer

## T-034 | done | Anlama katmanı fikir turu: Gemini (şerit: gemini)
Yalnız KENDİ dosyanı yaz (başka dosyaya dokunma). Bağlam: BOMU anlama katmanı, eğitimsiz (sinir ağı eğitimi YOK, gradyan YOK; yalnız sabit matematik, etiketsiz k-means/GMM, kapalı biçimli ridge/lojistik probe). CIFAR-10 linear probe: lider pd_soft_flip test %77.06, hedef %80+ (sonra %90). results/LEADERBOARD.md ve docs/ILERLEME.md'yi oku. Görev: anlama katmanını GÜÇLENDİRMEK için KENDİN düşündüğün EN FAZLA 5 özgün, henüz denenmemiş fikir yaz (docs/IDEAS.md ve mevcut eklentilerde olanları TEKRARLAMA). Her fikir: 1) neden işe yarar (kısa) 2) tam uygulama tarifi (hangi dosya, hangi sınıf, parametreler, D<=16384) 3) beklenen kazanç ve risk 4) nasıl ölçülür. Sonda en umut verici 2 fikri 'ÖNCELİK' diye işaretle. Bakış açın: Biyolojik/algısal esinli: V1 Gabor benzeri sabit filtreler, yerel kontrast normalizasyonu, uzamsal piramit, dikkat/saliency.
Sağlayıcı: gemini
Bağlam: docs/IDEAS.md, docs/ILERLEME.md, results/LEADERBOARD.md, experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py
Dosyalar: docs/IDEAS_ANLAMA_gemini.md
Kabul: pytest geçer

## T-035 | done | Anlama katmanı fikir turu: Cohere (şerit: cohere)
Yalnız KENDİ dosyanı yaz (başka dosyaya dokunma). Bağlam: BOMU anlama katmanı, eğitimsiz (sinir ağı eğitimi YOK, gradyan YOK; yalnız sabit matematik, etiketsiz k-means/GMM, kapalı biçimli ridge/lojistik probe). CIFAR-10 linear probe: lider pd_soft_flip test %77.06, hedef %80+ (sonra %90). results/LEADERBOARD.md ve docs/ILERLEME.md'yi oku. Görev: anlama katmanını GÜÇLENDİRMEK için KENDİN düşündüğün EN FAZLA 5 özgün, henüz denenmemiş fikir yaz (docs/IDEAS.md ve mevcut eklentilerde olanları TEKRARLAMA). Her fikir: 1) neden işe yarar (kısa) 2) tam uygulama tarifi (hangi dosya, hangi sınıf, parametreler, D<=16384) 3) beklenen kazanç ve risk 4) nasıl ölçülür. Sonda en umut verici 2 fikri 'ÖNCELİK' diye işaretle. Bakış açın: Ürün odaklı: video için de çalışacak (zamansal farklar, optik akış benzeri sabit özellikler), hız (ms/görüntü) ve düşük VRAM.
Sağlayıcı: cohere
Bağlam: docs/IDEAS.md, docs/ILERLEME.md, results/LEADERBOARD.md, experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py
Dosyalar: docs/IDEAS_ANLAMA_cohere.md
Kabul: pytest geçer

## T-036 | done | Anlama katmanı fikir turu: Gemma (şerit: openrouter)
Yalnız KENDİ dosyanı yaz (başka dosyaya dokunma). Bağlam: BOMU anlama katmanı, eğitimsiz (sinir ağı eğitimi YOK, gradyan YOK; yalnız sabit matematik, etiketsiz k-means/GMM, kapalı biçimli ridge/lojistik probe). CIFAR-10 linear probe: lider pd_soft_flip test %77.06, hedef %80+ (sonra %90). results/LEADERBOARD.md ve docs/ILERLEME.md'yi oku. Görev: anlama katmanını GÜÇLENDİRMEK için KENDİN düşündüğün EN FAZLA 5 özgün, henüz denenmemiş fikir yaz (docs/IDEAS.md ve mevcut eklentilerde olanları TEKRARLAMA). Her fikir: 1) neden işe yarar (kısa) 2) tam uygulama tarifi (hangi dosya, hangi sınıf, parametreler, D<=16384) 3) beklenen kazanç ve risk 4) nasıl ölçülür. Sonda en umut verici 2 fikri 'ÖNCELİK' diye işaretle. Bakış açın: Sıradışı/yaratıcı: başka alanlardan (sinyal işleme, fizik, genetik, kodlama kuramı) fikir ödünç al.
Sağlayıcı: openrouter-gemma
Bağlam: docs/IDEAS.md, docs/ILERLEME.md, results/LEADERBOARD.md, experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py
Dosyalar: docs/IDEAS_ANLAMA_gemma.md
Kabul: pytest geçer

## T-037 | done | Lider + kaydırmalı test-zamanı artırma (şerit: groq-gpt)
experiments/plugins/pd_flip_tta.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000 (daha büyüğü GPU'da probe belleğini aşar); modül düzeyinde `_DEFAULTS` sözlüğü (parametre adları ve varsayılanlar) ve küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm tensörleri aynı cihaza taşı. Eğitim YOK (gradyan/sinir ağı yok): sabit matematik + etiketsiz k-means. LİDER yöntem bağlamdaki pd_soft_flip.py (%77.06; yumuşak eşik + yatay çevirme). Onu içe aktarıp/uzatıp aşağıdaki değişikliği yap; yalnız bu dosyayı yaz. YÖNTEM: pd_soft_flip özelliklerini 5 görünüm üzerinden ortala: orijinal, yatay çevrilmiş, ve orijinal görüntünün 1 piksel sağa/sola kaydırılmış (yansıtma dolgulu) iki hâli (kaydırma sonrası boyut 32x32 korunur). Her görünüm için aynı sözlük, özellikleri elementwise ortala (boyut değişmez). params: k, alpha, pool, n_patches, seed, shifts (0 veya 1).
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_flip_tta.py
Kabul: pytest geçer

## T-038 | review | Lider + artırılmış veriyle sözlük öğrenme (şerit: gemini)
experiments/plugins/pd_flip_augfit.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000 (daha büyüğü GPU'da probe belleğini aşar); modül düzeyinde `_DEFAULTS` sözlüğü (parametre adları ve varsayılanlar) ve küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm tensörleri aynı cihaza taşı. Eğitim YOK (gradyan/sinir ağı yok): sabit matematik + etiketsiz k-means. LİDER yöntem bağlamdaki pd_soft_flip.py (%77.06; yumuşak eşik + yatay çevirme). Onu içe aktarıp/uzatıp aşağıdaki değişikliği yap; yalnız bu dosyayı yaz. YÖNTEM: sözlüğü yalnız x_train yerine x_train, x_train.flip(3) ve rastgele (seed'li) ±2 piksel kaydırılmış kopyası üzerinde öğren (n_patches aynı, örnekler üç gruptan eşit çekilir). transform lider ile aynı (çevirme ortalaması). params: k, alpha, pool, n_patches, seed, shift (varsayılan 2).
Sağlayıcı: gemini
Bağlam: experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_flip_augfit.py
Kabul: pytest geçer

## T-039 | review | Lider + ek gri-ton/zıt-renk sözlüğü (şerit: cohere)
experiments/plugins/pd_flip_color.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000 (daha büyüğü GPU'da probe belleğini aşar); modül düzeyinde `_DEFAULTS` sözlüğü (parametre adları ve varsayılanlar) ve küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm tensörleri aynı cihaza taşı. Eğitim YOK (gradyan/sinir ağı yok): sabit matematik + etiketsiz k-means. LİDER yöntem bağlamdaki pd_soft_flip.py (%77.06; yumuşak eşik + yatay çevirme). Onu içe aktarıp/uzatıp aşağıdaki değişikliği yap; yalnız bu dosyayı yaz. YÖNTEM: lider sözlüğüne ek olarak, görüntüyü zıt renk kanallarına çevir (o1=(R-G)/2, o2=(R+G-2B)/4, gri=(R+G+B)/3; her kanal ayrı ölçeklenir) ve bu 3 kanallı görüntüde ikinci, daha küçük bir sözlük (k2=300) kur; iki özelliği cat et. Toplam boyut <=10000 olmalı (ör. k=800 ve k2=300 ile pool 2). params: k, k2, alpha, pool, n_patches, seed.
Sağlayıcı: cohere
Bağlam: experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_flip_color.py
Kabul: pytest geçer

## T-040 | done | Lider + 2x2 ve 3x3 çok ızgaralı havuzlama (şerit: nvidia-nemotron)
experiments/plugins/pd_flip_grid.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000 (daha büyüğü GPU'da probe belleğini aşar); modül düzeyinde `_DEFAULTS` sözlüğü (parametre adları ve varsayılanlar) ve küçük CPU'da hızlı `SMOKE_PARAMS`; cihazdan bağımsız; torchvision YOK; tüm tensörleri aynı cihaza taşı. Eğitim YOK (gradyan/sinir ağı yok): sabit matematik + etiketsiz k-means. LİDER yöntem bağlamdaki pd_soft_flip.py (%77.06; yumuşak eşik + yatay çevirme). Onu içe aktarıp/uzatıp aşağıdaki değişikliği yap; yalnız bu dosyayı yaz. YÖNTEM: lider yumuşak eşik kodlarını (pos/neg) hem 2x2 hem 3x3 adaptive_avg_pool2d ile havuzla, cat et ve çevirme ortalamasını koru. Boyut 2*k*(4+9)=26k olduğundan k=350 (9100) kullan. params: k=350, alpha, n_patches, seed.
Sağlayıcı: nvidia-nemotron
Bağlam: experiments/plugins/pd_soft_flip.py, experiments/plugins/pd_softthresh.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_flip_grid.py
Kabul: pytest geçer

## T-041 | done | Kavram aritmetiği: nesne + sahne birleştirme ("ormanda kedi")
experiments/diffusion_compose.py yaz. Amaç: nesne ve sahne kavramlarını AYRI öğrenip üretimde birleştirmek (eğitimde hiç görülmemiş kombinasyon, ör. 'ormanda kedi'). experiments/diffusion_concept.py'yi (bağlam) örnek al: aynı özellik->PCA koşulu, aynı TinyUNet/akış eşleme eğitimi, aynı CFG/Heun örnekleme ve aynı argümanlar (--pca --time-budget-min --out --data-root --smoke); bu dosyayı içe aktarabilirsin ama DEĞİŞTİRME. CIFAR-10'da sahne etiketi yoksa şunu yap: sahne ekseni = koşul uzayında sınıf prototipleri arasındaki fark yönü (ör. 'su' yönü = ortalama(gemi, uçak... ) - ortalama(kara sınıfları); 'kara' yönü tersi). Üretim: nesne prototipi (at, kedi, köpek, geyik) + lambda * sahne yönü, lambda in {0, 0.5, 1, 1.5}. Ölçüm (metrics.json): her lambda için nesne sınıfı probe doğruluğu (nesne korunuyor mu), sahne skoru (probe'un su/kara sınıfı olasılığı kaymış mı), eğitim setindeki en yakın piksel uzaklığı (yeni mi), çeşitlilik. Çıktı: grid_compose.png (satır=nesne, sütun=lambda). Eğitim süresi --time-budget-min ile sınırlı (varsayılan 10). tests/test_diffusion_compose.py: --smoke ile küçük koşu geçsin (CPU, <120 sn). Yalnız bu iki dosyayı yaz.
Sağlayıcı: groq-gpt
Bağlam: experiments/diffusion_concept.py, experiments/diffusion_cond.py, src/diffusion/flow.py, src/diffusion/model.py
Dosyalar: experiments/diffusion_compose.py, tests/test_diffusion_compose.py
Kabul: pytest geçer

## T-042 | done | Lider + özellik beyazlatma (PCA ile ilintisizleştirme)
experiments/plugins/pd_featwhiten.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000; modül düzeyinde `_DEFAULTS` ve hızlı `SMOKE_PARAMS`; cihazdan bağımsız, tüm tensörleri aynı cihaza taşı; torchvision YOK; eğitim/gradyan YOK. LİDER pd_soft_flip.py (bağlam) üstüne ekle, yalnız bu dosyayı yaz.  YÖNTEM: pd_soft_flip özelliklerini (D'=8000-12000) fit'te eğitim özelliklerinden PCA ile hesapla, ortalamayı çıkar, ilk 8000 bileşeni sqrt(eigval)+eps ile böl (kısmi beyazlatma: güç beta=0.5 parametre), transform bunu uygular. Ridge probe ilintili özelliklerde zayıf; ilintisizleştirme kazandırır.
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_featwhiten.py
Kabul: pytest geçer

## T-043 | done | Lider + iki sözlük topluluğu (4x4 ve 6x6 yama, boyut sınırlı)
experiments/plugins/pd_dual.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000; modül düzeyinde `_DEFAULTS` ve hızlı `SMOKE_PARAMS`; cihazdan bağımsız, tüm tensörleri aynı cihaza taşı; torchvision YOK; eğitim/gradyan YOK. LİDER pd_soft_flip.py (bağlam) üstüne ekle, yalnız bu dosyayı yaz.  YÖNTEM: iki ayrı soft_flip sözlüğü (yama 4 ve yama 6, her biri k=500, pool 2) özelliklerini birleştir, toplam D<=10000.
Sağlayıcı: groq-qwen
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_dual.py
Kabul: pytest geçer

## T-044 | done | Lider + yerel kontrast normalizasyonu + renk beyazlatma önişlemi
experiments/plugins/pd_lcn.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000; modül düzeyinde `_DEFAULTS` ve hızlı `SMOKE_PARAMS`; cihazdan bağımsız, tüm tensörleri aynı cihaza taşı; torchvision YOK; eğitim/gradyan YOK. LİDER pd_soft_flip.py (bağlam) üstüne ekle, yalnız bu dosyayı yaz.  YÖNTEM: giriş görüntülerine her kanalda yerel (5x5 ortalama) kontrast normalizasyonu uygula, sonra pd_soft_flip özelliklerini çıkar; parametre lcn_size ve karışım lcn_mix (orijinal ile ağırlıklı ortalama).
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/pd_lcn.py
Kabul: pytest geçer

## T-045 | done | Difüzyon güçlendirme: uzun/büyük eğitim + 50 adım örnekleme (gerçekçi çıktı)
experiments/diffusion_hq.py yaz. experiments/diffusion_concept.py'yi (bağlam) temel al, İÇE AKTARMA veya kopyala ama onu DEĞİŞTİRME. Değişiklikler: --base varsayılan 96, EMA 0.9995, kosinüs öğrenme oranı (1e-3 -> 1e-4) ve 500 adım ısınma, --sample-steps 50 (Heun), guidance 1.5, sınıf koşulu için --pca 16, 45k eğitim, --time-budget-min 35. Çıktı: grid_prototype.png (10 sınıf x 8 örnek, 3x büyütülmüş), metrics.json (kayıp, en yakın eğitim uzaklığı, sınıf doğruluğu). tests/test_diffusion_hq.py: --smoke geçsin (CPU, <120 sn).
Sağlayıcı: groq-gpt
Bağlam: experiments/diffusion_concept.py, experiments/diffusion_cond.py, src/diffusion/flow.py, src/diffusion/model.py
Dosyalar: experiments/diffusion_hq.py, tests/test_diffusion_hq.py
Kabul: pytest geçer

## T-046 | review | Konsey: Çoklu Genişletilmiş Yama Sözlüğü (şerit: openrouter-nemotron)
experiments/plugins/c_pd_multi_dilation.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000; modül düzeyinde `_DEFAULTS` ve hızlı `SMOKE_PARAMS`; cihazdan bağımsız, tüm tensörleri aynı cihaza taşı; torchvision YOK; eğitim/gradyan YOK. LİDER pd_soft_flip.py (bağlam) ile uyumlu. Yalnız bu dosyayı yaz. YÖNTEM (konsey kararı): build(params) → `k` (toplam küme sayısı, vars. 1200), `patch` (6), `stride` (1), `dilation_rates` (liste, vars. [1,2,4]), `alpha` (0.4). _DEFAULTS = {"k":1200,"patch":6,"stride":1,"dilation_rates":[1,2,4],"alpha":0.4}. SMOKE_PARAMS = {"k":300,"patch":4,"stride":2,"dilation_rates":[1,2]}. fit(x): her görüntüde `dilation_rates`‑daki boşluklu pencerelerle `patch`‑boyutlu yamalar çıkar, tüm yamaları vektörleştir ve tek bir MiniBatchKMeans(`k`) ile kümele, merkezleri sakla. transform(x): aynı çoklu‑dilasyon yamalarını çıkar, her yama için merkeze Euclidean mesafesi hesapla, soft‑assign (`softmax(-α·dist)`) uygula ve her dilasyon seviyesinden gelen kodlamaları yatay birleştirerek `(N, k·len(dilation_rates))` (örn. 3600) float32 matrisini üret. D≤10000, gradyan yok, pd_soft_flip üzerine eklenebilir.
Sağlayıcı: openrouter-nemotron
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/c_pd_multi_dilation.py
Kabul: pytest geçer

## T-047 | review | Konsey: DCT Tabanlı Yama Sözlüğü (şerit: groq-gpt)
experiments/plugins/c_pd_dct_patch_dict.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000; modül düzeyinde `_DEFAULTS` ve hızlı `SMOKE_PARAMS`; cihazdan bağımsız, tüm tensörleri aynı cihaza taşı; torchvision YOK; eğitim/gradyan YOK. LİDER pd_soft_flip.py (bağlam) ile uyumlu. Yalnız bu dosyayı yaz. YÖNTEM (konsey kararı): build(params) → `k` (k‑means küme sayısı, vars. 1500), `patch` (6), `stride` (1), `use_dct` (True), `freq_mask` ("low_mid"). _DEFAULTS = {"k":1500,"patch":6,"stride":1,"use_dct":true,"freq_mask":"low_mid"}. SMOKE_PARAMS = {"k":200,"patch":4,"stride":2}. fit(x): tüm eğitim görüntülerinden `patch`‑boyutlu yamalar çıkar, her 8×8 yama üzerine 2D‑DCT uygula, `freq_mask` ile düşük‑orta frekans katsayılarını seç, bu vektörlerle MiniBatchKMeans(`k`) çalıştır ve merkezleri sakla. transform(x): aynı DCT ve frekans seçimini yap, her yama için merkeze Euclidean mesafesiyle soft‑assign (`softmax(-α·dist)`) ve tüm yamalar üzerinden ortalama alarak `(N, k)` matrisini döndür; gerekirse sabit rastgele projeksiyonla D≤10000’e indirir. Bu sınıf pd_soft_flip'in renk‑piksel temelli kodlamasını frekans‑uzayı temelli bir temsil ile zenginleştirir.
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/c_pd_dct_patch_dict.py
Kabul: pytest geçer

## T-048 | done | Konsey: Kalıntı‑Karışım Yama Sözlüğü (şerit: nvidia-nemotron)
experiments/plugins/c_pd_residual_mixture.py yaz. Eklenti sözleşmesi: `build(params)` fit(x_train) (etiketsiz, self döndür) ve transform(x)->(N,D) float32 CPU tensör olan nesne döndürsün; x float32 (N,3,32,32) [0,1]; D<=10000; modül düzeyinde `_DEFAULTS` ve hızlı `SMOKE_PARAMS`; cihazdan bağımsız, tüm tensörleri aynı cihaza taşı; torchvision YOK; eğitim/gradyan YOK. LİDER pd_soft_flip.py (bağlam) ile uyumlu. Yalnız bu dosyayı yaz. YÖNTEM (konsey kararı): build(params) → `k` (ana küme sayısı, vars. 1000), `k_res` (kalıntı küme sayısı, vars. 1000), `alpha` (0.4). _DEFAULTS = {"k":1000,"k_res":1000,"alpha":0.4}. SMOKE_PARAMS = {"k":200,"k_res":200}. fit(x): önce MiniBatchKMeans(`k`) ile ana yama merkezleri C öğrenilir; her yama p için en yakın merkez cₙ bulunur ve kalıntı r = p‑cₙ hesaplanır. r vektörleriyle ikinci MiniBatchKMeans(`k_res`) uygulanarak kalıntı merkezleri R elde edilir. transform(x): aynı iki aşamayı tekrar eder, p‑yi C ve r‑yi R’ye soft‑assign (`softmax(-α·dist)`) yapar, iki `(N,k)` ve `(N,k_res)` matrisini yatay birleştirerek `(N,2000)` float32 özellik matrisi üretir; D≤10000, gradyan içermez. pd_soft_flip’in ham piksel kodlamasını bırakıp, hem temel renk‑yapı hem de kalıntı‑detay sinyallerini birlikte sunar.
Sağlayıcı: nvidia-nemotron
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/patch_dict.py
Dosyalar: experiments/plugins/c_pd_residual_mixture.py
Kabul: pytest geçer

## T-049 | done | Düzelt: c_pd_multi_dilation GPU belleği (OOM)
experiments/plugins/c_pd_multi_dilation.py CUDA OOM verdi (fit içinde _normalize_patches 2.9 GiB ayırmaya çalıştı, T4 14.5 GB). Dosyayı düzelt: yama çıkarmayı ve normalizasyonu parçalar (chunk ~2000 görüntü) halinde yap, k-means için en fazla 50000 yama örnekle, ara tensörleri CPU'da tut/sil, D<=10000 koru. Davranış ve parametre adları aynı kalsın; _DEFAULTS ve SMOKE_PARAMS koru. Yalnız bu dosyayı yaz.
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/c_pd_multi_dilation.py, experiments/plugins/pd_soft_flip.py
Dosyalar: experiments/plugins/c_pd_multi_dilation.py
Kabul: pytest geçer

## T-050 | done | Düzelt: c_pd_dct_patch_dict GPU belleği (OOM)
experiments/plugins/c_pd_dct_patch_dict.py CUDA OOM verdi (fit satır ~116). Dosyayı düzelt: yama/DCT hesabını parçalar (chunk ~2000 görüntü) halinde yap, k-means için en fazla 50000 yama örnekle, ara tensörleri serbest bırak, D<=10000 koru. Parametre adları ve _DEFAULTS/SMOKE_PARAMS aynı kalsın. Yalnız bu dosyayı yaz.
Sağlayıcı: groq-qwen
Bağlam: experiments/plugins/c_pd_dct_patch_dict.py, experiments/plugins/pd_soft_flip.py
Dosyalar: experiments/plugins/c_pd_dct_patch_dict.py
Kabul: pytest geçer

## T-051 | review | Öğrenme katmanı 1: dondurulmuş lider özellikler üstünde küçük eğitilen baş
experiments/learned_head.py yaz. Lider pd_soft_flip özelliklerini (experiments/plugins/pd_soft_flip.py, build({'k':1000,'alpha':0.4}), fit(x_train), transform) bir kez çıkar, sonra bu SABİT özellikler üstünde küçük bir baş eğit: (a) doğrusal (Adam, weight decay, 30 epoch), (b) 1 gizli katmanlı MLP (D->1024->10, dropout 0.3, BatchNorm, AdamW, cosine lr, 40 epoch), özellikleri fp16 GPU'da tut, batch 512. Argümanlar: --n-train 45000 --epochs 40 --out --data-root --smoke (CPU, küçük). Çıktı: metrics.json (ridge probe, doğrusal baş, MLP baş: val ve test doğruluğu, eğitim saniyesi). Kaggle'da T4'te <10 dk olmalı. src/understand/common.py load_cifar10 kullan. tests/test_learned_head.py: --smoke geçsin (CPU <120 sn). Yalnız bu iki dosyayı yaz.
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/pd_soft_flip.py, src/understand/common.py, src/understand/probe.py, experiments/diffusion_concept.py
Dosyalar: experiments/learned_head.py, tests/test_learned_head.py
Kabul: pytest geçer

## T-052 | done | Öğrenme katmanı 2: hızlı küçük evrişimli ağ, ilk katman yama sözlüğünden başlatılır
experiments/fast_convnet.py yaz. Hedef: CIFAR-10'da T4'te ~10 dk içinde %90+ (airbench tarzı). Tarif: 3 evrişim bloğu (kanal 64-256-256; Conv3x3-BN-GELU, her blokta MaxPool2), son katman doğrusal; ilk evrişim katmanı (3->64, 3x3 yama=27 boyut) src.understand.patch_dict.PatchDictionary'nin beyazlatılmış k-means merkezlerinden (k=64) BAŞLATILSIN (--init dict|random seçeneği, karşılaştırma için ikisi de); veri artırma: rastgele yatay çevirme + 2 piksel kaydırma (GPU'da, torchvision YOK); SGD nesterov lr 0.1 one-cycle, label smoothing 0.1, fp16 autocast, batch 512, --epochs 15. Argümanlar: --init --epochs --n-train 45000 --out --data-root --smoke (CPU, küçük). Çıktı: metrics.json (val ve test doğruluğu, eğitim saniyesi, tepe bellek). tests/test_fast_convnet.py: --smoke geçsin (CPU <120 sn). Yalnız bu iki dosyayı yaz.
Sağlayıcı: nvidia-nemotron
Bağlam: src/understand/patch_dict.py, src/understand/common.py, experiments/diffusion_concept.py
Dosyalar: experiments/fast_convnet.py, tests/test_fast_convnet.py
Kabul: pytest geçer

## T-053 | review | Difüzyon: çapraz dikkatli (cross-attention) U-Net, çok parçalı koşul
src/diffusion/model_xattn.py yaz (src/diffusion/model.py'ye DOKUNMA, onu bozma). Sınıf XAttnUNet(base=64, tok_dim=64, n_tok=8): forward(x, t, tokens=None) -> hız tahmini, x:(B,3,32,32), t:(B,), tokens:(B,N,tok_dim) veya None. TinyUNet ile aynı yapı (zaman gömmesi, kalıntı bloklar, skip) ama 16x16 ve 8x8 çözünürlüklerde her blokta: GroupNorm -> kendine dikkat (self-attn) -> çapraz dikkat (sorgu görüntü pikselleri, anahtar/değer tokenlar, 4 kafa) -> MLP; tokens None veya sıfır ise çapraz dikkat çıktısı 0 olsun (CFG'nin koşulsuz kolu: öğrenilebilir null token kullan, tokens=None => null token). Ayrıca yardımcı: token_dropout(tokens, p) (örnek başına tüm tokenı null'a çevir) ve count_params. fp16 autocast uyumlu, channels_last denesin. tests/test_model_xattn.py: çıktı şekli, tokens=None çalışır, geri yayılım NaN değil, <60 sn CPU. Yalnız bu iki dosyayı yaz.
Sağlayıcı: gemini-flash
Bağlam: src/diffusion/model.py, src/diffusion/flow.py, src/diffusion/memory.py
Dosyalar: src/diffusion/model_xattn.py, tests/test_model_xattn.py
Kabul: pytest geçer

## T-054 | review | Difüzyon: anlama katmanından çok tokenlı koşulla üretim deneyi
experiments/diffusion_tokens.py yaz (T-053 sonrası; src/diffusion/model_xattn.py XAttnUNet kullan). experiments/diffusion_attr.py'yi örnek al (ResNet9 eğitimi, özellik çıkarma, held-out kombinasyonlar, ızgara, metrics.json). Fark: koşul TEK vektör değil, token dizisi: (1) nesne tokenı (PCA16 -> Linear -> tok_dim), (2) renk tokenı (ortalama RGB + 2x2 bölge ortalama RGB -> Linear), (3) ResNet9 l3 özellik haritasından 4x4=16 uzamsal token (1x1 Linear). Her token türü bağımsız dropout (0.15) + hepsi 0.1; örneklemede kavram başına ayrı kılavuz (nesne, renk, uzamsal) ağırlıkları --w-obj 2.5 --w-col 1.5 --w-spatial 1.0. Aynı held-out kombinasyonlar (HELD listesi) ile sınıf/renk/ikisi doğruluğu seen ve held_out için ayrı raporla, ızgara grid_tokens.png. Argümanlar: --net-epochs --diff-min --base --out --data-root --smoke (CPU küçük). tests/test_diffusion_tokens.py: --smoke geçsin (<150 sn). Yalnız bu iki dosyayı yaz.
Sağlayıcı: groq-gpt
Bağlam: experiments/diffusion_attr.py, experiments/fast_convnet.py, src/diffusion/model_xattn.py, src/diffusion/flow.py, src/diffusion/memory.py
Dosyalar: experiments/diffusion_tokens.py, tests/test_diffusion_tokens.py
Kabul: pytest geçer

## T-055 | review | Difüzyon kalitesi: eğitim yardımcıları (keskinlik, hız)
src/diffusion/train_utils.py yaz (flow.py ve model.py'ye DOKUNMA). İçerik: (a) sample_t_logit_normal(b, device, mean=0.0, std=1.0) -> t in (0,1) (orta gürültü seviyelerine ağırlık), (b) flow_matching_loss_weighted(model, x1, cond, t_sampler) aynı loss ama verilen t örnekleyiciyle, (c) cosine_warmup_lr(opt, step, total, warmup) , (d) tek fonksiyonda train_loop(model, data_fn, minutes, lr, ema_decay=0.9995, use_logit_normal=True, grad_clip=1.0, fp16=True) süre bütçeli eğitim; EMA için src.diffusion.memory.EMA kullan; (e) edge_loss(pred_x1, x1) küçük Sobel kenar kaybı (bulanıklığa karşı, ağırlık 0.1, opsiyonel). tests/test_train_utils.py: küçük TinyUNet ile 20 adım CPU <60 sn, loss sonlu. Yalnız bu iki dosyayı yaz.
Sağlayıcı: nvidia-nemotron
Bağlam: src/diffusion/flow.py, src/diffusion/memory.py, src/diffusion/model.py, experiments/diffusion_hq.py
Dosyalar: src/diffusion/train_utils.py, tests/test_train_utils.py
Kabul: pytest geçer

## T-056 | review | Düzelt: c_pd_dct_patch_dict gerçek DCT kullansın
experiments/plugins/c_pd_dct_patch_dict.py şu an torch.fft.fft2(...).real kullanıyor, bu gerçek DCT değil. Yama başına 2B DCT-II'yi matris çarpımı ile uygula (ortonormal DCT matrisi D: D @ yama @ D.T, kanal başına), yama/chunk boyutlarını ve OOM korumalarını (chunk ~2000, en fazla 50000 yama k-means) KORU. Parametre adları, _DEFAULTS ve SMOKE_PARAMS aynı kalsın. tests: DCT matrisi ortonormal (D@D.T ~ I) ve DC bileşeni sabit yamada tek sıfırdan farklı olduğunu doğrulayan küçük bir test ekle (tests/test_dct_exact.py). Yalnız bu iki dosyayı yaz.
Sağlayıcı: groq-gpt
Bağlam: experiments/plugins/c_pd_dct_patch_dict.py, experiments/plugins/pd_soft_flip.py
Dosyalar: experiments/plugins/c_pd_dct_patch_dict.py, tests/test_dct_exact.py
Kabul: pytest geçer

## T-057 | review | Düzelt: c_pd_multi_dilation k-means Python döngüsünü vektörleştir
experiments/plugins/c_pd_multi_dilation.py içindeki _mini_batch_kmeans'te `for j in range(k)` Python döngüsü var (yavaş). Küme merkezi güncellemesini torch.index_add_ / scatter ile vektörleştir (toplam ve sayaç tensörleri), boş kümeleri rastgele örnekle yeniden başlat. Davranış, parametre adları, _DEFAULTS ve SMOKE_PARAMS aynı kalsın; OOM korumaları (chunk, 50000 yama sınırı) korunsun. Yalnız bu dosyayı yaz.
Sağlayıcı: nvidia-nemotron
Bağlam: experiments/plugins/c_pd_multi_dilation.py
Dosyalar: experiments/plugins/c_pd_multi_dilation.py
Kabul: pytest geçer
