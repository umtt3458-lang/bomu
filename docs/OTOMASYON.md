# Otomasyon

Hepsi GitHub Actions üzerinde; LLM yalnız hata düzeltmede (Groq), Kaggle dışında GPU yok.

| Parça | Dosya | Ne yapar |
|---|---|---|
| Kuyruk | `kaggle/QUEUE.json`, `scripts/jobqueue.py`, `kaggle-queue.yml` | Bekleyen işleri boş yuva + kota yettikçe başlatır; her iş bitince sıradakini çeker |
| Kota defteri | `logs/gpu_ledger.json` | Son 7 gün GPU saati (kendi kaydımız; Kaggle'dan okunamıyor). Eksik kayıt kotayı fazla gösterir |
| Hata sınıfı | `scripts/failure.py` | ok / code_error / quota / timeout / push_failed / other. Yalnız code_error Groq'a gider |
| Groq düzeltici | `scripts/auto_fix.py`, `auto-fix.yml` | Sınırlı yama, CI'da test, commit, tek yeniden gönderim |
| Rapor | `scripts/report.py` | `results/REPORT.md`, `docs/report.html`, `results/REPORT_last.md` |
| Bildirim | `kaggle-run.yml` son adımlar | Her koşu sonunda GitHub Issue açar (mobil uygulama bildirimi) |
| Tarama | `scripts/make_sweep.py` | `kaggle/SWEEP_*.json` ızgarasından istekler üretip kuyruğa ekler |
| Sır taraması | `scripts/secret_scan.py` | Commit öncesi ve CI'da anahtar deseni arar, Kaggle kullanıcı adını siler |
| Temizlik | `scripts/prune.py`, `maintenance.yml` | Eski checkpoint/büyük dosyaları siler (geçmiş küçülmez) |
| Sağlık | `maintenance.yml` | Günlük: sır taraması, son CI, disk; CI kırmızıysa Issue |
| Ortak kontrol | `experiments/health.py` | NaN/inf'te koşu nedenle durur (şimdilik latent_label'da) |

## Kullanım
- İş ekle: `python scripts/jobqueue.py add RUN_X.json [--goal-metric fd_r9 --goal-max 45]`, push et, `kaggle-queue` iş akışını başlat.
- Tarama: `python scripts/make_sweep.py kaggle/SWEEP_ornek.json`.
- Kota yüzünden duran kuyruk: `kaggle-queue` iş akışında `resume=true`.
- Kuyruk dışı elle koşu: `kaggle-run` (queue=false) eskisi gibi çalışır.

## Bilinen sınırlar
- Kota kendi kaydımıza dayanır; hesapta başka kullanım varsa gerçek kalan süre daha az olabilir.
- Aynı anda biten iki koşu `QUEUE.json`'u yarıştırabilir; sıralı yeniden deneme var ama kusursuz değil.
- Otomatik ek tohum yok; hedef kaçırılırsa `goal_met: false` işaretlenir, yeni koşuyu sen ya da ben ekleriz.
