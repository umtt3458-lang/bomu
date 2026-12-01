# Difüzyon hattı: ortak arayüz (tüm difüzyon görevleri buna uyar)

Amaç: CIFAR-10 (3x32x32, [0,1]) üzerinde **flow matching (rectified flow)** ile çalışan küçük, VRAM/hız dostu bir üretim hattı. Önce küçük kurulur, T4'te doğrulanır, sonra büyütülür. Tüm kod cihazdan bağımsız (CPU'da küçük smoke testi geçmeli), torchvision YOK, önceden eğitilmiş ağırlık YOK, ağ erişimi YOK.

Hedef gerçek: az VRAM (T4 15 GB'ı bile rahat doldurmasın; ürün tarafında 4 GB kartlarda çalışabilsin), az adım (1-8 adımda örnekleme), hızlı eğitim.

## Modüller ve sabit imzalar

`src/diffusion/__init__.py` (boş)

`src/diffusion/flow.py`
- `flow_matching_loss(model, x1, cond=None) -> Tensor`  # x0~N(0,I), t~U(0,1), xt=(1-t)*x0+t*x1, hedef v=x1-x0, MSE; model(xt, t, cond) -> v
- `sample_euler(model, shape, steps=8, cond=None, device="cpu", generator=None) -> Tensor`
- `sample_heun(model, shape, steps=8, cond=None, device="cpu", generator=None) -> Tensor`  # 2. derece
- `time_schedule(steps, shift=1.0) -> Tensor`  # t=0..1, shift>1 gürültülü tarafa daha çok adım

`src/diffusion/model.py`
- `class TinyUNet(nn.Module)`: `__init__(self, base=32, mults=(1,2,4), n_classes=0, attn_res=8, use_sdpa=True, checkpoint=False)`; `forward(self, x, t, cond=None) -> v`; t skaler/(B,) float [0,1]; sinüs zaman gömmesi; GroupNorm; attention yalnız attn_res çözünürlüğünde ve `F.scaled_dot_product_attention` ile; `checkpoint=True` ise bloklar `torch.utils.checkpoint` ile; parametre sayısı < 8M (varsayılan).
- `count_params(model) -> int`

`src/diffusion/quant.py` (eğitim sonrası, eğitimsiz)
- `quantize_weights(model, bits=8, per_channel=True, skip=("time","emb")) -> nn.Module`  # Linear/Conv2d ağırlıklarını bits (8 veya 4) simetrik nicemler, int8 depolar + ölçek; forward'da anında dequant
- `model_bytes(model) -> int`  # parametre+buffer bayt toplamı (nicemlenmiş depolama dahil)
- `max_error(fp_model, q_model, x, t) -> float`

`src/diffusion/memory.py`
- `autocast_ctx(device, dtype="bf16")`  # cuda: torch.autocast(fp16/bf16 uygun olanı); cpu: nullcontext
- `class EMA`: `__init__(model, decay=0.999)`, `update(model)`, `copy_to(model)`
- `peak_memory_mb(device) -> float`  # cuda: max_memory_allocated; cpu: 0.0
- `enable_channels_last(model) -> model`

`src/diffusion/fewstep.py`
- `reflow_pairs(teacher, n, shape, steps, device, cond=None) -> (x0, x1)`  # öğretmen örnekleyiciyle (x0 gürültü, x1 örnek) çiftleri
- `reflow_loss(student, x0, x1, cond=None) -> Tensor`  # x_t=(1-t)x0+t x1, hedef x1-x0 (yeniden akış)
- `consistency_distill_loss(student, ema_student, teacher, x1, cond=None, steps=8) -> Tensor`  # tutarlılık damıtması: student(x_t,t) çıktısı x1 tahmini ile ema_student(x_s,s) arasındaki fark, x_s öğretmenin bir adımıyla bulunur

`experiments/diffusion_train.py`
- `main(argv=None)`; argümanlar: `--steps`, `--batch`, `--amp {none,bf16,fp16}`, `--ckpt`, `--ema`, `--time-budget-min`, `--out`; `--smoke` ise sentetik veriyle ~20 adım CPU; sonuçları `--out` altında `metrics.json` (kayıp eğrisi, adım/sn, peak_memory_mb, param sayısı, model_bytes) ve örnek ızgara `samples.png`.

## Kurallar
- Her görev yalnız KENDİ dosyasını (ve varsa kendi `tests/test_diffusion_*.py` dosyasını) yazar; başka modülü yukarıdaki imzalarla içe aktarır, kendisi yeniden yazmaz.
- Testler CPU'da <20 sn, sentetik rastgele veriyle çalışmalı.
- Hiçbir ağ/GPU gerektirmeyen smoke testi şart; gerçek eğitim Kaggle'da.
