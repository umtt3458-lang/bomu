# BOMU sonuç raporu

| koşu | kol | FD (R9) | FD (cetvel) | sınıf doğr. (cetvel) | keskinlik |
|---|---|---|---|---|---|
| agent-diffusion-repa | baseline | - | 0.376 | - | - |
| agent-diffusion-repa | repa | - | 0.256 | - | - |
| agent-diffusion-repa | repa_logit_edge | - | 0.536 | - | - |
| agent-latent-cond | - | 42.1 | 0.516 | 0.876 | 0.972 |
| agent-latent-tok | - | 38.3 | 0.421 | 0.638 | 0.963 |
| agent-data30 | all | 47.7 | 0.664 | - | - |
| agent-data30 | random30 | 46.6 | 0.663 | - | - |
| agent-latent-label | all | 51.4 | 0.771 | 0.865 | 0.966 |
| agent-latent-label | clean | 64.7 | 1.107 | 0.911 | 0.968 |
| agent-data10 | all | 45.0 | 0.382 | - | - |
| agent-data10 | random30 | 53.3 | 0.698 | - | - |

FD düşük = daha iyi. Rakamlar metrics.json dosyalarından olduğu gibi alınmıştır.
