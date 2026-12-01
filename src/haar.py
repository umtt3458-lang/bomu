import numpy as np


def _check_image(img: np.ndarray) -> None:
    """Girdi görüntünün geçerli olup olmadığını kontrol eder.

    - Görüntü 2D (H, W) ya da 3D (H, W, C) olmalıdır.
    - Yükseklik (H) ve genişlik (W) çift sayı olmalıdır.
    """
    if img.ndim not in (2, 3):
        raise ValueError("Input must be a 2D or 3D array.")
    h, w = img.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError("Height and width must be even numbers.")


def haar2d(img: np.ndarray):
    """Tek seviyeli 2D Haar dalgacık dönüşümü.

    Parametreler
    ----------
    img : np.ndarray
        (H, W) ya da (H, W, C) şekline sahip float dizi.
        H ve W çift olmalıdır; aksi takdirde ValueError fırlatılır.

    Returns
    -------
    tuple
        (LL, LH, HL, HH) alt bantları. Girdi tek kanallıysa çıktılar da 2D,
        çok kanallıysa 3D (H/2, W/2, C) olur.
    """
    img = np.asarray(img, dtype=float)
    _check_image(img)
    sqrt2 = np.sqrt(2.0)

    # Tek kanal için kanal eksenini ekle, böylece işlemler tek tip olur.
    single_channel = False
    if img.ndim == 2:
        img = img[..., None]
        single_channel = True

    # Satır yönünde düşük ve yüksek geçiş
    low = (img[:, ::2, :] + img[:, 1::2, :]) / sqrt2
    high = (img[:, ::2, :] - img[:, 1::2, :]) / sqrt2

    # Sütun yönünde düşük ve yüksek geçiş
    LL = (low[::2, :, :] + low[1::2, :, :]) / sqrt2
    LH = (low[::2, :, :] - low[1::2, :, :]) / sqrt2
    HL = (high[::2, :, :] + high[1::2, :, :]) / sqrt2
    HH = (high[::2, :, :] - high[1::2, :, :]) / sqrt2

    if single_channel:
        LL = LL[..., 0]
        LH = LH[..., 0]
        HL = HL[..., 0]
        HH = HH[..., 0]
    return LL, LH, HL, HH


def ihaar2d(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray):
    """Haar dalgacık dönüşümünün tersini uygular.

    Parametreler
    ----------
    ll, lh, hl, hh : np.ndarray
        Dönüşümden elde edilen alt bantlar. Hepsi aynı şekle sahip olmalıdır.
        Şekil (H/2, W/2) ya da (H/2, W/2, C) olabilir.

    Returns
    -------
    np.ndarray
        Orijinal görüntü (H, W) ya da (H, W, C).
    """
    ll = np.asarray(ll, dtype=float)
    lh = np.asarray(lh, dtype=float)
    hl = np.asarray(hl, dtype=float)
    hh = np.asarray(hh, dtype=float)

    if not (ll.shape == lh.shape == hl.shape == hh.shape):
        raise ValueError("All subbands must have the same shape.")
    if ll.ndim not in (2, 3):
        raise ValueError("Subbands must be 2D or 3D arrays.")

    sqrt2 = np.sqrt(2.0)
    single_channel = False
    if ll.ndim == 2:
        ll = ll[..., None]
        lh = lh[..., None]
        hl = hl[..., None]
        hh = hh[..., None]
        single_channel = True

    # Sütun yönünün ters dönüşümü
    low_even = (ll + lh) / sqrt2
    low_odd = (ll - lh) / sqrt2
    high_even = (hl + hh) / sqrt2
    high_odd = (hl - hh) / sqrt2

    h2, w2, c = ll.shape
    low = np.empty((h2 * 2, w2, c), dtype=ll.dtype)
    high = np.empty_like(low)
    low[::2, :, :] = low_even
    low[1::2, :, :] = low_odd
    high[::2, :, :] = high_even
    high[1::2, :, :] = high_odd

    # Satır yönünün ters dönüşümü
    img = np.empty((h2 * 2, w2 * 2, c), dtype=ll.dtype)
    img[:, ::2, :] = (low + high) / sqrt2
    img[:, 1::2, :] = (low - high) / sqrt2

    if single_channel:
        img = img[..., 0]
    return img
