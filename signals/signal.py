"""Signal helpers shared by the scripts in prep/: NaN filling, flat runs,
ECG R-peak and PPG max-slope detection, and ECG-to-PPG delay estimation."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def fill_nan(x: np.ndarray) -> np.ndarray:
    bad = np.isnan(x)
    if bad.any() and (~bad).sum() > 1:
        idx = np.arange(len(x))
        x = x.copy()
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def longest_const_run(x: np.ndarray) -> int:
    if len(x) < 2:
        return len(x)
    change = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate([[-1], change, [len(x) - 1]])
    return int(np.diff(edges).max())


def detect_ecg(ecg: np.ndarray, fs: float):
    import neurokit2 as nk
    raw, inverted = nk.ecg_invert(ecg, sampling_rate=fs)
    clean = nk.ecg_clean(raw, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit")
    r = np.asarray(info["ECG_R_Peaks"], dtype=int)
    try:
        q = np.asarray(nk.ecg_quality(clean, rpeaks=r, sampling_rate=fs, method="averageQRS"))
    except Exception:  # noqa: BLE001
        q = np.full(len(ecg), np.nan)
    return r, bool(inverted), q


def detect_ppg(ppg: np.ndarray, fs: float, quality: bool = True):
    """Systolic peaks, then the max-slope point in the 350 ms before each peak.

    quality=False skips the template-match quality and returns q = None."""
    import neurokit2 as nk
    clean = nk.ppg_clean(ppg, sampling_rate=fs, method="elgendi")
    pk = np.asarray(nk.ppg_findpeaks(clean, sampling_rate=fs, method="elgendi")["PPG_Peaks"], dtype=int)
    d1 = np.gradient(clean)
    back = int(0.35 * fs)
    ms = []
    for k in pk:
        a = max(0, k - back)
        if k - a < 3:
            continue
        j = a + int(np.argmax(d1[a:k + 1]))
        if 0 < j < len(d1) - 1:  # parabolic refinement of the slope maximum
            y0, y1, y2 = d1[j - 1], d1[j], d1[j + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            ms.append(j + float(np.clip(off, -0.5, 0.5)))
        else:
            ms.append(float(j))
    if not quality:
        return np.asarray(ms), pk, None
    try:
        q = np.asarray(nk.ppg_quality(clean, peaks=pk, sampling_rate=fs, method="templatematch"))
    except Exception:  # noqa: BLE001
        q = np.full(len(ppg), np.nan)
    return np.asarray(ms), pk, q



def lag_in_range(r, p, lo=0.95, hi=1.65, tol=0.05):
    """Delay PPG - ECG within [lo, hi] s: sharpest peak of the pairwise delay histogram,
    then the median of per-beat delays matched within `tol` of that peak."""
    d = (p[None, :] - r[:, None]).ravel()
    d = d[(d >= lo) & (d <= hi)]
    if len(r) < 3 or len(d) < 3:
        return None
    edges = np.arange(lo, hi + 1e-9, 0.005)
    h, _ = np.histogram(d, edges)
    h = gaussian_filter1d(h.astype(float), 2.0)
    c = (edges[:-1] + edges[1:]) / 2
    k = int(np.argmax(h))
    far = np.abs(c - c[k]) > 0.15
    second = h[far].max() if far.any() else 0.0
    m = []
    for rr in r:
        j = np.argmin(np.abs(p - (rr + c[k])))
        if abs(p[j] - rr - c[k]) <= tol:
            m.append(p[j] - rr)
    if len(m) < 3:
        return None
    q25, q50, q75 = np.percentile(m, [25, 50, 75])
    return dict(lag=q50, jitter_iqr=q75 - q25, match=len(m) / len(r), ratio=h[k] / max(second, 1e-9))
