"""Evaluate generated ECG windows against the reference windows of a split.

    python evaluate.py --gen gen/bsfm_s0 --data data/mcmed_w10_raw --split test --out results/bsfm_s0.json

Definitions of the paper
  R-peaks       NeuroKit2 at 120 Hz on both signals, after its check for inverted signals. Generated R-peaks are matched
                one-to-one to reference R-peaks within 150 ms, closest pairs first.
  F1            F1 score at a tolerance of 50 ms, pooled over all windows.
  timing MAE    mean absolute R-peak time error of the matched beats (ms).
  missed        proportion of reference beats without a match.
  false QRS     generated R-peaks without a match, per minute of signal.
  preserved R-R proportion of reference R-R intervals with both R-peaks matched and no other generated R-peak in between.
  R-R MAE       each reference interval against the generated interval that contains its midpoint (ms); intervals without a
                generated R-peak on both sides of the midpoint are left out (coverage is reported).
  heart rate    60 / mean R-R interval of a window; MAE in bpm; windows with fewer than two generated R-peaks are left out.
  Pearson r     per window, then averaged.
  FD            Frechet distance on the z-scored samples without a learned feature extractor.
Every metric is computed per sample file s<n>.npy and averaged over the files. The paper then averages three training seeds.

--shift d moves the generated signal by d samples (1/120 s) before the comparison. The paper uses 0 on MC-MED and VitalDB and
one constant per model and fold, chosen on the validation data, on BIDMC and MIMIC PERform AF.

Not included: the evaluation sets of beats with a weak pulse, the strict recovery criteria and the bootstrap intervals.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import glob
import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import linalg

FS, L, WIN_S = 120, 1200, 10.0
TOL_MATCH, TOL_F1 = 0.150, 50.0  # s, ms


def zscore(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)


def r_peaks(x):
    """R-peak times (s) of one 120-Hz window; empty if the detector fails."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw, _ = nk.ecg_invert(x, sampling_rate=FS)
            clean = nk.ecg_clean(raw, sampling_rate=FS, method="neurokit")
            _, info = nk.ecg_peaks(clean, sampling_rate=FS, method="neurokit")
            return np.sort(np.asarray(info["ECG_R_Peaks"], dtype=float)) / FS
        except Exception:  # noqa: BLE001
            return np.zeros(0)


def match(gen, ref, tol=TOL_MATCH):
    """Greedy one-to-one matching by distance -> index of the matched generated peak per reference peak (-1: missed)."""
    out = np.full(len(ref), -1)
    if len(gen) == 0 or len(ref) == 0:
        return out
    dist = np.abs(gen[:, None] - ref[None, :])
    pairs = np.argwhere(dist <= tol)
    used = set()
    for a, b in pairs[np.argsort(dist[pairs[:, 0], pairs[:, 1]], kind="stable")]:
        if a not in used and out[b] < 0:
            used.add(a)
            out[b] = a
    return out


def correlation(gen, ref, shift):
    if shift:
        gen, ref = gen[max(0, -shift):L - max(0, shift)], ref[max(0, shift):L - max(0, -shift)]
    g, r = gen - gen.mean(), ref - ref.mean()
    den = np.sqrt((g ** 2).sum() * (r ** 2).sum())
    return float((g * r).sum() / den) if den > 0 else 0.0


COLS = ["n_ref", "n_gen", "matched", "within50", "abs_err_ms", "intervals", "preserved", "covered", "rr_abs_err_ms",
        "hr_ok", "hr_abs_err", "r"]


def window(args):
    """Counts and error sums of one window (COLS)."""
    gen, ref, t, shift = args
    g = r_peaks(gen) + shift / FS
    g = g[(g >= 0) & (g < WIN_S)]
    m = match(g, t)
    hit = m >= 0
    # rounded: 50 ms is exactly 6 samples, and a beat at the tolerance counts as detected
    err = np.round(np.abs(g[m[hit]] - t[hit]) * 1000.0, 6)
    n_iv = max(len(t) - 1, 0)
    kept = covered = rr_err = hr_ok = hr_err = 0.0
    if n_iv:
        kept = float((hit[:-1] & hit[1:] & (m[1:] - m[:-1] == 1)).sum())
        # integer arithmetic in half samples: an R-peak exactly at a midpoint is assigned without rounding error
        g2, t1 = np.rint(g * FS).astype(np.int64) * 2, np.rint(t * FS).astype(np.int64)
        pos = np.searchsorted(g2, t1[:-1] + t1[1:], side="left")
        ok = (pos >= 1) & (pos < len(g2))
        covered = float(ok.sum())
        if covered:
            rr_err = float(np.abs((g2[pos[ok]] - g2[pos[ok] - 1]) / 2 / FS - np.diff(t)[ok]).sum() * 1000.0)
        if len(g) >= 2:
            hr_ok, hr_err = 1.0, abs(60.0 / np.diff(g).mean() - 60.0 / np.diff(t).mean())
    return [len(t), len(g), hit.sum(), (err <= TOL_F1).sum(), err.sum(), n_iv, kept, covered, rr_err, hr_ok, hr_err,
            correlation(gen, ref, shift)]


def frechet(a, b):
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = np.asarray(linalg.sqrtm(s1 @ s2)).real
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1 + s2 - 2 * root))


def summarize(c, fd):
    s = {k: float(c[:, i].sum()) for i, k in enumerate(COLS)}
    return {
        "R-peak F1 (%)": 200 * s["within50"] / (s["n_ref"] + s["n_gen"]),
        "timing MAE (ms)": s["abs_err_ms"] / s["matched"],
        "missed beats (%)": 100 * (1 - s["matched"] / s["n_ref"]),
        "false QRS (/min)": (s["n_gen"] - s["matched"]) / (len(c) * WIN_S / 60),
        "preserved R-R intervals (%)": 100 * s["preserved"] / s["intervals"],
        "R-R MAE (ms)": s["rr_abs_err_ms"] / s["covered"],
        "R-R coverage (%)": 100 * s["covered"] / s["intervals"],
        "heart-rate MAE (bpm)": s["hr_abs_err"] / s["hr_ok"],
        "Pearson r": s["r"] / len(c),
        "FD": fd,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="folder written by sample.py")
    ap.add_argument("--data", required=True, help="folder written by the scripts in prep/")
    ap.add_argument("--split", default="val")
    ap.add_argument("--shift", type=int, default=0, help="constant time shift of the generated signal in samples (1/120 s)")
    ap.add_argument("--exclude-records", default="", help="comma-separated record names (column csn) to leave out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True, help="JSON file")
    a = ap.parse_args()
    ref = zscore(np.load(f"{a.data}/{a.split}_ecg.npy").astype(np.float32))
    names = pd.read_csv(f"{a.data}/{a.split}_meta.csv", dtype={"csn": str}).csn
    rows = np.flatnonzero(~names.isin([x for x in a.exclude_records.split(",") if x]).to_numpy())
    files = sorted(glob.glob(f"{a.gen}/s[0-9]*.npy"))
    assert files, f"no s<n>.npy in {a.gen}"
    res = []
    with Pool(a.workers) as pool:
        t = pool.map(r_peaks, [ref[j] for j in rows], chunksize=64)
        for f in files:
            gen = np.load(f).astype(np.float64)
            assert gen.shape == ref.shape, (f, gen.shape, ref.shape)
            c = np.array(pool.map(window, [(gen[j], ref[j], t[i], a.shift) for i, j in enumerate(rows)], chunksize=64), float)
            fd = frechet(gen[rows], ref[rows]) if len(rows) > L else float("nan")
            res.append(summarize(c, fd))
            print(os.path.basename(f), json.dumps({k: round(v, 3) for k, v in res[-1].items()}), flush=True)
    mean = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(dict(gen=a.gen, split=a.split, shift=a.shift, windows=len(rows), samples=len(files), mean=mean, per_sample=res), fh, indent=2)
    print("mean", json.dumps({k: round(v, 3) for k, v in mean.items()}))


if __name__ == "__main__":
    main()
