"""Build paired 10 s lead II / Pleth windows from MC-MED for PPG-to-ECG training.

Per window (start t in WFDB header time):
  ecg  [1200] float32  lead II, resampled to 120 Hz, covers [t, t+10)
  ppg  [480]  float32  Pleth, band-pass 0.5-8 Hz, 40 Hz, covers [t, t+12)
  rpk  [40]   float32  R-peak times in s from the ECG window start, NaN-padded
  ppk  [50]   float32  PPG max-slope times in s from the PPG start, NaN-padded
The PPG is stored 2 s longer than the ECG because Pleth lags lead II by ~1.26 s in header
time (median over the training visits). The loader uses the first 10 s: no time alignment. Values are
not z-scored; the loader does that per window. Filters run zero-phase on 2 s of padding.

Windows: K per visit at stratified random positions over the time both signals exist,
never overlapping. Windows with any missing sample are dropped (as in PPG2ECG).
`clean` uses single-signal criteria only, so it does not select for ECG-PPG agreement.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from signals.signal import detect_ecg, detect_ppg, lag_in_range, longest_const_run  # noqa: E402
from signals.visits import load_segments, paired_visits  # noqa: E402
from signals.wfdb_lite import read_slice  # noqa: E402

WIN, PPG_SPAN, PAD = 10.0, 12.0, 2.0
FS_E, FS_P = 120, 40
N_E, N_P = int(WIN * FS_E), int(PPG_SPAN * FS_P)
MAX_R, MAX_P = 40, 50
MIN_GAP = 10.5  # min distance between window starts in one visit
ECG_BANDPASS = True  # --ecg-filter none stores lead II resampled only (PPG2ECG describes no filter)
PPG_HI = 8.0  # upper edge of the PPG band-pass (Hz); --ppg-hi / --fs-ppg make a high-resolution PPG build (see main)


def bandpass(x, fs, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x)


def resample(x, fs_in, fs_out):
    from fractions import Fraction
    from scipy.signal import resample_poly
    f = Fraction(int(fs_out), int(fs_in))
    return resample_poly(x, f.numerator, f.denominator)


def feasible_ranges(ecg_segs, ppg_segs):
    """Start-time ranges where ECG covers [t-PAD, t+WIN+PAD] and PPG covers [t-PAD, t+PPG_SPAN+PAD]."""
    ref = min(s.start for s in ecg_segs + ppg_segs)
    out = []
    for ei, e in enumerate(ecg_segs):
        e0 = (e.start - ref).total_seconds()
        for pi, p in enumerate(ppg_segs):
            p0 = (p.start - ref).total_seconds()
            lo = max(e0, p0) + PAD
            hi = min(e0 + e.duration - WIN - PAD, p0 + p.duration - PPG_SPAN - PAD)
            if hi > lo:
                out.append((ei, pi, e0, p0, lo, hi))
    return out


def pick_starts(ranges, k, rng):
    lens = np.array([r[5] - r[4] for r in ranges])
    total = lens.sum()
    if total <= 0:
        return []
    k = max(1, min(k, int(total // (MIN_GAP + 1.5))))
    cum = np.concatenate([[0], np.cumsum(lens)])
    stratum = total / k
    span = stratum - MIN_GAP if k > 1 else stratum
    out = []
    for i in range(k):
        u = min(i * stratum + rng.uniform(0, span), total - 1e-6)
        j = min(int(np.searchsorted(cum, u, side="right") - 1), len(ranges) - 1)
        out.append((j, ranges[j][4] + (u - cum[j])))
    return out


def pad_to(x, n):
    out = np.full(n, np.nan, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)[:n]
    out[:len(x)] = x
    return out


def process_visit(args):
    csn, split, k, seed = args
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, int(csn)])
    reasons = Counter()
    try:
        ecg_segs, ppg_segs = load_segments(csn, "II"), load_segments(csn, "Pleth")
        ranges = feasible_ranges(ecg_segs, ppg_segs)
    except Exception:  # noqa: BLE001
        reasons["visit read error"] += 1
        return [], None, reasons
    starts = pick_starts(ranges, k, rng)
    if not starts:
        reasons["visit no overlap"] += 1
        return [], None, reasons

    metas, ecgs, ppgs, rpks, ppks = [], [], [], [], []
    for wi, (j, t) in enumerate(starts):
        ei, pi, e0, p0 = ranges[j][:4]
        e, p = ecg_segs[ei], ppg_segs[pi]
        i0 = int(round((t - PAD - e0) * e.fs))
        j0 = int(round((t - PAD - p0) * p.fs))
        ne, npp = int(round((WIN + 2 * PAD) * e.fs)), int(round((PPG_SPAN + 2 * PAD) * p.fs))
        xe, xp = read_slice(e, i0, i0 + ne), read_slice(p, j0, j0 + npp)
        if len(xe) < ne or len(xp) < npp:
            reasons["short read"] += 1
            continue
        ce = slice(int(PAD * e.fs), int((PAD + WIN) * e.fs))
        cp = slice(int(PAD * p.fs), int((PAD + PPG_SPAN) * p.fs))
        if np.isnan(xe).any() or np.isnan(xp).any():
            reasons["missing samples"] += 1
            continue
        if xe[ce].std() == 0 or xp[cp].std() == 0:
            reasons["constant signal"] += 1
            continue
        t_e = e0 + i0 / e.fs + PAD  # exact header time of the ECG window start
        t_p = p0 + j0 / p.fs + PAD
        try:
            r_idx, inverted, ecg_q = detect_ecg(xe, e.fs)
            p_ms, _, ppg_q = detect_ppg(xp, p.fs)
        except Exception:  # noqa: BLE001
            reasons["detector error"] += 1
            continue
        r = r_idx / e.fs - PAD
        r = r[(r >= 0) & (r < WIN)]
        q = p_ms / p.fs - PAD
        q = q[(q >= 0) & (q < PPG_SPAN)]
        rr, pp = np.diff(r), np.diff(q)
        lag = lag_in_range(r, q + (t_p - t_e)) or {}
        xe_f = bandpass(xe, e.fs, 0.5, 40.0) if ECG_BANDPASS else xe
        ecg_out = resample(xe_f, e.fs, FS_E)[int(PAD * FS_E):int(PAD * FS_E) + N_E]
        ppg_out = resample(bandpass(xp, p.fs, 0.5, PPG_HI), p.fs, FS_P)[int(PAD * FS_P):int(PAD * FS_P) + N_P]
        if len(ecg_out) != N_E or len(ppg_out) != N_P:
            reasons["resample length"] += 1
            continue
        core_p = xp[cp]
        meta = dict(
            csn=csn, split=split, w=wi, t_ecg=round(t_e, 4), dt_ppg=round(t_p - t_e, 5),
            ecg_seg=ei, ppg_seg=pi, inverted=inverted, n_r=len(r), n_p=len(q),
            hr_ecg=60 / np.median(rr) if len(rr) >= 2 else np.nan,
            hr_ppg=60 / np.median(pp) if len(pp) >= 2 else np.nan,
            ecg_q=float(np.nanmean(ecg_q[ce])), ppg_q=float(np.nanmean(ppg_q[cp])),
            ecg_flat_s=longest_const_run(xe[ce]) / e.fs, ppg_flat_s=longest_const_run(core_p) / p.fs,
            ppg_clip=float(((core_p == core_p.max()) | (core_p == core_p.min())).mean()),
            lag=lag.get("lag", np.nan), lag_match=lag.get("match", 0.0),
        )
        meta["clean"] = bool(
            meta["n_r"] >= 3 and 30 <= (meta["hr_ecg"] if meta["hr_ecg"] == meta["hr_ecg"] else 0) <= 200
            and meta["ecg_q"] >= 0.5 and meta["ppg_q"] >= 0.9 and meta["ecg_flat_s"] < 0.5
            and meta["ppg_flat_s"] < 0.5 and meta["ppg_clip"] < 0.05)
        reasons["kept"] += 1
        metas.append(meta)
        ecgs.append(ecg_out.astype(np.float32))
        ppgs.append(ppg_out.astype(np.float32))
        rpks.append(pad_to(r, MAX_R))
        ppks.append(pad_to(q, MAX_P))
    if not metas:
        return [], None, reasons
    return metas, (np.stack(ecgs), np.stack(ppgs), np.stack(rpks), np.stack(ppks)), reasons


ARRAYS = [("ecg", N_E), ("ppg", N_P), ("rpk", MAX_R), ("ppk", MAX_P)]


def build_split(split, visits, k, seed, out, workers, limit=None):
    jobs = [(c, s, k, seed) for c, s in visits if s == split]
    if limit:
        jobs = jobs[:limit]
    cap = len(jobs) * k
    tmp = {n: np.lib.format.open_memmap(f"{out}/.{split}_{n}.tmp.npy", mode="w+", dtype=np.float32, shape=(cap, d))
           for n, d in ARRAYS}
    metas, reasons, row, t0 = [], Counter(), 0, time.time()
    with Pool(workers) as pool:
        for v, (m, arrs, why) in enumerate(pool.imap_unordered(process_visit, jobs, chunksize=8), 1):
            reasons.update(why)
            if m:
                n = len(m)
                for (name, _), a in zip(ARRAYS, arrs):
                    tmp[name][row:row + n] = a
                for x in m:
                    x["_row"] = row
                    row += 1
                metas += m
            if v % 2000 == 0 or v == len(jobs):
                el = time.time() - t0
                print(f"[{split}] {v}/{len(jobs)} visits, {row:,} windows, {el / 60:.1f} min, "
                      f"eta {el / v * (len(jobs) - v) / 60:.1f} min", flush=True)
    meta = pd.DataFrame(metas).sort_values(["csn", "t_ecg"]).reset_index(drop=True)
    order = meta.pop("_row").to_numpy()
    for name, d in ARRAYS:  # write final arrays in sorted order, in chunks
        final = np.lib.format.open_memmap(f"{out}/{split}_{name}.npy", mode="w+", dtype=np.float32, shape=(len(order), d))
        for a in range(0, len(order), 50_000):
            idx = order[a:a + 50_000]
            srt = np.argsort(idx)
            block = np.empty((len(idx), d), dtype=np.float32)
            block[srt] = tmp[name][idx[srt]]
            final[a:a + len(idx)] = block
        final.flush()
        del final
        os.remove(f"{out}/.{split}_{name}.tmp.npy")
    meta.to_csv(f"{out}/{split}_meta.csv", index=False)
    return dict(visits=len(jobs), windows=len(meta), clean=int(meta.clean.sum()),
                visits_with_windows=int(meta.csn.nunique()), reasons=dict(reasons))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mcmed_w10_raw")
    ap.add_argument("--k-train", type=int, default=20)
    ap.add_argument("--k-eval", type=int, default=2)
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--limit", type=int, default=None, help="visits per split, for a quick test")
    ap.add_argument("--ecg-filter", choices=["none", "bandpass"], default="none")
    ap.add_argument("--ppg-hi", type=float, default=8.0,
                    help="upper edge of the PPG band-pass in Hz (default 8, the usual choice). A higher value keeps the "
                         "steep upstroke of the pulse, which carries the beat timing; use it with --fs-ppg 120")
    ap.add_argument("--fs-ppg", type=int, default=40, help="stored PPG sampling rate in Hz (default 40, as in PPG2ECG)")
    a = ap.parse_args()
    global ECG_BANDPASS, PPG_HI, FS_P, N_P
    ECG_BANDPASS = a.ecg_filter == "bandpass"  # read by forked workers
    PPG_HI, FS_P = a.ppg_hi, a.fs_ppg
    N_P = int(PPG_SPAN * FS_P)
    ARRAYS[1] = ("ppg", N_P)  # width of the stored PPG rows
    os.makedirs(a.out, exist_ok=True)
    visits = paired_visits()
    summary = dict(args=vars(a), win_s=WIN, ppg_span_s=PPG_SPAN, fs_ecg=FS_E, fs_ppg=FS_P,
                   ecg_filter=("butter4 band 0.5-40 Hz, sosfiltfilt, " if ECG_BANDPASS else "none, ")
                   + "500->120 Hz resample_poly",
                   ppg_filter=f"butter4 band 0.5-{PPG_HI:g} Hz, sosfiltfilt, 125->{FS_P} Hz resample_poly",
                   delay_s_from_train_audit=1.263, splits={})
    for split in a.splits.split(","):
        k = a.k_train if split == "train" else a.k_eval
        summary["splits"][split] = build_split(split, visits, k, a.seed, a.out, a.workers, a.limit)
        print(json.dumps(summary["splits"][split]), flush=True)
        with open(f"{a.out}/summary.json", "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
