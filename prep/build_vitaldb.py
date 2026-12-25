"""Paired 10 s lead II / PPG windows from VitalDB (open surgical dataset), in the layout of prep/build_windows.py.

Source: the two 500 Hz tracks SNUADC/ECG_II and SNUADC/PLETH of every case that has both, fetched from the open API
(https://api.vitaldb.net/<track id>, list in /trks, clinical table with `subjectid` in /cases) into
<src>/tracks/<caseid>_{ecg,ppg}.csv.gz. Both tracks come from one acquisition device and share the time axis.

Signal processing is the one of the MC-MED build with --ecg-filter none (ECG resampled 500 -> 120 Hz and nothing else,
PPG band-pass 0.5-8 Hz zero-phase on 2 s of padding and resampled to 40 Hz), the same detectors and `clean` rule, and
no time alignment (dt_ppg = 0). Windows with any missing sample are dropped.

Windows: K per case at stratified random positions over the stretches where both signals exist, never overlapping
(as in the MC-MED build): --k-train for training cases, --k-eval for validation and test cases.
Split: by SUBJECT (a subject can have several cases), 80 / 10 / 10 with a fixed seed. One split, no folds: the dataset
is large. --exclude-subjects takes a text file with one VitalDB subject id per line. Their training windows are marked
clean = False (never used for training) and their validation windows are removed; the test split does not change. The
paper excludes the subjects of the VitalDB Arrhythmia Database in this way.

  python prep/build_vitaldb.py --src data/ext_raw/vitaldb --out data/ext/vitaldb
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
from prep.build_external import ARRAYS, FS_E, FS_P, LAG_HI, LAG_LO, MAX_P, MAX_R, N_E, N_P, PAD, PPG_SPAN, WIN, bandpass, pad_to, resample  # noqa: E402

FS = 500.0
MIN_GAP = 10.5  # min distance between window starts in one case


def pick_starts(ranges, k, rng):
    """k stratified random start times over the (lo, hi) ranges, at least MIN_GAP apart (prep/build_windows.py)."""
    lens = np.array([hi - lo for lo, hi in ranges])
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
        out.append(ranges[j][0] + (u - cum[j]))
    return out


def process_case(args):
    caseid, subject, split, k, seed, src = args
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, int(caseid)])
    reasons = Counter()
    try:
        ecg = pd.read_csv(f"{src}/tracks/{caseid}_ecg.csv.gz", usecols=[1], dtype=np.float32).iloc[:, 0].to_numpy()
        ppg = pd.read_csv(f"{src}/tracks/{caseid}_ppg.csv.gz", usecols=[1], dtype=np.float32).iloc[:, 0].to_numpy()
    except Exception:  # noqa: BLE001
        reasons["case read error"] += 1
        return [], None, reasons
    n = min(len(ecg), len(ppg))
    ok = ~(np.isnan(ecg[:n]) | np.isnan(ppg[:n]))
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    need = PPG_SPAN + 2 * PAD
    ranges = [(a / FS + PAD, b / FS - PPG_SPAN - PAD) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
              if (b - a) / FS > need]
    starts = pick_starts(ranges, k, rng) if ranges else []
    if not starts:
        reasons["case without a stretch of both signals"] += 1
        return [], None, reasons
    ne, npp = int(round((WIN + 2 * PAD) * FS)), int(round((PPG_SPAN + 2 * PAD) * FS))
    ce, cp = slice(int(PAD * FS), int((PAD + WIN) * FS)), slice(int(PAD * FS), int((PAD + PPG_SPAN) * FS))
    metas, ecgs, ppgs, rpks, ppks = [], [], [], [], []
    for wi, t in enumerate(starts):
        i0 = int(round((t - PAD) * FS))
        xe, xp = ecg[i0:i0 + ne].astype(np.float64), ppg[i0:i0 + npp].astype(np.float64)
        if len(xe) < ne or len(xp) < npp:
            reasons["short read"] += 1
            continue
        if np.isnan(xe).any() or np.isnan(xp).any():
            reasons["missing samples"] += 1
            continue
        if xe[ce].std() == 0 or xp[cp].std() == 0:
            reasons["constant signal"] += 1
            continue
        try:
            r_idx, inverted, ecg_q = detect_ecg(xe, FS)
            p_ms, _, ppg_q = detect_ppg(xp, FS)
        except Exception:  # noqa: BLE001
            reasons["detector error"] += 1
            continue
        r = r_idx / FS - PAD
        r = r[(r >= 0) & (r < WIN)]
        q = p_ms / FS - PAD
        q = q[(q >= 0) & (q < PPG_SPAN)]
        rr, pp = np.diff(r), np.diff(q)
        lag = lag_in_range(r, q, lo=LAG_LO, hi=LAG_HI) or {}
        ecg_out = resample(xe, FS, FS_E)[int(PAD * FS_E):int(PAD * FS_E) + N_E]
        ppg_out = resample(bandpass(xp, FS, 0.5, 8.0), FS, FS_P)[int(PAD * FS_P):int(PAD * FS_P) + N_P]
        if len(ecg_out) != N_E or len(ppg_out) != N_P:
            reasons["resample length"] += 1
            continue
        core_p = xp[cp]
        meta = dict(
            csn=str(caseid), subject=str(subject), split=split, w=wi, t_ecg=round(i0 / FS + PAD, 4), dt_ppg=0.0,
            ecg_seg=0, ppg_seg=0, inverted=inverted, n_r=len(r), n_p=len(q),
            hr_ecg=60 / np.median(rr) if len(rr) >= 2 else np.nan,
            hr_ppg=60 / np.median(pp) if len(pp) >= 2 else np.nan,
            ecg_q=float(np.nanmean(ecg_q[ce])), ppg_q=float(np.nanmean(ppg_q[cp])),
            ecg_flat_s=longest_const_run(xe[ce]) / FS, ppg_flat_s=longest_const_run(core_p) / FS,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/ext_raw/vitaldb")
    ap.add_argument("--out", default="data/ext/vitaldb")
    ap.add_argument("--k-train", type=int, default=20)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="cases, for a quick test")
    ap.add_argument("--exclude-subjects", default="", help="text file: subject ids kept out of training and validation")
    a = ap.parse_args()
    excluded = set(open(a.exclude_subjects).read().split()) if a.exclude_subjects else set()
    os.makedirs(a.out, exist_ok=True)
    raw = open(f"{a.src}/cases.csv", "rb").read(2)
    cases = pd.read_csv(f"{a.src}/cases.csv", compression="gzip" if raw == b"\x1f\x8b" else None, encoding="utf-8-sig")
    subj_of = dict(zip(cases.caseid.astype(int), cases.subjectid.astype(int)))
    have = sorted(int(f.split("_")[0]) for f in os.listdir(f"{a.src}/tracks") if f.endswith("_ecg.csv.gz")
                  and os.path.exists(f"{a.src}/tracks/{f.split('_')[0]}_ppg.csv.gz"))
    have = [c for c in have if c in subj_of]
    if a.limit:
        have = have[:a.limit]
    subjects = np.array(sorted({subj_of[c] for c in have}))
    perm = np.random.default_rng(a.seed).permutation(len(subjects))
    n_val = n_test = len(subjects) // 10
    split_of = {int(s): ("test" if i < n_test else "val" if i < n_test + n_val else "train") for i, s in zip(np.argsort(perm), subjects)}
    jobs = [(c, subj_of[c], split_of[subj_of[c]], a.k_train if split_of[subj_of[c]] == "train" else a.k_eval, a.seed, a.src) for c in have]
    metas, parts, reasons, t0 = [], {n: [] for n, _ in ARRAYS}, Counter(), time.time()
    with Pool(a.workers) as pool:
        for v, (m, arrs, why) in enumerate(pool.imap_unordered(process_case, jobs, chunksize=4), 1):
            reasons.update(why)
            if m:
                metas += m
                for (name, _), x in zip(ARRAYS, arrs):
                    parts[name].append(x)
            if v % 500 == 0 or v == len(jobs):
                el = time.time() - t0
                print(f"{v}/{len(jobs)} cases, {len(metas):,} windows, {el / 60:.1f} min, eta {el / v * (len(jobs) - v) / 60:.1f} min", flush=True)
    meta = pd.DataFrame(metas)
    data = {n: np.concatenate(v) for n, v in parts.items()}
    order = np.lexsort((meta.t_ecg.to_numpy(), meta.csn.astype(int).to_numpy()))
    meta = meta.iloc[order].reset_index(drop=True)
    data = {n: v[order] for n, v in data.items()}
    ex = meta.subject.isin(excluded).to_numpy()
    meta.loc[ex & (meta.split == "train").to_numpy(), "clean"] = False
    keep = ~(ex & (meta.split == "val").to_numpy())
    meta, data = meta[keep].reset_index(drop=True), {n: v[keep] for n, v in data.items()}
    summary = dict(args=vars(a), cases=len(have), subjects=len(subjects), reasons=dict(reasons),
                   ecg_filter="none, 500->120 Hz resample_poly", ppg_filter="butter4 band 0.5-8 Hz, sosfiltfilt, 500->40 Hz resample_poly", splits={})
    for split in ("test", "val", "train"):
        rows = np.flatnonzero((meta.split == split).to_numpy())
        m = meta.iloc[rows]
        for name, _ in ARRAYS:
            np.save(f"{a.out}/{split}_{name}.npy", data[name][rows])
        m.to_csv(f"{a.out}/{split}_meta.csv", index=False)
        g = m[m.clean]
        summary["splits"][split] = dict(
            windows=len(m), clean=int(m.clean.sum()), cases=int(m.csn.nunique()), subjects=int(m.subject.nunique()),
            inverted_share=float(m.inverted.mean()),
            lag_s=dict(median=float(g.lag.median()), p10=float(g.lag.quantile(0.1)), p90=float(g.lag.quantile(0.9)),
                       case_median_sd=float(g.groupby("csn").lag.median().std())),
            hr=dict(median=float(g.hr_ecg.median()), p10=float(g.hr_ecg.quantile(0.1)), p90=float(g.hr_ecg.quantile(0.9))))
        print(f"{split}: {json.dumps(summary['splits'][split])}", flush=True)
    assert not set(meta.subject[meta.split == "train"]) & set(meta.subject[meta.split != "train"])
    assert not set(meta.subject[meta.split == "val"]) & set(meta.subject[meta.split == "test"])
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"reasons: {dict(reasons)}", flush=True)


if __name__ == "__main__":
    main()
