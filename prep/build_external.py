"""Paired 10 s lead II / PPG windows from public datasets, in the layout of prep/build_windows.py, with subject-wise folds.

Datasets (both 125 Hz bedside-monitor recordings, lead II and fingertip PPG):
  bidmc             PhysioNet "BIDMC PPG and Respiration Dataset" 1.0.0, bidmc_csv/ (53 records of 8 min)
  mimic_perform_af  Zenodo 6807403 "MIMIC PERform AF", the two *_csv.zip archives unpacked (35 records of 20 min,
                    19 in atrial fibrillation, 16 not)
                    Records af005, af007 and af014 do not contain lead II. They are kept in the folds; the paper leaves them
                    out of the evaluation (evaluate.py --exclude-records af005,af007,af014).

Signal processing is the one of the MC-MED build with --ecg-filter none: ECG resampled to 120 Hz and nothing else,
PPG band-pass 0.5-8 Hz (zero-phase, 2 s of padding) and resampled to 40 Hz, the same R-peak / pulse detectors and the
same `clean` rule. ECG and PPG are cut at the same record time (dt_ppg = 0): no time alignment. The PPG is stored 2 s
longer than the ECG only to keep the file layout; the loader uses the first 10 s.

Windows: every `--stride` seconds over each record ("dense"); the windows on the non-overlapping 10 s grid carry
grid = True. A record is one `csn`; folds are made over SUBJECTS (original MIMIC subject ids from the *_Fix.txt /
*_fix.txt files), stratified by the AF label where there is one.
Fold k (root <out>/fold<k>, readable by train.py and sample.py as --data):
  test  = grid windows of the subjects of part k
  val   = grid windows of the subjects of part (k + 1) mod K
  train = dense windows of all other subjects
<out>/all holds the grid windows of every subject as one test split (the union of the five test parts), for models
trained on other data.

  python prep/build_external.py --dataset bidmc --src data/ext_raw/bidmc --out data/ext/bidmc
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from signals.signal import detect_ecg, detect_ppg, lag_in_range, longest_const_run  # noqa: E402

WIN, PPG_SPAN, PAD = 10.0, 12.0, 2.0
FS_E, FS_P = 120, 40
N_E, N_P = int(WIN * FS_E), int(PPG_SPAN * FS_P)
MAX_R, MAX_P = 40, 50
ARRAYS = [("ecg", N_E), ("ppg", N_P), ("rpk", MAX_R), ("ppk", MAX_P)]
LAG_LO, LAG_HI = 0.05, 0.85  # s; search range of the R-peak -> PPG max-slope delay in these recordings


def bandpass(x, fs, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x)


def resample(x, fs_in, fs_out):
    from fractions import Fraction
    from scipy.signal import resample_poly
    f = Fraction(int(fs_out), int(fs_in))
    return resample_poly(x, f.numerator, f.denominator)


def pad_to(x, n):
    out = np.full(n, np.nan, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)[:n]
    out[:len(x)] = x
    return out


def field(text: str, key: str) -> str:
    m = re.search(rf"^{re.escape(key)}:[ \t]*(\S*)", text, flags=re.M)
    return m.group(1) if m else ""


def records(dataset: str, src: str) -> list[dict]:
    out = []
    if dataset == "bidmc":
        for f in sorted(glob.glob(f"{src}/bidmc_*_Signals.csv")):
            rid = os.path.basename(f)[:8].replace("_", "")
            fix = open(f.replace("_Signals.csv", "_Fix.txt"), errors="replace").read()
            out.append(dict(csn=rid, path=f, subject=field(fix, "MIMIC II matched wdb ID") or rid, ecg_col="II",
                            ppg_col="PLETH", label=0, age=field(fix, "Age"), sex=field(fix, "Gender")))
    elif dataset == "mimic_perform_af":
        for grp, lab in (("af", 1), ("non_af", 0)):
            for f in sorted(glob.glob(f"{src}/mimic_perform_{grp}_csv/*_data.csv")):
                rid = os.path.basename(f).replace("mimic_perform_", "").replace("_data.csv", "").replace("_", "")
                fix = open(f.replace("_data.csv", "_fix.txt"), errors="replace").read()
                out.append(dict(csn=rid, path=f, subject=field(fix, "Original Subject ID") or rid, ecg_col="ECG",
                                ppg_col="PPG", label=lab, age="", sex=""))
    else:
        raise ValueError(dataset)
    return out


def process_record(args):
    rec, stride, fs = args
    warnings.filterwarnings("ignore")
    reasons = Counter()
    df = pd.read_csv(rec["path"])
    df.columns = [c.strip() for c in df.columns]
    if rec["ecg_col"] not in df.columns or rec["ppg_col"] not in df.columns:
        reasons["record without lead II or PPG"] += 1
        return [], None, reasons
    ecg, ppg = df[rec["ecg_col"]].to_numpy(dtype=np.float64), df[rec["ppg_col"]].to_numpy(dtype=np.float64)
    dur = len(ecg) / fs
    ne, npp = int(round((WIN + 2 * PAD) * fs)), int(round((PPG_SPAN + 2 * PAD) * fs))
    ce, cp = slice(int(PAD * fs), int((PAD + WIN) * fs)), slice(int(PAD * fs), int((PAD + PPG_SPAN) * fs))
    per_grid = int(round(WIN / stride))
    metas, ecgs, ppgs, rpks, ppks = [], [], [], [], []
    k = 0
    while PAD + k * stride + PPG_SPAN + PAD <= dur + 1e-9:
        t = PAD + k * stride
        k += 1
        i0 = int(round((t - PAD) * fs))
        xe, xp = ecg[i0:i0 + ne], ppg[i0:i0 + npp]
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
            r_idx, inverted, ecg_q = detect_ecg(xe, fs)
            p_ms, _, ppg_q = detect_ppg(xp, fs)
        except Exception:  # noqa: BLE001
            reasons["detector error"] += 1
            continue
        r = r_idx / fs - PAD
        r = r[(r >= 0) & (r < WIN)]
        q = p_ms / fs - PAD
        q = q[(q >= 0) & (q < PPG_SPAN)]
        rr, pp = np.diff(r), np.diff(q)
        lag = lag_in_range(r, q, lo=LAG_LO, hi=LAG_HI) or {}
        ecg_out = resample(xe, fs, FS_E)[int(PAD * FS_E):int(PAD * FS_E) + N_E]
        ppg_out = resample(bandpass(xp, fs, 0.5, 8.0), fs, FS_P)[int(PAD * FS_P):int(PAD * FS_P) + N_P]
        if len(ecg_out) != N_E or len(ppg_out) != N_P:
            reasons["resample length"] += 1
            continue
        core_p = xp[cp]
        meta = dict(
            csn=rec["csn"], subject=rec["subject"], label=rec["label"], w=k - 1, grid=bool((k - 1) % per_grid == 0),
            t_ecg=round(t, 4), dt_ppg=0.0, ecg_seg=0, ppg_seg=0, inverted=inverted, n_r=len(r), n_p=len(q),
            hr_ecg=60 / np.median(rr) if len(rr) >= 2 else np.nan,
            hr_ppg=60 / np.median(pp) if len(pp) >= 2 else np.nan,
            ecg_q=float(np.nanmean(ecg_q[ce])), ppg_q=float(np.nanmean(ppg_q[cp])),
            ecg_flat_s=longest_const_run(xe[ce]) / fs, ppg_flat_s=longest_const_run(core_p) / fs,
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


def assign_parts(meta: pd.DataFrame, k: int, seed: int) -> dict:
    """subject -> part in 0..k-1; subjects with the AF label are dealt separately so every part has both groups."""
    subj = meta.groupby("subject").label.max()
    rng = np.random.default_rng(seed)
    part, i = {}, 0
    for lab in sorted(subj.unique()):
        names = np.array(sorted(subj.index[subj == lab]))
        for s in names[rng.permutation(len(names))]:
            part[s] = i % k
            i += 1
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["bidmc", "mimic_perform_af"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fs", type=float, default=125.0)
    ap.add_argument("--stride", type=float, default=2.0, help="s between window starts (training windows overlap)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = records(a.dataset, a.src)
    metas, parts, reasons = [], {n: [] for n, _ in ARRAYS}, Counter()
    with Pool(a.workers) as pool:
        for m, arrs, why in pool.imap(process_record, [(r, a.stride, a.fs) for r in recs]):
            reasons.update(why)
            if m:
                metas += m
                for (name, _), x in zip(ARRAYS, arrs):
                    parts[name].append(x)
    meta = pd.DataFrame(metas)
    data = {n: np.concatenate(v) for n, v in parts.items()}
    order = np.lexsort((meta.t_ecg.to_numpy(), meta.csn.to_numpy()))
    meta = meta.iloc[order].reset_index(drop=True)
    data = {n: v[order] for n, v in data.items()}
    print(f"{a.dataset}: {len(recs)} records, {meta.subject.nunique()} subjects, {len(meta):,} windows "
          f"({int(meta.grid.sum()):,} on the 10 s grid), clean {meta.clean.mean():.1%}; {dict(reasons)}", flush=True)
    part = assign_parts(meta, a.folds, a.seed)
    meta["part"] = meta.subject.map(part).astype(int)
    meta.to_csv(f"{a.out}/all_meta.csv", index=False)
    g = meta[meta.grid & meta.clean]
    summary = dict(args=vars(a), records=len(recs), subjects=int(meta.subject.nunique()), windows=len(meta),
                   grid_windows=int(meta.grid.sum()), clean_share=float(meta.clean.mean()), reasons=dict(reasons),
                   inverted_share=float(meta.inverted.mean()),
                   lag_s=dict(median=float(g.lag.median()), p10=float(g.lag.quantile(0.1)), p90=float(g.lag.quantile(0.9)),
                              record_median_sd=float(g.groupby("csn").lag.median().std())),
                   hr=dict(median=float(g.hr_ecg.median()), p10=float(g.hr_ecg.quantile(0.1)), p90=float(g.hr_ecg.quantile(0.9))),
                   ecg_filter="none, 125->120 Hz resample_poly", ppg_filter="butter4 band 0.5-8 Hz, sosfiltfilt, 125->40 Hz resample_poly",
                   folds={})
    p, is_grid = meta.part.to_numpy(), meta.grid.to_numpy()
    for k in range(a.folds):
        root = f"{a.out}/fold{k}"
        os.makedirs(root, exist_ok=True)
        sel = dict(test=(p == k) & is_grid, val=(p == (k + 1) % a.folds) & is_grid,
                   train=(p != k) & (p != (k + 1) % a.folds))
        info = {}
        for split, mask in sel.items():
            rows = np.flatnonzero(mask)
            for name, _ in ARRAYS:
                np.save(f"{root}/{split}_{name}.npy", data[name][rows])
            m = meta.iloc[rows].copy()
            m.insert(1, "split", split)
            m.to_csv(f"{root}/{split}_meta.csv", index=False)
            info[split] = dict(windows=len(rows), clean=int(m.clean.sum()), records=int(m.csn.nunique()),
                               subjects=int(m.subject.nunique()), af_records=int(m.groupby("csn").label.max().sum()))
        assert not set(meta.subject[sel["train"]]) & (set(meta.subject[sel["val"]]) | set(meta.subject[sel["test"]]))
        assert not set(meta.subject[sel["val"]]) & set(meta.subject[sel["test"]])
        summary["folds"][k] = info
        print(f"fold {k}: " + "; ".join(f"{s} {v['windows']:,} windows ({v['clean']:,} clean), {v['records']} records, "
                                         f"{v['subjects']} subjects" for s, v in info.items()), flush=True)
    root = f"{a.out}/all"  # grid windows of every subject as one test split: for models trained on other data
    os.makedirs(root, exist_ok=True)
    rows = np.flatnonzero(is_grid)
    for name, _ in ARRAYS:
        np.save(f"{root}/test_{name}.npy", data[name][rows])
    m = meta.iloc[rows].copy()
    m.insert(1, "split", "test")
    m.to_csv(f"{root}/test_meta.csv", index=False)
    summary["all"] = dict(windows=len(rows), clean=int(m.clean.sum()), records=int(m.csn.nunique()))
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("lag_s", "hr", "inverted_share", "clean_share")}), flush=True)


if __name__ == "__main__":
    main()
