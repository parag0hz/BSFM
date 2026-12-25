"""Visit-level access to MC-MED waveforms: segment headers, ECG/PPG overlaps, splits."""
from __future__ import annotations

import glob
import os

import pandas as pd

from signals.wfdb_lite import read_header

DATA = os.environ.get("MCMED_DATA", "data/mc-med/data")  # the `data` folder of the MC-MED release




def visit_dir(csn: str) -> str:
    return f"{DATA}/waveforms/{csn[-3:]}/{csn}"


def load_segments(csn: str, typ: str):
    heas = glob.glob(f"{visit_dir(csn)}/{typ}/*.hea")
    heas.sort(key=lambda p: int(os.path.basename(p).rsplit("_", 1)[1].split(".")[0]))
    return [read_header(p) for p in heas]


def overlaps(ecg_segs, ppg_segs, min_len: float):
    """Absolute-time intersections of every ECG segment with every PPG segment."""
    ref = min(s.start for s in ecg_segs + ppg_segs)
    out = []
    for ei, e in enumerate(ecg_segs):
        e0 = (e.start - ref).total_seconds()
        e1 = e0 + e.duration
        for pi, p in enumerate(ppg_segs):
            p0 = (p.start - ref).total_seconds()
            p1 = p0 + p.duration
            s, t = max(e0, p0), min(e1, p1)
            if t - s >= min_len:
                out.append(dict(ei=ei, pi=pi, s=s, t=t, e0=e0, p0=p0))
    return out



def paired_visits():
    summ = pd.read_csv(f"{DATA}/waveform_summary.csv", dtype={"CSN": str})
    types = summ.groupby("CSN")["Type"].apply(set)
    paired = [c for c, t in types.items() if {"II", "Pleth"} <= t]
    split = {}
    for sp in ["train", "val", "test"]:
        for c in pd.read_csv(f"{DATA}/split_random_{sp}.csv", header=None, dtype=str)[0]:
            split[c] = sp
    return [(c, split.get(c, "none")) for c in paired]

