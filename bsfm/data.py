"""Dataset over the windows written by the scripts in prep/.

A data folder holds, for each split (train, val, test):
    <split>_ecg.npy   [N, 1200]  lead II ECG, 10 s at 120 Hz
    <split>_ppg.npy   [N, 480]   PPG, 12 s at 40 Hz that start at the same recording time as the ECG window
    <split>_rpk.npy   [N, K]     R-peak times of the ECG window in seconds, NaN-padded (NeuroKit2)
    <split>_meta.csv             one row per window; the column `clean` marks the windows that pass the quality criteria
The models use the first 10 s of the stored PPG: ECG and PPG are cut at the same recording time without time alignment.
Both signals are z-scored per window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

FS_E, FS_P, N_P = 120, 40, 400


def zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


class Windows(torch.utils.data.Dataset):
    """Returns the z-scored ECG [1200] and PPG [400], the R-peak times and the row index of a window.

    clean_only=True keeps the windows that pass the signal-quality criteria (training); False keeps every window
    (evaluation: all windows of a split in stored order).
    """

    def __init__(self, root: str, split: str, clean_only: bool = True):
        self.meta = pd.read_csv(f"{root}/{split}_meta.csv")
        self.ecg = np.load(f"{root}/{split}_ecg.npy", mmap_mode="r")
        self.ppg = np.load(f"{root}/{split}_ppg.npy", mmap_mode="r")
        self.rpk = np.load(f"{root}/{split}_rpk.npy", mmap_mode="r")
        assert self.ppg.shape[1] // 12 == FS_P, "the stored PPG must span 12 s at 40 Hz"
        self.rows = np.flatnonzero(self.meta.clean.to_numpy()) if clean_only else np.arange(len(self.meta))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        j = self.rows[i]
        return dict(
            ecg=torch.from_numpy(zscore(np.asarray(self.ecg[j], dtype=np.float32))),
            ppg=torch.from_numpy(zscore(np.asarray(self.ppg[j, :N_P], dtype=np.float32))),
            rpeaks=torch.from_numpy(np.array(self.rpk[j], dtype=np.float32)),
            row=int(j),
        )


def collate(items, device):
    return {k: torch.stack([x[k] for x in items]).to(device) for k in ("ecg", "ppg", "rpeaks")}
