"""Generate ECG windows for every window of a split with a trained model.

    python sample.py --ckpt runs/bsfm_s0/ckpt.pt --data <data folder> --split test --out gen/bsfm_s0
    python sample.py --ckpt runs/fm_s0/ckpt.pt   --data <data folder> --split test --out gen/fm_s0 --grid quadratic

Settings of the paper (defaults): moving-average weights, 10 steps, eight samples per window, batch 256, bfloat16
autocast. Sample n starts from the ECG noise of seed n and the beat-signal noise of seed 1,000,003 + n in every variant,
so comparisons between variants are paired by noise. The paper samples the variants fm, fm_beat_loss and fm_beat_cogen
with --grid quadratic and the other three with --grid uniform. Each generated window is z-scored before it is stored.
Outputs: <out>/s<n>.npy [N, 1200] float32 and, for variants with a beat signal, <out>/b_s<n>.npy [N, 1200] float16.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from bsfm import BSFM
from bsfm.data import Windows, collate

L = 1200
SEED_B = 1_000_003


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--grid", choices=["uniform", "quadratic"], default="uniform")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"{a.out} exists and is not overwritten"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)  # a checkpoint written by train.py
    model = BSFM(ck["args"]["variant"], ck["args"]["lambda_b"], ck["args"]["lambda_aux"]).to(device).eval()
    model.load_state_dict(ck["ema"])
    ds = Windows(a.data, a.split, clean_only=False)
    N = len(ds)
    os.makedirs(a.out)
    for n in range(a.samples):
        g = torch.Generator(device=device).manual_seed(n)
        gb = torch.Generator(device=device).manual_seed(SEED_B + n)
        out = np.lib.format.open_memmap(os.path.join(a.out, f"s{n}.npy"), "w+", np.float32, (N, L))
        bout = None
        for s in range(0, N, a.bs):
            batch = collate([ds[i] for i in range(s, min(s + a.bs, N))], device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                x = model.sample(batch, a.nfe, g, gen_b=gb, grid=a.grid)
            x = x.float().cpu().numpy()
            if model.last_b is not None:
                if bout is None:
                    bout = np.lib.format.open_memmap(os.path.join(a.out, f"b_s{n}.npy"), "w+", np.float16, (N, L))
                bout[s:s + len(x)] = model.last_b.cpu().numpy().astype(np.float16)
            out[s:s + len(x)] = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
        out.flush()
        if bout is not None:
            bout.flush()
        assert np.isfinite(np.asarray(out)).all(), f"sample {n}: non-finite output"
    json.dump(dict(ckpt=a.ckpt, step=int(ck.get("step", -1)), split=a.split, nfe=a.nfe, grid=a.grid, samples=a.samples, windows=N),
              open(os.path.join(a.out, "DONE.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
