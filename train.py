"""Train one variant of the ablation study from scratch.

    python train.py --data <data folder> --out runs/bsfm_s0 --variant bsfm --seed 0

Settings of the paper (defaults): batch 128, AdamW (learning rate 2e-4, weight decay 0.01), linear warm-up over 2% of
the steps (at least 100) and cosine decay, gradient clipping at 1.0, bfloat16 autocast, exponential moving average of the weights (0.999),
100,000 steps on MC-MED. `--epochs` sets the number of steps from the size of the training set instead. The moving-average weights after the last step are the
evaluated model; no checkpoint is selected.
The validation numbers printed during training (1,024 windows, 10 steps, uniform grid) are a monitor only.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from bsfm import BSFM, VARIANTS
from bsfm.data import Windows, collate


@torch.no_grad()
def monitor(model, ds, idx, nfe, device, bs=256):
    """Mean Pearson correlation between generated and reference windows (sample seed 0)."""
    g = torch.Generator(device=device).manual_seed(0)
    rs = []
    for s in range(0, len(idx), bs):
        batch = collate([ds[i] for i in idx[s:s + bs]], device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            gen = model.sample(batch, nfe, g).float()
        gen = gen - gen.mean(1, keepdim=True)
        ref = batch["ecg"] - batch["ecg"].mean(1, keepdim=True)
        rs.append((gen * ref).sum(1) / (gen.norm(dim=1) * ref.norm(dim=1) + 1e-8))
    return float(torch.cat(rs).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder written by the scripts in prep/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="bsfm")
    ap.add_argument("--lambda-b", type=float, default=1.0, help="weight of the beat-signal loss (joint variants)")
    ap.add_argument("--lambda-aux", type=float, default=1.0, help="weight of the auxiliary loss (fm_beat_loss)")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--epochs", type=float, default=0.0, help="if set, the number of steps is epochs x steps per epoch")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=0, help="0: 2%% of the steps, at least 100 (2,000 of 100,000)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--nfe", type=int, default=10, help="sampling steps of the validation monitor")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-n", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert not os.path.exists(os.path.join(a.out, "ckpt.pt")), f"{a.out}/ckpt.pt exists: pick a new run name"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train = Windows(a.data, "train", clean_only=True)
    val = Windows(a.data, "val", clean_only=True)
    val_idx = np.random.default_rng(0).choice(len(val), min(a.eval_n, len(val)), replace=False)
    loader = torch.utils.data.DataLoader(train, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                         pin_memory=True, persistent_workers=a.workers > 0)
    if a.epochs:
        a.steps = int(round(a.epochs * len(loader)))
    a.warmup = a.warmup or max(100, round(0.02 * a.steps))
    model = BSFM(a.variant, a.lambda_b, a.lambda_aux).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(s / a.steps, 1.0))))
    n_par = sum(p.numel() for p in model.parameters())
    with open(f"{a.out}/args.json", "w") as f:
        json.dump(dict(vars(a), n_params=n_par, n_train=len(train), n_val=len(val)), f, indent=2)
    print(f"{a.variant}: {n_par:,} parameters, {len(train):,} training windows, {a.steps:,} steps on {device}", flush=True)

    step, t0, run_loss = 0, time.time(), []
    log = open(f"{a.out}/log.jsonl", "a")
    while step < a.steps:
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.ema)
            run_loss.append(loss.item())
            step += 1
            if step % 200 == 0:
                print(f"step {step} loss {np.mean(run_loss):.4f} {(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
                log.write(json.dumps(dict(step=step, loss=float(np.mean(run_loss)))) + "\n")
                log.flush()
                run_loss = []
            if step % a.eval_every == 0 or step == a.steps:
                r = monitor(ema, val, val_idx, a.nfe, device)
                print(f"validation monitor at step {step}: Pearson r {r:.4f}", flush=True)
                log.write(json.dumps(dict(step=step, val_pearson_r=r)) + "\n")
                log.flush()
                torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), step=step, args=vars(a)), f"{a.out}/ckpt.pt")
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
