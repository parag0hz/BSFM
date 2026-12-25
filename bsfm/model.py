"""Beat-Structured Flow Matching (BSFM) and the five other variants of the ablation study.

Notation of the paper
    x   ECG window: 10 s at 120 Hz, 1,200 samples, z-scored per window
    y   PPG window: 10 s at 40 Hz, 400 samples, z-scored per window
    b   beat signal: b = (h - MU_H) / S_H with h(tau) = max_k exp(-(tau - r_k)^2 / (2 SIGMA_B^2)),
        where r_k are the R-peak times of the reference ECG (training only)
Noise is at t = 0 and data at t = 1. Each component g in {x, b} is interpolated as
    g_t = (1 - alpha_g(t)) eps_g + alpha_g(t) g_1,
    alpha_x(t) = t - kappa_x t (1 - t),    alpha_b(t) = t + kappa_b t (1 - t).
The network predicts the direction d_g = g_1 - eps_g. The velocity is alpha_g'(t) d_g, so the sampler moves each component
by the increment of its own schedule:  g <- g + (alpha_g(t_{k+1}) - alpha_g(t_k)) d_g .

Variants: generated state, schedules, objective (Table 2 of the paper, first row to last row)
    fm                   x        alpha_x = t                        flow matching loss
    fm_beat_loss         x        alpha_x = t                        + regression of the clean beat signal b
    fm_beat_cogen        [x, b]   alpha_x = alpha_b = t              unweighted
    bsfm_no_beat_first   [x, b]   alpha_x = alpha_b = t^2            schedule-corrected
    bsfm                 [x, b]   alpha_x = t^2, alpha_b = 2t - t^2  schedule-corrected
and the sixth variant
    bsfm_linear_beat     [x, b]   alpha_x = t^2, alpha_b = t         schedule-corrected
The first three are sampled with grid="quadratic" in the paper, the other three with grid="uniform".
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .unet1d import UNet1D

FS, L = 120, 1200          # ECG sampling rate (Hz) and window length (samples)
SIGMA_B = 0.0625           # width of the Gaussian kernel (s)
MU_H, S_H = 0.2127, 0.3246  # mean and standard deviation of h over 100,000 clean MC-MED training windows

# name -> (joint generation, auxiliary output, kappa_x, kappa_b, schedule-corrected objective)
VARIANTS = {
    "fm": (False, False, 0.0, 0.0, False),
    "fm_beat_loss": (False, True, 0.0, 0.0, False),
    "fm_beat_cogen": (True, False, 0.0, 0.0, False),
    "bsfm_no_beat_first": (True, False, 1.0, -1.0, True),
    "bsfm_linear_beat": (True, False, 1.0, 0.0, True),
    "bsfm": (True, False, 1.0, 1.0, True),
}


def beat_signal(rpeaks: torch.Tensor) -> torch.Tensor:
    """R-peak times [B, K] in seconds (NaN-padded) -> standardized beat signal b [B, L]."""
    times = rpeaks.float()
    grid = torch.arange(L, device=times.device, dtype=torch.float32) / FS
    d = grid[None, None, :] - torch.nan_to_num(times, nan=-100.0)[:, :, None]
    h = torch.exp(-0.5 * (d / SIGMA_B) ** 2).amax(dim=1)
    return (h - MU_H) / S_H


class BSFM(nn.Module):
    def __init__(self, variant: str = "bsfm", lambda_b: float = 1.0, lambda_aux: float = 1.0):
        super().__init__()
        assert variant in VARIANTS, f"variant {variant}: one of {list(VARIANTS)}"
        self.variant = variant
        self.joint, self.aux, self.kappa_x, self.kappa_b, self.sc = VARIANTS[variant]
        self.lambda_b, self.lambda_aux = float(lambda_b), float(lambda_aux)
        # the joint variants add one input channel (b_t) and one output channel (direction of b); fm_beat_loss adds one output
        self.q = UNet1D(in_extra=1 if self.joint else 0, out_ch=2 if (self.joint or self.aux) else 1)
        self.last_parts, self.last_b = {}, None

    def alphas(self, t):
        """Signal fractions (alpha_x, alpha_b) at flow time t (tensor of any shape)."""
        ax = t if self.kappa_x == 0.0 else t - self.kappa_x * t * (1 - t)
        ab = t if self.kappa_b == 0.0 else t + self.kappa_b * t * (1 - t)
        return ax, ab

    def dalphas(self, t):
        """Derivatives (alpha_x', alpha_b') at t: the weights of the schedule-corrected objective."""
        return 1 - self.kappa_x * (1 - 2 * t), 1 + self.kappa_b * (1 - 2 * t)

    def loss(self, batch):
        """batch: ecg [B, L], ppg [B, 400], rpeaks [B, K] (s, NaN-padded; not needed for variant fm)."""
        x1, ppg = batch["ecg"], batch["ppg"]
        B = x1.shape[0]
        ex = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device)
        ax, ab = self.alphas(t[:, None])
        xt = (1 - ax) * ex + ax * x1
        if not (self.joint or self.aux):  # FM
            lx = ((self.q(xt, t, ppg) - (x1 - ex)) ** 2).mean()
            self.last_parts = {"flow": lx.detach()}
            return lx
        b1 = beat_signal(batch["rpeaks"])
        if self.aux:  # the clean beat signal is regressed and never generated
            y = self.q(xt, t, ppg)
            lx = ((y[:, 0] - (x1 - ex)) ** 2).mean()
            la = ((y[:, 1] - b1) ** 2).mean()
            self.last_parts = {"flow": lx.detach(), "aux_b": la.detach()}
            return lx + self.lambda_aux * la
        eb = torch.randn_like(b1)
        bt = (1 - ab) * eb + ab * b1
        y = self.q(xt, t, ppg, extra=bt[:, None])
        ex2, eb2 = (y[:, 0] - (x1 - ex)) ** 2, (y[:, 1] - (b1 - eb)) ** 2
        if self.sc:  # each component's error is weighted by the derivative of its schedule
            wx, wb = self.dalphas(t[:, None])
            ex2, eb2 = wx * ex2, wb * eb2
        lx, lb = ex2.mean(), eb2.mean()
        self.last_parts = {"flow": lx.detach(), "flow_b": lb.detach()}
        return lx + self.lambda_b * lb

    @torch.no_grad()
    def sample(self, batch, nfe: int = 10, generator=None, gen_b=None, grid: str = "uniform"):
        """Generate ECG windows [B, L] from batch["ppg"] with `nfe` network evaluations.

        generator  random generator of the ECG start noise
        gen_b      random generator of the beat-signal start noise (default: `generator`, after the ECG noise)
        grid       "uniform": t_k = k / nfe;
                   "quadratic": t_k = (k / nfe)^2, used in the paper for the variants with alpha_x = t
        The generated beat signal (joint variants) or the auxiliary estimate at the last step (fm_beat_loss) is kept in
        self.last_b. Inference needs only the PPG: no R-peak label, detector, or threshold is used.
        """
        assert grid in ("uniform", "quadratic"), grid
        ppg = batch["ppg"]
        B = ppg.shape[0]
        x = torch.randn(B, L, device=ppg.device, generator=generator)
        b = torch.randn(B, L, device=ppg.device, generator=gen_b if gen_b is not None else generator) if self.joint else None
        ts = torch.linspace(0, 1, nfe + 1, device=ppg.device)
        if grid == "quadratic":
            ts = ts * ts
        self.last_b = None
        for i in range(nfe):
            t0, t1 = ts[i], ts[i + 1]
            (ax0, ab0), (ax1, ab1) = self.alphas(t0), self.alphas(t1)
            if self.joint:
                y = self.q(x, t0.expand(B), ppg, extra=b[:, None])
                dx, db = y[:, 0], y[:, 1]
                b = b + (ab1 - ab0) * db
            else:
                y = self.q(x, t0.expand(B), ppg)
                dx = y[:, 0] if self.aux else y
                if self.aux:
                    self.last_b = y[:, 1].float()
            x = x + (ax1 - ax0) * dx
        if self.joint:
            self.last_b = b.float()
        return x
