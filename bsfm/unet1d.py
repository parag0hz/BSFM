"""1-D U-Net that predicts the direction of the flow for a 10-s, 120-Hz ECG window.

The PPG (400 samples, 40 Hz) is linearly upsampled to 1,200 samples and concatenated with x_t as an input channel.
Further input channels (the partly generated beat signal of the variants that generate it) are passed through `extra`.
The arguments `cemb` and `ctx` are optional conditioning inputs that the models of the paper do not use.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    ang = 1000.0 * t[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv1d(cin, cout, 7, padding=3)
        self.t = nn.Linear(tdim, 2 * cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv1d(cout, cout, 7, padding=3)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(temb)[..., None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x, ctx=None):
        h = self.n(x).transpose(1, 2)
        kv = h if ctx is None else torch.cat([h, ctx.to(h.dtype)], 1)
        h, _ = self.attn(h, kv, kv, need_weights=False)
        return x + h.transpose(1, 2)


BASE_CH = (64, 128, 256, 256)


def scaled_ch(width: float = 1.0):
    """Channel widths times `width`, rounded to multiples of 8 (GroupNorm groups, attention heads).
    A sequence of four channel counts is taken as it is (sizes below width 0.125, where the rounding would give 0)."""
    if isinstance(width, (list, tuple)):
        assert len(width) == 4 and all(int(c) % 8 == 0 and int(c) > 0 for c in width), width
        return tuple(int(c) for c in width)
    return tuple(int(round(c * width / 8)) * 8 for c in BASE_CH)


class UNet1D(nn.Module):
    def __init__(self, in_extra: int = 0, ch=(64, 128, 256, 256), tdim: int = 256, attn_levels=(3,), out_ch: int = 1,
                 use_ppg: bool = True):
        # use_ppg=False: no PPG input channel at all (the `ppg` argument of forward is ignored); 1 + in_extra input channels
        super().__init__()
        self.tdim, self.out_ch, self.use_ppg = tdim, out_ch, use_ppg
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv1d((2 if use_ppg else 1) + in_extra, ch[0], 7, padding=3)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        skips = []
        for i, co in enumerate(ch):
            blocks = nn.ModuleList([ResBlock(c, co, tdim), ResBlock(co, co, tdim)])
            att = Attention(co) if i in attn_levels else nn.Identity()
            self.down.append(nn.ModuleList([blocks, att]))
            skips.append(co)
            c = co
            self.pool.append(nn.Conv1d(c, c, 4, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
        self.mid = nn.ModuleList([ResBlock(c, c, tdim), Attention(c), ResBlock(c, c, tdim)])
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            blocks = nn.ModuleList([ResBlock(c + skips[i], co, tdim), ResBlock(co, co, tdim)])
            att = Attention(co) if i in attn_levels else nn.Identity()
            self.up.append(nn.ModuleList([blocks, att]))
            c = co
            self.unpool.append(nn.ConvTranspose1d(c, c, 4, stride=2, padding=1) if i > 0 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, out_ch, 7, padding=3))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x_t, t, ppg, extra=None, cemb=None, ctx=None):
        """x_t [B, L], t [B], ppg [B, Lp] -> velocity [B, L]."""
        L = x_t.shape[-1]
        cond = [F.interpolate(ppg[:, None], size=L, mode="linear", align_corners=False)] if getattr(self, "use_ppg", True) else []
        h = torch.cat([x_t[:, None]] + cond + ([extra] if extra is not None else []), dim=1)
        temb = self.tmlp(time_embedding(t, self.tdim))
        if cemb is not None:
            temb = temb + cemb.to(temb.dtype)

        def attend(att, h_):
            return att(h_, ctx) if isinstance(att, Attention) else att(h_)
        h = self.inp(h)
        hs, sizes = [], []
        for (blocks, att), pool in zip(self.down, self.pool):
            for b in blocks:
                h = b(h, temb)
            h = attend(att, h)
            hs.append(h)
            sizes.append(h.shape[-1])
            h = pool(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, temb), ctx), temb)
        for (blocks, att), unpool in zip(self.up, self.unpool):
            s = hs.pop()
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-1], mode="nearest")
            h = blocks[0](torch.cat([h, s], 1), temb)
            h = attend(att, blocks[1](h, temb))
            h = unpool(h)
        y = self.out(h)
        return y[:, 0] if self.out_ch == 1 else y  # [B, L] or [B, out_ch, L]
