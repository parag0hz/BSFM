"""Minimal reader for the single-signal WFDB records in MC-MED.

MC-MED stores lead II as format 16 (int16 LE) and Pleth as format 212 (12-bit packed).
Only these two formats and one signal per record are supported. Samples can be read as
a slice without loading the whole file.
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass

import numpy as np

INVALID = {16: -32768, 32: -2147483648, 80: -128, 212: -2048}


@dataclass
class SegHeader:
    dat_path: str
    name: str
    fs: float
    n: int
    start: dt.datetime
    fmt: int
    gain: float
    baseline: int
    byte_offset: int
    init_val: int
    checksum: int

    @property
    def duration(self) -> float:
        return self.n / self.fs


def _parse_datetime(tstr: str, dstr: str) -> dt.datetime:
    h, m, s = tstr.split(":")
    d, mo, y = (int(x) for x in dstr.split("/"))
    return dt.datetime(y, mo, d, int(h), int(m)) + dt.timedelta(seconds=float(s))


def read_header(hea_path: str) -> SegHeader:
    with open(hea_path) as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    rec = lines[0].split()
    if int(rec[1]) != 1:
        raise ValueError(f"{hea_path}: expected 1 signal, got {rec[1]}")
    fs = float(rec[2].split("/")[0].split("(")[0])
    n = int(rec[3])
    start = _parse_datetime(rec[4], rec[5])

    sig = lines[1].split()
    fmt_field = sig[1]
    byte_offset = int(fmt_field.split("+")[1]) if "+" in fmt_field else 0
    fmt = int(fmt_field.split("+")[0].split("x")[0].split(":")[0])
    if fmt not in INVALID:
        raise ValueError(f"{hea_path}: unsupported format {fmt}")
    gain_field = sig[2].split("/")[0]
    adc_zero = int(sig[4])
    if "(" in gain_field:
        gain = float(gain_field.split("(")[0])
        baseline = int(gain_field.split("(")[1].rstrip(")"))
    else:
        gain, baseline = float(gain_field), adc_zero
    if gain == 0:
        gain = 200.0  # WFDB default
    dat_path = os.path.join(os.path.dirname(hea_path), sig[0])
    return SegHeader(dat_path, rec[0], fs, n, start, fmt, gain, baseline, byte_offset,
                     int(sig[5]), int(sig[6]))


def read_adc(h: SegHeader, i0: int = 0, i1: int | None = None) -> np.ndarray:
    """Raw ADC samples [i0, i1) as int32."""
    i1 = h.n if i1 is None else min(i1, h.n)
    i0 = max(i0, 0)
    if i1 <= i0:
        return np.zeros(0, dtype=np.int32)
    if h.fmt == 16:
        return np.fromfile(h.dat_path, dtype="<i2", count=i1 - i0,
                           offset=h.byte_offset + 2 * i0).astype(np.int32)
    if h.fmt == 32:
        return np.fromfile(h.dat_path, dtype="<i4", count=i1 - i0,
                           offset=h.byte_offset + 4 * i0).astype(np.int64)
    if h.fmt == 80:  # 8-bit offset binary
        return np.fromfile(h.dat_path, dtype=np.uint8, count=i1 - i0,
                           offset=h.byte_offset + i0).astype(np.int32) - 128
    # format 212: two 12-bit samples per 3 bytes
    p0, p1 = i0 // 2, (i1 + 1) // 2
    raw = np.fromfile(h.dat_path, dtype=np.uint8, count=3 * (p1 - p0),
                      offset=h.byte_offset + 3 * p0)
    pad = (-len(raw)) % 3
    if pad:
        raw = np.concatenate([raw, np.zeros(pad, dtype=np.uint8)])
    b = raw.reshape(-1, 3).astype(np.int32)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    out = np.empty(2 * len(b), dtype=np.int32)
    out[0::2], out[1::2] = s0, s1
    out[out > 2047] -= 4096
    k = i0 - 2 * p0
    return out[k:k + (i1 - i0)]


def read_slice(h: SegHeader, i0: int = 0, i1: int | None = None) -> np.ndarray:
    """Physical units, float64, invalid samples as NaN."""
    adc = read_adc(h, i0, i1)
    x = (adc - h.baseline) / h.gain
    x[adc == INVALID[h.fmt]] = np.nan
    return x


def verify(h: SegHeader) -> bool:
    """Check the header's first-sample and 16-bit checksum fields against the file."""
    adc = read_adc(h)
    return len(adc) == h.n and adc[0] == h.init_val and (int(adc.sum()) & 0xFFFF) == (h.checksum & 0xFFFF)
