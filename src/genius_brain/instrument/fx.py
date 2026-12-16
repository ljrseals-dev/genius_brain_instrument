"""Tiny offline effects: Schroeder reverb and peak normalisation (stdlib only)."""
from __future__ import annotations


def reverb(x: list[float], sr: int, mix: float = 0.28, decay: float = 0.78,
           tail_s: float = 1.6,
           delays_ms: tuple[float, ...] = (29.7, 37.1, 41.1, 43.7)) -> list[float]:
    x = x + [0.0] * int(tail_s * sr)
    wet = [0.0] * len(x)
    for ms in delays_ms:
        d = max(1, int(sr * ms / 1000.0))
        buf = [0.0] * len(x)
        for n in range(len(x)):
            y = x[n] + (decay * buf[n - d] if n >= d else 0.0)
            buf[n] = y
            wet[n] += y * 0.25
    for ms, g in ((5.0, 0.7), (1.7, 0.7)):  # series allpass for density
        d = max(1, int(sr * ms / 1000.0))
        out = [0.0] * len(wet)
        for n in range(len(wet)):
            xd = wet[n - d] if n >= d else 0.0
            yd = out[n - d] if n >= d else 0.0
            out[n] = -g * wet[n] + xd + g * yd
        wet = out
    return [(1.0 - mix) * a + mix * b * 0.35 for a, b in zip(x, wet, strict=True)]


def normalize(x: list[float], peak: float = 0.89) -> list[float]:
    m = max((abs(v) for v in x), default=0.0)
    return x if m == 0.0 else [v * peak / m for v in x]
