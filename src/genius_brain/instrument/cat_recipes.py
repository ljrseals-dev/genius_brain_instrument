"""Cutting the Cat: stereo-field recipes, ported to stdlib (original: Lewis Seals & Crystal Cheairs, MIT).

M = (L+R)/2 is the mono core, D = (L-R)/2 the difference. cut (D=0), regenerate (new D'), anchor
(high-pass D at 120 Hz) and orbit (swing D) never touch M, so the mono fold-down is unchanged;
tape_pair and pingpong add echoes to the mono sound and do not preserve it.

Differences from the original: no NumPy/SciPy (biquad cascades), noise D' uses Python's PRNG (not the
same stream as numpy), and only the recipes that matter for this engine are ported."""
from __future__ import annotations

import math
import random

from .voicechain import highpass, lowpass, run

PRESERVES_FOLD_DOWN = {"anchor": True, "cycle": True, "section": True, "orbit": True,
                       "tape_pair": False, "pingpong": False}
BW4_Q = (0.5411961, 1.3065630)  # 4th-order Butterworth section Qs


def ms(left: list[float], right: list[float]) -> tuple[list[float], list[float]]:
    return ([(a + b) / 2.0 for a, b in zip(left, right, strict=True)],
            [(a - b) / 2.0 for a, b in zip(left, right, strict=True)])


def lr(m: list[float], d: list[float]) -> tuple[list[float], list[float]]:
    return ([a + b for a, b in zip(m, d, strict=True)], [a - b for a, b in zip(m, d, strict=True)])


def _rms(x: list[float]) -> float:
    return math.sqrt(sum(v * v for v in x) / len(x)) if x else 0.0


def hp4(x: list[float], sr: int, hz: float) -> list[float]:
    for q in BW4_Q:
        x = run(x, highpass(sr, hz, q))
    return x


def anchor_d(d: list[float], sr: int, cutoff_hz: float = 120.0) -> list[float]:
    return hp4(d, sr, cutoff_hz)


def make_d_prime(m: list[float], sr: int, kind: str = "decorrelated", amount: float = 0.3,
                 seed: int = 0, highpass_hz: float = 200.0) -> list[float]:
    if kind == "decorrelated":
        n = int(0.017 * sr)
        raw = [0.0] * n + m[: max(0, len(m) - n)]
    elif kind == "noise":
        rng = random.Random(seed)
        raw = [rng.gauss(0.0, 1.0) for _ in m]
    else:
        raise ValueError("kind must be 'decorrelated' or 'noise'")
    d = run(raw, highpass(sr, highpass_hz, 0.70710678))
    rd, rm = _rms(d), _rms(m)
    if rd < 1e-12 or rm < 1e-12:
        return [0.0] * len(m)
    k = amount * rm / rd
    return [v * k for v in d]


def orbit_gain(n: int, sr: int, rate_hz: float, depth: float, phase: float = 0.0) -> list[float]:
    return [1.0 + depth * math.sin(2 * math.pi * rate_hz * i / sr + phase) for i in range(n)]


def delay(x: list[float], n: int) -> list[float]:
    return list(x) if n <= 0 else [0.0] * n + x[: max(0, len(x) - n)]


def apply_recipe(left: list[float], right: list[float], sr: int, spec: str,
                 tempo: float = 90.0) -> tuple[list[float], list[float]]:
    """spec: 'anchor[:hz]', 'cycle[:amount[:kind]]', 'section[:seconds[:amount]]',
    'orbit[:rate_hz|beat[:depth]]', 'tape_pair', 'pingpong'."""
    name, *a = spec.split(":")
    m, d = ms(left, right)
    if name == "anchor":
        return lr(m, anchor_d(d, sr, float(a[0]) if a else 120.0))
    if name == "cycle":
        amt = float(a[0]) if a else 0.3
        kind = a[1] if len(a) > 1 else "decorrelated"
        return lr(m, anchor_d(make_d_prime(m, sr, kind, amt), sr))
    if name == "section":
        sec = float(a[0]) if a else 8.0
        amt = float(a[1]) if len(a) > 1 else 0.3
        n_sec, edge = max(1, int(sec * sr)), int(0.005 * sr)
        dn = [0.0] * len(m)
        for k, start in enumerate(range(0, len(m), n_sec)):
            seg = make_d_prime(m[start:start + n_sec], sr, "decorrelated", amt, k)
            if edge > 0 and len(seg) > 2 * edge:
                for i in range(edge):
                    r = 0.5 - 0.5 * math.cos(math.pi * i / edge)
                    seg[i] *= r
                    seg[-1 - i] *= r
            dn[start:start + len(seg)] = seg
        return lr(m, anchor_d(dn, sr))
    if name == "orbit":
        rate = (tempo / 120.0) if (not a or a[0] == "beat") else float(a[0])
        depth = float(a[1]) if len(a) > 1 else 0.8
        g = orbit_gain(len(d), sr, rate, depth)
        return lr(m, [x * y for x, y in zip(d, g, strict=True)])
    if name == "tape_pair":
        ls, rs = int(0.30 * sr), int(0.45 * sr)
        return ([x + 0.25 * y for x, y in zip(left, delay(m, ls), strict=True)],
                [x + 0.25 * y for x, y in zip(right, delay(m, rs), strict=True)])
    if name == "pingpong":
        step = int(round(60.0 / tempo * 0.75 * sr))
        wl, wr = [0.0] * len(m), [0.0] * len(m)
        for k in range(1, 4):
            tap = [v * 0.5 ** (k - 1) for v in delay(m, step * k)]
            tgt = wl if k % 2 == 1 else wr
            for i, v in enumerate(tap):
                tgt[i] += v * 0.7071
        return ([x + 0.3 * y for x, y in zip(left, wl, strict=True)],
                [x + 0.3 * y for x, y in zip(right, wr, strict=True)])
    raise ValueError(f"unknown recipe {name!r}")


# ---------------- metrics ----------------
def fold_down_error(l0: list[float], r0: list[float], l1: list[float], r1: list[float]) -> float:
    n = min(len(l0), len(l1))
    return max((abs((l0[i] + r0[i]) / 2 - (l1[i] + r1[i]) / 2) for i in range(n)), default=0.0)


def side_ratio(m: list[float], d: list[float]) -> float:
    rm = _rms(m)
    return _rms(d) / rm if rm > 1e-12 else 0.0


def mono_compat(m: list[float], d: list[float]) -> float:
    n = len(m)
    if not n:
        return 1.0
    sl = sum((a + b) ** 2 for a, b in zip(m, d, strict=True)) / n
    sr_ = sum((a - b) ** 2 for a, b in zip(m, d, strict=True)) / n
    den = 0.5 * (math.sqrt(sl) + math.sqrt(sr_))
    return _rms(m) / den if den > 1e-12 else 1.0


def anchor_level(m: list[float], d: list[float], sr: int, cutoff_hz: float = 120.0) -> float:
    """Share of low-band energy that is centred (1.0 = all bass in the middle)."""
    lp = lowpass(sr, cutoff_hz, 0.70710678)
    lm, ld = run(m, lp), run(d, lp)
    em, ed = sum(v * v for v in lm), sum(v * v for v in ld)
    return em / (em + ed) if em + ed > 1e-18 else 1.0


def koan_score(mono: float, anchor: float, side: float, w_mono: float = 0.4, w_anchor: float = 0.3,
               w_width: float = 0.3, target_width: float = 0.5) -> float:
    width = 1.0 - min(1.0, abs(side - target_width) / max(target_width, 1e-9))
    return w_mono * mono + w_anchor * anchor + w_width * width
