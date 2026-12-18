"""Extra instrument voices (original, stdlib): plucked strings (Karplus-Strong with fractional delay), sitar
buzz, inharmonic bells, breathy wind, birdsong chirps, snare, hat and noise riser. Deterministic (LCG noise).

Pitched voices are tuned: Karplus-Strong uses a fractional delay compensated for the loop filter, bells/winds
are generated at the exact target frequency. Tuning is measured in the tests."""
from __future__ import annotations

import math
from collections.abc import Callable

from .theory import midi_to_hz
from .voicechain import Bq, bandpass, highpass, lowpass

TWO_PI = 2.0 * math.pi
Voice = Callable[[float, int, float, float, int], list[float]]


class _Noise:
    def __init__(self, seed: int) -> None:
        self.s = (seed * 2654435761 + 12345) & 0x7FFFFFFF

    def next(self) -> float:
        self.s = (1103515245 * self.s + 12345) & 0x7FFFFFFF
        return self.s / 1073741824.0 - 1.0


def ks_pluck(f: float, sr: int, dur: float, vel: float, idx: int = 0, damping: float = 0.996,
             bright: float = 0.6, buzz: float = 0.0, drive: float = 0.0) -> list[float]:
    d = max(2.0, sr / f - 0.5)
    m = int(math.ceil(d)) + 3
    nz = _Noise(idx + 7)
    buf, lp = [0.0] * m, 0.0
    for i in range(int(d) + 1):  # excitation: low-passed noise burst
        lp += bright * (nz.next() - lp)
        buf[i] = lp * 2.0
    wp = int(d) + 1
    out = []
    norm = 1.0

    def rd(pos: float) -> float:
        pos %= m
        i0 = int(pos)
        fr = pos - i0
        return buf[i0] + fr * (buf[(i0 + 1) % m] - buf[i0])

    for n in range(int(dur * sr)):
        y = damping * 0.5 * (rd(wp - d) + rd(wp - d - 1.0))
        if buzz > 0.0:
            y = math.tanh((1.0 + 3.0 * buzz) * y) / (1.0 + 0.5 * buzz)
        buf[wp % m] = y
        wp += 1
        o = math.tanh(drive * y) / math.tanh(drive) if drive > 0.0 else y
        out.append(o * vel * 0.8 * norm)
    return out


def sitar(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    return ks_pluck(f, sr, dur, vel, idx, damping=0.9985, bright=0.8, buzz=0.9)


def acoustic(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    return ks_pluck(f, sr, dur, vel, idx, damping=0.995, bright=0.5)


def electric(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    return ks_pluck(f, sr, dur, vel, idx, damping=0.9992, bright=0.7, drive=4.0)


def bell(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    parts = ((1.0, 1.0, 0.9), (2.756, 0.55, 0.6), (5.404, 0.3, 0.35), (8.933, 0.15, 0.2))
    n = int(dur * sr)
    out = [0.0] * n
    for ratio, amp, dec in parts:
        fp = f * ratio
        if fp > 0.45 * sr:
            continue
        tau = max(0.05, dec * dur / 3.0)
        for i in range(n):
            t = i / sr
            out[i] += amp * math.sin(TWO_PI * fp * t) * math.exp(-t / tau) * (1.0 - math.exp(-t / 0.002))
    return [v * vel * 0.5 for v in out]


def wind(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    nz, lpf, ph, out = _Noise(idx + 3), Bq(lowpass(sr, min(3.0 * f, 0.45 * sr), 0.7071)), 0.0, []
    n = int(dur * sr)
    for i in range(n):
        t = i / sr
        vib = 1.0 + 0.0046 * math.sin(TWO_PI * 5.0 * t) * min(1.0, max(0.0, (t - 0.3) / 0.4))
        ph += TWO_PI * f * vib / sr
        env = min(1.0, t / 0.15) * min(1.0, max(0.0, (dur - t) / 0.25))
        breath = lpf.p(nz.next()) * 0.35
        out.append((math.sin(ph) + 0.2 * math.sin(2 * ph) + breath) * env * vel * 0.35)
    return out


def bird(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    """Birdsong: short up/down chirps around the tonal centre f (geometric centre of each sweep)."""
    nz = _Noise(idx + 11)
    n = int(dur * sr)
    out = [0.0] * n
    t = 0.0
    while t < dur - 0.08:
        syl = 0.035 + 0.035 * abs(nz.next())
        lo, hi = f * 0.93, f * 1.075
        up = nz.next() > 0
        ph = 0.0
        for i in range(int(syl * sr)):
            u = i / (syl * sr)
            fi = (lo * (hi / lo) ** u) if up else (hi * (lo / hi) ** u)
            ph += TWO_PI * fi / sr
            k = int(t * sr) + i
            if k < n:
                out[k] += math.sin(ph) * math.sin(math.pi * u) ** 2 * (0.7 + 0.3 * math.sin(TWO_PI * 45 * u * syl))
        t += syl + 0.03 + 0.05 * abs(nz.next())
    return [v * vel * 0.3 for v in out]


def snare(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    nz, hp = _Noise(idx + 5), Bq(highpass(sr, 1800.0, 0.7071))
    out = []
    for i in range(int(min(dur, 0.35) * sr)):
        t = i / sr
        tone = math.sin(TWO_PI * f * t) * math.exp(-t / 0.07)
        out.append((0.6 * tone + 0.8 * hp.p(nz.next()) * math.exp(-t / 0.10)) * vel * 0.7)
    return out


def hat(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    nz, hp = _Noise(idx + 9), Bq(highpass(sr, min(5000.0, 0.4 * sr), 0.7071))
    return [hp.p(nz.next()) * math.exp(-(i / sr) / (0.03 if dur < 0.2 else 0.12)) * vel * 0.5
            for i in range(int(min(dur, 0.4) * sr))]


def riser(f: float, sr: int, dur: float, vel: float, idx: int = 0) -> list[float]:
    nz, n = _Noise(idx + 13), int(dur * sr)
    out, y = [], 0.0
    for i in range(n):
        u = i / max(1, n)
        a = 0.02 + 0.6 * u * u  # one-pole low-pass opening up
        y += a * (nz.next() - y)
        out.append(y * u * u * vel * 0.8)
    return out


VOICES: dict[str, Voice] = {"bells": bell, "wind": wind, "guitar": acoustic, "e_guitar": electric,
                            "sitar": sitar, "birds": bird, "snare": snare, "hats": hat, "riser": riser}


def render_voice_events(events: list[tuple[float, float, int, float]], tempo: float, sr: int, name: str,
                        a4: float = 440.0, tail: float = 1.0) -> list[float]:
    fn = VOICES[name]
    spb = 60.0 / tempo
    ev = sorted(events)
    if not ev:
        return []
    end = max((s + d) * spb for s, d, _, _ in ev) + tail
    buf = [0.0] * int(end * sr)
    for k, (start, dur, midi, vel) in enumerate(ev):
        f = midi_to_hz(midi, a4) if name not in ("snare", "hats", "riser") else (185.0 if name == "snare" else 0.0)
        w = fn(f, sr, dur * spb, vel, k)
        i0 = int(start * spb * sr)
        for j, v in enumerate(w):
            if i0 + j >= len(buf):
                break
            buf[i0 + j] += v
    return buf


def bandpass_noise_check(x: list[float], sr: int, hz: float) -> float:  # small helper for tests
    b = Bq(bandpass(sr, hz, 2.0))
    return math.sqrt(sum(b.p(v) ** 2 for v in x) / max(1, len(x)))
