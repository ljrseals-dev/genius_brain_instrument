"""Vocal-studio QA helpers (original code written from documented behaviour only).

Semantics follow what the gan-singing-lab and flow-school READMEs describe: pitch tracks keep
unvoiced gaps (never bridged), onset matching is one-to-one, vibrato is measured on the
longest voiced run with the linear trend removed, and consonants lead the beat so vowels land on it.
Thresholds are placeholders, not calibrated against listening tests.
"""
from __future__ import annotations

import math
import re
import struct
import wave
from pathlib import Path

Contour = list[float | None]


def track_pitch(x: list[float], sr: int, fmin: float = 100.0, fmax: float = 900.0,
                frame: int | None = None, hop: int | None = None,
                voiced_thresh: float = 0.6) -> tuple[Contour, float]:
    """Normalised autocorrelation + parabolic interpolation. Returns (f0 per frame, hop seconds)."""
    lo, hi = int(sr / fmax), int(sr / fmin)
    frame = frame or max(4 * hi // 2, 2 * hi)
    hop = hop or max(1, sr // 100)
    out: Contour = []
    for start in range(0, len(x) - frame, hop):
        seg = x[start:start + frame]
        e0 = sum(v * v for v in seg)
        if e0 < 1e-6:
            out.append(None)
            continue
        best_lag, best_r = 0, 0.0
        rs: dict[int, float] = {}
        for lag in range(max(1, lo - 1), min(hi + 1, frame - 1)):
            num = sum(seg[i] * seg[i + lag] for i in range(frame - lag))
            den = math.sqrt(sum(v * v for v in seg[:frame - lag]) *
                            sum(v * v for v in seg[lag:]))
            rs[lag] = num / den if den else 0.0
        for lag in range(lo, min(hi, frame - 2) + 1):
            if lag in rs and rs[lag] > best_r:
                best_lag, best_r = lag, rs[lag]
        if best_lag == 0 or best_r < voiced_thresh:
            out.append(None)
            continue
        # prefer the first strong peak (avoid octave-down errors)
        for lag in range(lo, best_lag):
            if (lag in rs and rs.get(lag - 1, 0) < rs[lag] >= rs.get(lag + 1, 0)
                    and rs[lag] >= 0.9 * best_r):
                best_lag = lag
                break
        y0, y1, y2 = rs.get(best_lag - 1, 0.0), rs[best_lag], rs.get(best_lag + 1, 0.0)
        d = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / d if d else 0.0
        out.append(sr / (best_lag + max(-1.0, min(1.0, shift))))
    return out, hop / sr


def cents(f: float, ref: float) -> float:
    return 1200.0 * math.log2(f / ref)


def mean_abs_cents_error(pred: Contour, ref: Contour) -> float | None:
    if len(pred) != len(ref):
        return None
    errs = [abs(cents(p, r)) for p, r in zip(pred, ref, strict=True) if p and r]
    return sum(errs) / len(errs) if errs else None


def onset_error_ms(ref_onsets: list[float], pred_onsets: list[float]) -> float | None:
    if not ref_onsets or not pred_onsets:
        return None
    unused = list(pred_onsets)
    total = 0.0
    for r in ref_onsets:  # one-to-one nearest matching
        if not unused:
            total += 1.0  # unmatched reference costs a full second
            continue
        j = min(range(len(unused)), key=lambda i: abs(unused[i] - r))
        total += abs(unused[j] - r)
        unused.pop(j)
    return 1000.0 * total / len(ref_onsets)


def vibrato_stats(f0: Contour, hop_s: float) -> tuple[float, float] | None:
    """(rate Hz, depth cents) on the longest voiced run, trend removed. None if < 1 s."""
    runs: list[list[float]] = []
    cur: list[float] = []
    for v in f0:
        if v is None:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(v)
    if cur:
        runs.append(cur)
    if not runs:
        return None
    run = max(runs, key=len)
    if len(run) * hop_s < 1.0:
        return None
    mean_f = sum(run) / len(run)
    c = [cents(v, mean_f) for v in run]
    n = len(c)
    xm, ym = (n - 1) / 2.0, sum(c) / n
    sxx = sum((i - xm) ** 2 for i in range(n))
    slope = sum((i - xm) * (c[i] - ym) for i in range(n)) / sxx if sxx else 0.0
    d = [c[i] - (ym + slope * (i - xm)) for i in range(n)]
    depth = (max(d) - min(d)) / 2.0
    if depth < 2.0:
        return 0.0, depth
    crossings = sum(1 for a, b in zip(d, d[1:], strict=False) if (a < 0) != (b < 0))
    return (crossings / 2.0) / (n * hop_s), depth


# ---- consonant lead timing (so the vowel lands on the beat) ----
_CLASS = (("affricate", ("ch", "j")), ("fricative", ("sh", "th", "f", "v", "s", "z", "h")),
          ("plosive", ("p", "b", "t", "d", "k", "g", "c", "q", "x")),
          ("nasal", ("m", "n")), ("glide_liquid", ("w", "y", "l", "r")))
LEAD_S = {"affricate": 0.05, "fricative": 0.06, "plosive": 0.04, "nasal": 0.03,
          "glide_liquid": 0.02, "none": 0.0}


def split_word(word: str) -> tuple[str, str, str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    m = re.match(r"^([^aeiouy]*)([aeiouy]+)(.*)$", w)
    return (m.group(1), m.group(2), m.group(3)) if m else (w, "", "")


def consonant_class(onset: str) -> str:
    for name, starts in _CLASS:
        if onset.startswith(starts):
            return name
    return "none"


def consonant_leads(line: str) -> list[dict[str, str | float]]:
    out: list[dict[str, str | float]] = []
    for w in line.split():
        on, v, co = split_word(w)
        cls = consonant_class(on) if on else "none"
        out.append({"word": w, "onset": on, "vowel": v, "coda": co, "class": cls,
                    "lead_s": LEAD_S[cls] * (1.5 if len(on) > 1 else 1.0)})
    return out


def read_wav_mono(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path)) as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        if sw != 2:
            raise ValueError("16-bit PCM only")
        raw = struct.unpack(f"<{n * ch}h", w.readframes(n))
    mono = [sum(raw[i * ch:(i + 1) * ch]) / (ch * 32768.0) for i in range(n)]
    return mono, sr


def check_wav(path: Path, fmin: float = 100.0, fmax: float = 900.0) -> dict[str, object]:
    x, sr = read_wav_mono(path)
    f0, hop_s = track_pitch(x, sr, fmin, fmax)
    voiced = [v for v in f0 if v]
    return {"frames": len(f0), "voiced_ratio": len(voiced) / len(f0) if f0 else 0.0,
            "vibrato": vibrato_stats(f0, hop_s)}


def harmonic_levels(x: list[float], sr: int, f0: float, n: int = 5) -> list[float]:
    """Amplitude of harmonics 1..n of f0 (single-bin DFT at the exact frequencies). Use whole cycles for accuracy."""
    out = []
    for k in range(1, n + 1):
        w = 2 * math.pi * k * f0 / sr
        a = sum(v * math.cos(w * i) for i, v in enumerate(x))
        b = sum(v * math.sin(w * i) for i, v in enumerate(x))
        out.append(2.0 * math.hypot(a, b) / max(1, len(x)))
    return out
