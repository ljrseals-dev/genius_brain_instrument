"""Tuned kick and 808: pitched drums locked to the song's key, with measurable tuning.

Reference: equal temperament with A4 = `a4` Hz (default 440). The kick's settled body pitch is the
key's tonic in KICK_WINDOW; each 808 note is the current chord root in BASS_WINDOW. Pitch envelopes
only add attack (a downward sweep); the body settles on the target frequency, and `tuning_report`
measures the *rendered* stems (zero-crossing fundamental in a settled window) against the target.

Optional 'iron' colour for the 808 uses the bounded Jiles-Atherton hysteresis model from the
Fenwal-AJ research scaffold (MIT), ported here; it must not move the fundamental (tested)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .theory import midi_to_hz
from .voicechain import lowpass, run

KICK_WINDOW = (31, 42)  # G1 .. F#2
BASS_WINDOW = (26, 37)  # D1 .. C#2
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TWO_PI = 2.0 * math.pi


def pitch_in_window(pc: int, window: tuple[int, int]) -> int:
    return next(m for m in range(window[0], window[1] + 1) if m % 12 == pc % 12)


def note_name(m: int) -> str:
    return f"{NAMES[m % 12]}{m // 12 - 1}"


@dataclass(frozen=True)
class DrumRecipe:
    f_start_mult: float = 2.8  # sweep starts at f_target * this (>= 110 Hz)
    sweep_tau: float = 0.018  # seconds
    decay: float = 0.14  # body decay time constant (s)
    drive: float = 1.4  # tanh drive (adds harmonics, never moves the zero crossings)
    click: float = 0.2

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


DEFAULT_KICK = DrumRecipe()


def fundamental_hz(x: list[float], sr: int, t0: float, t1: float) -> float | None:
    """Mean period between interpolated upward zero crossings in [t0, t1]."""
    i0, i1 = max(1, int(t0 * sr)), min(len(x), int(t1 * sr))
    cr = []
    for i in range(i0, i1):
        a, b = x[i - 1], x[i]
        if a <= 0.0 < b:
            cr.append(i - 1 + (-a) / (b - a))
    if len(cr) < 3:
        return None
    return sr * (len(cr) - 1) / (cr[-1] - cr[0])


def cents(f: float, ref: float) -> float:
    return 1200.0 * math.log2(f / ref)


# ---------------- Jiles-Atherton (port of the Fenwal-AJ scaffold, bounded Euler form) ----------------
def _langevin(x: float) -> float:
    ax = abs(x)
    if ax < 1e-4:
        x2 = x * x
        x3 = x2 * x
        return x / 3.0 - x3 / 45.0 + 2.0 * x3 * x2 / 945.0
    return 1.0 / math.tanh(x) - 1.0 / x


def jiles_atherton(x: list[float], Ms: float = 1.0, a: float = 0.25, k: float = 0.40,
                   c: float = 0.15, alpha: float = 0.02) -> list[float]:
    M = hprev = 0.0
    out = []
    for h in x:
        he = h + alpha * M
        Man = Ms * _langevin(he / a)
        dh = h - hprev
        d = 1.0 if dh > 0 else (-1.0 if dh < 0 else 0.0)
        step = min(abs(dh), 1.0)
        M += step * (d * abs(Man - M) / k + c * (Man - M))
        M = max(min(M, 2.0 * Ms), -2.0 * Ms)
        hprev = h
        out.append(M)
    return out


# ---------------- voices ----------------
def kick_wave(f_t: float, sr: int, r: DrumRecipe = DEFAULT_KICK, dur: float = 0.5,
              vel: float = 1.0) -> list[float]:
    f_s = max(f_t * r.f_start_mult, 110.0)
    if f_s <= f_t * 1.2:
        f_s = f_t * 1.5
    norm = 1.0 / math.tanh(r.drive)
    ph, seed, out = 0.0, 22222, []
    for i in range(int(dur * sr)):
        t = i / sr
        f = f_t + (f_s - f_t) * math.exp(-t / r.sweep_tau)
        ph += TWO_PI * f / sr
        env = (1.0 - math.exp(-t / 0.002)) * math.exp(-t / r.decay)
        y = math.tanh(r.drive * math.sin(ph) * env) * norm
        if r.click and t < 0.004:
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            y += r.click * (seed / 1073741824.0 - 1.0) * (1.0 - t / 0.004)
        out.append(0.9 * vel * y)
    return out


def bass808_wave(f_t: float, sr: int, dur: float, vel: float = 1.0, f_from: float | None = None,
                 glide_tau: float = 0.012, drive: float = 2.0, iron: float = 0.0) -> list[float]:
    f0 = f_from if f_from else f_t * 2.0 ** (3.0 / 12.0)
    rel = 0.1
    n = int((dur + rel) * sr)
    norm = 1.0 / math.tanh(drive)
    ph, out = 0.0, []
    for i in range(n):
        t = i / sr
        f = f_t + (f0 - f_t) * math.exp(-t / glide_tau)
        ph += TWO_PI * f / sr
        env = (1.0 - math.exp(-t / 0.003)) * math.exp(-t / (1.6 * dur))
        if t > dur:
            env *= math.exp(-(t - dur) / 0.04)
        out.append(math.sin(ph) * env)
    y = [math.tanh(drive * v) * norm for v in out]
    if iron > 0.0:
        ja = jiles_atherton([v * 1.5 for v in y])
        m = max((abs(v) for v in ja), default=0.0) or 1.0
        mean = sum(ja) / len(ja)
        ja = [(v - mean) / m for v in ja]
        y = [(1.0 - iron) * a + iron * b for a, b in zip(y, ja, strict=True)]
    return [0.9 * vel * v for v in y]


def render_drums(events: list[tuple[float, float, int, float]], tempo: float, sr: int, kind: str,
                 a4: float = 440.0, recipe: DrumRecipe = DEFAULT_KICK, iron: float = 0.0,
                 tail: float = 0.6) -> list[float]:
    spb = 60.0 / tempo
    ev = sorted(events)
    if not ev:
        return []
    end = max((s + d) * spb for s, d, _, _ in ev) + tail
    buf = [0.0] * int(end * sr)
    prev_end, prev_f = -1e9, None
    for start, dur, midi, vel in ev:
        t0 = start * spb
        f_t = midi_to_hz(midi, a4)
        if kind == "kick":
            w = kick_wave(f_t, sr, recipe, vel=vel)
        else:
            glide = (t0 - prev_end) < 0.06 and prev_f is not None
            w = bass808_wave(f_t, sr, dur * spb, vel, f_from=prev_f if glide else None,
                             glide_tau=0.03 if glide else 0.012, iron=iron)
            prev_end, prev_f = t0 + dur * spb, f_t
        i0 = int(t0 * sr)
        for j, v in enumerate(w):
            if i0 + j >= len(buf):
                break
            buf[i0 + j] += v
    return buf


def tuning_report(stem: list[float], events: list[tuple[float, float, int, float]], tempo: float,
                  sr: int, a4: float, kind: str, tol_cents: float = 10.0) -> dict[str, object]:
    """Measure the settled fundamental of each isolated hit in the rendered stem."""
    spb = 60.0 / tempo
    ev = sorted(events)
    rows, skipped = [], 0
    for i, (start, dur, midi, _v) in enumerate(ev):
        t0 = start * spb
        w0 = t0 + (0.13 if kind == "kick" else 0.15)
        w1 = min(w0 + (0.10 if kind == "kick" else 0.20), t0 + dur * spb - 0.02
                 if kind == "808" else w0 + 0.10)
        nxt = ev[i + 1][0] * spb if i + 1 < len(ev) else 1e9
        prv_end = (ev[i - 1][0] + ev[i - 1][1]) * spb if i else -1e9
        glided = kind == "808" and (t0 - prv_end) < 0.06
        if w1 - w0 < 0.08 or nxt < w1 + 0.02 or glided:
            skipped += 1
            continue
        f = fundamental_hz(stem, sr, w0, w1)
        if f is None:
            skipped += 1
            continue
        tgt = midi_to_hz(midi, a4)
        rows.append({"note": note_name(midi), "target_hz": round(tgt, 3), "measured_hz": round(f, 3),
                     "error_cents": round(cents(f, tgt), 2)})
    errs = [abs(r["error_cents"]) for r in rows]
    return {"kind": kind, "a4": a4, "measured": len(rows), "skipped": skipped,
            "max_abs_cents": max(errs, default=None),
            "mean_abs_cents": round(sum(errs) / len(errs), 2) if errs else None,
            "tolerance_cents": tol_cents, "within_tolerance": all(e <= tol_cents for e in errs),
            "notes": sorted({r["note"] for r in rows}), "rows": rows[:12]}


# ---------------- recipe search (exhaustive grid, heuristic scoring) ----------------
def kick_score(f_t: float, sr: int, r: DrumRecipe) -> dict[str, float] | None:
    w = kick_wave(f_t, sr, r)
    f = fundamental_hz(w, sr, 7 * r.sweep_tau + 0.01, 7 * r.sweep_tau + 0.11)
    if f is None:
        return None
    err = abs(cents(f, f_t))
    if err > 5.0:
        return None  # not tuned: reject outright
    lp = run(w, lowpass(sr, 150.0, 0.7071))
    e_all = sum(v * v for v in w) or 1e-12
    sub = sum(v * v for v in lp) / e_all
    head = int(0.025 * sr)
    body = int(0.2 * sr)
    rms_body = math.sqrt(sum(v * v for v in w[:body]) / body) or 1e-12
    punch = min(1.0, max(abs(v) for v in w[:head]) / rms_body / 4.0)
    tail = next((i for i in range(len(w) - 1, 0, -1) if abs(w[i]) > 0.01), 0) / sr
    tail_pen = 0.0 if tail <= 0.45 else min(1.0, (tail - 0.45) * 2.0)
    score = 0.6 * sub + 0.4 * punch - 0.3 * tail_pen
    return {"score": round(score, 4), "tuning_error_cents": round(err, 3), "sub_ratio": round(sub, 3),
            "punch": round(punch, 3), "tail_s": round(tail, 3)}


def search_kick_recipes(f_t: float, sr: int = 16000, top: int = 8) -> list[dict[str, object]]:
    """Brute-force every combination on the grid; heuristics, not listening tests."""
    found = []
    for fm in (2.0, 2.8, 3.5, 5.0):
        for tau in (0.012, 0.018, 0.030):
            for dec in (0.10, 0.14, 0.22):
                for drv in (1.0, 1.4, 2.2):
                    r = DrumRecipe(fm, tau, dec, drv)
                    s = kick_score(f_t, sr, r)
                    if s:
                        found.append({"recipe": r.as_dict(), **s})
    found.sort(key=lambda d: (-d["score"], str(d["recipe"])))
    return found[:top]
