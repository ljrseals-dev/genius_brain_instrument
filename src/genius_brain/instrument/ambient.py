"""Ambient-Town-style field (documented behaviour only; not their code).

Behaviours taken from the public Every Frontier page for Ambient Town: the field is a room of 24 rows from
front to back (lower = quieter, duller, further into a long dark room); every sound loops at a length of
its own, like tape loops of unequal length, so the piece takes a long time to line up again; strokes age and
sink a few rows on every pass until they fade at the back wall; sounds are algorithmic and follow the key.

All numeric mappings below (gain per row, low-pass range, reverb send, loop-length choice) are MY choices."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .fx import reverb
from .synth import render_events
from .theory import SCALES, key_pc
from .voicechain import lowpass, run

ROWS = 24
BANDS = 4
AMBIENT_TIMBRE: dict[str, object] = dict(attack=1.0, decay=0.5, sustain=0.9, release=2.5,
                                         harmonics=((1, 1.0), (2, 0.2), (3, 0.07)))


@dataclass(frozen=True)
class Stroke:
    start: float  # beats
    dur: float  # beats
    midi: int
    vel: float
    row: int
    layer: int


def depth_params(row: int, sr: int) -> dict[str, float]:
    r = max(0, min(ROWS - 1, row)) / (ROWS - 1)
    return {"gain_db": -0.75 * row, "lowpass_hz": min(12000.0 * 0.1 ** r, 0.45 * sr),
            "reverb_mix": 0.15 + 0.75 * r}


def scale_pcs(key: str, mode: str) -> list[int]:
    return sorted({(key_pc(key) + i) % 12 for i in SCALES[mode]})


def loop_lengths(n: int, target_beats: float, seed: int) -> list[int]:
    """n pairwise-coprime loop lengths (beats) whose product (= when they all line up) reaches target_beats."""
    rng = random.Random(seed)
    for hi in (40, 64, 97):
        pool = list(range(9, hi + 1))
        for _ in range(200):
            rng.shuffle(pool)
            chosen: list[int] = []
            for c in pool:
                if all(math.gcd(c, o) == 1 for o in chosen):
                    chosen.append(c)
                if len(chosen) == n:
                    break
            if len(chosen) == n and math.prod(chosen) >= target_beats:
                return sorted(chosen)
    raise ValueError("could not find coprime loop lengths for that target")


def build_field(key: str, mode: str, total_beats: float, n_loops: int = 4, seed: int = 0, sink_rows: int = 2,
                start_rows: tuple[int, ...] = (1, 5, 9, 14), realign_beats: float = 0.0) -> list[Stroke]:
    """Loops of unequal length; each pass the strokes sink `sink_rows` rows until they pass the back wall."""
    rng = random.Random(seed)
    pcs = scale_pcs(key, mode)
    lens = loop_lengths(n_loops, max(realign_beats, total_beats), seed)
    regs = [(48, 59), (60, 71), (72, 83), (55, 66)]
    strokes: list[Stroke] = []
    for li, L in enumerate(lens):
        lo, hi = regs[li % len(regs)]
        k = rng.randint(2, 4)
        dur = float(rng.randint(4, 8))
        notes = []
        for _ in range(k):
            pc = rng.choice(pcs)
            m = next(x for x in range(lo, hi + 1) if x % 12 == pc)
            notes.append((rng.uniform(0.0, max(0.5, L - dur)), m))
        p = 0
        while p * L < total_beats:
            row = start_rows[li % len(start_rows)] + p * sink_rows
            if row >= ROWS:
                break  # faded into the back wall
            for off, m in notes:
                t = p * L + off
                if t < total_beats:
                    strokes.append(Stroke(t, dur, m, 0.55, row, li))
            p += 1
    return sorted(strokes, key=lambda s: (s.start, s.midi))


def render_field(strokes: list[Stroke], tempo: float, sr: int, a4: float = 440.0) -> list[float]:
    """Render by depth band; each band gets its centre row's gain, low-pass and reverb send."""
    out: list[float] = []
    for b in range(BANDS):
        lo, hi = b * ROWS // BANDS, (b + 1) * ROWS // BANDS - 1
        ev = [(s.start, s.dur, s.midi, s.vel) for s in strokes if lo <= s.row <= hi]
        if not ev:
            continue
        x = render_events(ev, tempo, sr, tail=0.5, timbre=AMBIENT_TIMBRE, a4=a4)
        dp = depth_params((lo + hi) // 2, sr)
        x = run(x, lowpass(sr, dp["lowpass_hz"], 0.7071))
        g = 10 ** (dp["gain_db"] / 20.0)
        x = reverb(x, sr, mix=dp["reverb_mix"], decay=0.84, tail_s=2.0)
        if len(out) < len(x):
            out += [0.0] * (len(x) - len(out))
        for i, v in enumerate(x):
            out[i] += v * g
    return out
