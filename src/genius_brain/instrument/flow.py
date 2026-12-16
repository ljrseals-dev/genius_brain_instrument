"""Vocal flow generators (original, rule-based; no lyrics and no artist material).

biggie : laid-back rap flow skeleton on a 16-step bar. Behind-the-beat push, multisyllabic
         runs, chained end-rhymes, a breath before the next bar. LOW uses a template,
         HIGH scores sampled patterns, MAX scores every pattern of the chosen density.
singer : melodic line on a fixed phrase rhythm; pitch chosen from scale tones with chord
         tones on strong beats. LOW = nearest chord tone, HIGH = greedy cost search,
         MAX = Viterbi (global optimum under `melody_cost`).

Both emit syllable slots you (or a lyricist) fill. They do not synthesise a voice.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from itertools import combinations

from ..models import Gear
from .theory import SCALES, Chord, key_pc

STEPS = 16
BACKBEAT = (4, 12)
Event = tuple[float, float, int, float]


@dataclass(frozen=True)
class FlowSpec:
    style: str = "biggie"  # "biggie" | "singer"
    bars: int = 4
    density: int = 11  # rap syllables per bar (4..14)
    seed: int = 7
    lyrics: str = ""  # optional, used only for the fit report and the Suno block, never edited


@dataclass(frozen=True)
class Slot:
    bar: int
    beat: float  # absolute beats from start
    dur: float
    stress: bool
    rhyme: str | None = None
    pitch: int | None = None


# ---------------- rap flow ----------------
def rap_score(hits: tuple[int, ...]) -> float:
    s = 2.0 * sum(1 for h in hits if h in BACKBEAT)
    s += 1.0 if any(h >= 14 for h in hits) else 0.0  # pickup into next bar
    s += min(4, sum(1 for h in hits if h % 2 == 1)) * 0.3  # off-grid syncopation
    runs = _runs(hits)
    s += 1.5 if 2 <= len(runs) <= 4 else 0.0
    for a, b in zip(hits, hits[1:], strict=False):
        if b - a > 4:
            s -= 1.5  # dead air mid-bar
    if hits and hits[-1] <= 13:
        s += 1.0  # breath at bar end
    return s


def _runs(hits: tuple[int, ...]) -> list[list[int]]:
    runs: list[list[int]] = []
    for h in hits:
        if runs and h - runs[-1][-1] == 1:
            runs[-1].append(h)
        else:
            runs.append([h])
    return runs


def _template(d: int) -> tuple[int, ...]:
    return tuple(sorted({round(i * STEPS / d) % STEPS for i in range(d)}))


def best_rap_pattern(density: int, gear: Gear, seed: int) -> tuple[int, ...]:
    d = max(4, min(14, density))
    tpl = _template(d)
    if gear is Gear.LOW:
        return tpl
    if gear is Gear.HIGH:
        rng = random.Random(seed)
        pool = {tpl} | {tuple(sorted(rng.sample(range(STEPS), d))) for _ in range(64)}
    else:
        pool = set(combinations(range(STEPS), d))
    return max(sorted(pool), key=lambda p: (rap_score(p), p))


def rap_slots(spec: FlowSpec, gear: Gear, layback: float = 0.05) -> list[Slot]:
    pat = best_rap_pattern(spec.density, gear, spec.seed)
    slots: list[Slot] = []
    for bar in range(spec.bars):
        hits = tuple(h for h in pat if not (bar == spec.bars - 1 and h >= 14))
        for run in _runs(hits):
            for h in run:
                slots.append(Slot(bar, bar * 4 + h * 0.25 + layback, 0.2,
                                  stress=h % 4 == 0, rhyme="A" if h == run[-1] else None))
    return slots


# ---------------- singer flow ----------------
SINGER_ONSETS = (0.0, 1.0, 1.5, 2.0, 3.0)  # beats within a 4/4 bar
LOW_P, HIGH_P, CENTER = 57, 79, 67.0


def _pool(key: str, mode: str, chords: list[Chord]) -> list[int]:
    pcs = {(key_pc(key) + i) % 12 for i in SCALES[mode]}
    for c in chords:
        pcs.update(c.pcs)
    return [m for m in range(LOW_P, HIGH_P + 1) if m % 12 in pcs]


def melody_cost(prev: int | None, cur: int, chord: Chord, strong: bool, phrase_end: bool) -> float:
    c = 0.2 * abs(cur - CENTER)
    if prev is not None:
        leap = abs(cur - prev)
        if leap == 0:
            c += 3.0  # discourage droning on one pitch
        elif leap <= 2:
            c += 0.5 * leap  # stepwise motion is cheap
        else:
            c += leap + (3.0 if leap > 5 else 0.0)
    if (strong or phrase_end) and cur % 12 not in chord.pcs:
        c += 6.0 if strong else 4.0
    return c


def singer_slots(spec: FlowSpec, key: str, mode: str, chords: list[Chord],
                 gear: Gear) -> tuple[list[Slot], float]:
    meta: list[tuple[int, float, float, bool, bool]] = []  # bar, beat, dur, strong, phrase_end
    for bar in range(spec.bars):
        for i, on in enumerate(SINGER_ONSETS):
            nxt = SINGER_ONSETS[i + 1] if i + 1 < len(SINGER_ONSETS) else 4.0
            last = i == len(SINGER_ONSETS) - 1
            meta.append((bar, bar * 4 + on, (nxt - on) * 0.95, on % 2 == 0,
                         last and bar % 2 == 1))
    pool = _pool(key, mode, chords)

    def ch(i: int) -> Chord:
        return chords[meta[i][0] % len(chords)]

    def c_(prev: int | None, cur: int, i: int) -> float:
        return melody_cost(prev, cur, ch(i), meta[i][3], meta[i][4])

    path: list[int] = []
    if gear is Gear.LOW:
        prev = int(CENTER)
        for i in range(len(meta)):
            tones = [m for m in range(LOW_P, HIGH_P + 1) if m % 12 in ch(i).pcs]
            prev = min(tones, key=lambda m: (abs(m - prev), m))
            path.append(prev)
    elif gear is Gear.HIGH:
        prev_p: int | None = None
        for i in range(len(meta)):
            p = min(pool, key=lambda m: (c_(prev_p, m, i), m))
            path.append(p)
            prev_p = p
    else:
        layers = [{m: c_(None, m, 0) for m in pool}]
        back: list[dict[int, int | None]] = [{m: None for m in pool}]
        for i in range(1, len(meta)):
            layer: dict[int, float] = {}
            bp: dict[int, int | None] = {}
            for m in pool:
                u = min(pool, key=lambda x: (layers[i - 1][x] + c_(x, m, i), x))
                layer[m] = layers[i - 1][u] + c_(u, m, i)
                bp[m] = u
            layers.append(layer)
            back.append(bp)
        end = min(pool, key=lambda m: (layers[-1][m], m))
        path = [end]
        for i in range(len(meta) - 1, 0, -1):
            u = back[i][path[-1]]
            assert u is not None
            path.append(u)
        path.reverse()
    total, prev_c = 0.0, None
    for i, p in enumerate(path):
        total += c_(prev_c, p, i)
        prev_c = p
    slots = [Slot(b, bt, d, st, None, p) for (b, bt, d, st, _), p in zip(meta, path, strict=True)]
    return slots, total


# ---------------- lyrics fit (never edits the user's text) ----------------
def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z']", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not re.search(r"[^aeiouy]le$", w) and not w.endswith("ee") and n > 1:
        n -= 1
    return max(1, n)


def fit_report(lyrics: str, slots: list[Slot]) -> list[dict[str, int | str]]:
    per_bar: dict[int, int] = {}
    for s in slots:
        per_bar[s.bar] = per_bar.get(s.bar, 0) + 1
    lines = [ln for ln in lyrics.splitlines() if ln.strip() and not ln.strip().startswith("[")]
    bars = sorted(per_bar)  # line i goes to the i-th bar that actually has vocal slots
    out = []
    for i, ln in enumerate(lines):
        syl = sum(count_syllables(w) for w in ln.split())
        cap = per_bar[bars[i]] if i < len(bars) else 0
        out.append({"line": i + 1, "bar": bars[i] if i < len(bars) else -1, "text": ln,
                    "syllables": syl, "slots": cap, "delta": syl - cap})
    return out


def slot_events(slots: list[Slot], style: str) -> list[Event]:
    if style == "singer":
        return [(s.beat, s.dur, s.pitch or 60, 0.85 if s.stress else 0.7) for s in slots]
    return [(s.beat, s.dur, 55, 0.95 if s.stress else 0.65) for s in slots]


STYLE_LINES = {
    "biggie": "Boom bap hip-hop, {t:g} BPM; dusty drums, deep bass and warm keys under a "
              "laid-back, behind-the-beat rap with chained internal rhymes.",
    "singer": "Soulful melodic vocal, {t:g} BPM; smooth legato lead with stepwise phrases, "
              "chord tones on strong beats and a long held note ending each phrase.",
}


def suno_block(style: str, tempo: float, lyrics: str) -> dict[str, str]:
    return {"style": STYLE_LINES[style].format(t=tempo), "lyrics": lyrics, "exclude": ""}
