"""Minimal original music theory: keys, scales, roman-numeral chords."""
from __future__ import annotations

import re
from dataclasses import dataclass

NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10), "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11), "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10), "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "whole_tone": (0, 2, 4, 6, 8, 10), "octatonic": (0, 2, 3, 5, 6, 8, 9, 11),
}
QUALITIES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6),
    "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
}
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7}
_TOKEN = re.compile(r"^(?P<a>[b#]?)(?P<r>[ivIV]+)(?P<s>maj7|dim|7)?$")


def midi_to_hz(m: int, a4: float = 440.0) -> float:
    """Equal temperament with A4 (midi 69) = a4 Hz."""
    return a4 * 2.0 ** ((m - 69) / 12.0)


def key_pc(key: str) -> int:
    if not key or key[0].upper() not in NOTE_PC:
        raise ValueError(f"bad key: {key!r}")
    pc = NOTE_PC[key[0].upper()]
    for ch in key[1:]:
        if ch == "#":
            pc += 1
        elif ch == "b":
            pc -= 1
        else:
            raise ValueError(f"bad key: {key!r}")
    return pc % 12


@dataclass(frozen=True)
class Chord:
    root_pc: int
    quality: str

    @property
    def pcs(self) -> tuple[int, ...]:
        return tuple((self.root_pc + i) % 12 for i in QUALITIES[self.quality])


def parse_chord(token: str, key: str, mode: str = "major") -> Chord:
    if mode not in SCALES:
        raise ValueError(f"unsupported mode: {mode}")
    if len(SCALES[mode]) != 7:
        raise ValueError(f"roman numerals need a 7-note mode, not {mode}")
    m = _TOKEN.match(token)
    if not m:
        raise ValueError(f"bad chord token: {token!r}")
    r, suffix = m.group("r"), m.group("s")
    deg = _ROMAN.get(r.lower())
    if deg is None:
        raise ValueError(f"bad numeral: {r!r}")
    upper = r.isupper()
    if suffix == "maj7":
        q = "maj7"
    elif suffix == "dim":
        q = "dim"
    elif suffix == "7":
        q = "dom7" if upper else "min7"
    else:
        q = "maj" if upper else "min"
    acc = m.group("a")
    # Standard roman-numeral convention: an accidental is relative to the MAJOR scale (bII = lowered 2nd,
    # bVII = lowered 7th); a bare numeral is diatonic to the current mode.
    offset = (SCALES["major"][deg - 1] + {"b": -1, "#": 1}[acc]) if acc else SCALES[mode][deg - 1]
    return Chord((key_pc(key) + offset) % 12, q)


def parse_progression(text: str, key: str, mode: str = "major") -> list[Chord]:
    toks = text.split()
    if not toks:
        raise ValueError("empty progression")
    return [parse_chord(t, key, mode) for t in toks]
