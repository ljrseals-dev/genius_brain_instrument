"""Modal Markov harmony for the enigmatic style, built on the vendored Markov toolkit (MIT).

State sets and transition weights are MY design (flagged in ASSUMPTIONS.md): they favour pedal-tonic returns,
flat-II / flat-VII colour and unresolved motion. Every token parses in its mode. Deterministic per seed."""
from __future__ import annotations

import random

from .markov import MarkovChain

MINOR_STATES = ("i", "bII", "III", "iv", "v", "bVI", "bVII")
MINOR_WEIGHTS = (  # rows: from i, bII, III, iv, v, bVI, bVII
    (3, 3, 1, 2, 1, 2, 3),
    (6, 1, 1, 1, 1, 1, 2),
    (2, 2, 1, 2, 1, 3, 2),
    (4, 3, 1, 1, 2, 2, 2),
    (5, 2, 1, 2, 1, 2, 2),
    (3, 2, 2, 2, 1, 1, 4),
    (6, 2, 1, 1, 1, 2, 1),
)
MAJOR_STATES = ("I", "II", "iii", "IV", "V", "vi", "bVII")
MAJOR_WEIGHTS = (
    (3, 2, 1, 3, 2, 2, 3),
    (3, 1, 2, 3, 1, 1, 2),
    (2, 1, 1, 3, 1, 3, 1),
    (4, 1, 1, 1, 3, 2, 3),
    (5, 1, 1, 2, 1, 3, 1),
    (3, 1, 2, 3, 2, 1, 2),
    (5, 1, 1, 3, 1, 1, 1),
)
MINOR_LIKE = {"phrygian", "minor", "harmonic_minor", "dorian", "locrian"}


def chain_for(mode: str, rng: random.Random) -> MarkovChain:
    if mode in MINOR_LIKE:
        return MarkovChain.from_weights(MINOR_STATES, MINOR_WEIGHTS, rng=rng)
    return MarkovChain.from_weights(MAJOR_STATES, MAJOR_WEIGHTS, rng=rng)


def markov_progression(mode: str, bars: int, seed: int) -> list[str]:
    """`bars` chord tokens starting on the tonic."""
    chain = chain_for(mode, random.Random(seed))
    start = "i" if mode in MINOR_LIKE else "I"
    return [str(t) for t in chain.walk(start, bars - 1)]
