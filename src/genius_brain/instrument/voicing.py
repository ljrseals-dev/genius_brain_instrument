"""Chord voicing search. Gear controls how much of the search space is explored.

LOW : root-position stack, no search.
HIGH: greedy per-chord search (best next voicing given the previous one).
MAX : exhaustive candidate set + dynamic programming = globally optimal under `cost`.
"""
from __future__ import annotations

from itertools import product

from ..models import Gear
from .theory import Chord

Voicing = tuple[int, ...]
LO, HI, SPAN, CENTER = 45, 75, 14, 62.0


def candidates(chord: Chord) -> list[Voicing]:
    opts = [[m for m in range(LO, HI + 1) if m % 12 == pc] for pc in chord.pcs]
    out: list[Voicing] = []
    for combo in product(*opts):
        v = tuple(sorted(combo))
        if len(set(v)) == len(v) and v[-1] - v[0] <= SPAN:
            out.append(v)
    return sorted(set(out))


def cost(prev: Voicing | None, cur: Voicing) -> float:
    c = 0.25 * abs(sum(cur) / len(cur) - CENTER)
    if prev is not None:
        n = min(len(prev), len(cur))
        c += sum(abs(a - b) for a, b in zip(prev[:n], cur[:n], strict=True))
        c += 5.0 * abs(len(prev) - len(cur))
    return c


def total_cost(seq: list[Voicing]) -> float:
    t, prev = 0.0, None
    for v in seq:
        t += cost(prev, v)
        prev = v
    return t


def _stack(chord: Chord) -> Voicing:
    root = next(m for m in range(52, 64) if m % 12 == chord.root_pc)
    notes = [root]
    for pc in chord.pcs[1:]:
        m = notes[-1] + 1
        while m % 12 != pc:
            m += 1
        notes.append(m)
    return tuple(notes)


def voice_progression(chords: list[Chord], gear: Gear) -> list[Voicing]:
    if gear is Gear.LOW:
        return [_stack(c) for c in chords]
    cands = [candidates(c) for c in chords]
    if gear is Gear.HIGH:
        out: list[Voicing] = []
        prev: Voicing | None = None
        for cs in cands:
            best = min(cs, key=lambda v: (cost(prev, v), v))
            out.append(best)
            prev = best
        return out
    # MAX: Viterbi over every candidate voicing
    best_cost = [{v: cost(None, v) for v in cands[0]}]
    back: list[dict[Voicing, Voicing | None]] = [{v: None for v in cands[0]}]
    for i in range(1, len(cands)):
        layer: dict[Voicing, float] = {}
        bp: dict[Voicing, Voicing | None] = {}
        for v in cands[i]:
            p = min(best_cost[i - 1], key=lambda u: (best_cost[i - 1][u] + cost(u, v), u))
            layer[v] = best_cost[i - 1][p] + cost(p, v)
            bp[v] = p
        best_cost.append(layer)
        back.append(bp)
    end = min(best_cost[-1], key=lambda v: (best_cost[-1][v], v))
    path = [end]
    for i in range(len(cands) - 1, 0, -1):
        prev_v = back[i][path[-1]]
        assert prev_v is not None
        path.append(prev_v)
    return path[::-1]
