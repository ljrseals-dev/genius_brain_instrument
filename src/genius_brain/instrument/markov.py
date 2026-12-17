#!/usr/bin/env python3
"""
markov.py
=========
Standalone Markov-chain toolkit for generative music.

Pure Python 3.9+. Zero external dependencies. Deterministic.
Suitable for AI training loops, mathematical analysis, and
clean-room integration with any music environment.

Primitives
----------
    WeightedChooser       stateless weighted selection
    MarkovChain           first-order discrete chain
    HigherOrderMarkov     order-k chain over tuple contexts

Presets
-------
    melodic_chain(rng)              scale-degree walk
    rhythmic_chain(rng)             duration transitions (ticks)
    diatonic_chain(rng)             functional harmony
    cadence_chooser(section, rng)   phrase-terminal distribution

Run as a script for a full demonstration:

    python3 markov.py
"""

from __future__ import annotations

import json
import math
import random
from typing import Hashable, Iterator, Mapping, Optional, Sequence


__all__ = [
    "WeightedChooser", "MarkovChain", "HigherOrderMarkov",
    "melodic_chain", "rhythmic_chain", "diatonic_chain", "cadence_chooser",
    "MELODIC_STATES", "MELODIC_WEIGHTS",
    "RHYTHMIC_STATES", "RHYTHMIC_WEIGHTS",
    "DIATONIC_STATES", "DIATONIC_WEIGHTS",
    "CADENCE_STATES", "CADENCE_WEIGHTS",
]


# ══════════════════════════════════════════════════════════════════════
# WEIGHTED CHOOSER
# ══════════════════════════════════════════════════════════════════════

class WeightedChooser:
    """Stateless weighted selection. One RNG draw per call.

    Example
    -------
        c = WeightedChooser(("a", "b", "c"), (3, 1, 1), random.Random(0))
        c()                 # one item
        c.sample(10)        # ten items
        c.probabilities     # (0.6, 0.2, 0.2)
    """

    __slots__ = ("_items", "_cumulative", "rng")

    def __init__(
        self,
        items: Sequence[Hashable],
        weights: Sequence[float],
        rng: Optional[random.Random] = None,
    ) -> None:
        items = tuple(items)
        weights = tuple(float(w) for w in weights)
        if not items:
            raise ValueError("items must be non-empty")
        if len(items) != len(weights):
            raise ValueError("items and weights must be the same length")
        if any(w < 0.0 for w in weights):
            raise ValueError("weights must be non-negative")
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("total weight must be positive")

        cum: list[float] = []
        acc = 0.0
        for w in weights:
            acc += w / total
            cum.append(acc)
        cum[-1] = 1.0

        self._items = items
        self._cumulative = tuple(cum)
        self.rng = rng if rng is not None else random.Random()

    def __call__(self) -> Hashable:
        r = self.rng.random()
        for item, c in zip(self._items, self._cumulative):
            if r < c:
                return item
        return self._items[-1]

    def sample(self, n: int) -> list[Hashable]:
        return [self() for _ in range(n)]

    @property
    def items(self) -> tuple[Hashable, ...]:
        return self._items

    @property
    def probabilities(self) -> tuple[float, ...]:
        prev, out = 0.0, []
        for c in self._cumulative:
            out.append(c - prev)
            prev = c
        return tuple(out)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"WeightedChooser(n={len(self._items)})"


# ══════════════════════════════════════════════════════════════════════
# MARKOV CHAIN
# ══════════════════════════════════════════════════════════════════════

class MarkovChain:
    """First-order discrete Markov chain over a finite state space.

    States may be any hashable object. Rows are stored as tuples of
    floats that sum to 1.0 (within floating-point tolerance). Sampling
    uses a single uniform draw per step against precomputed cumulative
    rows.

    Complexity
    ----------
        step        O(n)          one RNG draw
        walk(start, k)  O(n·k)    k RNG draws
        sample(k)   O(n + k)      k RNG draws
        stationary  O(n²·iters)   no RNG draws
        entropy     O(n²)         no RNG draws
    """

    __slots__ = ("_states", "_index", "_rows", "_cumulative", "rng")

    def __init__(
        self,
        states: Sequence[Hashable],
        rows: Sequence[Sequence[float]],
        rng: Optional[random.Random] = None,
        *,
        already_normalised: bool = False,
    ) -> None:
        states = tuple(states)
        n = len(states)
        if n == 0:
            raise ValueError("state space must be non-empty")
        if len(set(states)) != n:
            raise ValueError("states must be unique")
        if len(rows) != n:
            raise ValueError(f"expected {n} rows, got {len(rows)}")

        normalised: list[tuple[float, ...]] = []
        cumulative: list[tuple[float, ...]] = []
        for i, row in enumerate(rows):
            row = tuple(float(x) for x in row)
            if len(row) != n:
                raise ValueError(f"row {i}: expected {n} entries, got {len(row)}")
            if any(x < 0.0 for x in row):
                raise ValueError(f"row {i}: negative weight")
            total = sum(row)
            if total <= 0.0:
                row = tuple(1.0 / n for _ in range(n))
                total = 1.0
            if not already_normalised:
                row = tuple(x / total for x in row)
            acc = 0.0
            cum: list[float] = []
            for x in row:
                acc += x
                cum.append(acc)
            cum[-1] = 1.0
            normalised.append(row)
            cumulative.append(tuple(cum))

        self._states = states
        self._index = {s: i for i, s in enumerate(states)}
        self._rows = tuple(normalised)
        self._cumulative = tuple(cumulative)
        self.rng = rng if rng is not None else random.Random()

    # ------------------------------------------------------- properties
    @property
    def states(self) -> tuple[Hashable, ...]:
        return self._states

    @property
    def rows(self) -> tuple[tuple[float, ...], ...]:
        return self._rows

    @property
    def n(self) -> int:
        return len(self._states)

    def index(self, state: Hashable) -> int:
        return self._index[state]

    def state(self, i: int) -> Hashable:
        return self._states[i]

    def __getitem__(self, state: Hashable) -> dict[Hashable, float]:
        i = self._index[state]
        return dict(zip(self._states, self._rows[i]))

    def entries(self) -> Iterator[tuple[Hashable, tuple[tuple[Hashable, float], ...]]]:
        for i, s in enumerate(self._states):
            yield s, tuple(zip(self._states, self._rows[i]))

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"MarkovChain(n={self.n}, states={self._states!r})"

    # --------------------------------------------------------- builders
    @classmethod
    def from_weights(
        cls,
        states: Sequence[Hashable],
        weights: Sequence[Sequence[float]],
        rng: Optional[random.Random] = None,
    ) -> "MarkovChain":
        return cls(states, weights, rng=rng)

    @classmethod
    def from_counts(
        cls,
        states: Sequence[Hashable],
        counts: Sequence[Sequence[int]],
        rng: Optional[random.Random] = None,
    ) -> "MarkovChain":
        return cls(states, counts, rng=rng)

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[Hashable, Mapping[Hashable, float]],
        states: Optional[Sequence[Hashable]] = None,
        rng: Optional[random.Random] = None,
    ) -> "MarkovChain":
        if states is None:
            seen: list[Hashable] = []
            seen_set: set[Hashable] = set()
            for src, row in mapping.items():
                if src not in seen_set:
                    seen.append(src)
                    seen_set.add(src)
                for dst in row:
                    if dst not in seen_set:
                        seen.append(dst)
                        seen_set.add(dst)
            states = tuple(seen)

        n = len(states)
        idx = {s: i for i, s in enumerate(states)}
        dense = [[0.0] * n for _ in range(n)]
        for src, row in mapping.items():
            i = idx.get(src)
            if i is None:
                continue
            for dst, w in row.items():
                j = idx.get(dst)
                if j is not None:
                    dense[i][j] = float(w)
        return cls(states, dense, rng=rng)

    @classmethod
    def uniform(
        cls,
        states: Sequence[Hashable],
        rng: Optional[random.Random] = None,
    ) -> "MarkovChain":
        states = tuple(states)
        n = len(states)
        row = tuple(1.0 / n for _ in range(n))
        return cls(states, tuple(row for _ in range(n)),
                   rng=rng, already_normalised=True)

    # --------------------------------------------------------- sampling
    def step(self, state: Hashable) -> Hashable:
        i = self._index[state]
        return self._states[self.step_index(i)]

    def step_index(self, i: int) -> int:
        r = self.rng.random()
        cum = self._cumulative[i]
        for j, c in enumerate(cum):
            if r < c:
                return j
        return len(cum) - 1

    def walk(self, start: Hashable, n: int) -> list[Hashable]:
        out = [start]
        cur = start
        for _ in range(n):
            cur = self.step(cur)
            out.append(cur)
        return out

    def walk_indices(self, start: int, n: int) -> list[int]:
        out = [start]
        cur = start
        for _ in range(n):
            cur = self.step_index(cur)
            out.append(cur)
        return out

    def sample(
        self,
        n: int,
        weights: Optional[Sequence[float]] = None,
    ) -> list[Hashable]:
        if weights is None:
            weights = self.stationary()
        if len(weights) != self.n:
            raise ValueError(f"expected {self.n} weights, got {len(weights)}")

        cum: list[float] = []
        acc = 0.0
        for w in weights:
            acc += float(w)
            cum.append(acc)
        cum[-1] = 1.0

        out: list[Hashable] = []
        for _ in range(n):
            r = self.rng.random()
            for j, c in enumerate(cum):
                if r < c:
                    out.append(self._states[j])
                    break
            else:
                out.append(self._states[-1])
        return out

    # --------------------------------------------------------- analysis
    def stationary(
        self,
        tol: float = 1e-10,
        max_iter: int = 10_000,
    ) -> tuple[float, ...]:
        """Stationary distribution π satisfying πP = π (power iteration)."""
        n = self.n
        pi = [1.0 / n] * n
        for _ in range(max_iter):
            nxt = [0.0] * n
            for i, p in enumerate(pi):
                if p == 0.0:
                    continue
                row = self._rows[i]
                for j in range(n):
                    nxt[j] += p * row[j]
            delta = sum(abs(nxt[j] - pi[j]) for j in range(n))
            pi = nxt
            if delta < tol:
                break
        total = sum(pi)
        if total <= 0.0:
            return tuple(1.0 / n for _ in range(n))
        return tuple(x / total for x in pi)

    def entropy(self) -> float:
        """Entropy rate in bits per step:
        H = − Σᵢ πᵢ Σⱼ Pᵢⱼ log₂ Pᵢⱼ
        """
        pi = self.stationary()
        h = 0.0
        for i, p in enumerate(pi):
            if p == 0.0:
                continue
            row_h = 0.0
            for q in self._rows[i]:
                if q > 0.0:
                    row_h -= q * math.log2(q)
            h += p * row_h
        return h

    def expected_return_time(self, state: Hashable) -> float:
        """1 / π(state). Expected steps to return to `state`."""
        pi = self.stationary()
        i = self._index[state]
        return float("inf") if pi[i] == 0.0 else 1.0 / pi[i]

    # ----------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {
            "states": [_encode(s) for s in self._states],
            "rows": [list(r) for r in self._rows],
        }

    @classmethod
    def from_dict(
        cls,
        d: Mapping,
        rng: Optional[random.Random] = None,
    ) -> "MarkovChain":
        states = tuple(_decode(s) for s in d["states"])
        rows = tuple(tuple(r) for r in d["rows"])
        return cls(states, rows, rng=rng, already_normalised=True)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, separators=(",", ":"))

    @classmethod
    def load(
        cls,
        path: str,
        rng: Optional[random.Random] = None,
    ) -> "MarkovChain":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d, rng=rng)


# ══════════════════════════════════════════════════════════════════════
# HIGHER-ORDER MARKOV
# ══════════════════════════════════════════════════════════════════════

class HigherOrderMarkov:
    """Order-k chain over length-k context tuples.

    Wraps a `MarkovChain` whose state space consists of tuples of
    length k. Every step advances the context window by one symbol.
    """

    __slots__ = ("order", "_chain")

    def __init__(
        self,
        contexts: Sequence[tuple[Hashable, ...]],
        rows: Sequence[Sequence[float]],
        order: int,
        rng: Optional[random.Random] = None,
    ) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        if not contexts:
            raise ValueError("contexts must be non-empty")
        for c in contexts:
            if len(c) != order:
                raise ValueError(f"all contexts must have length {order}")
        self.order = order
        self._chain = MarkovChain(contexts, rows, rng=rng)

    @classmethod
    def from_sequence(
        cls,
        sequence: Sequence[Hashable],
        order: int = 2,
        rng: Optional[random.Random] = None,
        smoothing: float = 0.0,
    ) -> "HigherOrderMarkov":
        if order < 1:
            raise ValueError("order must be >= 1")
        seq = tuple(sequence)
        if len(seq) <= order:
            raise ValueError(
                f"sequence of length {len(seq)} is too short for order {order}")

        counts: dict[tuple, dict[Hashable, float]] = {}
        for i in range(len(seq) - order):
            ctx = seq[i:i + order]
            nxt = seq[i + order]
            row = counts.setdefault(ctx, {})
            row[nxt] = row.get(nxt, 0.0) + 1.0

        contexts = tuple(counts.keys())
        idx = {c: i for i, c in enumerate(contexts)}
        n = len(contexts)

        rows = [[smoothing] * n for _ in range(n)]
        for ctx, dist in counts.items():
            i = idx[ctx]
            tail = ctx[1:]
            for symbol, cnt in dist.items():
                next_ctx = tail + (symbol,)
                j = idx.get(next_ctx)
                if j is not None:
                    rows[i][j] += cnt

        return cls(contexts, rows, order=order, rng=rng)

    @property
    def chain(self) -> MarkovChain:
        return self._chain

    @property
    def contexts(self) -> tuple[tuple[Hashable, ...], ...]:
        return self._chain.states  # type: ignore[return-value]

    def step(self, context: tuple[Hashable, ...]) -> tuple[Hashable, ...]:
        if len(context) != self.order:
            raise ValueError(f"expected context of length {self.order}")
        return self._chain.step(context)  # type: ignore[return-value]

    def walk(
        self,
        start: tuple[Hashable, ...],
        n: int,
    ) -> list[Hashable]:
        if len(start) != self.order:
            raise ValueError(f"expected start of length {self.order}")
        symbols: list[Hashable] = list(start)
        ctx = start
        for _ in range(n):
            ctx = self._chain.step(ctx)  # type: ignore[assignment]
            symbols.append(ctx[-1])
        return symbols

    def __len__(self) -> int:
        return len(self._chain)

    def __repr__(self) -> str:
        return f"HigherOrderMarkov(order={self.order}, n={len(self._chain)})"


# ══════════════════════════════════════════════════════════════════════
# SERIALISATION HELPERS
# ══════════════════════════════════════════════════════════════════════

def _encode(x: Hashable):
    if isinstance(x, tuple):
        return {"t": [_encode(i) for i in x]}
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def _decode(x):
    if isinstance(x, dict) and "t" in x:
        return tuple(_decode(i) for i in x["t"])
    return x


# ══════════════════════════════════════════════════════════════════════
# MUSICAL PRESETS
# ══════════════════════════════════════════════════════════════════════

# ---- Melodic -------------------------------------------------------

MELODIC_STATES = ("I", "ii", "iii", "IV", "V", "vi", "vii")

MELODIC_WEIGHTS = (
    (1, 8, 1, 2, 4, 1, 1),
    (6, 1, 8, 1, 2, 4, 1),
    (1, 8, 1, 8, 1, 2, 4),
    (2, 1, 8, 1, 8, 1, 2),
    (4, 2, 1, 8, 1, 8, 1),
    (1, 4, 2, 1, 8, 1, 8),
    (1, 1, 4, 2, 1, 8, 1),
)


def melodic_chain(rng: Optional[random.Random] = None) -> MarkovChain:
    """Scale-degree Markov chain for melodic lead lines.

    Stepwise motion dominates; thirds and fourths are permitted leaps;
    tonic and dominant exert gravitational pull.
    """
    return MarkovChain.from_weights(MELODIC_STATES, MELODIC_WEIGHTS, rng=rng)


# ---- Rhythmic ------------------------------------------------------

RHYTHMIC_STATES = (
    480,    # eighth
    960,    # quarter
    1440,   # dotted quarter
    1920,   # half
    3840,   # whole
)

RHYTHMIC_WEIGHTS = (
    (3, 6, 2, 2, 1),
    (4, 3, 3, 3, 1),
    (3, 4, 2, 4, 1),
    (2, 3, 2, 3, 4),
    (1, 2, 1, 3, 3),
)


def rhythmic_chain(rng: Optional[random.Random] = None) -> MarkovChain:
    """Duration Markov chain. States are tick counts."""
    return MarkovChain.from_weights(RHYTHMIC_STATES, RHYTHMIC_WEIGHTS, rng=rng)


# ---- Diatonic ------------------------------------------------------

DIATONIC_STATES = ("I", "ii", "iii", "IV", "V", "vi", "vii")

DIATONIC_WEIGHTS = (
    (1, 3, 1, 3, 5, 2, 1),
    (1, 1, 1, 1, 6, 1, 2),
    (1, 1, 1, 3, 2, 5, 1),
    (3, 3, 1, 1, 6, 2, 1),
    (8, 1, 1, 1, 1, 3, 1),
    (1, 4, 1, 5, 4, 1, 1),
    (8, 1, 1, 1, 1, 2, 1),
)


def diatonic_chain(rng: Optional[random.Random] = None) -> MarkovChain:
    """Diatonic functional-harmony chain.

    Row for V has strong weight on I (authentic cadence) with vi
    (deceptive cadence) as the alternate. Row for vii is similar.
    """
    return MarkovChain.from_weights(DIATONIC_STATES, DIATONIC_WEIGHTS, rng=rng)


# ---- Cadence -------------------------------------------------------

CADENCE_STATES = ("I", "ii", "iii", "IV", "V", "vi", "vii")

CADENCE_WEIGHTS = {
    "verse":   (5, 1, 3, 1, 3, 1, 1),
    "chorus":  (6, 1, 4, 1, 2, 1, 1),
    "bridge":  (2, 3, 2, 2, 3, 2, 1),
    "outro":   (7, 1, 1, 1, 1, 1, 1),
    "intro":   (4, 2, 2, 2, 2, 2, 2),
    "default": (4, 2, 3, 1, 3, 1, 1),
}


def cadence_chooser(
    section_kind: str = "default",
    rng: Optional[random.Random] = None,
) -> WeightedChooser:
    """One-shot chooser for phrase-terminal scale degrees.

    Keyed by section: "verse", "chorus", "bridge", "intro",
    "outro", or "default" for anything else.
    """
    weights = CADENCE_WEIGHTS.get(section_kind, CADENCE_WEIGHTS["default"])
    return WeightedChooser(CADENCE_STATES, weights, rng=rng)


# ══════════════════════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════════════════════

def _demo() -> None:
    print("=" * 68)
    print("markov.py — demonstration")
    print("=" * 68)

    print("\n[1] WeightedChooser")
    c = WeightedChooser(("a", "b", "c"), (3, 1, 1), random.Random(0))
    print(f"  items         : {c.items}")
    print(f"  probabilities : {tuple(round(p, 3) for p in c.probabilities)}")
    print(f"  sample ×10    : {c.sample(10)}")

    print("\n[2] MarkovChain — melodic")
    m = melodic_chain(random.Random(0))
    print(f"  walk          : {m.walk('I', 16)}")
    print(f"  stationary    : {tuple(round(x, 3) for x in m.stationary())}")
    print(f"  entropy       : {m.entropy():.3f} bits/step")
    print(f"  return to I   : {m.expected_return_time('I'):.2f} steps")

    print("\n[3] MarkovChain — rhythmic")
    r = rhythmic_chain(random.Random(1))
    print(f"  walk (ticks)  : {r.walk(960, 12)}")
    print(f"  entropy       : {r.entropy():.3f} bits/step")

    print("\n[4] MarkovChain — diatonic")
    d = diatonic_chain(random.Random(2))
    print(f"  walk          : {d.walk('I', 16)}")
    row_V = d["V"]
    print(f"  row for V     : "
          f"{{{', '.join(f'{k}:{v:.3f}' for k, v in row_V.items())}}}")

    print("\n[5] Cadence chooser — chorus")
    cad = cadence_chooser("chorus", random.Random(3))
    print(f"  probs         : "
          f"{tuple(round(p, 3) for p in cad.probabilities)}")
    print(f"  sample ×10    : {cad.sample(10)}")

    print("\n[6] HigherOrderMarkov — order 2")
    seq = ["I", "IV", "V", "I", "vi", "IV", "V", "I",
           "IV", "V", "I", "vi", "IV", "V", "I"]
    k2 = HigherOrderMarkov.from_sequence(seq, order=2, rng=random.Random(4))
    print(f"  contexts      : {len(k2)}")
    print(f"  walk          : {k2.walk(('I', 'IV'), 12)}")

    print("\n[7] HigherOrderMarkov — order 3")
    k3 = HigherOrderMarkov.from_sequence(seq, order=3, rng=random.Random(5))
    print(f"  contexts      : {len(k3)}")
    print(f"  walk          : {k3.walk(('I', 'IV', 'V'), 10)}")

    print("\n[8] Serialisation round-trip")
    import tempfile, os
    p = tempfile.mktemp(suffix=".json")
    d.save(p)
    reloaded = MarkovChain.load(p, rng=random.Random(0))
    print(f"  states match  : {reloaded.states == d.states}")
    print(f"  rows match    : {reloaded.rows == d.rows}")
    os.unlink(p)

    print("\n[9] from_mapping (sparse)")
    sparse = MarkovChain.from_mapping(
        {"I": {"IV": 3, "V": 5, "vi": 2},
         "IV": {"V": 6, "I": 3},
         "V": {"I": 8, "vi": 3},
         "vi": {"IV": 5, "V": 4}},
        rng=random.Random(6),
    )
    print(f"  states        : {sparse.states}")
    print(f"  walk          : {sparse.walk('I', 12)}")

    print("\n[10] Determinism")
    def stream(seed):
        c = melodic_chain(random.Random(seed))
        return c.walk("I", 500)
    print(f"  seed 0 == 0   : {stream(0) == stream(0)}")
    print(f"  seed 0 != 1   : {stream(0) != stream(1)}")

    print("\n" + "=" * 68)
    print("demo complete")
    print("=" * 68)


if __name__ == "__main__":
    _demo()
