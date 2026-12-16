"""Gear sensitivity map built from paired low/max runs."""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import Gear


@dataclass
class SensitivityMap:
    low_threshold: float = 0.05
    high_threshold: float = 0.20
    _deltas: dict[str, list[float]] = field(default_factory=dict)

    def record(self, kind: str, low_score: float, max_score: float) -> None:
        self._deltas.setdefault(kind, []).append(max_score - low_score)

    def sensitivity(self, kind: str) -> float | None:
        d = self._deltas.get(kind)
        return sum(d) / len(d) if d else None

    def recommend(self, kind: str) -> Gear:
        s = self.sensitivity(kind)
        if s is None:
            return Gear.HIGH  # unknown: do not cap
        if s < self.low_threshold:
            return Gear.LOW
        if s < self.high_threshold:
            return Gear.HIGH
        return Gear.MAX
