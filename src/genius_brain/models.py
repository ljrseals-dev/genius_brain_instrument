"""Core data types. Frozen dataclasses so every decision is hashable and auditable."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Gear(str, Enum):
    LOW = "low"
    HIGH = "high"
    MAX = "max"


GEAR_ORDER: tuple[Gear, ...] = (Gear.LOW, Gear.HIGH, Gear.MAX)


def gear_up(g: Gear) -> Gear:
    return GEAR_ORDER[min(GEAR_ORDER.index(g) + 1, len(GEAR_ORDER) - 1)]


def gear_down(g: Gear) -> Gear:
    return GEAR_ORDER[max(GEAR_ORDER.index(g) - 1, 0)]


@dataclass(frozen=True)
class TaskEnvelope:
    task_id: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    complexity: int = 1  # 1 (trivial) .. 5 (hard)
    risk: int = 0  # 0 (none) .. 3 (high)
    security_flag: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.complexity <= 5:
            raise ValueError("complexity must be 1..5")
        if not 0 <= self.risk <= 3:
            raise ValueError("risk must be 0..3")


@dataclass(frozen=True)
class GearDecision:
    task_id: str
    gear: Gear
    reasons: tuple[str, ...]
    attempt: int = 0


FAILURE_KINDS = frozenset({"compile", "syntax", "security", "timeout", "quality"})


@dataclass(frozen=True)
class FailureSignal:
    task_id: str
    kind: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in FAILURE_KINDS:
            raise ValueError(f"unknown failure kind: {self.kind}")
