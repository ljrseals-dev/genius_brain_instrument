"""Adaptive escalation on retry."""
from __future__ import annotations

from .models import FailureSignal, Gear, GearDecision, gear_down, gear_up


def escalate(decision: GearDecision, failure: FailureSignal) -> GearDecision:
    if failure.task_id != decision.task_id:
        raise ValueError("failure signal belongs to a different task")
    if failure.kind == "security":
        gear, why = Gear.MAX, "security->max"
    elif failure.kind in ("compile", "syntax"):
        gear, why = gear_down(decision.gear), f"{failure.kind}->lower"
    else:  # quality, timeout
        gear, why = gear_up(decision.gear), f"{failure.kind}->higher"
    return GearDecision(
        decision.task_id, gear, decision.reasons + (why,), attempt=decision.attempt + 1
    )
