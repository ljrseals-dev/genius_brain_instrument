"""Gear routing. The router only advises; Brain-C (the caller) keeps authority."""
from __future__ import annotations

from .models import Gear, GearDecision, TaskEnvelope
from .sensitivity import SensitivityMap


def route_task(env: TaskEnvelope, sensitivity: SensitivityMap | None = None) -> GearDecision:
    reasons: list[str] = []
    if env.security_flag:
        return GearDecision(env.task_id, Gear.MAX, ("security_flag",))
    score = env.complexity + env.risk
    if score <= 2:
        gear = Gear.LOW
    elif score <= 5:
        gear = Gear.HIGH
    else:
        gear = Gear.MAX
    reasons.append(f"score={score}(complexity={env.complexity},risk={env.risk})")
    if sensitivity is not None and gear is not Gear.LOW and env.risk == 0:
        rec = sensitivity.recommend(env.kind)
        if rec is Gear.LOW:
            gear = Gear.LOW
            reasons.append("sensitivity_cap=low")
    return GearDecision(env.task_id, gear, tuple(reasons))
