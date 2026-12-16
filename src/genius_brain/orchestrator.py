"""Orchestrator: route -> approve (Brain-C) -> run -> on failure escalate -> ledger."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .escalation import escalate
from .models import FailureSignal, GearDecision, TaskEnvelope
from .provenance import Ledger
from .providers import ModelProvider, StubLocalProvider, StubRemoteProvider, provider_for
from .redact import redact
from .router import route_task
from .sensitivity import SensitivityMap

T = TypeVar("T")


class GateError(Exception):
    """Base for failures a handler can raise with a known FailureSignal kind."""

    kind = "quality"


class QualityError(GateError):
    kind = "quality"


class SecurityGateError(GateError):
    kind = "security"


class ApprovalDenied(Exception):
    pass


Handler = Callable[[TaskEnvelope, GearDecision, ModelProvider], T]
Approver = Callable[[TaskEnvelope, GearDecision], bool]


@dataclass
class Outcome(Generic[T]):
    result: T
    decision: GearDecision
    ledger: Ledger


def _signal(task_id: str, exc: Exception) -> FailureSignal:
    if isinstance(exc, GateError):
        kind = exc.kind
    elif isinstance(exc, SyntaxError):
        kind = "syntax"
    elif isinstance(exc, TimeoutError):
        kind = "timeout"
    else:
        kind = "quality"
    return FailureSignal(task_id, kind, str(exc)[:200])


class Orchestrator:
    def __init__(
        self,
        approve: Approver | None = None,
        sensitivity: SensitivityMap | None = None,
        local: ModelProvider | None = None,
        remote: ModelProvider | None = None,
        max_attempts: int = 4,
    ) -> None:
        self.approve = approve or (lambda env, dec: True)
        self.sensitivity = sensitivity
        self.local = local or StubLocalProvider()
        self.remote = remote or StubRemoteProvider()
        self.max_attempts = max_attempts

    def run(self, env: TaskEnvelope, handler: Handler[T], ledger: Ledger | None = None) -> Outcome[T]:
        ledger = ledger or Ledger()
        decision = route_task(env, self.sensitivity)
        ledger.append(
            redact({"event": "route", "task_id": env.task_id, "kind": env.kind,
                    "gear": decision.gear.value, "reasons": list(decision.reasons)})
        )
        last_exc: Exception | None = None
        for _ in range(self.max_attempts):
            if not self.approve(env, decision):
                ledger.append({"event": "denied", "task_id": env.task_id,
                               "gear": decision.gear.value})
                raise ApprovalDenied(env.task_id)
            provider = provider_for(decision.gear, self.local, self.remote)
            try:
                result = handler(env, decision, provider)
            except Exception as exc:  # noqa: BLE001 - handler failures drive escalation
                last_exc = exc
                sig = _signal(env.task_id, exc)
                nxt = escalate(decision, sig)
                ledger.append(redact({"event": "failure", "task_id": env.task_id,
                                      "kind": sig.kind, "detail": sig.detail,
                                      "from": decision.gear.value, "to": nxt.gear.value}))
                decision = nxt
                continue
            ledger.append({"event": "success", "task_id": env.task_id,
                           "gear": decision.gear.value, "attempt": decision.attempt,
                           "provider": provider.name})
            return Outcome(result, decision, ledger)
        assert last_exc is not None
        raise last_exc


def result_summary(o: Outcome[Any]) -> dict[str, Any]:
    return {"gear": o.decision.gear.value, "attempts": o.decision.attempt + 1,
            "ledger_ok": o.ledger.verify()}
