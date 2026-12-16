from genius_brain import (FailureSignal, Gear, Orchestrator, QualityError, SecurityGateError,
                          SensitivityMap, TaskEnvelope, escalate, route_task)
from genius_brain.orchestrator import ApprovalDenied
from genius_brain.provenance import Ledger, canonical_json, sha256_hex
from genius_brain.redact import redact


def env(**kw):
    base = dict(task_id="t1", kind="voicing", complexity=1, risk=0)
    base.update(kw)
    return TaskEnvelope(**base)


def test_route_gears():
    assert route_task(env()).gear is Gear.LOW
    assert route_task(env(complexity=3)).gear is Gear.HIGH
    assert route_task(env(complexity=5, risk=3)).gear is Gear.MAX
    assert route_task(env(security_flag=True)).gear is Gear.MAX


def test_escalation_rules():
    d = route_task(env(complexity=3))
    assert escalate(d, FailureSignal("t1", "compile")).gear is Gear.LOW
    assert escalate(d, FailureSignal("t1", "quality")).gear is Gear.MAX
    assert escalate(d, FailureSignal("t1", "security")).gear is Gear.MAX
    assert escalate(d, FailureSignal("t1", "syntax")).attempt == 1


def test_canonical_hash_is_order_independent():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert sha256_hex({"a": 1}) == sha256_hex({"a": 1})


def test_ledger_detects_tampering():
    lg = Ledger()
    lg.append({"event": "x"})
    lg.append({"event": "y"})
    assert lg.verify()
    lg.entries[0]["event"] = "evil"
    assert not lg.verify()


def test_redaction():
    out = redact({"k": "token=abc123 and sk-ABCDEFGHIJKLMNOP"})
    assert "abc123" not in out["k"] and "sk-ABCDEF" not in out["k"]


def test_sensitivity_cap():
    sm = SensitivityMap()
    for _ in range(3):
        sm.record("voicing", 0.80, 0.81)
    assert sm.recommend("voicing") is Gear.LOW
    assert route_task(env(complexity=3), sm).gear is Gear.LOW
    assert route_task(env(complexity=3, risk=1), sm).gear is Gear.HIGH


def test_orchestrator_escalates_on_quality_and_logs():
    seen = []

    def handler(e, d, p):
        seen.append(d.gear)
        if d.gear is Gear.LOW:
            raise QualityError("bad")
        return "ok"

    out = Orchestrator().run(env(), handler)
    assert seen == [Gear.LOW, Gear.HIGH] and out.result == "ok"
    assert out.ledger.verify()


def test_security_failure_jumps_to_max():
    seen = []

    def handler(e, d, p):
        seen.append(d.gear)
        if d.gear is not Gear.MAX:
            raise SecurityGateError("flag")
        return 1

    Orchestrator().run(env(), handler)
    assert seen == [Gear.LOW, Gear.MAX]


def test_brain_c_can_deny():
    orch = Orchestrator(approve=lambda e, d: False)
    try:
        orch.run(env(), lambda e, d, p: 1)
    except ApprovalDenied:
        return
    raise AssertionError("expected ApprovalDenied")
