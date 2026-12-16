# Assumptions
1. The original Genius Brain spec document was **not available** when this repo was written.
   Names follow your described tree (TaskEnvelope, GearDecision, FailureSignal, route_task,
   escalate, SensitivityMap, Orchestrator) but bodies are original. Diff against your spec
   before treating this as the canonical implementation.
2. Gear thresholds (score<=2 low, <=5 high, else max) are placeholders.
3. Escalation: compile/syntax -> one gear lower, security -> max, quality/timeout -> one higher.
4. Sensitivity thresholds (0.05 / 0.20) are placeholders; the map can only cap a task to LOW
   when risk is 0 and no security flag is set.
5. Providers are STUBs; nothing touches the network. Tests need no network.
6. Voicing cost function is a simple voice-leading + register heuristic, not a claim of musical taste.
7. No lint/type-check run happened in the authoring sandbox (tools not installable offline).
8. "Enigmatic Music" was read as: the full engine from this thread plus a dark/ambiguous style
   composer. If it names something else (an existing project or product), say so.
9. Timbres are simple additive voices, not sampled instruments; the mix is a demo-quality render.
10. Motif port: role mapping (pad=keys, pulse=guitar, lead/rap=vocal) is mine; true-peak estimate is an
    estimate (as upstream says); no limiter, so a stem set that exceeds the ceiling is turned down, not squashed.
11. The package is no longer purely clean-room: it vendors your Motif weights and ports logic from your
    own MIT repo. See CLEAN_ROOM.md.
12. "sexret-voice" was read as ljrseals-dev/secret-voice and "secret" as the book repo. The three "Book:" styles are
    my interpretation; the book gives no full parameter sets.
13. Vocal-style stems are the engine's synth guide lead/rap, not recorded vocals.
