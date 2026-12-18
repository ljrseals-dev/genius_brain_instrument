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
14. "key reference. A" was read as: A4 = 440 Hz tuning reference, and the demo key defaults to A. If you meant
    something else (e.g. A = 432 Hz, or kicks always on A), use --a4 / --key.
15. Kick/808 pitch windows (G1..F#2 and D1..C#2), sweep settings and the drum-recipe score weights are my choices.
16. Brute Genius, Equation-Solver-v2 and equal_3 were not callable here; the recipe search is a plain grid search.
17. Roman-numeral accidentals are relative to the MAJOR scale (bII = lowered 2nd, bVII = lowered 7th); bare numerals are
    diatonic to the mode. Earlier builds applied accidentals to the mode's own degree, which made e.g. "bII" in A
    phrygian play A (not Bb) and "bVII" in A minor play F# (not G). Fixed; earlier demo harmony differed from its labels.
18. Markov transition weights, the vowel source-filter shaping and the Frontline-to-mixer level (dual-mono, -3 dB) are my choices.
19. Track->DeFormer family mapping (pad/pulse/ambient -> keys, hats/snare/kick -> drums, birds/riser -> sfx, etc.),
    per-stem pans for roles without a Motif preset, and the layer arrangements are my choices.
20. 44.1 kHz renders work (about 95 s for the full arrangement); earlier demos used 16 kHz (8 kHz bandwidth).
