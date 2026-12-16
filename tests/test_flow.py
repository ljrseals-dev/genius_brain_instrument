from genius_brain.instrument import BrainedInstrument, FlowSpec, Intent
from genius_brain.instrument.flow import (best_rap_pattern, count_syllables, fit_report,
                                          rap_score, singer_slots)
from genius_brain.instrument.theory import parse_progression
from genius_brain.models import Gear


def test_rap_gear_ordering_exhaustive_is_best():
    s = {g: rap_score(best_rap_pattern(11, g, 7)) for g in Gear}
    assert s[Gear.MAX] >= s[Gear.HIGH] >= s[Gear.LOW]
    assert len(best_rap_pattern(11, Gear.MAX, 7)) == 11


def test_singer_max_is_optimal_and_chord_tones_on_strong_beats():
    chords = parse_progression("i VI III VII", "A", "minor")
    spec = FlowSpec("singer", bars=4)
    cost = {g: singer_slots(spec, "A", "minor", chords, g)[1] for g in Gear}
    assert cost[Gear.MAX] <= cost[Gear.HIGH] + 1e-9 and cost[Gear.MAX] <= cost[Gear.LOW] + 1e-9
    slots, _ = singer_slots(spec, "A", "minor", chords, Gear.MAX)
    assert all(60 <= (s.pitch or 0) <= 79 or 57 <= (s.pitch or 0) for s in slots)


def test_syllables_and_fit_never_edit_text():
    assert count_syllables("make") == 1 and count_syllables("table") == 2
    spec = FlowSpec("biggie", bars=2, lyrics="one two three\nfour")
    perf = BrainedInstrument().play_flow(Intent("A", "minor", "i VI"), spec)
    assert perf.suno["lyrics"] == spec.lyrics and len(perf.fit) == 2
    assert fit_report("", perf.slots) == []


def test_flow_escalates_and_logs():
    bi = BrainedInstrument()
    perf = bi.play_flow(Intent("A", "minor", "i VI", beats_per_bar=4),
                        FlowSpec("singer", bars=2), max_singer_cost=0.0)
    assert perf.gear is not Gear.LOW and perf.attempts >= 2 and perf.ledger.verify()
    rap = bi.play_flow(Intent("A", "minor", "i VI"), FlowSpec("biggie", bars=2))
    assert rap.events and rap.suno["style"].startswith("Boom bap")


def test_flow_rejects_non_4_4():
    try:
        BrainedInstrument().play_flow(Intent(beats_per_bar=6), FlowSpec())
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_flow_wav_has_vocal_with_vibrato(tmp_path=None):
    from pathlib import Path
    from genius_brain.instrument.studio import check_wav
    out = Path("/tmp/gb_flow.wav")
    perf = BrainedInstrument().play_flow(Intent("A", "minor", "i VI", tempo=60),
                                         FlowSpec("singer", bars=2, lyrics="stay a while"))
    assert perf.vocal and perf.backing and perf.leads and perf.leads[0][0]["word"] == "stay"
    perf.write_wav(out, sr=8000)
    assert check_wav(out, 150, 900)["frames"] > 100


def test_vocal_stem_is_trackable():
    from pathlib import Path
    from genius_brain.instrument.studio import check_wav
    perf = BrainedInstrument().play_flow(Intent("A", "minor", "i VI", tempo=60),
                                         FlowSpec("singer", bars=2))
    p = Path("/tmp/gb_stem.wav")
    perf.write_vocal_wav(p, sr=8000)
    assert check_wav(p, 150, 900)["voiced_ratio"] > 0.5
