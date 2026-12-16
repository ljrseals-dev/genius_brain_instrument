import math
import struct
import wave
from pathlib import Path

from genius_brain.instrument import BrainedInstrument, Intent, Synth
from genius_brain.instrument.midi import to_smf, vlq
from genius_brain.instrument.synth import render_events, write_wav
from genius_brain.instrument.theory import key_pc, midi_to_hz, parse_progression
from genius_brain.instrument.voicing import total_cost, voice_progression
from genius_brain.models import Gear


def test_theory():
    assert abs(midi_to_hz(69) - 440.0) < 1e-9
    assert key_pc("Bb") == 10 and key_pc("F#") == 6
    c = parse_progression("I vi IV V7", "C")
    assert c[0].pcs == (0, 4, 7) and c[1].pcs == (9, 0, 4)
    assert c[3].pcs == (7, 11, 2, 5)


def test_max_gear_is_globally_optimal():
    chords = parse_progression("I vi IV V7 iii ii7 V7 I", "G")
    costs = {g: total_cost(voice_progression(chords, g)) for g in Gear}
    assert costs[Gear.MAX] <= costs[Gear.HIGH] + 1e-9
    assert costs[Gear.MAX] <= costs[Gear.LOW] + 1e-9


def test_voicings_contain_right_pitch_classes():
    chords = parse_progression("ii7 V7 maj7".replace("maj7", "Imaj7"), "C")
    for g in Gear:
        for ch, v in zip(chords, voice_progression(chords, g), strict=True):
            assert {m % 12 for m in v} == set(ch.pcs)


def test_vlq():
    assert vlq(0) == b"\x00" and vlq(127) == b"\x7f"
    assert vlq(128) == b"\x81\x00" and vlq(480) == b"\x83\x60"


def test_smf_header_and_end():
    data = to_smf([(0.0, 1.0, 60, 0.8)], 120)
    assert data[:4] == b"MThd" and data[14:18] == b"MTrk"
    assert data.endswith(b"\x00\xff\x2f\x00")
    assert struct.unpack(">I", data[18:22])[0] == len(data) - 22


def test_synth_pull_model():
    s = Synth(sr=8000)
    s.note_on(60)
    block = s.render_block(2000)
    assert max(abs(x) for x in block) > 0.01 and all(math.isfinite(x) for x in block)
    s.note_off(60)
    s.render_block(8000)
    assert s.active_voices == 0
    assert max(abs(x) for x in s.render_block(100)) == 0.0


def test_polyphony_cap():
    s = Synth(sr=8000, max_voices=4)
    for m in range(60, 70):
        s.note_on(m)
    assert len(s._voices) <= 4


def test_offline_render_and_wav(tmp_path: Path = Path("/tmp/gbtest")):
    tmp_path.mkdir(exist_ok=True)
    out = render_events([(0, 1, 60, 0.8), (1, 1, 64, 0.8)], 120, sr=8000, tail=0.1)
    assert len(out) > 8000
    p = tmp_path / "t.wav"
    write_wav(p, out, 8000)
    with wave.open(str(p)) as w:
        assert w.getframerate() == 8000 and w.getnchannels() == 1


def test_brained_instrument_end_to_end_and_escalation():
    # 3 chords route to LOW; an unreachable quality bar forces escalation to HIGH
    perf = BrainedInstrument(max_avg_transition_cost=0.5).play(
        Intent(key="C", progression="I IV V"))
    assert perf.gear in (Gear.HIGH, Gear.MAX) and perf.attempts >= 2
    assert perf.ledger.verify() and perf.events
    calm = BrainedInstrument().play(Intent(progression="I IV"))
    assert calm.attempts >= 1 and calm.note.startswith("[stub-")
