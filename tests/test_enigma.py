import json
from pathlib import Path

from genius_brain.instrument import EnigmaSpec, SectionSpec, compose
from genius_brain.instrument.enigma import TEMPLATES, euclid
from genius_brain.instrument.fx import normalize, reverb
from genius_brain.instrument.theory import parse_chord

TINY = (SectionSpec("intro", 1, 0.25), SectionSpec("verse", 2, 0.6), SectionSpec("outro", 1, 0.2))


def test_euclid_patterns():
    assert euclid(3, 8) == [1, 0, 0, 1, 0, 0, 1, 0]
    assert euclid(0, 4) == [0] * 4 and euclid(5, 5) == [1] * 5
    assert sum(euclid(5, 16)) == 5 and len(euclid(5, 16)) == 16


def test_accidentals_and_all_templates_parse():
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    assert names[parse_chord("bII", "A", "phrygian").root_pc] == "A#"  # Bb: the lowered 2nd
    assert names[parse_chord("bII", "D", "phrygian").root_pc] == "D#"
    assert names[parse_chord("bVII", "A", "minor").root_pc] == "G"
    assert names[parse_chord("bVI", "A", "minor").root_pc] == "F"
    assert names[parse_chord("bII", "A", "harmonic_minor").root_pc] == "A#"  # Neapolitan
    assert names[parse_chord("bVII", "A", "mixolydian").root_pc] == "G"
    assert names[parse_chord("iv", "A", "phrygian").root_pc] == "D"  # bare numerals stay diatonic to the mode
    assert parse_chord("bII", "A", "phrygian").quality == "maj" 
    for mode, temps in TEMPLATES.items():
        for t in temps:
            for tok in t.split():
                parse_chord(tok, "C", mode)


def test_non_seven_note_mode_rejected_for_roman():
    try:
        parse_chord("I", "C", "whole_tone")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_compose_is_deterministic_and_seed_sensitive():
    a = compose(EnigmaSpec(sections=TINY, seed=3))
    b = compose(EnigmaSpec(sections=TINY, seed=3))
    c = compose(EnigmaSpec(sections=TINY, seed=4))
    assert a.tracks == b.tracks and a.sections == b.sections
    assert a.tracks != c.tracks
    assert a.ledger.verify() and a.total_bars == 4


def test_structure_and_unresolved_ending():
    s = compose(EnigmaSpec(sections=TINY, seed=1))
    assert [x["name"] for x in s.sections] == ["intro", "verse", "outro"]
    assert s.sections[-1]["progression"] == "bII"
    assert s.tracks["pad"] and s.tracks["bass"] and s.tracks["lead"]
    assert all(0 <= m <= 127 for ev in s.tracks.values() for _, _, m, _ in ev)


def test_vocal_tracks_and_fit():
    s = compose(EnigmaSpec(sections=TINY, vocal="biggie", lyrics="one two three\nfour five"))
    assert s.tracks["rap"] and s.vocal_slots and len(s.fit) == 2
    s2 = compose(EnigmaSpec(sections=TINY, vocal="singer"))
    assert not s2.tracks["rap"] and s2.vocal_slots


def test_fx_bounded():
    x = [0.5, -0.5] * 400
    y = normalize(reverb(x, 8000))
    assert len(y) > len(x) and max(abs(v) for v in y) <= 0.89 + 1e-9


def test_write_all_manifest_and_multitrack_midi(tmp: Path = Path("/tmp/gb_enigma")):
    s = compose(EnigmaSpec(sections=(SectionSpec("intro", 1, 0.3), SectionSpec("outro", 1, 0.2)),
                           seed=2))
    m = s.write_all(tmp, sr=8000, stems=False)
    assert m["ledger_ok"] and "enigma.wav" in m["files"] and "enigma.mid" in m["files"]
    data = (tmp / "enigma.mid").read_bytes()
    assert data[:4] == b"MThd" and data[8:10] == b"\x00\x01"  # format 1
    assert json.loads((tmp / "manifest.json").read_text())["bars"] == 2


def test_fit_maps_lines_to_bars_that_have_vocals():
    s = compose(EnigmaSpec(sections=TINY, vocal="singer", lyrics="one two three\nfour five"))
    assert [f["bar"] for f in s.fit] == [1, 2] and all(f["slots"] == 5 for f in s.fit)
