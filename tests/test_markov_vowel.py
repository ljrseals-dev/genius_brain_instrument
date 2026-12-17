import math

from genius_brain.instrument import EnigmaSpec, SectionSpec, compose
from genius_brain.instrument.enigma import TEMPLATES
from genius_brain.instrument.harmony import markov_progression
from genius_brain.instrument.markov import MarkovChain
from genius_brain.instrument.studio import track_pitch
from genius_brain.instrument.synth import VOWELS, render_events, vowel_harmonics
from genius_brain.instrument.theory import parse_chord

TINY = (SectionSpec("intro", 1, 0.25), SectionSpec("verse", 4, 0.6), SectionSpec("outro", 1, 0.2))


def test_vendored_markov_is_importable_deterministic_and_row_stochastic():
    import random
    c = MarkovChain.from_weights(("a", "b"), ((1, 3), (2, 2)), rng=random.Random(0))
    assert c.walk("a", 8) == MarkovChain.from_weights(("a", "b"), ((1, 3), (2, 2)),
                                                       rng=random.Random(0)).walk("a", 8)
    assert abs(sum(c.stationary()) - 1.0) < 1e-9


def test_markov_progressions_parse_in_every_mode_and_are_deterministic():
    for mode in TEMPLATES:
        toks = markov_progression(mode, 8, seed=5)
        assert len(toks) == 8 and toks == markov_progression(mode, 8, seed=5)
        assert toks[0] in ("i", "I")
        for t in toks:
            parse_chord(t, "A", mode)
    assert markov_progression("phrygian", 16, 1) != markov_progression("phrygian", 16, 2)


def test_compose_with_markov_harmony():
    a = compose(EnigmaSpec(sections=TINY, harmony="markov", seed=3))
    b = compose(EnigmaSpec(sections=TINY, harmony="markov", seed=3))
    t = compose(EnigmaSpec(sections=TINY, harmony="templates", seed=3))
    assert a.tracks == b.tracks and a.sections[-1]["progression"] == "bII"
    assert a.sections[1]["progression"].split()[0] == "i"
    assert a.sections[0]["progression"] == t.sections[0]["progression"]  # intro unchanged
    try:
        EnigmaSpec(harmony="nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_vowel_harmonics_follow_the_formants():
    f0 = 220.0
    amp = {v: dict(vowel_harmonics(f0, v, 16000)) for v in VOWELS}
    assert amp["i"][1] > amp["a"][1]  # /i/ has its first formant low, /a/ high
    assert max(amp["a"].get(3, 0), amp["a"].get(4, 0)) > amp["a"].get(2, 0)  # near 730 Hz beats 440 Hz
    assert amp["i"].get(10, 0) > amp["i"].get(6, 0)  # near 2290 Hz beats 1320 Hz
    assert all(0.0 < a <= 1.0 for a in amp["o"].values())
    try:
        vowel_harmonics(220, "x", 16000)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_vowel_voice_stays_in_tune():
    sr = 16000
    for vow in "aeiou":
        x = render_events([(0, 2, 57, 0.8)], 90, sr=sr, tail=0.05, timbre={"vowel": vow})  # A3 = 220 Hz
        f0, _ = track_pitch(x, sr, 150, 400, hop=200)
        v = sorted(1200 * math.log2(f / 220.0) for f in f0 if f)
        assert len(v) > 30 and abs(v[len(v) // 2]) < 15.0, (vow, v[len(v) // 2])
