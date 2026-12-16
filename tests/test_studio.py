from genius_brain.instrument.studio import (consonant_leads, cents, mean_abs_cents_error,
                                            onset_error_ms, split_word, track_pitch,
                                            vibrato_stats)
from genius_brain.instrument.synth import render_events

SR = 16000


def test_tracker_is_accurate_on_a_steady_note():
    x = render_events([(0, 2, 69, 0.8)], 90, sr=SR, tail=0.05)
    f0, _ = track_pitch(x, SR, 300, 700, hop=200)
    v = [cents(f, 440.0) for f in f0 if f]
    assert len(v) > 50 and abs(sum(v) / len(v)) < 5.0


def test_vibrato_measured_near_target_and_absent_when_off():
    x = render_events([(0, 3, 69, 0.8)], 90, sr=SR, tail=0.05, vibrato=(5.5, 50.0, 0.2))
    f0, h = track_pitch(x, SR, 300, 700, hop=200)
    rate, depth = vibrato_stats(f0, h)
    assert 4.5 <= rate <= 6.5 and 35 <= depth <= 65
    y = render_events([(0, 2, 69, 0.8)], 90, sr=SR, tail=0.05)
    f1, h1 = track_pitch(y, SR, 300, 700, hop=200)
    rate1, depth1 = vibrato_stats(f1, h1)
    assert rate1 == 0.0 and depth1 < 2.0


def test_vibrato_needs_one_second_and_gaps_are_not_bridged():
    assert vibrato_stats([440.0] * 50, 0.01) is None
    gappy = [440.0] * 60 + [None] + [440.0] * 60
    assert vibrato_stats(gappy, 0.01) is None  # longest run is only 0.6 s


def test_cents_and_onset_metrics():
    assert mean_abs_cents_error([440.0, None], [440.0, 880.0]) == 0.0
    assert abs(mean_abs_cents_error([466.16], [440.0]) - 100.0) < 0.1
    assert mean_abs_cents_error([440.0], [440.0, 440.0]) is None
    assert abs(onset_error_ms([1.0, 2.0], [1.01, 2.03]) - 20.0) < 1e-6
    assert onset_error_ms([], [1.0]) is None


def test_consonant_leads():
    assert split_word("strong") == ("str", "o", "ng")
    leads = consonant_leads("the sky is blue")
    assert leads[1]["class"] == "fricative" and leads[1]["lead_s"] > 0
    assert consonant_leads("on")[0]["lead_s"] == 0.0
