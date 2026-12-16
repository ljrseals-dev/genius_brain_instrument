import json
import math
from pathlib import Path

from genius_brain.instrument import mixer as m
from genius_brain.instrument.mixer import ShaperTable, loudness, motif_mix, true_peak_db

SR = 8000


def sine(f, amp=0.5, n=SR, sr=SR, ph=0.0):
    return [amp * math.sin(2 * math.pi * f * i / sr + ph) for i in range(n)]


def rms(x):
    return math.sqrt(sum(v * v for v in x) / len(x))


def test_all_vendored_weights_verify_and_match_classical():
    for k in m.KINDS:
        t = m.shaper_table(k)
        assert t.valid, k
        err = max(abs(t.eval(x / 10) - m.classical(k, x / 10)) for x in range(-30, 31))
        assert err < 0.01, (k, err)
    assert len(m.load_role_presets()) == 9


def test_tampered_weights_are_refused_and_fall_back():
    doc = json.loads((m.WEIGHTS / "shaper_tube.json").read_text())
    doc["weights"][3] += 0.01
    assert not ShaperTable(doc).valid
    doc2 = json.loads((m.WEIGHTS / "shaper_tube.json").read_text())
    doc2["layers"][0]["activation"] = "relu"  # topology/digest change
    assert not ShaperTable(doc2).valid
    bad = json.loads((m.WEIGHTS / "role_presets_v1.json").read_text())
    bad["presets"][0]["pan"] = 0.9
    assert m.preset_digest(bad) != bad["sha256"]


def test_highpass_and_peaking_behaviour():
    hp = m.highpass(sine(25), 100, SR)
    assert rms(hp[SR // 2:]) < 0.1 * rms(sine(25)[SR // 2:])
    flat = m.highpass(sine(2000), 100, SR)
    assert abs(rms(flat[SR // 2:]) / rms(sine(2000)[SR // 2:]) - 1) < 0.01
    boosted = m.peaking(sine(1000), 1000, 6.0, 1.0, SR)
    assert 1.8 < rms(boosted[SR // 2:]) / rms(sine(1000)[SR // 2:]) < 2.2  # about +6 dB


def test_saturation_is_bounded_and_level_matched():
    x = sine(300, 0.5)
    for k in m.KINDS:
        y = m.saturate(x, SR, k, 12.0, 1.0, 0.0, oversample=2)
        assert all(math.isfinite(v) for v in y) and max(abs(v) for v in y) < 3.0
    y = m.saturate(x, SR, "tape", 12.0, 1.0, 0.0, oversample=2)
    assert abs(20 * math.log10(rms(y[500:-500]) / rms(x[500:-500]))) < 1.5
    dry = m.saturate(x, SR, "tube", 12.0, 0.0, 0.0, oversample=2)
    assert max(abs(a - b) for a, b in zip(dry, x, strict=True)) < 1e-9


def test_loudness_calibration_and_true_peak():
    sr = 48000
    amp = 10 ** (-23 / 20)
    s = sine(1000, amp, 5 * sr, sr)
    assert abs(loudness(s, s, sr)["integrated_lufs"] - (-23.0)) < 0.4
    q = sine(sr // 4, 1.0, 4000, sr, math.pi / 4)  # samples sit at +-0.707, true peak 1.0
    assert max(abs(v) for v in q) < 0.72 and true_peak_db(q) > -1.0


def test_motif_mix_pans_levels_and_reports():
    stems = {"pad": sine(220, 0.3, 2 * SR), "bass": sine(55, 0.4, 2 * SR),
             "mystery": sine(440, 0.2, 2 * SR)}
    L, R, rep = motif_mix(stems, SR, role_map={"mystery": "unknown_role"}, target_lufs=-18.0)
    assert len(L) == len(R) > 2 * SR
    assert abs(rep["loudness_after"]["integrated_lufs"] - (-18.0)) < 0.7 or rep["true_peak_limited"]
    assert rep["loudness_after"]["true_peak_db_est"] <= -0.9
    roles = {s["stem"]: s["role"] for s in rep["stems"]}
    assert roles["pad"] == "keys" and roles["mystery"] is None
    assert all(rep["shaper_tables_valid"].values())
    # keys preset pans right of centre
    pad_only = motif_mix({"pad": sine(220, 0.3, SR)}, SR)
    assert rms(pad_only[1]) > rms(pad_only[0])
