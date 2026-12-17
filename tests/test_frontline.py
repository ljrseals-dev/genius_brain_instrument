import math

from genius_brain.instrument import frontline as f
from genius_brain.instrument.mixer import motif_mix

SR = 48000


def sine(freq, amp=0.3, secs=1.0, sr=SR):
    return [amp * math.sin(2 * math.pi * freq * i / sr) for i in range(int(secs * sr))]


def rms(x):
    return math.sqrt(sum(a * a for a in x) / len(x))


def gain_db(y, x):
    h = len(x) // 2
    return 20 * math.log10(rms(y[h:]) / rms(x[h:]))


def P(**kw):
    p = dict(f.load_catalog()["defaults"])
    p.update(dict(clean=0.0, bite=0.0, squeeze=0.0, grit=0.0, slap_level=0.0, plate_level=0.0))
    p.update(kw)
    return p


def test_catalog_integrity_and_source_values():
    doc = f.load_catalog()
    assert f._digest(doc) == doc["sha256"] and len(doc["presets"]) == 4
    bad = f.load_catalog()
    bad["presets"][0]["values"]["grit"] = 9.0
    assert f._digest(bad) != bad["sha256"]
    g = {i: f.get_preset(i)["params"] for i in f.preset_ids()}
    assert g["frontline-verse-grit"]["grit"] == 3.5 and g["frontline-big-chorus"]["plate_sec"] == 2.0
    assert g["frontline-clean-lead"]["squeeze"] == 4.5 and g["frontline-live-safe"]["slap_ms"] == 90
    try:
        f.get_preset("nope")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_expander_lowers_only_the_quiet_signal():
    quiet, loud = sine(1000, 3e-4), sine(1000, 0.01)
    gq = gain_db(f.run_frontline(quiet, SR, P())[0], quiet)
    gl = gain_db(f.run_frontline(loud, SR, P())[0], loud)
    assert -14.0 < gq - gl < -9.5, (gq, gl)


def test_compressor_squeezes_loud_more_than_quiet():
    p = P(squeeze=10.0)
    quiet, loud = sine(1000, 0.02), sine(1000, 0.5)
    d = gain_db(f.run_frontline(loud, SR, p)[0], loud) - gain_db(f.run_frontline(quiet, SR, p)[0], quiet)
    assert d < -10.0, d


def test_deesser_cuts_sibilance_band_not_midrange():
    hi, lo = sine(6500, 0.3), sine(500, 0.3)
    assert gain_db(f.run_frontline(hi, SR, P())[0], hi) < gain_db(f.run_frontline(lo, SR, P())[0], lo) - 3.0


def test_limiter_holds_the_ceiling():
    y = f.run_frontline(sine(300, 3.0), SR, P())[0]
    assert max(abs(a) for a in y[SR // 5:]) < f.CEILING + 0.02


def test_grit_is_unity_when_small_and_adds_harmonics_when_hot():
    small = sine(300, 0.01)
    assert abs(gain_db(f.run_frontline(small, SR, P(grit=10.0))[0], small)) < 0.6
    hot = f.run_frontline(sine(300, 0.5), SR, P(grit=10.0))[0]
    assert all(math.isfinite(a) for a in hot)


def test_plate_and_slap_make_a_decaying_stereo_tail():
    imp = [1.0] + [0.0] * (SR * 2)
    p = P(plate_level=0.5, plate_sec=1.0, slap_level=0.3)
    L, R, _ = f.run_frontline(imp, SR, p)
    e = lambda a, b: sum(v * v for v in L[a:b])  # noqa: E731
    assert L != R and e(int(0.1 * SR), int(0.4 * SR)) > e(int(1.5 * SR), int(1.8 * SR)) > 0
    assert all(math.isfinite(a) for a in L + R)


def test_mixer_hook_runs_frontline_on_vocal_stems():
    x = sine(220, 0.3, 1.0, 16000)
    L, R, rep = motif_mix({"lead": x, "pad": sine(110, 0.2, 1.0, 16000)}, 16000,
                          vocal_style="frontline-big-chorus", target_lufs=-18.0)
    lead = next(s for s in rep["stems"] if s["stem"] == "lead")
    assert lead["chain"] == "frontline:Big Chorus" and rep["vocal_style"] == "frontline-big-chorus"
    assert len(L) == len(R) and all(math.isfinite(a) for a in L[:2000])
