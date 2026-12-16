import math

from genius_brain.instrument import voicechain as v
from genius_brain.instrument.mixer import motif_mix

SR = 48000


def sine(f, amp=0.3, secs=1.0, sr=SR):
    return [amp * math.sin(2 * math.pi * f * i / sr) for i in range(int(secs * sr))]


def rms(x):
    return math.sqrt(sum(a * a for a in x) / len(x))


def tail(x):
    return x[len(x) // 2:]


def db(a, b):
    return 20 * math.log10(rms(tail(a)) / rms(tail(b)))


def P(**kw):
    p = dict(v.load_catalog()["defaults"])
    p.update(kw)
    return p


def test_catalog_integrity_and_source_values():
    doc = v.load_catalog()
    assert len(doc["styles"]) == 9 and v._digest(doc) == doc["sha256"]
    bad = v.load_catalog()
    bad["styles"][0]["values"]["hpf_freq"] = 1.0
    assert v._digest(bad) != bad["sha256"]
    g = {s: v.get_style(s)["params"] for s in v.style_ids()}
    assert g["seals-windsor-signature"]["hpf_freq"] == 90 and g["seals-windsor-signature"]["eq_lm_q"] == 1.2
    assert g["rap-vocal"]["mb_b4_att"] == 1.5 and g["rap-vocal"]["mb_b3_mkup"] == 2
    assert g["vintage-tape-vocal"]["in_xfmr"] == 1 and g["broadcast-voice-over"]["eq_type"] == 1
    n = g["noise-bed-texture"]
    assert n["nb_bypass"] == 0 and n["nb_level"] == -46 and n["pd_shape"] == 3 and n["pd_bypass"] == 0
    assert g["warm-ballad"]["mb_b1_thr"] == -20 and g["warm-ballad"]["mb_b2_att"] == 12  # default carried
    try:
        v.get_style("nope")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_filters_shelves_and_crossover_flatness():
    assert db(v.run(sine(30), v.highpass(SR, 100, 0.707)), sine(30)) < -20
    assert abs(db(v.run(sine(30), v.lowshelf(SR, 100, 0.7071, 6.0)), sine(30)) - 6.0) < 0.5
    for f in (100, 1000, 5000):
        x = sine(f)
        xo = v.LR4(SR, 1000.0)
        y = [xo.allpass(s) for s in x]
        assert abs(db(y, x)) < 0.3, f


def test_multiband_flat_at_unity_and_compresses_when_loud():
    flat = P(**{f"mb_b{b}_ratio": 1.0 for b in range(1, 5)})
    for f in (150, 600, 2000, 6000):
        x = sine(f)
        assert abs(db(v.multiband(x, SR, flat), x)) < 0.6, f
    hot = P(**{f"mb_b{b}_thr": -30.0 for b in range(1, 5)}, **{f"mb_b{b}_ratio": 6.0 for b in range(1, 5)})
    x = sine(1000, 0.5)
    assert db(v.multiband(x, SR, hot), x) < -3.0


def test_deesser_targets_the_sibilance_band():
    p = P(ds_freq=7000.0, ds_thr=-30.0, ds_ratio=8.0)
    hi, lo = sine(7000, 0.3), sine(500, 0.3)
    assert db(v.deess(hi, SR, p), hi) < -3.0 and abs(db(v.deess(lo, SR, p), lo)) < 0.5


def test_saturation_linear_when_small_and_bounded_when_hot():
    x = sine(300, 0.01)
    assert abs(db(v.saturate_sv(x, SR, 0, 100.0 * 0, 100.0), x)) < 0.1  # tape: unity small-signal gain
    # tube: the 0.35 bias gives slope sech^2(0.35) = -1.04 dB (the upstream comment says unity; the maths says this)
    assert abs(db(v.saturate_sv(x, SR, 1, 0.0, 100.0), x) - 20 * math.log10(1 - math.tanh(0.35) ** 2)) < 0.1
    for mode in (0, 1):
        y = v.saturate_sv(sine(300, 0.9), SR, mode, 100.0, 100.0)
        assert all(math.isfinite(a) for a in y) and max(abs(a) for a in y) < 1.5


def test_noise_bed_level_and_determinism():
    x = [0.0] * SR
    a = v.noise_bed(x, SR, P(nb_bypass=0.0, nb_level=-30.0, nb_lo=20.0, nb_hi=20000.0))
    b = v.noise_bed(x, SR, P(nb_bypass=0.0, nb_level=-30.0, nb_lo=20.0, nb_hi=20000.0))
    assert a == b and abs(20 * math.log10(rms(tail(a))) - (-30.0)) < 3.0


def test_limiter_holds_ceiling_and_is_transparent_when_quiet():
    hot = v.limiter(sine(200, 2.0, 1.0), SR, -1.0)
    assert len(hot) == SR and max(abs(a) for a in hot[SR // 10:]) < 10 ** (-1 / 20) + 0.02
    q = sine(200, 0.1, 0.5)
    assert max(abs(a - b) for a, b in zip(v.limiter(q, SR, -1.0), q, strict=True)) < 1e-9


def test_prodither_quantises_to_the_target_grid():
    x = sine(440, 0.2, 0.3)
    q = 1.0 / 8388608.0
    for shape in (0, 1, 2, 3):
        y = v.prodither(x, SR, 1, shape, 1, True)
        assert all(abs(a / q - round(a / q)) < 1e-6 for a in y[::97])
        assert max(abs(a - b) for a, b in zip(x, y, strict=True)) < 64 * q
    assert v.prodither(x, SR, 2, 0, 1, True) == x


def test_run_style_end_to_end_and_mixer_hook():
    x = sine(220, 0.3, 1.0, 16000)
    y, rep = v.run_style(x, 16000, v.get_style("noise-bed-texture")["params"])
    assert len(y) == len(x) and all(math.isfinite(a) for a in y)
    assert {"multiband", "noise", "limiter", "prodither"} <= set(rep["modules"])
    L, R, mrep = motif_mix({"lead": x, "pad": sine(110, 0.2, 1.0, 16000)}, 16000,
                           vocal_style="rap-vocal", target_lufs=-18.0)
    lead = next(s for s in mrep["stems"] if s["stem"] == "lead")
    assert lead["chain"] == "secret-voice:rap-vocal" and mrep["vocal_style"] == "rap-vocal"
    assert len(L) == len(R)
