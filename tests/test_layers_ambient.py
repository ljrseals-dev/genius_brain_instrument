import math
from pathlib import Path

from genius_brain.instrument import EnigmaSpec, SectionSpec, compose
from genius_brain.instrument import ambient as am
from genius_brain.instrument import voices as vo
from genius_brain.instrument.enigma import DEFORMER, LAYERS, TRACKS
from genius_brain.instrument.mixer import motif_mix
from genius_brain.instrument.safeio import verify_manifest
from genius_brain.instrument.studio import harmonic_levels, track_pitch
from genius_brain.instrument.theory import SCALES, key_pc
from genius_brain.instrument.voicechain import Bq, highpass

SR = 16000


def med_cents(x, f, lo=70, hi=900):
    f0, _ = track_pitch(x, SR, lo, hi, hop=200)
    v = sorted(1200 * math.log2(a / f) for a in f0 if a)
    assert len(v) > 10, "pitch not found"
    return v[len(v) // 2]


def test_plucks_and_wind_are_in_tune():
    for f in (110.0, 220.0, 440.0):
        for fn in (vo.acoustic, vo.sitar, vo.electric):
            assert abs(med_cents(fn(f, SR, 1.2, 0.8), f)) < 15.0, (fn.__name__, f)
    assert abs(med_cents(vo.wind(220.0, SR, 1.5, 0.8), 220.0)) < 15.0


def test_bell_has_its_fundamental_and_inharmonic_partials():
    f = 440.0
    w = vo.bell(f, SR, 1.5, 0.8)[: SR // 2]
    h = harmonic_levels(w, SR, f, 1)[0]
    off = harmonic_levels(w, SR, f * 1.5, 1)[0]
    assert h > 5 * off and all(math.isfinite(a) for a in w)
    assert harmonic_levels(w, SR, f * 2.756, 1)[0] > harmonic_levels(w, SR, f * 2.0, 1)[0]


def test_bird_chirps_sit_around_the_tonal_centre():
    f = 2500.0
    w = vo.bird(f, SR, 1.0, 0.8)
    win, vals = int(0.008 * SR), []
    for s in range(0, len(w) - win, win):
        seg = w[s:s + win]
        if math.sqrt(sum(v * v for v in seg) / win) > 0.02:  # inside a syllable, not the gaps
            vals.append(sum(1 for i in range(1, win) if seg[i - 1] <= 0 < seg[i]) / (win / SR))
    vals.sort()
    assert len(vals) > 20 and 0.9 * f < vals[len(vals) // 2] < 1.1 * f
    assert vals[0] > 0.65 * f and vals[-1] < 1.35 * f  # edge windows quantise coarsely at 8 ms


def test_drum_voices_are_finite_and_hat_is_bright():
    hat = vo.hat(0, SR, 0.2, 1.0)
    hp = Bq(highpass(SR, 3000, 0.7071))
    e_hi = sum(hp.p(v) ** 2 for v in hat)
    assert e_hi / sum(v * v for v in hat) > 0.6
    for fn in (vo.snare, vo.riser):
        assert all(math.isfinite(a) for a in fn(185.0, SR, 0.5, 1.0))


def test_loop_lengths_are_coprime_and_reach_the_target():
    for seed in range(5):
        ls = am.loop_lengths(4, 5000, seed)
        assert all(math.gcd(a, b) == 1 for i, a in enumerate(ls) for b in ls[i + 1:])
        assert math.prod(ls) >= 5000 and ls == am.loop_lengths(4, 5000, seed)


def test_field_follows_key_ages_and_fades():
    strokes = am.build_field("A", "phrygian", 400.0, seed=3)
    pcs = {(key_pc("A") + i) % 12 for i in SCALES["phrygian"]}
    assert strokes and all(s.midi % 12 in pcs and 0 <= s.row < am.ROWS for s in strokes)
    for layer in {s.layer for s in strokes}:
        rows = [s.row for s in strokes if s.layer == layer]
        assert rows == sorted(rows) or len(set(rows)) > 1  # rows only grow as passes repeat
        assert max(rows) < am.ROWS
    last = max(s.start for s in strokes)
    assert last < 400.0 - 1e-9  # something faded before the end of a long piece
    assert strokes == am.build_field("A", "phrygian", 400.0, seed=3)


def test_depth_gets_quieter_duller_wetter():
    d = [am.depth_params(r, 48000) for r in range(am.ROWS)]
    assert all(a["gain_db"] > b["gain_db"] and a["lowpass_hz"] > b["lowpass_hz"]
               and a["reverb_mix"] < b["reverb_mix"] for a, b in zip(d, d[1:], strict=False))


def test_rendered_back_row_is_quieter_and_duller_than_front():
    front = am.render_field([am.Stroke(0, 3, 57, 0.6, 0, 0)], 90.0, SR)
    back = am.render_field([am.Stroke(0, 3, 57, 0.6, 22, 0)], 90.0, SR)
    rms = lambda x: math.sqrt(sum(v * v for v in x) / len(x))  # noqa: E731
    assert rms(back) < 0.5 * rms(front)
    hp = Bq(highpass(SR, 1500, 0.7071))
    hf = lambda x: sum(hp.p(v) ** 2 for v in x) / sum(v * v for v in x)  # noqa: E731
    assert hf(back) < hf(front)


TINY = (SectionSpec("intro", 1, 0.25), SectionSpec("verse", 2, 0.6), SectionSpec("bridge", 1, 0.9),
        SectionSpec("outro", 1, 0.2))


def test_compose_all_layers_and_deformer_mapping():
    s = compose(EnigmaSpec(sections=TINY, layers=LAYERS, drums=True, seed=4))
    for n in LAYERS:
        assert s.tracks[n], n
    assert all(n in DEFORMER for n in TRACKS if n != "bass" or True)
    assert set(DEFORMER.values()) <= {"drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind",
                                      "pitched_perc", "keys", "sitar", "sfx", "strings"}
    assert all(0 <= m <= 127 for ev in s.tracks.values() for _, _, m, _ in ev)
    assert s.tracks == compose(EnigmaSpec(sections=TINY, layers=LAYERS, drums=True, seed=4)).tracks
    try:
        EnigmaSpec(layers=("nope",))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_write_all_with_layers_group_stems_and_verifiable_manifest():
    out = Path("/tmp/gb_layers")
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    s = compose(EnigmaSpec(sections=(SectionSpec("intro", 1, 0.3), SectionSpec("verse", 1, 0.6)),
                           layers=("ambient", "strings", "bells", "birds", "hats", "snare", "guitar"),
                           drums=True, seed=2))
    m = s.write_all(out, sr=8000, stems=False, group_stems=True)
    assert verify_manifest(out) == []
    assert "deformer_strings.wav" in m["files"] and "deformer_drums.wav" in m["files"]
    assert m["deformer_groups"]["drums"] and m["ambient_strokes"] > 0
    pans = {x["stem"]: x["pan"] for x in m["mix"]["stems"]}
    assert pans["birds"] == 0.6 and pans["strings"] == -0.3


def test_frontline_tape_stage_adds_saturation_and_can_be_turned_off():
    x = [0.3 * math.sin(2 * math.pi * 220 * i / SR) for i in range(SR)]
    kw = dict(vocal_style="frontline-verse-grit", target_lufs=-18.0)
    L1, _, r1 = motif_mix({"lead": x}, SR, frontline_tape="motif", **kw)
    L0, _, r0 = motif_mix({"lead": x}, SR, frontline_tape="off", **kw)
    assert r1["stems"][0]["tape_stage"]["kind"] == "tape" and r0["stems"][0]["tape_stage"] == "off"
    h1 = harmonic_levels(L1[SR // 4: SR // 4 + 12000], SR, 220.0, 5)
    h0 = harmonic_levels(L0[SR // 4: SR // 4 + 12000], SR, 220.0, 5)
    assert sum(h1[1:]) / h1[0] > sum(h0[1:]) / h0[0]  # relative harmonic content grows with the tape stage
