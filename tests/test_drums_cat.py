import math

from genius_brain.instrument import EnigmaSpec, SectionSpec, compose
from genius_brain.instrument import cat_recipes as c
from genius_brain.instrument import drums as d
from genius_brain.instrument.recipe_search import apply_chain, search_recipes
from genius_brain.instrument.theory import key_pc, midi_to_hz

SR = 16000


def test_a4_reference_and_pitch_windows():
    assert midi_to_hz(69) == 440.0 and abs(midi_to_hz(69, 432.0) - 432.0) < 1e-9
    assert abs(midi_to_hz(33) - 55.0) < 1e-9  # A1
    for pc in range(12):
        k, b = d.pitch_in_window(pc, d.KICK_WINDOW), d.pitch_in_window(pc, d.BASS_WINDOW)
        assert k % 12 == pc and 31 <= k <= 42 and b % 12 == pc and 26 <= b <= 37
    assert d.note_name(d.pitch_in_window(key_pc("A"), d.KICK_WINDOW)) == "A1"


def test_kick_and_808_are_tuned_for_every_key():
    for pc in range(12):
        for a4 in (440.0, 432.0):
            kt = midi_to_hz(d.pitch_in_window(pc, d.KICK_WINDOW), a4)
            bt = midi_to_hz(d.pitch_in_window(pc, d.BASS_WINDOW), a4)
            fk = d.fundamental_hz(d.kick_wave(kt, SR), SR, 0.13, 0.23)
            fb = d.fundamental_hz(d.bass808_wave(bt, SR, 1.0), SR, 0.15, 0.35)
            assert abs(d.cents(fk, kt)) < 3.0 and abs(d.cents(fb, bt)) < 3.0, (pc, a4)


def test_iron_colour_is_bounded_and_keeps_the_fundamental():
    w = d.bass808_wave(55.0, SR, 1.0, iron=0.7)
    assert all(math.isfinite(v) for v in w) and max(abs(v) for v in w) <= 1.0
    assert abs(d.cents(d.fundamental_hz(w, SR, 0.15, 0.35), 55.0)) < 8.0


def test_kick_recipe_search_returns_only_tuned_recipes():
    res = d.search_kick_recipes(55.0, SR)
    assert res and all(r["tuning_error_cents"] <= 5.0 for r in res)
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)


TINY = (SectionSpec("intro", 1, 0.25), SectionSpec("verse", 2, 0.6), SectionSpec("outro", 1, 0.2))


def test_song_drums_follow_key_and_chords_and_measure_in_tolerance():
    s = compose(EnigmaSpec(key="A", mode="phrygian", sections=TINY, drums=True, seed=2))
    assert s.tracks["kick"] and s.tracks["808"] and not s.tracks["bass"]
    assert {m for _, _, m, _ in s.tracks["kick"]} == {33}  # A1
    stems = s.render_stems(SR)
    for name in ("kick", "808"):
        rep = d.tuning_report(stems[name], s.tracks[name], s.spec.tempo, SR, s.spec.a4, name)
        assert rep["measured"] >= 1 and rep["within_tolerance"], rep
    off = compose(EnigmaSpec(sections=TINY, seed=2))
    assert not off.tracks["kick"] and off.tracks["bass"]


def test_fold_down_preserved_by_ported_recipes():
    n = SR * 2
    m = [0.3 * math.sin(2 * math.pi * 220 * i / SR) for i in range(n)]
    dd = [0.1 * math.sin(2 * math.pi * 1500 * i / SR) + 0.1 * math.sin(2 * math.pi * 55 * i / SR)
          for i in range(n)]
    L, R = c.lr(m, dd)
    for spec in ("anchor", "cycle:0.3", "cycle:0.3:noise", "orbit:beat:0.6", "section:1:0.3"):
        l, r = c.apply_recipe(L, R, SR, spec, 90.0)
        assert c.fold_down_error(L, R, l, r) < 1e-9, spec
    l, r = c.apply_recipe(L, R, SR, "tape_pair")
    assert c.fold_down_error(L, R, l, r) > 1e-4 and not c.PRESERVES_FOLD_DOWN["tape_pair"]
    la, ra = c.apply_recipe(L, R, SR, "anchor:120")
    ma, da = c.ms(la, ra)
    assert c.anchor_level(ma, da, SR) > c.anchor_level(m, dd, SR)


def test_recipe_search_ranks_and_preserves_fold_down():
    n = SR * 4
    m = [0.3 * math.sin(2 * math.pi * 220 * i / SR) + 0.3 * math.sin(2 * math.pi * 55 * i / SR)
         for i in range(n)]
    dd = [0.15 * math.sin(2 * math.pi * 55 * i / SR) + 0.1 * math.sin(2 * math.pi * 1500 * i / SR)
          for i in range(n)]
    L, R = c.lr(m, dd)
    res = search_recipes(L, R, SR, seconds=2.0)
    assert res["evaluated"] == 80 and res["fold_down_preserved"]
    assert res["top"][0]["score"] >= res["baseline"]["score"]
    l, r = apply_chain(L, R, SR, res["top"][0]["chain"])
    assert c.fold_down_error(L, R, l, r) < 1e-9
