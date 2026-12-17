import json
import math
import struct
from pathlib import Path

from genius_brain.instrument import EnigmaSpec, SectionSpec, compose
from genius_brain.instrument.rom import RomError, load_ukre
from genius_brain.instrument.studio import track_pitch
from genius_brain.instrument.synth import render_events

L = 256


def make_rom(path: Path, n: int = 3, bad_meta: bool = False, nan: bool = False) -> Path:
    waves = [[math.sin(2 * math.pi * (i + 1) * k / L) / (1 + 0.0 * i) for k in range(L)] for i in range(n)]
    if nan:
        waves[0][5] = float("nan")
    names = ["sine", "octave_blend", "third"][:n]
    meta = json.dumps([{"name": nm, "category": "test"} for nm in names][: n - 1 if bad_meta else n]).encode()
    data = b"".join(struct.pack(f"<{L}f", *w) for w in waves)
    data_off = 32
    meta_off = data_off + len(data)
    hdr = b"UKRE" + struct.pack("<7I", 1, n, L, 44100, 0, meta_off, data_off)
    path.write_bytes(hdr + data + struct.pack("<I", len(meta)) + meta)
    return path


def test_loader_reads_and_resolves_names():
    r = load_ukre(make_rom(Path("/tmp/gb_rom_ok.ukre")))
    assert len(r.waves) == 3 and r.table_len == L and r.index("sine") == 0
    assert r.index("octave") == 1 and r.index(2) == 2 and r.index("2") == 2
    for bad in ("nope", 9):
        try:
            r.index(bad)
        except RomError:
            continue
        raise AssertionError(bad)


def test_loader_rejects_malformed_roms():
    p = Path("/tmp/gb_rom_bad.ukre")
    for maker in (lambda: p.write_bytes(b"NOPE" + b"\0" * 60),
                  lambda: make_rom(p, bad_meta=True), lambda: make_rom(p, nan=True),
                  lambda: p.write_bytes(make_rom(Path("/tmp/gb_rom_t.ukre")).read_bytes()[:100])):
        maker()
        try:
            load_ukre(p)
        except RomError:
            continue
        raise AssertionError("accepted a malformed ROM")
    try:
        load_ukre("/tmp/definitely_missing.ukre")
    except RomError:
        return
    raise AssertionError("expected RomError")


def test_wavetable_voice_is_in_tune():
    sr = 16000
    r = load_ukre(make_rom(Path("/tmp/gb_rom_ok.ukre")))
    x = render_events([(0, 2, 57, 0.8)], 90, sr=sr, tail=0.05, timbre={"table": r.table("sine")})
    f0, _ = track_pitch(x, sr, 150, 400, hop=200)
    v = sorted(1200 * math.log2(f / 220.0) for f in f0 if f)
    assert len(v) > 30 and abs(v[len(v) // 2]) < 10.0


def test_enigma_uses_rom_waves_and_validates_options():
    p = make_rom(Path("/tmp/gb_rom_ok.ukre"))
    tiny = (SectionSpec("intro", 1, 0.25), SectionSpec("verse", 2, 0.6))
    s = compose(EnigmaSpec(sections=tiny, rom=str(p), lead_wave="octave", pad_wave="0"))
    st = s.render_stems(8000)
    assert st["lead"] and st["pad"] and all(math.isfinite(a) for a in st["lead"][:2000])
    for kw in (dict(lead_wave="sine"), dict(rom=str(p), lead_wave="sine", lead_vowel="a")):
        try:
            EnigmaSpec(**kw)
        except ValueError:
            continue
        raise AssertionError(kw)
