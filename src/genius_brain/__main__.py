from __future__ import annotations

import argparse
import json
from pathlib import Path

from .instrument import BrainedInstrument, Intent


def main() -> int:
    ap = argparse.ArgumentParser(prog="genius_brain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write demo.mid, demo.wav and ledger.json")
    d.add_argument("--out", default="out")
    d.add_argument("--key", default="C")
    d.add_argument("--mode", default="major")
    d.add_argument("--progression", default="I vi IV V")
    d.add_argument("--tempo", type=float, default=90.0)
    f = sub.add_parser("flow", help="write a flow (biggie|singer) guide track, ledger and Suno block")
    f.add_argument("--style", choices=["biggie", "singer"], default="biggie")
    f.add_argument("--out", default="out")
    f.add_argument("--key", default="A")
    f.add_argument("--mode", default="minor")
    f.add_argument("--progression", default="i VI III VII")
    f.add_argument("--tempo", type=float, default=90.0)
    f.add_argument("--bars", type=int, default=4)
    f.add_argument("--density", type=int, default=11)
    f.add_argument("--lyrics-file", default="")
    c = sub.add_parser("studio-check", help="pitch/vibrato check of a 16-bit mono/stereo WAV")
    c.add_argument("wav")
    c.add_argument("--fmin", type=float, default=100.0)
    c.add_argument("--fmax", type=float, default=900.0)
    e = sub.add_parser("enigma", help="compose + render a full Enigmatic Music piece")
    e.add_argument("--out", default="out_enigma")
    e.add_argument("--key", default="A")
    e.add_argument("--mode", default="phrygian")
    e.add_argument("--tempo", type=float, default=72.0)
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--vocal", choices=["none", "singer", "biggie"], default="none")
    e.add_argument("--lyrics-file", default="")
    e.add_argument("--sr", type=int, default=16000)
    e.add_argument("--no-stems", action="store_true")
    e.add_argument("--mixer", choices=["motif", "simple"], default="motif")
    e.add_argument("--quality", choices=["fast", "full"], default="fast")
    e.add_argument("--target-lufs", type=float, default=None,
                   help="default: the style's suggested loudness, else -16")
    e.add_argument("--vocal-style", default=None,
                   help="Secret Voice strip for lead/rap stems; see `styles`")
    e.add_argument("--drums", action="store_true", help="tuned kick + 808 (808 replaces the sine bass)")
    e.add_argument("--a4", type=float, default=440.0, help="tuning reference, Hz (default 440)")
    e.add_argument("--iron", type=float, default=0.0, help="0..1 Jiles-Atherton colour on the 808")
    e.add_argument("--search-drums", action="store_true", help="brute-force kick recipes, use the best")
    e.add_argument("--tape-stage", choices=["motif", "off"], default="motif",
                   help="tape saturation before the Frontline chain (default: the Motif vocal tape stage)")
    e.add_argument("--harmony", choices=["templates", "markov"], default="templates")
    e.add_argument("--lead-vowel", choices=list("aeiou"), default=None,
                   help="formant-shaped singing-like lead timbre")
    e.add_argument("--layers", default="", help="comma list or 'all': ambient,strings,piano,bells,wind,guitar,"
                   "e_guitar,sitar,birds,hats,snare,riser")
    e.add_argument("--group-stems", action="store_true",
                   help="also write stems grouped into DeFormer's 12 instrument families")
    e.add_argument("--rom", default=None, help="ROMForge .ukre wavetable ROM")
    e.add_argument("--lead-wave", default=None, help="ROM waveform index or name for the lead")
    e.add_argument("--pad-wave", default=None, help="ROM waveform index or name for the pad")
    e.add_argument("--cat", default="", help="comma list: anchor,cycle:0.3,orbit:beat:0.6,... or 'auto'")
    sub.add_parser("styles", help="list the Secret Voice vocal styles")
    rl = sub.add_parser("rom-list", help="list waveforms in a ROMForge .ukre ROM")
    rl.add_argument("rom")
    v = sub.add_parser("verify", help="verify an output folder against its manifest.json")
    v.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "styles":
        from .instrument.voicechain import load_catalog
        for st in load_catalog()["styles"]:
            lu = st.get("suggested_lufs")
            print(f"{st['id']:26s} {st['name']:30s} {('%g LUFS' % lu) if lu else '-':>10s}  {st['origin']}")
        from .instrument.frontline import load_catalog as fl_catalog
        for st in fl_catalog()["presets"]:
            print(f"{st['id']:26s} {st['name']:30s} {'-':>10s}  Frontline Chain.h kPresets (rock vocal chain)")
        return 0
    if a.cmd == "rom-list":
        from .instrument.rom import load_ukre
        r = load_ukre(a.rom)
        print(f"{len(r.waves)} waveforms, {r.table_len} samples each, ref {r.sample_rate} Hz")
        for i, m in enumerate(r.meta):
            print(f"{i:4d}  {m.get('name', '?'):34s} {m.get('category', '')}")
        return 0
    if a.cmd == "verify":
        from .instrument.safeio import verify_manifest
        probs = verify_manifest(Path(a.dir))
        print("OK" if not probs else "\n".join(probs))
        return 1 if probs else 0
    if a.cmd == "enigma":
        from .instrument.drums import KICK_WINDOW, DrumRecipe, pitch_in_window, search_kick_recipes
        from .instrument.enigma import LAYERS, EnigmaSpec, compose
        from .instrument.theory import key_pc, midi_to_hz
        lyr = Path(a.lyrics_file).read_text() if a.lyrics_file else ""
        recipe, found = None, []
        if a.search_drums:
            f_t = midi_to_hz(pitch_in_window(key_pc(a.key), KICK_WINDOW), a.a4)
            found = search_kick_recipes(f_t, min(a.sr, 16000))
            recipe = DrumRecipe(**found[0]["recipe"]) if found else None
        song = compose(EnigmaSpec(a.key, a.mode, a.tempo, a.seed, vocal=a.vocal, lyrics=lyr,
                                  drums=a.drums, a4=a.a4, kick_recipe=recipe, iron=a.iron,
                                  harmony=a.harmony, lead_vowel=a.lead_vowel, rom=a.rom,
                                  lead_wave=a.lead_wave, pad_wave=a.pad_wave,
                                  layers=LAYERS if a.layers == "all" else tuple(x for x in a.layers.split(",") if x)))
        song.drum_search = found
        m = song.write_all(Path(a.out), a.sr, stems=not a.no_stems, mixer=a.mixer,
                           quality=a.quality, target_lufs=a.target_lufs, vocal_style=a.vocal_style,
                           cat=tuple(x for x in a.cat.split(",") if x), tape_stage=a.tape_stage,
                           group_stems=a.group_stems)
        print(f"{m['bars']} bars, gears={[s['gear'] for s in m['sections']]}, "
              f"ledger_ok={m['ledger_ok']}")
        for k, t in m["tuning"].items():
            print(f"tuning {k}: notes={t['notes']} max_err={t['max_abs_cents']} cents "
                  f"in_tol={t['within_tolerance']} (A4={m['tuning_reference']['a4_hz']} Hz)")
        return 0
    if a.cmd == "studio-check":
        from .instrument.studio import check_wav
        print(json.dumps(check_wav(Path(a.wav), a.fmin, a.fmax), indent=2))
        return 0
    if a.cmd == "flow":
        from .instrument import FlowSpec
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        lyr = Path(a.lyrics_file).read_text() if a.lyrics_file else ""
        fp = BrainedInstrument().play_flow(Intent(a.key, a.mode, a.progression, a.tempo),
                                           FlowSpec(a.style, a.bars, a.density, lyrics=lyr))
        fp.write_midi(out / f"flow_{a.style}.mid")
        (out / f"flow_{a.style}.json").write_text(json.dumps(
            {"gear": fp.gear.value, "score": fp.score, "fit": fp.fit, "suno": fp.suno,
             "slots": [s.__dict__ for s in fp.slots], "ledger": fp.ledger.entries}, indent=2))
        print(f"{a.style}: gear={fp.gear.value} slots={len(fp.slots)} score={fp.score:.1f}")
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    perf = BrainedInstrument().play(Intent(a.key, a.mode, a.progression, a.tempo))
    perf.write_midi(out / "demo.mid")
    perf.write_wav(out / "demo.wav")
    (out / "ledger.json").write_text(json.dumps(perf.ledger.entries, indent=2))
    print(f"gear={perf.gear.value} attempts={perf.attempts} cost={perf.cost:.1f} "
          f"ledger_ok={perf.ledger.verify()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
