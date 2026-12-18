# Genius Brain Instrument

A clean-room, stdlib-only Python project in two layers:

1. **Genius Brain**: a traceable reasoning-gear router (`low` / `high` / `max`) with adaptive
   escalation, a gear-sensitivity map, secret redaction and a SHA-256 hash-chained ledger.
   The router only advises; the caller (Brain-C) keeps approval authority.
2. **Instrument**: a playable software instrument whose "thinking effort" is set by the router.
   It voices chord progressions (LOW: root-position stack, HIGH: greedy voice-leading,
   MAX: exhaustive dynamic-programming optimum), then plays them through a polyphonic
   pull-model synth (`note_on` / `note_off` / `render_block`) and exports MIDI and WAV.

```bash
make install && make test
make demo          # writes out/demo.mid, out/demo.wav, out/ledger.json
```

```python
from genius_brain.instrument import BrainedInstrument, Intent
perf = BrainedInstrument().play(Intent(key="A", mode="minor", progression="i VI III VII", tempo=84))
perf.write_midi("a.mid"); perf.write_wav("a.wav")
```

## Flow modules
`python -m genius_brain flow --style biggie|singer` (4/4 only) writes a MIDI guide track plus JSON
with syllable slots, a lyric fit report (your text is never edited) and a Suno Style/Lyrics block.
- **biggie**: laid-back rap skeleton: backbeat landings, multisyllabic runs, chained end-rhyme
  marks, bar-end breath, slight behind-the-beat push. LOW template, HIGH sampled search, MAX exhaustive.
- **singer**: melodic line with chord tones on strong beats and phrase-end rests of motion;
  LOW nearest chord tone, HIGH greedy, MAX Viterbi optimum.
These generate rhythm/pitch skeletons, not a voice, and copy no artist's lyrics or recordings.

## Studio QA
`genius_brain.instrument.studio`: autocorrelation pitch tracker (keeps unvoiced gaps), cents error,
one-to-one onset error, detrended vibrato rate/depth, consonant lead timing. The singer guide
vocal renders with vibrato; `python -m genius_brain studio-check stem.wav` analyses a
monophonic stem (polyphonic mixes will read as mostly unvoiced). Thresholds are uncalibrated and
this is not a substitute for a listening panel. See `docs/SOURCES.md`.

## Enigmatic Music engine
`python -m genius_brain enigma --seed 7 --key D --mode phrygian --tempo 72 [--vocal singer|biggie]`
composes and renders a full piece (intro, verse, bridge, outro) deterministically from a seed:
ambiguous modes with flat-II/flat-VII colour, pedal drones, euclidean pulses, a motif lead,
unresolved ending, Schroeder reverb. Each section is a routed Genius Brain task (gear, escalation,
hash-chained ledger). Outputs: `enigma.wav`, stems, multitrack `enigma.mid`, `suno.json`, and
`manifest.json` (spec, gears, ledger, SHA-256 of every file). ~35 s of audio renders in ~9 s.
Modes: phrygian, harmonic_minor, dorian, minor, locrian, lydian, mixolydian, major.
Note: `studio-check` expects a single sustained voice; on a multi-note stem its vibrato
number is meaningless.

## Safe output and Harmonia gate
Every output goes through path confinement and atomic writes; `manifest.json` lists SHA-256s;
`python -m genius_brain verify DIR` re-checks them. Vocal runs also write `conditioning.json`
for a HarmoniaCodec-Music-style synthesiser, gated by `harmonia_bridge.readiness`. See
`docs/INTEGRATION.md`.

## Stereo mixing (Motif port)
The default mixer is a Python port of Motif-Autonomous-Mixing's classical core: per-role channel
strips (high-pass + 3 proportional-Q bands), saturation with **SHA-256-verified** shaper weights
(tape/tube/diode/fuzz/fold, classical fallback on any failure), constant-power pan, stereo
reverb, BS.1770 K-weighted loudness (gated integrated + ungated figures), 4x true-peak estimate,
normalisation to `--target-lufs` under a -1 dBTP ceiling. Weights are vendored from your repo
(`instrument/motif_weights/`, MIT notice included). `--mixer simple` keeps the old mono mix;
`--quality full` uses the presets' 4x oversampling (slower). Not ported: neural advisor, kick
genre matching, automatic role recognition (roles come from a fixed map: pad=keys, bass=bass,
pulse=guitar, lead/rap=vocal).

## Secret Voice styles
`python -m genius_brain styles` lists nine vocal styles; `--vocal-style warm-ballad` runs the lead/rap
stems through a Python port of the Secret Voice strip (trim, HPF, 4-band EQ, 4-band multiband,
de-esser, tape/tube saturation, noise bed, limiter, ProDither) instead of the generic Motif vocal
strip. Six styles are parsed straight from your plugin's `Presets.cpp`; three ("Book: ...") are
interpretive sketches of the book's case studies, each listing which numbers the book states and which
are my choices. Styles carry a SHA-256 digest and a suggested loudness (book delivery table); an
explicit `--target-lufs` wins. Not ported: the formant shifter (bypassed in every preset).

## Tuned drums and the A reference
`--drums` adds a kick and an 808 (the 808 replaces the sine bass). Both are pitched: the kick's settled
body is the key's tonic (window G1..F#2), each 808 note is the current chord root (window D1..C#2), and
A4 = `--a4` Hz (default 440) is the reference for every pitched stem. The pitch sweep only adds attack.
`manifest.json -> tuning` measures the *rendered* stems (zero-crossing fundamental in a settled window)
against the target Hz, per hit, in cents, with a 10-cent tolerance; the demo measured 0.0 and 0.3 cents.
`--iron 0..1` adds Jiles-Atherton colour to the 808 (ported from the Fenwal-AJ scaffold; tested not to
move the fundamental). `--search-drums` brute-forces kick recipes on a grid (tuning must be within
5 cents, then a heuristic sub/punch/tail score) and writes `drum_recipes.json`.

## Cutting the Cat recipes and recipe search
`--cat anchor,cycle:0.3,orbit:beat:0.6,section:8:0.3,tape_pair,pingpong` applies ported recipes from
your Cutting-the-Cat repo after the stereo reverb; the first four keep the mono fold-down exactly
(measured and reported), the last two do not. `--cat auto` runs my own exhaustive grid search (80 chains
of cycle/orbit/anchor on a 6 s excerpt, scored by `koan_score` plus an anchor-level penalty) and applies
the winner; the ranking is in `recipes_found.json`. This is not the Brute Genius server or
Equation-Solver-v2 (neither was reachable from here), and `koan_score` is an unvalidated heuristic. A
`cycle` step replaces the mix's own side signal with a regenerated one.

## Frontline rock-vocal chain
`--vocal-style frontline-verse-grit | frontline-big-chorus | frontline-clean-lead | frontline-live-safe` runs
the lead/rap stems through a port of Frontline's chain (Grit tanh saturation with anti-aliasing, gentle expander,
low cut + 300 Hz cut, 6.5 kHz de-esser, compressor, body/presence/air EQ, parallel slap + 4-line plate, -1 dBFS
sample-peak limiter). Presets are parsed from the plugin source. Static parameters (no 10 ms glide); a mono stem
is treated as dual-mono so the plate is stereo. Frontline itself says it has not been listened to or tried in a DAW.

## Markov harmony, vowel lead, ROMForge voices
- `--harmony markov`: verse/bridge chords come from a Markov chain (your vendored `markov.py`) over modal
  roman numerals; the transition weights are my design. Deterministic per seed.
- `--lead-vowel a|e|i|o|u`: formant-shaped lead (vowel formants from your Hybrid-Pipeline ROM generator, applied
  as a source-filter harmonic shape). Heuristic; unverified by listening.
- `--rom file.ukre --lead-wave "Vowel A Saw" --pad-wave Triangle`: wavetable voices from a ROMForge ROM
  (defensive loader; `rom-list` shows names). Tables are 2048 samples with no mip-mapping, so very high notes can alias.

## More tracks, the ambient field and DeFormer's 12 stems
`--layers all` (or a comma list) adds: ambient, strings, piano, bells, wind, guitar, e_guitar, sitar, birds, hats,
snare, riser. Plucks use Karplus-Strong with a fractional delay (measured within 15 cents), bells are inharmonic
partials, birds are key-following chirps (tonal centres in the scale), the riser is a noise sweep.
`ambient` follows the behaviours Ambient Town documents publicly (not its code): a 24-row room where lower rows are
quieter, duller and wetter; loops of pairwise-coprime lengths that never line up; strokes that sink a few rows on each
pass and fade at the back wall; notes drawn from the current key and mode. `--group-stems` writes the stems folded
into DeFormer's 12 instrument families (drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys,
sitar, sfx, strings) as `deformer_*.wav` (the track-to-family mapping is mine). That gives you a synthetic
multitrack with exact ground truth in that taxonomy.

## Tape stage before Frontline
Frontline's own Grit is tanh saturation, and the Frontline path used to bypass the Motif vocal tape stage. Now
`--tape-stage motif` (default) runs the Motif vocal tape shaper (drive 2 dB, mix 20%, verified weights) first, then the
Frontline chain; `--tape-stage off` restores the old behaviour. Test: harmonic content relative to the fundamental rises with the stage on.

## Status (honest)
- Tested: router, escalation, ledger tamper detection, redaction, voicing optimality, MIDI header,
  synth envelopes/polyphony, escalation end to end (95 tests).
- Not done: real-time audio output, Web MIDI input, GUI, a sound that rivals a sampled instrument,
  real model providers (both are STUBs), lint/type-check runs.
- See `docs/ROADMAP.md` for the path to a full instrument and `docs/RESEARCH.md` for sources.
