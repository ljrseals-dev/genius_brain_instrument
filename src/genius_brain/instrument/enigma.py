"""Enigmatic Music engine: seeded, section-based composer + renderer on top of Genius Brain.

Every section is a routed task: the router picks a gear, the gear sets how hard the voicing and
melody searches work, quality failures escalate, and each step lands in a hash-chained ledger.
Style: ambiguous modes, flat-II/flat-VII colour, pedal drones, euclidean pulses, unresolved
endings, reverb-soaked space. Output: multitrack MIDI, stems, mix, manifest with SHA-256s.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..models import GearDecision, TaskEnvelope
from ..orchestrator import Orchestrator, QualityError
from ..providers import ModelProvider
from ..provenance import Ledger
from .flow import FlowSpec, Slot, fit_report, rap_slots, singer_slots, slot_events
from .fx import normalize, reverb
from .drums import (BASS_WINDOW, DEFAULT_KICK, KICK_WINDOW, DrumRecipe, pitch_in_window,
                    render_drums, tuning_report)
from .harmonia_bridge import conditioning
from .harmony import markov_progression
from .midi import to_smf_multitrack
from .safeio import atomic_write_bytes, atomic_write_text, safe_join, sha256_file
from .mixer import motif_mix
from .synth import mix, render_events, wav_bytes, wav_bytes_stereo
from .theory import SCALES, key_pc, parse_chord
from .voicing import total_cost, voice_progression

Event = tuple[float, float, int, float]

TEMPLATES: dict[str, list[str]] = {
    "phrygian": ["i bII i bVII", "i bII bIII bII", "i bVII bVI bII", "i iv bII i"],
    "harmonic_minor": ["i V7 i bVI", "i iv V7 bVI", "i bII V7 i"],
    "dorian": ["i IV i bVII", "i ii IV i", "i bVII IV i"],
    "minor": ["i bVI bIII bVII", "i bII V7 i", "i iv bVI V7"],
    "locrian": ["i bII i bV", "i bV bII i"],
    "lydian": ["I II I vii", "I II iii I"],
    "mixolydian": ["I bVII IV I", "I bVII bVI bVII"],
    "major": ["I bVII IV I", "I bVI bVII I"],
}


@dataclass(frozen=True)
class SectionSpec:
    name: str
    bars: int
    density: float  # 0 sparse .. 1 full


DEFAULT_SECTIONS = (SectionSpec("intro", 2, 0.25), SectionSpec("verse", 4, 0.6),
                    SectionSpec("bridge", 2, 0.9), SectionSpec("outro", 2, 0.2))


@dataclass(frozen=True)
class EnigmaSpec:
    key: str = "A"
    mode: str = "phrygian"
    tempo: float = 72.0
    seed: int = 7
    sections: tuple[SectionSpec, ...] = DEFAULT_SECTIONS
    vocal: str = "none"  # "none" | "singer" | "biggie"
    lyrics: str = ""
    drums: bool = False  # tuned kick + 808 (the 808 replaces the sine bass track)
    a4: float = 440.0  # tuning reference for every pitched stem
    kick_recipe: DrumRecipe | None = None
    iron: float = 0.0  # 0..1 Jiles-Atherton colour on the 808
    harmony: str = "templates"  # "templates" | "markov" (vendored Markov toolkit)
    lead_vowel: str | None = None  # a/e/i/o/u: formant-shaped singing-like lead timbre
    rom: str | None = None  # path to a ROMForge .ukre wavetable ROM
    lead_wave: str | None = None  # waveform index or (partial) name in the ROM
    pad_wave: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in TEMPLATES:
            raise ValueError(f"mode must be one of {sorted(TEMPLATES)}")
        key_pc(self.key)
        if not 400.0 <= self.a4 <= 480.0:
            raise ValueError("a4 must be within 400..480 Hz")
        if (self.lead_wave or self.pad_wave) and not self.rom:
            raise ValueError("lead_wave / pad_wave need rom=<path to .ukre>")
        if self.lead_wave and self.lead_vowel:
            raise ValueError("choose either lead_wave or lead_vowel")
        if self.harmony not in ("templates", "markov"):
            raise ValueError("harmony must be 'templates' or 'markov'")
        if self.lead_vowel is not None and self.lead_vowel not in "aeiou":
            raise ValueError("lead_vowel must be one of a, e, i, o, u")
        if not 0.0 <= self.iron <= 1.0:
            raise ValueError("iron must be 0..1")
        if self.vocal not in ("none", "singer", "biggie"):
            raise ValueError("vocal must be none, singer or biggie")


TIMBRES: dict[str, dict[str, object]] = {
    "pad": dict(attack=0.5, decay=0.3, sustain=0.8, release=1.5,
                harmonics=((1, 1.0), (2, 0.25), (3, 0.08))),
    "bass": dict(attack=0.02, decay=0.2, sustain=0.9, release=0.4,
                 harmonics=((1, 1.0), (2, 0.18))),
    "pulse": dict(attack=0.004, decay=0.25, sustain=0.05, release=0.2,
                  harmonics=((1, 1.0), (2, 0.5), (3, 0.3), (5, 0.12))),
    "lead": dict(attack=0.05, decay=0.2, sustain=0.7, release=0.6,
                 harmonics=((1, 1.0), (2, 0.4), (3, 0.2))),
    "rap": dict(attack=0.003, decay=0.05, sustain=0.2, release=0.05,
                harmonics=((1, 1.0), (2, 0.6), (4, 0.3))),
}
GAIN = {"pad": 0.8, "bass": 0.9, "pulse": 0.6, "lead": 0.9, "rap": 0.7, "kick": 0.9, "808": 0.85}
CHANNEL = {"pad": 0, "bass": 1, "pulse": 2, "lead": 3, "rap": 4, "kick": 5, "808": 6}
PROGRAM = {"pad": 89, "bass": 38, "pulse": 11, "lead": 85, "rap": 54, "kick": 118, "808": 38}
TRACKS = (*TIMBRES, "kick", "808")
LEAD_VIBRATO = (5.2, 35.0, 0.3)


def euclid(k: int, n: int) -> list[int]:
    """Bjorklund: spread k onsets as evenly as possible over n steps."""
    if k <= 0:
        return [0] * n
    if k >= n:
        return [1] * n
    pattern = [[1] for _ in range(k)]
    rest = [[0] for _ in range(n - k)]
    while len(rest) > 1:
        take = min(len(pattern), len(rest))
        new = [pattern[i] + rest[i] for i in range(take)]
        leftover = pattern[take:] if len(pattern) > len(rest) else rest[take:]
        pattern, rest = new, leftover
    return [x for grp in pattern + rest for x in grp]


def _tokens(spec: EnigmaSpec, sec_index: int, sec: SectionSpec) -> list[str]:
    temps = TEMPLATES[spec.mode]
    base = temps[(spec.seed + (1 if sec.name == "bridge" else 0)) % len(temps)].split()
    toks = [base[i % len(base)] for i in range(sec.bars)]
    if sec.name == "intro":
        toks = [base[0]] * sec.bars
    if spec.harmony == "markov" and sec.name in ("verse", "bridge"):
        toks = markov_progression(spec.mode, sec.bars, spec.seed * 100 + sec_index)
    if sec.name == "outro":
        toks = [base[0]] * (sec.bars - 1) + ["bII"]  # unresolved: ends on the flat-II colour
    return toks


def _bass_midi(pc: int) -> int:
    return 36 + ((pc - 36) % 12)


@dataclass
class Song:
    spec: EnigmaSpec
    sections: list[dict[str, object]]
    tracks: dict[str, list[Event]]
    ledger: Ledger
    fit: list[dict[str, int | str]] = field(default_factory=list)
    vocal_slots: list[Slot] = field(default_factory=list)
    drum_search: list[dict[str, object]] = field(default_factory=list)

    @property
    def total_bars(self) -> int:
        return sum(s.bars for s in self.spec.sections)

    def suno_block(self) -> dict[str, str]:
        s = self.spec
        style = (f"Dark enigmatic instrumental, {s.tempo:g} BPM, {s.key} {s.mode.replace('_', ' ')}; "
                 "slow evolving pad, deep drone bass, sparse plucked pulse in an uneven pattern, "
                 "cavernous reverb, unresolved ending.")
        return {"style": style, "lyrics": s.lyrics or "[Instrumental]",
                "exclude": "drums, upbeat, bright major resolution"}

    def midi_bytes(self) -> bytes:
        names = [n for n in self.tracks if self.tracks[n]]
        return to_smf_multitrack(
            [(n, CHANNEL[n], PROGRAM[n], self.tracks[n]) for n in names], self.spec.tempo)

    def write_midi(self, path: Path) -> None:
        atomic_write_bytes(path, self.midi_bytes())

    def render_stems(self, sr: int) -> dict[str, list[float]]:
        stems: dict[str, list[float]] = {}
        rom_tables: dict[str, list[float]] = {}
        if self.spec.rom:
            from .rom import load_ukre
            rom = load_ukre(self.spec.rom)
            for trk, key in (("lead", self.spec.lead_wave), ("pad", self.spec.pad_wave)):
                if key is not None:
                    rom_tables[trk] = rom.table(key)
        for name, ev in self.tracks.items():
            if not ev:
                continue
            if name in ("kick", "808"):
                x = render_drums(ev, self.spec.tempo, sr, name, self.spec.a4,
                                 self.spec.kick_recipe or DEFAULT_KICK, self.spec.iron)
            else:
                vib = LEAD_VIBRATO if name == "lead" else None
                tim = dict(TIMBRES[name])
                if name == "lead" and self.spec.lead_vowel:
                    tim["vowel"] = self.spec.lead_vowel
                if name in rom_tables:
                    tim["table"] = rom_tables[name]
                x = render_events(ev, self.spec.tempo, sr, vibrato=vib, timbre=tim, a4=self.spec.a4)
            stems[name] = [v * GAIN[name] for v in x]
        return stems

    def render_mix(self, stems: dict[str, list[float]], sr: int) -> list[float]:
        out: list[float] = []
        for x in stems.values():
            out = mix(out, x) if out else x
        return normalize(reverb(out, sr))

    def write_all(self, out: Path, sr: int = 16000, stems: bool = True, mixer: str = "motif",
                  quality: str = "fast", target_lufs: float | None = None,
                  vocal_style: str | None = None, cat: tuple[str, ...] = ()) -> dict[str, object]:
        """Every file goes through safe_join + atomic write; manifest is written last."""
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(safe_join(out, "enigma.mid"), self.midi_bytes())
        st = self.render_stems(sr)
        mix_report: dict[str, object] = {"mixer": mixer}
        if target_lufs is None:  # an explicit value wins; else the style's suggestion; else -16
            target_lufs = -16.0
            if vocal_style and not vocal_style.startswith("frontline-"):
                from .voicechain import get_style
                target_lufs = get_style(vocal_style).get("suggested_lufs") or -16.0
        if mixer == "motif":
            left, right, rep = motif_mix(st, sr, target_lufs=target_lufs, quality=quality,
                                         vocal_style=vocal_style, cat=cat, tempo=self.spec.tempo)
            mix_report.update(rep)
            atomic_write_bytes(safe_join(out, "enigma.wav"), wav_bytes_stereo(left, right, sr))
        elif mixer == "simple":
            atomic_write_bytes(safe_join(out, "enigma.wav"),
                               wav_bytes(self.render_mix(st, sr), sr))
        else:
            raise ValueError("mixer must be 'motif' or 'simple'")
        if stems:
            for n, x in st.items():
                atomic_write_bytes(safe_join(out, f"stem_{n}.wav"), wav_bytes(normalize(x), sr))
        atomic_write_text(safe_join(out, "suno.json"), json.dumps(self.suno_block(), indent=2))
        tuning: dict[str, object] = {}
        for dn in ("kick", "808"):
            if self.tracks.get(dn) and dn in st:
                tuning[dn] = tuning_report(st[dn], self.tracks[dn], self.spec.tempo, sr,
                                           self.spec.a4, dn)
        if self.drum_search:
            atomic_write_text(safe_join(out, "drum_recipes.json"),
                              json.dumps(self.drum_search, indent=2))
        found = mix_report.get("cat", {}).get("search") if isinstance(mix_report.get("cat"), dict) else None
        if found:
            atomic_write_text(safe_join(out, "recipes_found.json"), json.dumps(found, indent=2))
        if self.vocal_slots:
            cond = conditioning(self.vocal_slots, self.spec.lyrics, self.spec.tempo,
                                self.spec.vocal)
            atomic_write_text(safe_join(out, "conditioning.json"), json.dumps(cond))
        files = sorted(p.name for p in out.iterdir()
                       if p.is_file() and p.name != "manifest.json" and not p.name.startswith(".tmp-"))
        manifest = {
            "engine": "genius-brain/enigma", "seed": self.spec.seed,
            "spec": {"key": self.spec.key, "mode": self.spec.mode, "tempo": self.spec.tempo,
                     "vocal": self.spec.vocal, "sr": sr},
            "sections": self.sections, "bars": self.total_bars,
            "files": {f: sha256_file(out / f) for f in files},
            "ledger_ok": self.ledger.verify(), "ledger": self.ledger.entries,
            "fit": self.fit, "mix": mix_report, "tuning": tuning,
            "tuning_reference": {"a4_hz": self.spec.a4, "key": self.spec.key},
        }
        atomic_write_text(safe_join(out, "manifest.json"), json.dumps(manifest, indent=2))
        return manifest


def compose(spec: EnigmaSpec, orch: Orchestrator | None = None,
            max_avg_cost: float = 8.0) -> Song:
    orch = orch or Orchestrator()
    ledger = Ledger()
    tracks: dict[str, list[Event]] = {n: [] for n in TRACKS}
    secs: list[dict[str, object]] = []
    vslots: list[Slot] = []
    start_bar = 0
    for si, sec in enumerate(spec.sections):
        toks = _tokens(spec, si, sec)
        chords = [parse_chord(t, spec.key, spec.mode) for t in toks]
        off = start_bar * 4.0
        env = TaskEnvelope(task_id=f"enigma:{spec.seed}:{si}:{sec.name}", kind="enigma_section",
                           payload={"bars": sec.bars}, complexity=min(5, 1 + sec.bars // 2))

        def handler(e: TaskEnvelope, d: GearDecision, p: ModelProvider, *, sec: SectionSpec = sec,
                    si: int = si, chords: list = chords, off: float = off,
                    sb: int = start_bar) -> dict[str, object]:
            rng = random.Random(spec.seed * 1000 + si)
            vs = voice_progression(chords, d.gear)
            avg = total_cost(vs) / len(vs)
            if avg > max_avg_cost:
                raise QualityError(f"voicing too jumpy ({avg:.1f})")
            t: dict[str, list[Event]] = {n: [] for n in TRACKS}
            vel = 0.35 + 0.25 * sec.density
            for bar, v in enumerate(vs):
                b0 = off + bar * 4.0
                t["pad"].extend((b0, 4 * 0.98, m, vel) for m in v)
                root = (_bass_midi(key_pc(spec.key)) if sec.name in ("intro", "outro")
                        else _bass_midi(chords[bar].root_pc))
                t["bass"].append((b0, 4 * 0.98, root, 0.8))
            if spec.drums:
                kick_m = pitch_in_window(key_pc(spec.key), KICK_WINDOW)
                loud = sec.density >= 0.5
                kp = euclid(2 + round(3 * sec.density), 16) if loud else [0] * 16
                if loud:
                    kp[0] = 1
                for bar, ch in enumerate(chords):
                    b0 = off + bar * 4.0
                    for step, on in enumerate(kp):
                        if on:
                            t["kick"].append((b0 + step * 0.25, 0.5, kick_m, 0.95 if step == 0 else 0.8))
                    root = pitch_in_window(ch.root_pc, BASS_WINDOW)
                    if loud:
                        t["808"].append((b0, 2.8, root, 0.95))
                        t["808"].append((b0 + 3.0, 0.9, root, 0.8))
                    else:
                        t["808"].append((b0, 3.8, pitch_in_window(key_pc(spec.key), BASS_WINDOW), 0.85))
                t["bass"] = []
            if sec.density >= 0.2:
                k = max(3, min(9, round(3 + 4 * sec.density)))
                pat = euclid(k, 16)
                rot = rng.randrange(16)
                pat = pat[rot:] + pat[:rot]
                n_hit = 0
                for bar, v in enumerate(vs):
                    up = [m + 12 for m in v]
                    for step, on in enumerate(pat):
                        if on:
                            t["pulse"].append((off + bar * 4.0 + step * 0.25, 0.22,
                                               up[n_hit % len(up)], 0.35 + 0.2 * sec.density))
                            n_hit += 1
            slots: list[Slot] = []
            if sec.name in ("verse", "bridge"):
                sl, _ = singer_slots(FlowSpec("singer", bars=sec.bars), spec.key, spec.mode,
                                     chords, d.gear)
                lead = [replace(s, bar=s.bar + sb, beat=s.beat + off) for s in sl]
                t["lead"] = slot_events(lead, "singer")
                if spec.vocal == "singer":
                    slots = lead
                elif spec.vocal == "biggie":
                    rs = rap_slots(FlowSpec("biggie", bars=sec.bars, seed=spec.seed), d.gear)
                    slots = [replace(s, bar=s.bar + sb, beat=s.beat + off) for s in rs]
                    t["rap"] = slot_events(slots, "biggie")
            p.complete(f"{sec.name} {spec.key} {spec.mode}", d.gear)
            return {"tracks": t, "slots": slots, "cost": avg}

        out = orch.run(env, handler, ledger)
        res = out.result
        for n, ev in res["tracks"].items():  # type: ignore[union-attr]
            tracks[n].extend(ev)
        vslots.extend(res["slots"])  # type: ignore[arg-type]
        secs.append({"name": sec.name, "start_bar": start_bar, "bars": sec.bars,
                     "progression": " ".join(toks), "gear": out.decision.gear.value,
                     "attempts": out.decision.attempt + 1,
                     "avg_voicing_cost": round(float(res["cost"]), 2)})  # type: ignore[arg-type]
        start_bar += sec.bars
    fit = fit_report(spec.lyrics, vslots) if spec.lyrics and vslots else []
    return Song(spec, secs, tracks, ledger, fit, vslots)


__all__ = ["DEFAULT_SECTIONS", "EnigmaSpec", "SCALES", "SectionSpec", "Song", "compose", "euclid"]
