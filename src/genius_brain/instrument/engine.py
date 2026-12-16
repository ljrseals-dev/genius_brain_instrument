"""BrainedInstrument: musical intent -> gear-routed voicing search -> notes/MIDI/audio."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..models import Gear, GearDecision, TaskEnvelope
from ..orchestrator import Orchestrator, QualityError
from ..providers import ModelProvider
from ..provenance import Ledger
from .flow import (FlowSpec, Slot, fit_report, rap_slots, singer_slots, slot_events,
                   suno_block)
from .midi import write_midi
from .studio import consonant_leads
from .synth import mix, render_events, write_wav
from .theory import Chord, parse_progression
from .voicing import Voicing, total_cost, voice_progression

Event = tuple[float, float, int, float]
MOOD = {"major": "warm, open", "minor": "dark, mellow"}


@dataclass(frozen=True)
class Intent:
    key: str = "C"
    mode: str = "major"
    progression: str = "I vi IV V"
    tempo: float = 90.0
    beats_per_bar: int = 4
    risk: int = 0

    def style_line(self) -> str:
        """Short plain-text description, usable as a text-to-music style prompt."""
        return (f"{self.key} {self.mode} instrumental, {self.tempo:g} BPM, "
                f"{MOOD.get(self.mode, 'neutral')} keys with a simple bass line")


@dataclass
class Performance:
    intent: Intent
    gear: Gear
    attempts: int
    chords: list[Chord]
    voicings: list[Voicing]
    cost: float
    events: list[Event]
    note: str
    ledger: Ledger = field(repr=False, default_factory=Ledger)

    def write_midi(self, path: Path) -> None:
        write_midi(path, self.events, self.intent.tempo)

    def write_wav(self, path: Path, sr: int = 22050) -> None:
        write_wav(path, render_events(self.events, self.intent.tempo, sr), sr)


def comp_events(voicings: list[Voicing], bpb: int) -> list[Event]:
    ev: list[Event] = []
    for bar, v in enumerate(voicings):
        t0 = float(bar * bpb)
        hits = (0.0, bpb / 2.0) if bpb >= 4 else (0.0,)
        for h in hits:
            dur = (bpb / 2.0 if len(hits) == 2 else float(bpb)) * 0.95
            ev.extend((t0 + h, dur, m, 0.7) for m in v)
        root = v[0]
        while root > 52:
            root -= 12
        ev.append((t0, bpb * 0.95, root, 0.85))
    return ev


class BrainedInstrument:
    def __init__(self, orchestrator: Orchestrator | None = None,
                 max_avg_transition_cost: float = 6.0) -> None:
        self.orch = orchestrator or Orchestrator()
        self.max_avg = max_avg_transition_cost

    def play(self, intent: Intent) -> Performance:
        chords = parse_progression(intent.progression, intent.key, intent.mode)
        env = TaskEnvelope(
            task_id=f"play:{intent.key}:{intent.mode}:{intent.progression}",
            kind="voicing",
            payload={"n": len(chords)},
            complexity=min(5, 1 + len(chords) // 2),
            risk=intent.risk,
        )

        def handler(e: TaskEnvelope, d: GearDecision, p: ModelProvider) -> Performance:
            vs = voice_progression(chords, d.gear)
            c = total_cost(vs)
            if d.gear is Gear.LOW and c / len(vs) > self.max_avg:
                raise QualityError(f"voice-leading too jumpy ({c / len(vs):.1f}/chord)")
            note = p.complete(intent.style_line(), d.gear)
            return Performance(intent, d.gear, d.attempt + 1, chords, vs, c,
                               comp_events(vs, intent.beats_per_bar), note)

        out = self.orch.run(env, handler)
        out.result.ledger = out.ledger
        return out.result


@dataclass
class FlowPerformance:
    intent: Intent
    spec: FlowSpec
    gear: Gear
    attempts: int
    slots: list[Slot]
    score: float  # rap: higher is better; singer: melody cost, lower is better
    events: list[Event]
    fit: list[dict[str, int | str]]
    suno: dict[str, str]
    note: str
    ledger: Ledger = field(repr=False, default_factory=Ledger)
    backing: list[Event] = field(repr=False, default_factory=list)
    vocal: list[Event] = field(repr=False, default_factory=list)
    leads: list[list[dict[str, str | float]]] = field(repr=False, default_factory=list)

    def write_midi(self, path: Path) -> None:
        write_midi(path, self.events, self.intent.tempo)

    def write_vocal_wav(self, path: Path, sr: int = 16000) -> None:
        """Monophonic guide-vocal stem only (what `studio-check` can analyse)."""
        vib = (5.5, 45.0, 0.25) if self.spec.style == "singer" else None
        write_wav(path, render_events(self.vocal, self.intent.tempo, sr, vibrato=vib), sr)

    def write_wav(self, path: Path, sr: int = 22050) -> None:
        """Backing plain, guide vocal with vibrato (singer style only)."""
        vib = (5.5, 45.0, 0.25) if self.spec.style == "singer" else None
        back = render_events(self.backing, self.intent.tempo, sr)
        voc = render_events(self.vocal, self.intent.tempo, sr, vibrato=vib)
        write_wav(path, mix(back, voc), sr)


def _play_flow(self: BrainedInstrument, intent: Intent, spec: FlowSpec,
               min_rap_score: float | None = None,
               max_singer_cost: float | None = None) -> FlowPerformance:
    if intent.beats_per_bar != 4:
        raise ValueError("flow generators support 4/4 only")
    if spec.style not in ("biggie", "singer"):
        raise ValueError("style must be 'biggie' or 'singer'")
    from .flow import rap_score  # local import keeps module top light

    chords = parse_progression(intent.progression, intent.key, intent.mode)
    env = TaskEnvelope(
        task_id=f"flow:{spec.style}:{intent.key}:{intent.progression}:{spec.bars}:{spec.seed}",
        kind="flow", payload={"bars": spec.bars},
        complexity=min(5, 1 + spec.bars // 2 + (1 if spec.lyrics else 0)), risk=intent.risk)

    def handler(e: TaskEnvelope, d: GearDecision, p: ModelProvider) -> FlowPerformance:
        if spec.style == "biggie":
            slots = rap_slots(spec, d.gear)
            per_bar = [tuple(round((s.beat - s.bar * 4) / 0.25) for s in slots if s.bar == b)
                       for b in range(spec.bars)]
            score = rap_score(per_bar[0]) if per_bar and per_bar[0] else 0.0
            if d.gear is Gear.LOW and min_rap_score is not None and score < min_rap_score:
                raise QualityError(f"rap flow score {score:.1f} < {min_rap_score}")
        else:
            slots, score = singer_slots(spec, intent.key, intent.mode, chords, d.gear)
            if d.gear is Gear.LOW and max_singer_cost is not None and score > max_singer_cost:
                raise QualityError(f"melody cost {score:.1f} > {max_singer_cost}")
        vs = voice_progression(chords, d.gear)
        backing = comp_events(vs, 4)
        vocal = slot_events(slots, spec.style)
        lines = [ln for ln in spec.lyrics.splitlines() if ln.strip() and not ln.startswith("[")]
        return FlowPerformance(intent, spec, d.gear, d.attempt + 1, slots, score,
                               backing + vocal,
                               fit_report(spec.lyrics, slots) if spec.lyrics else [],
                               suno_block(spec.style, intent.tempo, spec.lyrics),
                               p.complete(intent.style_line(), d.gear),
                               backing=backing, vocal=vocal,
                               leads=[consonant_leads(ln) for ln in lines])

    out = self.orch.run(env, handler)
    out.result.ledger = out.ledger
    return out.result


BrainedInstrument.play_flow = _play_flow  # type: ignore[attr-defined]
