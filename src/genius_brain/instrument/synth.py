"""Pull-model polyphonic additive synth (stdlib only). Real-time-shaped API:
note_on / note_off / render_block, plus an offline event renderer."""
from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path

from .theory import midi_to_hz

HARMONICS = ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10))
TWO_PI = 2.0 * math.pi


VOWELS: dict[str, tuple[tuple[float, float], ...]] = {
    # (centre Hz, bandwidth Hz), from the Hybrid-Pipeline Universal_rom.py VOWEL_PRESETS
    "a": ((730, 100), (1090, 120), (2440, 150)),
    "e": ((530, 90), (1840, 130), (2480, 160)),
    "i": ((270, 80), (2290, 150), (3010, 200)),
    "o": ((460, 100), (1020, 120), (2520, 160)),
    "u": ((300, 80), (870, 120), (2240, 180)),
}


def vowel_harmonics(f0: float, vowel: str, sr: float, max_h: int = 18) -> tuple[tuple[int, float], ...]:
    """Source-filter approximation: a 1/k sawtooth source shaped by the vowel's resonances (unit-peak
    2nd-order magnitude per formant, summed as in the ROM's parallel filters). Heuristic, unverified by listening."""
    if vowel not in VOWELS:
        raise ValueError(f"vowel must be one of {sorted(VOWELS)}")
    out = []
    for k in range(1, max_h + 1):
        f = k * f0
        if f > 0.45 * sr:
            break
        h = 0.0
        for fc, bw in VOWELS[vowel]:
            q = fc / bw
            h += 1.0 / math.sqrt(1.0 + (q * (f / fc - fc / f)) ** 2)
        out.append((k, (1.0 / k) * (0.12 + h)))
    peak = max((a for _, a in out), default=1.0)
    return tuple((k, a / peak) for k, a in out if a / peak > 0.01)


@dataclass
class _Voice:
    midi: int
    vel: float
    inc: float
    sr: int
    attack: float
    decay: float
    sustain: float
    release: float
    phase: float = 0.0
    level: float = 0.0
    stage: str = "attack"
    vib_rate: float = 0.0
    vib_depth: float = 0.0  # cents
    vib_delay: float = 0.25
    t: float = 0.0
    harmonics: tuple[tuple[int, float], ...] = HARMONICS
    table: list[float] | None = None

    def next(self) -> float:
        if self.stage == "attack":
            self.level += 1.0 / max(1.0, self.attack * self.sr)
            if self.level >= 1.0:
                self.level, self.stage = 1.0, "decay"
        elif self.stage == "decay":
            self.level -= (1.0 - self.sustain) / max(1.0, self.decay * self.sr)
            if self.level <= self.sustain:
                self.level, self.stage = self.sustain, "sustain"
        elif self.stage == "release":
            self.level *= math.exp(-6.9 / max(1.0, self.release * self.sr))
        tb = self.table
        if tb is not None:
            pos = self.phase * (len(tb) / TWO_PI)
            i0 = int(pos) % len(tb)
            fr = pos - int(pos)
            s = 1.5 * (tb[i0] + fr * (tb[(i0 + 1) % len(tb)] - tb[i0]))
        else:
            s = sum(a * math.sin(h * self.phase) for h, a in self.harmonics)
        inc = self.inc
        if self.vib_depth > 0.0 and self.t >= self.vib_delay:
            tv = self.t - self.vib_delay
            ramp = min(1.0, tv / 0.3)
            cents = self.vib_depth * ramp * math.sin(2 * math.pi * self.vib_rate * tv)
            inc = self.inc * 2.0 ** (cents / 1200.0)
        self.t += 1.0 / self.sr
        self.phase = (self.phase + inc) % (2 * math.pi)
        return s * self.level * self.vel * 0.18

    @property
    def done(self) -> bool:
        return self.stage == "release" and self.level < 1e-4


@dataclass
class Synth:
    sr: int = 22050
    attack: float = 0.01
    decay: float = 0.12
    sustain: float = 0.6
    release: float = 0.25
    max_voices: int = 16
    vib_rate: float = 0.0
    vib_depth: float = 0.0
    vib_delay: float = 0.25
    harmonics: tuple[tuple[int, float], ...] = HARMONICS
    a4: float = 440.0
    vowel: str | None = None
    table: list[float] | None = None
    _voices: dict[int, _Voice] = field(default_factory=dict)
    _dying: list[_Voice] = field(default_factory=list)

    def note_on(self, midi: int, vel: float = 0.8) -> None:
        if not 0 <= midi <= 127:
            raise ValueError("midi note out of range")
        self.note_off(midi)
        if len(self._voices) >= self.max_voices:
            self.note_off(next(iter(self._voices)))
        hz = midi_to_hz(midi, self.a4)
        harm = vowel_harmonics(hz, self.vowel, self.sr) if self.vowel else self.harmonics
        inc = 2 * math.pi * hz / self.sr
        self._voices[midi] = _Voice(midi, max(0.0, min(1.0, vel)), inc, self.sr,
                                    self.attack, self.decay, self.sustain, self.release,
                                    vib_rate=self.vib_rate, vib_depth=self.vib_depth,
                                    vib_delay=self.vib_delay, harmonics=harm, table=self.table)

    def note_off(self, midi: int) -> None:
        v = self._voices.pop(midi, None)
        if v is not None:
            v.stage = "release"
            self._dying.append(v)

    def all_notes_off(self) -> None:
        for m in list(self._voices):
            self.note_off(m)

    @property
    def active_voices(self) -> int:
        return len(self._voices) + len(self._dying)

    def render_block(self, frames: int) -> list[float]:
        out = [0.0] * frames
        live = list(self._voices.values()) + self._dying
        for v in live:
            for i in range(frames):
                out[i] += v.next()
        self._dying = [v for v in self._dying if not v.done]
        return [math.tanh(x) for x in out]


def render_events(events: list[tuple[float, float, int, float]], tempo: float,
                  sr: int = 22050, tail: float = 0.6,
                  vibrato: tuple[float, float, float] | None = None,
                  timbre: dict[str, object] | None = None, a4: float = 440.0) -> list[float]:
    """events: (start_beat, dur_beats, midi, velocity)."""
    spb = 60.0 / tempo
    tl: list[tuple[int, int, int, float]] = []  # (sample, order, midi, vel) vel<0 => off
    for start, dur, midi, vel in events:
        tl.append((round(start * spb * sr), 1, midi, vel))
        tl.append((round((start + dur) * spb * sr), 0, midi, -1.0))
    tl.sort()
    synth = Synth(sr=sr, a4=a4)
    for k, v in (timbre or {}).items():
        if k in ("attack", "decay", "sustain", "release", "harmonics", "vowel", "table"):
            setattr(synth, k, v)
    if vibrato is not None:
        synth.vib_rate, synth.vib_depth, synth.vib_delay = vibrato
    out: list[float] = []
    pos = 0
    for sample, _, midi, vel in tl:
        if sample > pos:
            out.extend(synth.render_block(sample - pos))
            pos = sample
        if vel < 0:
            synth.note_off(midi)
        else:
            synth.note_on(midi, vel)
    out.extend(synth.render_block(int(tail * sr)))
    return out


def wav_bytes(samples: list[float], sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767))
                               for s in samples))
    return buf.getvalue()


def wav_bytes_stereo(left: list[float], right: list[float], sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        def c(v: float) -> int:
            return int(max(-1.0, min(1.0, v)) * 32767)
        w.writeframes(b"".join(struct.pack("<hh", c(a), c(b)) for a, b in zip(left, right, strict=True)))
    return buf.getvalue()


def write_wav(path: Path, samples: list[float], sr: int) -> None:
    path.write_bytes(wav_bytes(samples, sr))


def mix(a: list[float], b: list[float]) -> list[float]:
    n = max(len(a), len(b))
    a = a + [0.0] * (n - len(a))
    b = b + [0.0] * (n - len(b))
    return [math.tanh(x + y) for x, y in zip(a, b, strict=True)]
