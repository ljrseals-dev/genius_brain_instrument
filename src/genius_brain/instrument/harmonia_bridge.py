"""Gated bridge from this engine to a HarmoniaCodec-Music-style singing synthesiser.

HarmoniaCodec-Music is described (README) as conditioning synthesis on phonetic content,
F0, voicing and loudness, and as an active research scaffold with no trained competitor yet.
This module only (1) exports those conditioning streams from the engine's vocal slots and
(2) provides a readiness guard + adapter protocol. It never loads checkpoints, never imports
the codec, and falls back to the built-in synth unless every gate passes.

ASSUMPTION: field names / frame rate below are mine, not read from that repo's source."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .flow import Slot
from .safeio import sha256_file
from .studio import split_word
from .theory import midi_to_hz

FRAME_HZ = 100


def syllabify(word: str) -> list[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return []
    syl = re.findall(r"[^aeiouy]*[aeiouy]+(?:[^aeiouy]+$)?|[^aeiouy]+$", w)
    if (len(syl) > 1 and w.endswith("e") and not re.search(r"[^aeiouy]le$", w)
            and not w.endswith("ee") and re.fullmatch(r"[^aeiouy]*e", syl[-1])):
        last = syl.pop()
        syl[-1] += last
    if len(syl) > 1 and not re.search(r"[aeiouy]", syl[-1]):
        last = syl.pop()
        syl[-1] += last
    return syl


def conditioning(slots: list[Slot], lyrics: str, tempo: float, style: str) -> dict[str, object]:
    spb = 60.0 / tempo
    ordered = sorted(slots, key=lambda s: s.beat)
    end_t = max((s.beat + s.dur) * spb for s in ordered) if ordered else 0.0
    n = int(end_t * FRAME_HZ) + 1
    f0: list[float] = [0.0] * n
    voiced = [0] * n
    loud = [-80.0] * n
    for s in ordered:
        a, b = int(s.beat * spb * FRAME_HZ), int((s.beat + s.dur) * spb * FRAME_HZ)
        for i in range(a, min(b, n)):
            voiced[i] = 1
            f0[i] = midi_to_hz(s.pitch) if s.pitch else 0.0  # 0.0 = unpitched (spoken/rap)
            loud[i] = -12.0 if s.stress else -18.0
    words = [w for ln in lyrics.splitlines() if not ln.strip().startswith("[") for w in ln.split()]
    syls = [x for w in words for x in syllabify(w)]
    out: list[dict[str, object]] = []
    for i, s in enumerate(ordered):
        if i >= len(syls):
            break
        on, v, co = split_word(syls[i])
        out.append({"slot": i, "start_s": round(s.beat * spb, 4),
                    "end_s": round((s.beat + s.dur) * spb, 4),
                    "text": syls[i], "onset": on, "vowel": v, "coda": co})
    return {
        "version": 1, "frame_hz": FRAME_HZ, "tempo": tempo, "style": style,
        "frames": {"f0_hz": [round(x, 2) for x in f0], "voiced": voiced, "loudness_db": loud},
        "syllables": out, "overflow_syllables": max(0, len(syls) - len(ordered)),
        "unfilled_slots": max(0, len(ordered) - len(syls)) if syls else len(ordered),
        "notes": ["phonetic labels are estimated from spelling, not a phonemizer",
                  "loudness is a stress-based placeholder",
                  "unpitched slots (rap) have f0_hz = 0.0 with voiced = 1"],
    }


@dataclass(frozen=True)
class HarmoniaConfig:
    enabled: bool = False
    weights_path: str = ""
    expected_weights_sha256: str = ""
    benchmark_report_path: str = ""


def readiness(cfg: HarmoniaConfig) -> tuple[bool, list[str]]:
    """All gates must pass: opt-in, weights present, hash matches, named benchmark passed."""
    if not cfg.enabled:
        return False, ["disabled (no explicit opt-in)"]
    why: list[str] = []
    wp = Path(cfg.weights_path) if cfg.weights_path else None
    got = ""
    if wp is None or not wp.is_file():
        why.append("trained weights file missing")
    else:
        got = sha256_file(wp)
        if not cfg.expected_weights_sha256 or got != cfg.expected_weights_sha256:
            why.append("weights sha256 does not match configured value")
    rp = Path(cfg.benchmark_report_path) if cfg.benchmark_report_path else None
    if rp is None or not rp.is_file():
        why.append("benchmark report missing")
    else:
        try:
            rep = json.loads(rp.read_text())
        except ValueError:
            rep = {}
        if not rep.get("benchmark_id"):
            why.append("benchmark report has no benchmark_id")
        if rep.get("passed") is not True:
            why.append("benchmark did not pass")
        if got and rep.get("weights_sha256") != got:
            why.append("benchmark report is for different weights")
    return (not why), why


class HarmoniaAdapter(Protocol):
    def synthesize(self, cond: dict[str, object]) -> list[float]: ...


def render_vocal(cond: dict[str, object], cfg: HarmoniaConfig,
                 adapter: HarmoniaAdapter | None,
                 fallback: Callable[[], list[float]]) -> tuple[list[float], str]:
    """Use the adapter only when every gate passes; otherwise the built-in guide synth."""
    ok, why = readiness(cfg)
    if ok and adapter is not None:
        return adapter.synthesize(cond), "harmonia"
    reason = "; ".join(why) if why else "no adapter provided"
    return fallback(), f"fallback: {reason}"
