"""Standard MIDI File (type 0) writer."""
from __future__ import annotations

import struct
from pathlib import Path

PPQ = 480


def vlq(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative delta")
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def to_smf(events: list[tuple[float, float, int, float]], tempo: float) -> bytes:
    raw: list[tuple[int, int, bytes]] = []  # (tick, order, message)
    for start, dur, midi, vel in events:
        v = max(1, min(127, round(vel * 127)))
        raw.append((round(start * PPQ), 1, bytes([0x90, midi, v])))
        raw.append((round((start + dur) * PPQ), 0, bytes([0x80, midi, 0])))
    raw.sort()
    us = round(60_000_000 / tempo)
    track = b"\x00\xff\x51\x03" + us.to_bytes(3, "big")
    last = 0
    for tick, _, msg in raw:
        track += vlq(tick - last) + msg
        last = tick
    track += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, PPQ) + b"MTrk" + struct.pack(">I", len(track)) + track


def write_midi(path: Path, events: list[tuple[float, float, int, float]], tempo: float) -> None:
    path.write_bytes(to_smf(events, tempo))


def to_smf_multitrack(tracks: list[tuple[str, int, int, list[tuple[float, float, int, float]]]],
                      tempo: float) -> bytes:
    """tracks: (name, channel, gm_program, events). Format 1: tempo track + one track each."""
    def meta_name(name: str) -> bytes:
        b = name.encode("ascii", "replace")
        return b"\x00\xff\x03" + vlq(len(b)) + b

    us = round(60_000_000 / tempo)
    chunks = [meta_name("tempo") + b"\x00\xff\x51\x03" + us.to_bytes(3, "big")
              + b"\x00\xff\x2f\x00"]
    for name, ch, prog, events in tracks:
        raw: list[tuple[int, int, bytes]] = []
        for start, dur, midi, vel in events:
            v = max(1, min(127, round(vel * 127)))
            raw.append((round(start * PPQ), 1, bytes([0x90 | ch, midi, v])))
            raw.append((round((start + dur) * PPQ), 0, bytes([0x80 | ch, midi, 0])))
        raw.sort()
        body = meta_name(name) + b"\x00" + bytes([0xC0 | ch, prog])
        last = 0
        for tick, _, msg in raw:
            body += vlq(tick - last) + msg
            last = tick
        chunks.append(body + b"\x00\xff\x2f\x00")
    out = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), PPQ)
    for c in chunks:
        out += b"MTrk" + struct.pack(">I", len(c)) + c
    return out
