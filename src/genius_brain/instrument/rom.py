"""Loader for ROMForge `.ukre` wavetable ROMs (format: ROMForge docs/FORMAT.md, MIT).

Defensive parsing: magic/version check, every offset and length bounds-checked, size cap, all samples must be
finite. Read-only: the ROM is treated as untrusted data, never executed."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 64 * 1024 * 1024
MAX_WAVES, MAX_TABLE = 4096, 65536


class RomError(ValueError):
    pass


@dataclass
class Rom:
    waves: list[list[float]]
    meta: list[dict]
    table_len: int
    sample_rate: int

    def index(self, key: str | int) -> int:
        """Waveform by index, exact name, or unique case-insensitive substring of the name."""
        if isinstance(key, int) or str(key).isdigit():
            i = int(key)
            if 0 <= i < len(self.waves):
                return i
            raise RomError(f"waveform index {i} out of range 0..{len(self.waves) - 1}")
        k = str(key).lower()
        exact = [i for i, m in enumerate(self.meta) if str(m.get("name", "")).lower() == k]
        if exact:
            return exact[0]
        part = [i for i, m in enumerate(self.meta) if k in str(m.get("name", "")).lower()]
        if len(part) == 1:
            return part[0]
        raise RomError(f"waveform {key!r}: " + ("no match" if not part else f"{len(part)} matches, be specific"))

    def table(self, key: str | int) -> list[float]:
        return self.waves[self.index(key)]


def load_ukre(path: str | Path) -> Rom:
    p = Path(path)
    if not p.is_file():
        raise RomError(f"no such ROM file: {p}")
    if p.stat().st_size > MAX_BYTES:
        raise RomError("ROM file too large")
    d = p.read_bytes()
    if len(d) < 32 or d[:4] != b"UKRE":
        raise RomError("not a .ukre file (bad magic)")
    version, n, length, sr, _flags, meta_off, data_off = struct.unpack_from("<7I", d, 4)
    if version != 1:
        raise RomError(f"unsupported .ukre version {version}")
    if not (0 < n <= MAX_WAVES and 16 <= length <= MAX_TABLE):
        raise RomError("implausible wave count or table length")
    end = data_off + n * length * 4
    if data_off < 32 or end > len(d) or meta_off < 32 or meta_off + 4 > len(d):
        raise RomError("data/metadata offsets out of bounds")
    (meta_len,) = struct.unpack_from("<I", d, meta_off)
    if meta_off + 4 + meta_len > len(d):
        raise RomError("metadata length out of bounds")
    try:
        meta = json.loads(d[meta_off + 4: meta_off + 4 + meta_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RomError(f"bad metadata JSON: {exc}") from exc
    if not isinstance(meta, list) or len(meta) != n:
        raise RomError("metadata count does not match waveform count")
    flat = struct.unpack_from(f"<{n * length}f", d, data_off)
    if not all(math.isfinite(v) for v in flat):
        raise RomError("non-finite samples in ROM")
    waves = [list(flat[i * length:(i + 1) * length]) for i in range(n)]
    return Rom(waves, [m if isinstance(m, dict) else {} for m in meta], length, sr)
