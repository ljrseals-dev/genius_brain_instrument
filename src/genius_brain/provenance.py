"""Canonical JSON + SHA-256 hash-chained ledger."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

GENESIS = "0" * 64


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass
class Ledger:
    entries: list[dict[str, Any]] = field(default_factory=list)

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        prev = self.entries[-1]["hash"] if self.entries else GENESIS
        body = {"seq": len(self.entries), **record, "prev_hash": prev}
        entry = {**body, "hash": sha256_hex(body)}
        self.entries.append(entry)
        return entry

    def verify(self) -> bool:
        prev = GENESIS
        for i, e in enumerate(self.entries):
            body = {k: v for k, v in e.items() if k != "hash"}
            if body.get("seq") != i or body.get("prev_hash") != prev:
                return False
            if sha256_hex(body) != e["hash"]:
                return False
            prev = e["hash"]
        return True
