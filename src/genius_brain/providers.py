"""ModelProvider interface. Both implementations are STUBs: no network, deterministic."""
from __future__ import annotations

from typing import Protocol

from .models import Gear
from .redact import redact_text


class ModelProvider(Protocol):
    name: str

    def complete(self, prompt: str, gear: Gear) -> str: ...


class StubLocalProvider:
    """STUB for a small local model (Minico-class). Replace with a real local runtime."""

    name = "stub-local"

    def complete(self, prompt: str, gear: Gear) -> str:
        return f"[{self.name}/{gear.value}] {redact_text(prompt)[:120]}"


class StubRemoteProvider:
    """STUB for a remote model (DeepSeek-class). Never opens a socket."""

    name = "stub-remote"

    def complete(self, prompt: str, gear: Gear) -> str:
        return f"[{self.name}/{gear.value}] {redact_text(prompt)[:120]}"


def provider_for(gear: Gear, local: ModelProvider, remote: ModelProvider) -> ModelProvider:
    return local if gear is Gear.LOW else remote
