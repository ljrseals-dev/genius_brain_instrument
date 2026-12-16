"""Output-side safety primitives (original code, modelled on the four StackAlign primitives
the book describes: fixed path safety, atomic writes, integrity verification; allowlisted
execution is N/A because this package never spawns processes).

Static-review grade only: no runtime clearance is claimed."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from ..provenance import Ledger


class UnsafePath(ValueError):
    pass


def safe_join(root: Path, name: str) -> Path:
    """Resolve `name` under `root`; reject absolute paths, '..', NULs and symlinked parts."""
    if not name or "\x00" in name:
        raise UnsafePath("empty or NUL path")
    p = Path(name)
    if p.is_absolute() or ".." in p.parts:
        raise UnsafePath(f"path escapes root: {name!r}")
    root_r = root.resolve()
    cur = root_r
    for part in p.parts:
        cur = cur / part
        if cur.is_symlink():
            raise UnsafePath(f"symlink in path: {name!r}")
    target = (root_r / p).resolve()
    if root_r != target and root_r not in target.parents:
        raise UnsafePath(f"path escapes root: {name!r}")
    return target


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write to a temp file in the same directory, fsync, then rename into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    try:
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass  # directory fsync is best-effort (not available everywhere)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(out_dir: Path) -> list[str]:
    """Return a list of problems (empty = every listed file matches and the ledger chain holds)."""
    problems: list[str] = []
    try:
        man = json.loads(safe_join(out_dir, "manifest.json").read_text())
    except (OSError, ValueError, UnsafePath) as exc:
        return [f"manifest unreadable: {exc}"]
    for name, want in man.get("files", {}).items():
        try:
            p = safe_join(out_dir, name)
        except UnsafePath as exc:
            problems.append(f"unsafe name {name!r}: {exc}")
            continue
        if not p.is_file():
            problems.append(f"missing: {name}")
        elif sha256_file(p) != want:
            problems.append(f"hash mismatch: {name}")
    if not Ledger(list(man.get("ledger", []))).verify():
        problems.append("ledger chain broken")
    return problems
