import json
import os
from pathlib import Path

from genius_brain.instrument import EnigmaSpec, SectionSpec, compose
from genius_brain.instrument.flow import Slot
from genius_brain.instrument.harmonia_bridge import (HarmoniaConfig, conditioning, readiness,
                                                     render_vocal, syllabify)
from genius_brain.instrument.safeio import (UnsafePath, atomic_write_bytes, safe_join,
                                            sha256_file, verify_manifest)
from genius_brain.instrument.flow import count_syllables

ROOT = Path("/tmp/gb_safe")


def _fresh() -> Path:
    import shutil
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True)
    return ROOT


def test_safe_join_rejects_escapes():
    r = _fresh()
    assert safe_join(r, "a/b.wav").parent.name == "a"
    for bad in ("../x", "/etc/passwd", "a/../../x", "", "a\x00b"):
        try:
            safe_join(r, bad)
        except UnsafePath:
            continue
        raise AssertionError(f"accepted {bad!r}")
    (r / "link").symlink_to("/tmp")
    try:
        safe_join(r, "link/x")
    except UnsafePath:
        return
    raise AssertionError("symlink accepted")


def test_atomic_write_never_leaves_partial_or_temp():
    r = _fresh()
    t = r / "f.bin"
    atomic_write_bytes(t, b"old")

    class Boom(bytes):
        pass

    real = os.replace

    def fail(*a, **k):
        raise OSError("disk full")

    os.replace = fail  # type: ignore[assignment]
    try:
        try:
            atomic_write_bytes(t, b"new")
        except OSError:
            pass
    finally:
        os.replace = real  # type: ignore[assignment]
    assert t.read_bytes() == b"old"
    assert not [p for p in r.iterdir() if p.name.startswith(".tmp-")]


def test_manifest_verifies_then_detects_tampering():
    r = _fresh() / "song"
    song = compose(EnigmaSpec(sections=(SectionSpec("intro", 1, 0.3), SectionSpec("outro", 1, 0.2))))
    song.write_all(r, sr=8000, stems=False)
    assert verify_manifest(r) == []
    (r / "enigma.mid").write_bytes(b"tampered")
    assert any("hash mismatch: enigma.mid" in p for p in verify_manifest(r))
    (r / "suno.json").unlink()
    assert any("missing: suno.json" in p for p in verify_manifest(r))
    m = json.loads((r / "manifest.json").read_text())
    assert m["files"]["enigma.wav"] == sha256_file(r / "enigma.wav")


def test_syllabify_matches_counter():
    for w in ["make", "table", "stay", "a", "while", "midnight", "strong", "beautiful"]:
        assert len(syllabify(w)) == count_syllables(w), w


def test_conditioning_frames_and_syllables():
    slots = [Slot(0, 0.0, 0.5, True, None, 69), Slot(0, 1.0, 0.5, False, None, 72)]
    c = conditioning(slots, "stay a while", 60.0, "singer")
    f = c["frames"]
    assert c["frame_hz"] == 100 and f["voiced"][10] == 1 and f["voiced"][70] == 0
    assert abs(f["f0_hz"][10] - 440.0) < 0.01
    assert c["syllables"][0]["text"] == "stay" and c["overflow_syllables"] == 1
    rap = conditioning([Slot(0, 0.0, 0.5, True)], "", 60.0, "biggie")
    assert rap["frames"]["f0_hz"][10] == 0.0 and rap["frames"]["voiced"][10] == 1


def test_readiness_gates_and_fallback():
    r = _fresh()
    ok, why = readiness(HarmoniaConfig())
    assert not ok and "disabled" in why[0]
    w = r / "w.bin"
    w.write_bytes(b"weights")
    h = sha256_file(w)
    rep = r / "rep.json"
    rep.write_text(json.dumps({"benchmark_id": "b1", "passed": True, "weights_sha256": h}))
    good = HarmoniaConfig(True, str(w), h, str(rep))
    assert readiness(good) == (True, [])
    assert not readiness(HarmoniaConfig(True, str(w), "0" * 64, str(rep)))[0]
    rep.write_text(json.dumps({"benchmark_id": "b1", "passed": False, "weights_sha256": h}))
    assert "benchmark did not pass" in readiness(good)[1]
    rep.write_text(json.dumps({"benchmark_id": "", "passed": True, "weights_sha256": h}))
    assert any("benchmark_id" in x for x in readiness(good)[1])

    class A:
        def synthesize(self, cond):
            return [1.0]

    rep.write_text(json.dumps({"benchmark_id": "b1", "passed": True, "weights_sha256": h}))
    assert render_vocal({}, good, A(), lambda: [0.0])[1] == "harmonia"
    out, why = render_vocal({}, HarmoniaConfig(), A(), lambda: [0.0])
    assert out == [0.0] and why.startswith("fallback")
