# Clean-room statement
- All code here was written from scratch from a behavioural description. No third-party
  source was copied or adapted. Third-party projects were read only as public documentation
  to understand architecture (see docs/RESEARCH.md).
- **Not included on purpose:** the Suno Universal Production Pack v5.0 (its terms allow
  personal, non-commercial use only and forbid redistribution) and any file derived from it.
  `Intent.style_line()` uses a short original vocabulary only.
- Cross-repo code (Brute Genius / redesigned-fiesta, StackAlign, 5-Senses) is not vendored.
  If you later import any of it, carry its copyright notice and record it here.

## Update: vendored and ported code
`instrument/motif_weights/` contains unmodified files from ljrseals-dev/Motif-Autonomous-Mixing (MIT),
and `instrument/mixer.py` is a Python port of its DSP written from reading its headers. The notice
is in `motif_weights/NOTICE.md`. Everything else remains original.

## Update: Secret Voice
`instrument/secret_voice/styles_v1.json` is generated from ljrseals-dev/secret-voice (MIT) and
`instrument/voicechain.py` is a Python port of its DSP, written from reading its source; see
`secret_voice/NOTICE.md`.
