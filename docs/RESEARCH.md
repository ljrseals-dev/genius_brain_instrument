# Research notes (searched 2026-12-14; paraphrased)
Architecture patterns found for software instruments:
- Browser polyphonic synths commonly combine Web Audio, Web MIDI (Chromium-only hardware input),
  a looper and AudioWorklet; one open project even hosts WASM plug-in bundles in a worklet.
  https://github.com/Shubin123/midi
- Three-thread split: main thread conductor, Web Worker for heavy I/O (sample loading),
  AudioWorklet for sample-level rendering; avoid allocating many audio nodes per note.
  https://dev.to/adminkov7/under-the-hood-of-a-browser-daw-building-a-three-thread-midi-synthesizer-soundfont-engine-2b3m
- Rust -> WASM -> AudioWorklet (+ SharedArrayBuffer) is the pattern used by engines such as Glicol.
  https://news.ycombinator.com/item?id=31329587
- Web Synth (8-operator FM, MIDI editor, loopers, patch graph) shows a full-featured target.
  https://github.com/ameobea/web-synth
- A minimal OscillatorNode + GainNode + ADSR + filter synth fits in ~100 lines (starting point only).
  https://www.mysimulator.uk/content/tutorials/synthesizer-100-lines-tutorial.html
