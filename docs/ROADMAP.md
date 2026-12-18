# Roadmap: from engine to full instrument
Done since first draft: studio QA metrics, flows, enigma composer, safe I/O, Harmonia gate, **stereo Motif mixing**, **Secret Voice styles**, **tuned kick/808**, **Cat recipes + search**, **Frontline**, **Markov harmony**, **vowel lead**, **ROM voices**, **12 extra layers + ambient field**, **DeFormer-family stem export**.
Ordered by what blocks a playable instrument.
1. **Real-time audio out**: wrap `Synth.render_block` in an AudioWorklet (browser) or a
   JUCE/Cmajor processor (native). Pure Python is offline-only; port the DSP to Rust/C++ -> WASM
   or native, keep Python as the Brain/offline tool.
2. **Live input**: Web MIDI (Chromium only) or native MIDI; map note_on/off/pitch bend/sustain/panic.
3. **Sound design**: replace the fixed additive voice with oscillators + filter + LFO + modulation
   matrix; add presets as versioned JSON.
4. **Brain in the loop**: Brain-C decides gear per request; MAX runs Brute-Genius-style exhaustive
   search offline (voicings, patch parameters), HIGH/LOW run live.
5. **Performance layer**: looper, sequencer, arpeggiator, humanize; export stems.
6. **Packaging**: CLAP/VST3/AU build via JUCE or Cmajor; web build via WASM; presets + docs.
7. **Evaluation**: audio regression tests (spectral hashes), latency budget, CPU budget.
