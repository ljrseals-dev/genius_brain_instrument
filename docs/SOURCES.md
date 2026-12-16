# Sources consulted for the flow and studio layers
Read (public READMEs only, 2026-12-14): ljrseals-dev/gan-singing-lab, ljrseals-dev/flow-school,
ljrseals-dev/noxious-vampire (BiggieFlow). Seen only through search snippets:
refactored-octo-memory (SingerFlow), jubilant-palm-tree (Blowtorch).
**Not read:** any source code (cadence.py, metrics.py, SingerFlow/Blowtorch DSP). Everything in
`flow.py` and `studio.py` is original code written to the documented behaviour; it is not a port
and makes no claim of numerical equivalence with those repos.
Documented behaviours reproduced: unvoiced gaps never bridged, one-to-one onset matching,
detrended longest-run vibrato (>= 1 s), consonant-lead timing, 16-slot flow grid,
consent-first / no-timbre-cloning stance.
Open items: BiggieFlow's 6-field CadenceVector (fields unseen), Blowtorch lyric craft meter,
SingerFlow formant tuner, gan-singing-lab data_ledger.csv conventions.
