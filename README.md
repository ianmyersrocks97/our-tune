# ourtune
Offline pitch correction (pyin + WORLD). `python ourtune.py in.wav out.wav --key C --scale major --speed 0 --humanize --vibrato 0 --formant preserve --midi t.mid --export-notes n.json`
Edit `n.json`, re-render with `--notes n.json`. `python demo.py` regenerates demo/ and prints the numbers. `pytest` runs one check per feature.

Note JSON fields: `pitch` (target midi), `drift` (0 flatten .. 1 keep), `tstart`/`tend` (move/stretch the note, seconds), `gain_db`.

| Feature | How |
|---|---|
| Flex-Tune | `--flex 40` corrects only frames within 40 cents of target (soft edge); slides pass through |
| Formant / throat | `--formant shift 4` (semitones) and/or `--throat 25` (tract length %, + = deeper); pitch untouched. `--no-correct` keeps the sung pitch for formant/timing/gain-only edits |
| Timing + gain | `tstart`/`tend`/`gain_db` in the notes JSON, applied by WORLD frame remapping |
| Harmony | `--harmony 3 5 -3 [--stems dir]` diatonic voices with random detune (+-8c) and timing jitter (+-15ms); out = lead + voices |
| Polyphonic | `python ourtune.py poly in.wav --export-notes p.json --midi-out p.mid`; edit a note's `pitch` (keeps `src_pitch`), then `poly in.wav --notes p.json --out moved.wav`. CQT-based; works on clean chords, degrades on real mixes (overlapping partials, transients). basic-pitch not installed (would downgrade numpy + pull TensorFlow) |
| Browser editor | `python ourtune.py edit in.wav [--port 8765]` -> http://127.0.0.1:8765/ (loopback only). Drag note = pitch (up/down) + time (left/right), drag edge = resize, click + gain box = per-note dB, Save writes `in.notes.json`, Render writes `in.edited.wav`, Play before/after |
