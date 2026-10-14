# ourtune
Offline pitch correction (pyin + WORLD). `python ourtune.py in.wav out.wav --key C --scale major --speed 0 --humanize --vibrato 0 --formant preserve --midi t.mid --export-notes n.json`
Edit `n.json` (note `pitch`, `drift`), re-render with `--notes n.json`. `python demo.py` regenerates demo/ and prints cents error. `pytest` runs the check.
