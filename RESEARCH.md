# Pitch-correction research (clean-room, public pages only)

Date 2026-10-13. Nothing downloaded/decompiled from the paid products; product names appear only to describe what they do. Our tool is "ourtune".

## Sources actually read
- Dubspot ranked list (scores + prices): https://blog.dubspot.com/plugins/best/vocal-pitch
- Antares vendor blog, feature table: https://www.antarestech.com/blog/best-pitch-correction-plugins-2026
- Web search roundup (prices vary by edition/sale): https://mixinggpt.com/blog/best-autotune-plugins-2026 , https://rysupaudio.com/blogs/news/best-pitch-correction-plugins , https://www.guideflow.com/blog/vocal-tuning-software
- Vendor feature pages (Melodyne, Waves, Synchro Arts) were NOT fetched; Melodyne edition prices ($99 Essential / $249 Assistant / $399 Editor / $699 Studio) come from the roundup, so verify before quoting. Feature facts for those come from the Antares/Dubspot pages plus general public knowledge of the products.

## Top 5 (by price + standing)
| # | Product | Price (as found) | Why |
|---|---|---|---|
| 1 | Antares Auto-Tune Pro (now "AutoTune Pro 11 / Advanced") | one-time or subscription; Advanced listed $450; Artist $229 | Industry standard, real-time + Graph mode |
| 2 | Celemony Melodyne 5 Studio | $699 (Studio); Essential $99 | Top Dubspot score 9.1; only polyphonic (DNA) |
| 3 | Synchro Arts Revoice Pro 5 | $599 | Dubspot 8.7; pitch + timing alignment, doubling, harmony. Evidence says it outranks Nectar |
| 4 | Waves Tune Real-Time (with Waves Tune) | $35-$149 (MSRP ~$199, often on sale) | Standard low-latency real-time tuner, ~3 ms |
| 5 | Synchro Arts RePitch | $69 Elements / $149 Standard | Pitch/timing/vibrato editor, ARA |

Alternates: iZotope Nectar 4 ($55-$224; vocal chain, pitch is minor, so dropped), Zynaptiq PITCHMAP ($399, real-time polyphonic), Antares Harmony Engine, UA Topline Vocal Tune ($99), Soundtoys Little AlterBoy ($99), Graillon 3 (free/paid).

## Feature parity table
Ours: **have** / **partial** / **not yet**. Feasibility: E easy, M medium, H hard (research-grade).

| Feature | AT Pro | Melodyne | Revoice | Waves Tune RT | RePitch | Ours | Feasible |
|---|---|---|---|---|---|---|---|
| Auto key/scale correction | yes | yes | yes | yes | yes | have (offline) | E |
| Custom scale | yes | yes (tuning/scale editor) | yes | yes | yes | have (semitone list) | E |
| Hard tune (0 ms) vs natural | yes (0-400) | via editing | yes | speed knob | yes | have (`--speed`) | E |
| Retune speed | yes | n/a (per-note macros) | yes | yes | yes | have | E |
| Humanize (slower on sustained) | yes | n/a | no | no | no | have (basic) | E |
| Flex-Tune (dead-zone around target) | yes | n/a | n/a | no | no | have (`--flex CENTS`, soft edge) | E |
| MIDI target notes | yes | yes | yes | yes | yes | have (file) / not yet (live MIDI in) | E/M |
| Formant preserve | yes | yes | yes | yes | yes | have (WORLD envelope kept) | E |
| Formant shift | yes (+-12) | yes | yes | no | yes | have (`--formant shift N`) | E |
| Throat modeling | yes | no | no | no | no | partial (`--throat %` = uniform vocal-tract-length warp; no true tract model) | H |
| Vibrato amount control | yes (DVA) | yes | yes | no | yes | have (scale 0..1 per note/global) | E |
| Vibrato rate/shape editing | Graph mode | yes | yes | no | yes | not yet | M |
| Note-blob editing: pitch center | Graph | yes | yes | no | yes | have (browser piano roll `ourtune.py edit`, JSON) | M |
| Pitch drift per note | no | yes | yes | no | yes | partial (JSON `drift` 0..1) | M |
| Timing edit (move/stretch notes) | no | yes | yes | no | yes | have (`tstart`/`tend` in note JSON, WORLD time remap; editor drag) | M |
| Amplitude per note | no | yes | yes | no | no | have (`gain_db` in note JSON) | E |
| Separation / sibilance handling | basic | yes | yes | basic | yes | not yet (WORLD aperiodicity only) | M |
| Polyphonic (DNA) | no | yes | no | no | no | partial (CQT detect + harmonic-mask pitch move; clean chords only) | H (research) |
| Real-time / low latency | yes (<1 ms mode) | no | no | yes (~3 ms) | no | not yet (offline) | M (needs native DSP) |
| Plugin format (VST3/AU/ARA) | yes | yes | yes | yes | yes | not yet | M |
| Harmony / doubling | Harmony Player | no | yes | no | no | have (`--harmony 3 5 -3`, diatonic, detune/timing humanize, stems) | M |
| Timing/pitch alignment to guide | no | partial | yes | no | yes | not yet | M |

## Open-source building blocks used / candidates
| Lib | License | Use |
|---|---|---|
| librosa 0.11 (pyin) | ISC | pitch detection |
| pyworld 0.3.5 (WORLD vocoder wrapper; WORLD itself is modified BSD) | MIT wrapper / BSD-3 core | analysis + resynthesis, formants kept |
| soundfile (libsndfile) | BSD-3 / LGPL-2.1+ (libsndfile) | wav IO |
| mido | MIT | MIDI read |
| numpy / scipy | BSD-3 | math |
| pytest | MIT | test |
| Candidates not used yet: CREPE (MIT), pesto, Rubber Band (GPL-2+/commercial), signalsmith-stretch (MIT), JUCE (GPL-3/commercial), nih-plug (ISC, VST3 needs GPL-3 binding), Praat/Parselmouth (GPL-3), Chowdsp libs (BSD-3) | | |

Licence note: everything shipped today is permissive. Moving to JUCE or nih-plug's VST3 export brings GPL-3 into any distributed plugin unless a commercial licence is bought.

## Extension notes (14 Oct)
- basic-pitch (Apache-2.0) NOT installed: `pip install` would downgrade numpy 2.4 -> 1.26 and pull TensorFlow 2.15 into the working interpreter. Polyphonic detection is our own CQT fallback (harmonic-sum salience with fundamental requirement + partial cancellation). Swap basic-pitch in later via a separate venv if needed.
- Polyphonic pitch move = comb-mask the note's harmonics (STFT 4096), pitch-shift that part (phase vocoder), add back to the residual. Verified on synthetic chords only. Real instruments: overlapping partials of neighbour notes move/vanish with it, attack transients stay behind, notes below ~150 Hz blur.
- Timing edits are absolute-position anchors; a shared boundary between adjacent notes follows whichever note carries the explicit edit.
