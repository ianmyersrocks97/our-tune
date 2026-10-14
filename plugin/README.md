# our-tune (realtime plugin)

Low-latency monophonic pitch correction: **VST3 + CLAP** for DAWs and a **native OBS Studio audio filter**, all on one Rust DSP core (`dsp/`).
Clean-room: written from public algorithm descriptions (YIN, TD-PSOLA) and public product feature lists; nothing decompiled or copied from paid products.

OBS 32 cannot host VST3 (its built-in "VST 2.x Plug-in" filter, `obs-vst.dll`, is VST2 only), so OBS gets its own native filter module instead.

## How it works
- **Detect**: YIN on a 16 kHz decimated copy, refined at full rate, median-of-3, voiced/unvoiced gate.
- **Correct**: nearest note in key+scale (with hysteresis so vibrato on a note boundary does not flip targets), one-pole retune smoother, Flex-Tune window.
- **Resynthesize**: TD-PSOLA. A waveform-correlation epoch tracker cuts pitch-synchronous grains; grains are re-laid at the corrected period. Formant shift resamples each grain. The correction for each grain is looked up at that grain's own time, so vibrato is flattened without lag.
- No allocation, no locks, no I/O in `process`. (OBS settings reach the audio thread through atomics.)

## Knobs
| Knob | Meaning |
|---|---|
| Key / Scale | Notes the voice may snap to. Chromatic, Major, Minor, Harmonic minor, Major/Minor pentatonic, Blues, Dorian, Mixolydian. |
| Retune speed (ms) | 0 = hard robot (instant snap). 20 = tight pop. 100-400 = natural, keeps some of the singer's drift/vibrato. |
| Humanize (0-1) | Notes you hold retune slower the longer you hold them (up to +200 ms), so sustained notes keep life. |
| Flex-Tune range (cents) | Only notes within this many cents of a scale note are corrected; pitch further away (slides, scoops, deliberate bends) is left alone (soft knee, 20 cents). 150 = off (always correct). |
| Formant / throat shift (st) | Moves the vocal-tract character without changing the sung pitch. Best within about +-6; larger values work but get thinner/rougher. |
| Mix | 0 = dry, 100% = fully tuned. Dry is delay-matched. |
| Low voice range | Tracks down to 65 Hz instead of 100 Hz (bass voices, deep speech). Costs about +10 ms latency (the host is told). |
| Bypass | Passes the delayed dry signal, so toggling never shifts timing. |

## Latency
Reported to the host (VST3/CLAP `set_latency_samples`). Fixed = 2 x longest period + 24 samples:
- Normal range (>= 100 Hz): **984 samples = 20.5 ms at 48 kHz**.
- Low voice range (>= 65 Hz): **1500 samples = 31.3 ms at 48 kHz**.

In OBS the filter delays the mic by that much; use *Advanced Audio Properties -> Sync Offset* on the mic to line it up with video.

## Build
Needs Rust (rustup) and MSVC Build Tools (VC++ workload). CMake is not needed.
```
powershell -ExecutionPolicy Bypass -File build.ps1            # build + assemble dist\
powershell -ExecutionPolicy Bypass -File build.ps1 -Install   # also copy to system folders (VST3/CLAP folders need an admin shell)
```
`dist\` then contains `our-tune.vst3\`, `our-tune.clap`, `obs\bin\64bit\our-tune.dll`, `harness.exe`.

## Install
- VST3: `dist\our-tune.vst3` -> `C:\Program Files\Common Files\VST3\`
- CLAP: `dist\our-tune.clap` -> `C:\Program Files\Common Files\CLAP\`
- OBS: `dist\obs\bin` -> `C:\ProgramData\obs-studio\plugins\our-tune\bin` (i.e. `...\our-tune\bin\64bit\our-tune.dll`), then restart OBS. The log (`%APPDATA%\obs-studio\logs`) shows `[our-tune] loaded`.

## Use in OBS
Audio Mixer -> gear on your mic -> **Filters** -> Audio Filters **+** -> **our-tune (pitch correction)**. Pick Key and Scale, set Retune speed. Put it **after** noise suppression/gate and **before** compressor/limiter. For a spoken voice try Key = C, Scale = Chromatic with Retune 100+ and a little Humanize; for the "robot" effect set Retune 0.

## Verification (real numbers)
`tests/measure.py` runs the same DSP code (`harness.exe`) and measures with an independent tracker (WORLD harvest): mean |cents| from the nearest C-major note, voiced frames. Outputs are in `demo/`.

| Input | before | hard (retune 0) | natural (120 ms, humanize 1) |
|---|---|---|---|
| synthetic vocal, 22.05 kHz, 30-40 c sharp + 25 c vibrato | 33.1 c | **6.0 c** | 23.8 c |
| same, 48 kHz | 33.1 c | **3.1 c** | 22.9 c |
| `speech_before.wav` (low male voice, mostly 73-115 Hz) | 44.4 c | 40.9 c (normal range) / **30.3 c** (low voice range; median 20.8) | 43.0 / 44.0 c |

Natural mode is meant to leave drift/vibrato in, so its error stays high by design. Hard tune on speech is limited: speech glides, has creak and unvoiced stretches, and the offline engine (pyin+WORLD) gets 24.5 c on the same clip. CPU: about 1.6% of one core per channel at 48 kHz.
Also checked: pluginval strictness 10 passes on the VST3; CLAP entry point loads; OBS 32.2.2 loads the module, registers `our_tune_filter`, and audio recorded through the filter (key C major, speed 0, synthetic vocal) measured 3.2 c mean error versus 33.1 c unfiltered (`tests/obs_probe.py`, `tests/analyze_rec.py`).

## Not done / limits
- Monophonic only. Each channel is tuned independently.
- No custom GUI (DAW generic parameter UI; OBS properties panel).
- No live MIDI target-note input, no per-note editing (the offline `ourtune.py` has those).
- No official CLAP validator was run.

## License
GPL-3.0-or-later. The VST3 export uses nih-plug's VST3 bindings (GPL-3); fine for internal use, a distributed VST3 would need Steinberg's license arrangements. The DSP core and OBS module are our own code.
