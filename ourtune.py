"""ourtune - offline pitch correction. pyin (detect) + WORLD (resynth, formants kept). Clean-room."""
import argparse, json
import numpy as np, librosa, pyworld as pw, soundfile as sf

FP = 5.0  # WORLD frame period, ms
SCALES = {"major": "0,2,4,5,7,9,11", "minor": "0,2,3,5,7,8,10", "chromatic": "0,1,2,3,4,5,6,7,8,9,10,11",
          "pentatonic": "0,2,4,7,9", "blues": "0,3,5,6,7,10", "dorian": "0,2,3,5,7,9,10"}
KEYS = {n: i for i, n in enumerate("C C# D D# E F F# G G# A A# B".split())}
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def scale_pcs(key, scale):
    root = KEYS[FLATS.get(key, key)]
    return sorted((root + int(x)) % 12 for x in SCALES.get(scale, scale).split(","))


def snap(m, pcs):
    """nearest in-scale midi note (float array in, float array out)"""
    cands = np.array([o * 12 + p for o in range(-1, 11) for p in pcs], float)
    return cands[np.abs(m[:, None] - cands[None]).argmin(1)]


def detect(x, sr, fmin=70.0, fmax=800.0):
    hop = int(round(sr * FP / 1000))
    f0, vf, _ = librosa.pyin(x, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=hop)
    return np.where(vf & ~np.isnan(f0), f0, 0.0)


def segment(f0m, voiced, target, minlen=5):
    """notes = runs of voiced frames with equal target note"""
    notes, i, n = [], 0, len(f0m)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and voiced[j + 1] and target[j + 1] == target[i]:
            j += 1
        if j - i + 1 >= minlen:
            notes.append(dict(start=i * FP / 1000, end=(j + 1) * FP / 1000, pitch=float(target[i]),
                              center=float(np.median(f0m[i:j + 1])), drift=None))
        i = j + 1
    return notes


def auto_notes(f0, pcs, midi_notes=None):
    v = f0 > 0
    m = np.zeros(len(f0))
    m[v] = librosa.hz_to_midi(f0[v])
    t = np.zeros(len(f0))
    if midi_notes is not None:  # MIDI target mode: the sounding note at each frame; none sounding = uncorrected
        for s, e, p in midi_notes:
            t[int(s * 1000 / FP):int(e * 1000 / FP)] = p
        v = v & (t > 0)
    else:
        t[v] = snap(m[v], pcs)
        # median over neighbouring targets kills 1-frame flips from vibrato
        t0 = t.copy()
        for i in np.where(v)[0]:
            w = t0[max(0, i - 4):i + 5]
            w = w[w > 0]
            t[i] = snap(np.array([np.median(w)]), pcs)[0]
    return m, v, t


def read_midi(path):
    import mido
    now, on, out = 0.0, {}, []
    for msg in mido.MidiFile(path):
        now += msg.time
        if msg.type == "note_on" and msg.velocity:
            on[msg.note] = now
        elif msg.type in ("note_off", "note_on") and msg.note in on:
            out.append((on.pop(msg.note), now, msg.note))
    return out


def render(x, sr, f0, notes, speed=0.0, humanize=0.0, vibrato=0.0, formant=0.0):
    n = len(f0)
    m = np.zeros(n)
    v = f0 > 0
    m[v] = librosa.hz_to_midi(f0[v])
    cs = np.zeros(n)  # correction, semitones
    prev_end, state = -9, None
    for nt in sorted(notes, key=lambda d: d["start"]):
        a, b = int(round(nt["start"] * 1000 / FP)), min(n, int(round(nt["end"] * 1000 / FP)))
        idx = np.arange(a, b)[v[a:b]]
        if len(idx) == 0:
            continue
        center = np.median(m[idx])
        vib = vibrato if nt.get("drift") is None else nt["drift"]
        if a - prev_end > 1:
            state = None  # carry correction only across legato joins
        for k, i in enumerate(idx):
            c = nt["pitch"] + vib * (m[i] - center) - m[i]
            sustain = min(1.0, k * FP / 1000 / 0.25)  # ramps up over first 250 ms of a note
            tau = speed + humanize * 200.0 * sustain  # ms; humanize = slower retune on sustained notes
            al = 1.0 if tau <= 0 else 1 - np.exp(-FP / tau)
            state = c if state is None else state + al * (c - state)
            cs[i] = state
        prev_end = b
    out_f0 = np.where(v, librosa.midi_to_hz(m + cs), 0.0)
    x64 = x.astype(np.float64)
    f64 = f0.astype(np.float64)
    pos = np.arange(n) * FP / 1000
    sp = pw.cheaptrick(x64, f64, pos, sr)
    ap = pw.d4c(x64, f64, pos, sr)
    if formant:  # warp spectral envelope: sp_new(f) = sp(f / ratio)
        r = 2 ** (formant / 12)
        bins = sp.shape[1]
        src = np.clip(np.arange(bins) / r, 0, bins - 1)
        sp = np.stack([np.interp(src, np.arange(bins), row) for row in sp])
    y = pw.synthesize(out_f0, sp, ap, sr, FP)
    return y.astype(np.float32), out_f0


def tune(x, sr, key="C", scale="major", speed=0.0, humanize=0.0, vibrato=0.0, formant=0.0, midi=None, notes=None):
    f0 = detect(x, sr)
    if notes is None:
        m, v, t = auto_notes(f0, scale_pcs(key, scale), read_midi(midi) if midi else None)
        notes = segment(m, v, t)
    y, out_f0 = render(x, sr, f0, notes, speed, humanize, vibrato, formant)
    return y, notes, f0, out_f0


def main(argv=None):
    p = argparse.ArgumentParser(prog="ourtune")
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--key", default="C")
    p.add_argument("--scale", default="major", help="|".join(SCALES) + " or custom semitone list e.g. 0,2,4,7,9")
    p.add_argument("--speed", type=float, default=0, help="retune ms: 0 = hard tune .. 400 natural")
    p.add_argument("--humanize", nargs="?", const=1.0, type=float, default=0.0)
    p.add_argument("--vibrato", type=float, default=0.0, help="0 flatten .. 1 keep original vibrato/drift")
    p.add_argument("--formant", nargs="+", default=["preserve"], help="preserve | shift N (semitones)")
    p.add_argument("--midi", help="MIDI file = target notes")
    p.add_argument("--export-notes", help="write detected note blobs to JSON")
    p.add_argument("--notes", help="render from edited notes JSON")
    a = p.parse_args(argv)
    x, sr = sf.read(a.inp, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    fs = float(a.formant[1]) if a.formant[0] == "shift" else 0.0
    notes = json.load(open(a.notes))["notes"] if a.notes else None
    y, notes, _, _ = tune(x, sr, a.key, a.scale, a.speed, a.humanize, a.vibrato, fs, a.midi, notes)
    sf.write(a.out, y, sr)
    if a.export_notes:
        json.dump({"sr": sr, "notes": notes}, open(a.export_notes, "w"), indent=1)
    print(f"{len(notes)} notes -> {a.out}")


if __name__ == "__main__":
    main()
