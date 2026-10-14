"""synth a detuned vocal-like signal, tune it, measure cents error before/after, write demo/ wavs"""
import os, json
import numpy as np, soundfile as sf, librosa, pyworld as pw
from ourtune import tune, scale_pcs

SR = 22050


def synth(seq, vib_hz=5.5, vib_cents=25, glide=0.04):
    """seq: [(midi_float, dur_s)] -> harmonic voice, formant-ish envelope, vibrato, portamento"""
    f = np.concatenate([np.full(int(d * SR), m) for m, d in seq])
    k = int(glide * SR)
    f = np.convolve(np.pad(f, (k, k), mode="edge"), np.ones(k) / k, "same")[k:-k]
    t = np.arange(len(f)) / SR
    f = f + vib_cents / 100 * np.sin(2 * np.pi * vib_hz * t) * np.minimum(1, t / 0.3)
    hz = 440 * 2 ** ((f - 69) / 12)
    ph = 2 * np.pi * np.cumsum(hz) / SR
    y = np.zeros_like(t)
    for h in range(1, 20):
        fh = hz * h
        env = np.exp(-((fh - 700) / 500) ** 2) + .6 * np.exp(-((fh - 1200) / 600) ** 2) + .05
        y += env / h ** .5 * np.sin(h * ph) * (fh < SR / 2)
    y *= 0.5 / np.abs(y).max()
    return y.astype(np.float32), f


def measure(y, pcs):
    """independent pitch track (WORLD harvest); |cents| off nearest scale note over voiced frames"""
    f0, _ = pw.harvest(y.astype(np.float64), SR, frame_period=5.0)
    m = librosa.hz_to_midi(f0[f0 > 0])
    cands = np.array([o * 12 + p for o in range(11) for p in pcs], float)
    return np.abs((m - cands[np.abs(m[:, None] - cands).argmin(1)]) * 100)


def features(x):
    """one render per extended feature into demo/, with the number that proves it"""
    from test_ourtune import med_midi, env_centroid, chord
    from ourtune import render, detect, segment, auto_notes, harmony, poly_detect, poly_edit, write_midi
    pcs = scale_pcs("C", "major")
    # flex: two sung-flat notes; 20c off is snapped, 60c off (an 'expressive' slide target) is left
    f, _ = synth([(60.2, .6), (61.4, .6), (64.15, .6)], vib_cents=0)
    sf.write("demo/flex_before.wav", f, SR)
    for name, fl in (("off", 0), ("flex40", 40)):
        y = tune(f, SR, speed=0, flex=fl)[0]
        sf.write(f"demo/flex_{name}.wav", y, SR)
        print(f"flex {name:6s}: note medians {[round(med_midi(y, a, a + .3), 2) for a in (.15, .75, 1.35)]} (input 60.2 61.4 64.15)")
    # formant / throat: pitch must not move, envelope centroid must
    c0 = env_centroid(x)
    for name, kw in (("formant_up", dict(formant=4)), ("formant_down", dict(formant=-4)), ("throat_long", dict(throat=25))):
        y = tune(x, SR, correct=False, **kw)[0]
        sf.write(f"demo/{name}.wav", y, SR)
        print(f"{name:12s}: envelope centroid {env_centroid(y) / c0:.2f}x, pitch drift {med_midi(y, .2, .5) - med_midi(x, .2, .5):+.2f} st")
    # timing + gain on the 3-note steady vowel
    v, _ = synth([(60.0, .7), (62.0, .7), (64.0, .7)], vib_cents=0)
    f0 = detect(v, SR)
    notes = segment(*auto_notes(f0, pcs))
    notes[2].update(tstart=notes[2]["start"] + .4, tend=notes[2]["end"] + .5)
    y = render(v, SR, f0, notes, vibrato=1)[0]
    sf.write("demo/timing_edited.wav", y, SR)
    print(f"timing: {len(v) / SR:.2f}s -> {len(y) / SR:.2f}s; third note now at {notes[2]['tstart']:.2f}-{notes[2]['tend']:.2f}s, median pitch there {med_midi(y, 2.0, 2.4):.2f}")
    notes = segment(*auto_notes(f0, pcs))
    notes[1]["gain_db"] = -9
    notes[2]["gain_db"] = 4
    y = render(v, SR, f0, notes, vibrato=1)[0]
    y0 = render(v, SR, f0, segment(*auto_notes(f0, pcs)), vibrato=1)[0]
    sf.write("demo/gain_edited.wav", y, SR)
    r = lambda a, t0, t1: np.sqrt(np.mean(a[int(t0 * SR):int(t1 * SR)] ** 2))
    print("gain: note2 %+.1f dB (asked -9), note3 %+.1f dB (asked +4)" % (20 * np.log10(r(y, .9, 1.2) / r(y0, .9, 1.2)), 20 * np.log10(r(y, 1.6, 1.9) / r(y0, 1.6, 1.9))))
    # harmony
    notes = segment(*auto_notes(f0, pcs))
    stems, mix = harmony(v, SR, f0, notes, degrees=(3, 5, -3))
    for d, st in zip((3, 5, -3), stems):
        sf.write(f"demo/harmony_stem_{d}.wav", st, SR)
    sf.write("demo/harmony_mix.wav", mix, SR)
    print("harmony medians per note (lead C D E):", {d: [round(med_midi(st, a, a + .3), 2) for a in (.2, .9, 1.6)] for d, st in zip((3, 5, -3), stems)})
    # polyphonic: C-E-G chord then F-A-C chord, detect, export, move E4 -> F4 in chord 1
    ch = np.concatenate([chord([60, 64, 67], 1.0), chord([65, 69, 72], 1.0)])
    sf.write("demo/poly_chords.wav", ch, SR)
    pn = poly_detect(ch, SR)
    write_midi(pn, "demo/poly_chords.mid")
    json.dump({"sr": SR, "poly": True, "notes": pn}, open("demo/poly_notes.json", "w"), indent=1)
    truth = {(60, 0), (64, 0), (67, 0), (65, 1), (69, 1), (72, 1)}
    got = {(n["pitch"], int((n["start"] + n["end"]) / 2)) for n in pn}
    print(f"poly detect: {len(pn)} notes {sorted(got)}  precision {len(got & truth) / len(got):.2f} recall {len(got & truth) / len(truth):.2f}")
    e = next(n for n in pn if n["pitch"] == 64 and n["start"] < 1)
    e["pitch"] = 65
    y = poly_edit(ch, SR, pn)
    sf.write("demo/poly_moved_E_to_F.wav", y, SR)
    print("poly edit E4->F4 chord 1 now detects as", sorted({n["pitch"] for n in poly_detect(y[:SR], SR)}), "(want [60, 65, 67])")


def run():
    os.makedirs("demo", exist_ok=True)
    pcs = scale_pcs("C", "major")
    seq = [(60.35, .6), (63.7, .6), (67.25, .6), (68.6, .6), (67.3, .6), (64.38, .6), (61.67, .6), (60.3, .8)]
    x, _ = synth(seq)
    sf.write("demo/synth_before.wav", x, SR)
    b = measure(x, pcs)
    print(f"synth  before       : mean {b.mean():.1f}c  median {np.median(b):.1f}c  p90 {np.percentile(b, 90):.1f}c")
    for name, kw in {"hard": dict(speed=0, vibrato=0), "natural": dict(speed=120, humanize=1, vibrato=1)}.items():
        y = tune(x, SR, "C", "major", **kw)[0]
        sf.write(f"demo/synth_after_{name}.wav", y, SR)
        e = measure(y, pcs)
        print(f"synth  after {name:8s}: mean {e.mean():.1f}c  median {np.median(e):.1f}c  p90 {np.percentile(e, 90):.1f}c")
    features(x)
    try:  # public-domain LibriSpeech clip via librosa; speech glides so numbers are looser
        s, _ = librosa.load(librosa.example("libri1"), sr=SR, duration=6.0)
        sf.write("demo/speech_before.wav", s, SR)
        y = tune(s, SR, "C", "major", speed=0)[0]
        sf.write("demo/speech_after_hard.wav", y, SR)
        b, a = measure(s, pcs), measure(y, pcs)
        print(f"speech before: mean {b.mean():.1f}c median {np.median(b):.1f}c | after hard: mean {a.mean():.1f}c median {np.median(a):.1f}c")
    except Exception as e:
        print("speech sample unavailable:", type(e).__name__, str(e)[:80])


if __name__ == "__main__":
    run()
