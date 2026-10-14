"""synth a detuned vocal-like signal, tune it, measure cents error before/after, write demo/ wavs"""
import os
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
