"""Run the realtime DSP (harness.exe) on test audio and measure pitch error with an INDEPENDENT tracker
(WORLD harvest, same measure as ../demo.py: |cents| from the nearest C-major note over voiced frames).
usage: python measure.py   (from plugin/; needs librosa pyworld soundfile numpy; harness built in target/release)"""
import os, subprocess, sys
import numpy as np, soundfile as sf, librosa, pyworld as pw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXE = os.path.join(ROOT, "target", "release", "harness.exe")
DEMO = os.path.join(ROOT, "demo")
SRC = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "our-tune", "demo")  # original demo wavs
if not os.path.isdir(SRC):
    SRC = r"D:/Repos/our-tune/demo"
PCS = [0, 2, 4, 5, 7, 9, 11]


def synth(sr, seq, vib_hz=5.5, vib_cents=25, glide=0.04):
    f = np.concatenate([np.full(int(d * sr), m) for m, d in seq])
    k = int(glide * sr)
    f = np.convolve(np.pad(f, (k, k), mode="edge"), np.ones(k) / k, "same")[k:-k]
    t = np.arange(len(f)) / sr
    f = f + vib_cents / 100 * np.sin(2 * np.pi * vib_hz * t) * np.minimum(1, t / 0.3)
    hz = 440 * 2 ** ((f - 69) / 12)
    ph = 2 * np.pi * np.cumsum(hz) / sr
    y = np.zeros_like(t)
    for h in range(1, 20):
        fh = hz * h
        env = np.exp(-((fh - 700) / 500) ** 2) + .6 * np.exp(-((fh - 1200) / 600) ** 2) + .05
        y += env / h ** .5 * np.sin(h * ph) * (fh < sr / 2)
    return (y * 0.5 / np.abs(y).max()).astype(np.float32)


def errs(y, sr, pcs=PCS):
    f0, _ = pw.harvest(y.astype(np.float64), sr, frame_period=5.0)
    m = librosa.hz_to_midi(f0[f0 > 0])
    c = np.array([o * 12 + p for o in range(11) for p in pcs], float)
    return np.abs((m - c[np.abs(m[:, None] - c).argmin(1)]) * 100)


def run(inp, out, **kw):
    args = [EXE, inp, out] + [f"{k}={v}" for k, v in kw.items()]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    return r.stderr.strip()


def stat(tag, e):
    print(f"  {tag:34s} mean {e.mean():5.1f}c  median {np.median(e):5.1f}c  p90 {np.percentile(e, 90):5.1f}c  (n={len(e)})")
    return e.mean()


def main():
    os.makedirs(DEMO, exist_ok=True)
    seq = [(60.35, .6), (63.7, .6), (67.25, .6), (68.6, .6), (67.3, .6), (64.38, .6), (61.67, .6), (60.3, .8)]
    modes = {"hard": dict(key="C", scale="Major", retune=0),
             "natural": dict(key="C", scale="Major", retune=120, humanize=1)}
    for sr in (22050, 48000):
        x = synth(sr, seq)
        tag = "synth" if sr == 22050 else "synth48k"
        src = f"{DEMO}/{tag}_before.wav"
        sf.write(src, x, sr)
        print(f"[{tag} sr={sr}] 30-40c sharp + 25c vibrato")
        stat("before", errs(x, sr))
        for name, kw in modes.items():
            dst = f"{DEMO}/{tag}_after_{name}.wav"
            info = run(src, dst, **kw)
            y, _ = sf.read(dst)
            stat(f"after {name}", errs(y, sr))
        print("  " + info)
    # real speech + the original synth from the offline engine
    for nm in ("speech", "synth"):
        src = f"{SRC}/{nm}_before.wav"
        x, sr = sf.read(src)
        sf.write(f"{DEMO}/{nm}_before.wav", x, sr)
        print(f"[{nm}_before.wav sr={sr}]")
        stat("before", errs(x, sr))
        for name, kw in modes.items():
            for low in (0, 1):
                dst = f"{DEMO}/{nm}_after_{name}{'_low' if low else ''}.wav"
                info = run(f"{DEMO}/{nm}_before.wav", dst, low=low, **kw)
                y, _ = sf.read(dst)
                stat(f"after {name}{' + low-voice range' if low else ''}", errs(y, sr))
                print("    " + info)
    # edge: silence / noise must stay silent-ish and finite
    n = (np.random.RandomState(0).randn(48000) * 0.05).astype(np.float32)
    sf.write(f"{DEMO}/_noise.wav", n, 48000)
    run(f"{DEMO}/_noise.wav", f"{DEMO}/_noise_out.wav", key="C", scale="Major", retune=0)
    o, _ = sf.read(f"{DEMO}/_noise_out.wav")
    assert np.isfinite(o).all()
    print(f"[noise] in rms {np.sqrt((n**2).mean()):.4f} out rms {np.sqrt((o**2).mean()):.4f}")
    os.remove(f"{DEMO}/_noise.wav"), os.remove(f"{DEMO}/_noise_out.wav")


if __name__ == "__main__":
    main()
