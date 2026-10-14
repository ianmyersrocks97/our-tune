"""ourtune - offline pitch correction. pyin (detect) + WORLD (resynth, formants kept). Clean-room."""
import argparse, json, os, sys
import numpy as np, librosa, pyworld as pw, soundfile as sf
from scipy.ndimage import maximum_filter1d, median_filter, binary_closing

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


def time_map(notes, n):
    """Melodyne-style timing: notes may carry tstart/tend (new position, s). Returns out-frame -> source-frame
    positions (float array) or None if nothing is moved. Piecewise-linear through (new,old) anchors."""
    ed = sorted(notes, key=lambda d: d["start"])
    if not any(nt.get("tstart") is not None or nt.get("tend") is not None for nt in ed):
        return None
    pts = {}  # source time (ms) -> new time; explicit edits beat the identity anchor of a shared boundary
    for explicit in (False, True):
        for nt in ed:
            for k, old in (("tstart", nt["start"]), ("tend", nt["end"])):
                if explicit == (nt.get(k) is not None):
                    pts[round(old * 1000)] = nt[k] if explicit else old
    out_t, src_t = [0.0], [0.0]
    for old, new in sorted(pts.items()):
        if new > out_t[-1] + 1e-3 and old / 1000 > src_t[-1] + 1e-3:  # drop anchors that would fold time back
            out_t.append(new), src_t.append(old / 1000)
    T = n * FP / 1000
    if T > src_t[-1]:
        out_t.append(T + out_t[-1] - src_t[-1]), src_t.append(T)
    on = int(np.ceil(out_t[-1] * 1000 / FP))
    return np.interp(np.arange(on) * FP / 1000, out_t, src_t) * 1000 / FP


def resample_frames(pos, f0, sp, ap):
    n = len(f0)
    i0 = np.clip(np.floor(pos).astype(int), 0, n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None]
    near = np.clip(np.round(pos).astype(int), 0, n - 1)
    both = (f0[i0] > 0) & (f0[i1] > 0)
    fg = np.exp(np.log(np.maximum(f0[i0], 1e-9)) * (1 - w[:, 0]) + np.log(np.maximum(f0[i1], 1e-9)) * w[:, 0])
    return np.where(both, fg, f0[near]), sp[i0] * (1 - w) + sp[i1] * w, ap[i0] * (1 - w) + ap[i1] * w


def render(x, sr, f0, notes, speed=0.0, humanize=0.0, vibrato=0.0, formant=0.0, flex=0.0, throat=0.0):
    """flex: cents. Frames further than flex from their target are left alone (soft edge), so expressive slides survive.
    throat: vocal-tract length change in percent (+ longer = formants down); stacks with formant (semitones)."""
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
            if flex:
                u = abs(nt["pitch"] - m[i]) / (flex / 100)
                c *= float(np.clip((1 - u) / 0.3, 0, 1))  # full inside 70% of flex, none beyond flex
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
    r = 2 ** (formant / 12) / (1 + throat / 100)
    if r != 1:  # warp spectral envelope: sp_new(f) = sp(f / ratio); pitch (out_f0) untouched
        bins = sp.shape[1]
        src = np.clip(np.arange(bins) / r, 0, bins - 1)
        sp = np.stack([np.interp(src, np.arange(bins), row) for row in sp])
    tm = time_map(notes, n)
    if tm is not None:
        out_f0, sp, ap = resample_frames(tm, out_f0, sp, ap)
    if any(nt.get("gain_db") for nt in notes):  # per-note gain (dB) on the envelope, in output time
        g = np.ones(len(out_f0))
        for nt in notes:
            ts, te = nt.get("tstart"), nt.get("tend")
            a, b = int(round((nt["start"] if ts is None else ts) * 1000 / FP)), int(round((nt["end"] if te is None else te) * 1000 / FP))
            g[max(a, 0):b] = 10 ** (nt.get("gain_db", 0) / 20)
        g = np.convolve(np.pad(g, 3, mode="edge"), np.ones(7) / 7, "valid")  # ~30 ms ramps, no clicks
        sp = sp * (g[:, None] ** 2)
    y = pw.synthesize(np.ascontiguousarray(out_f0), np.ascontiguousarray(sp), np.ascontiguousarray(ap), sr, FP)
    return y.astype(np.float32), out_f0


def tune(x, sr, key="C", scale="major", speed=0.0, humanize=0.0, vibrato=0.0, formant=0.0, midi=None, notes=None,
         flex=0.0, throat=0.0, correct=True):
    """correct=False: keep the sung pitch (notes snap to their own centre) - for formant/timing/gain-only edits."""
    f0 = detect(x, sr)
    if notes is None:
        m, v, t = auto_notes(f0, scale_pcs(key, scale), read_midi(midi) if midi else None)
        notes = segment(m, v, t)
        if not correct:
            for nt in notes:
                nt["pitch"] = nt["center"]
            vibrato = 1.0
    y, out_f0 = render(x, sr, f0, notes, speed, humanize, vibrato, formant, flex, throat)
    return y, notes, f0, out_f0


# ---------- harmony ----------
def harmony(x, sr, f0, notes, key="C", scale="major", degrees=(3, 5), detune=8.0, jitter=0.015, level_db=-4.0, seed=1, **kw):
    """Diatonic voices: degrees 3 = third above, 5 = fifth above, -3 = third below... Each note's target moves
    `degrees` along the scale; per-note random detune (+-cents) and start/end jitter (s) humanize the stacks.
    Returns (stems, mix) where mix = tuned lead + voices at level_db."""
    cand = sorted(o * 12 + p for o in range(-1, 11) for p in scale_pcs(key, scale))
    rng = np.random.default_rng(seed)
    stems = []
    for d in degrees:
        steps = d - 1 if d > 0 else d + 1
        vn = []
        for nt in notes:
            i = int(np.abs(np.array(cand) - nt["pitch"]).argmin())
            nn = dict(nt, pitch=cand[i + steps] + rng.uniform(-detune, detune) / 100, drift=1.0)
            nn["tstart"] = nt["start"] + rng.uniform(-jitter, jitter)
            nn["tend"] = max(nn["tstart"] + 0.05, nt["end"] + rng.uniform(-jitter, jitter))
            vn.append(nn)
        stems.append(render(x, sr, f0, vn, **kw)[0])
    lead = render(x, sr, f0, notes, **kw)[0]
    L = max([len(lead)] + [len(s) for s in stems])
    pad = lambda a: np.pad(a, (0, L - len(a)))
    mix = pad(lead) + sum(pad(s) for s in stems) * 10 ** (level_db / 20)
    return stems, (mix / max(1.0, np.abs(mix).max())).astype(np.float32)


# ---------- MIDI out ----------
def write_midi(notes, path, vel=90):
    import mido
    ev = []
    for nt in notes:
        a = nt["start"] if nt.get("tstart") is None else nt["tstart"]
        b = nt["end"] if nt.get("tend") is None else nt["tend"]
        p = int(round(nt["pitch"]))
        ev += [(a, 1, mido.Message("note_on", note=p, velocity=vel)), (b, 0, mido.Message("note_off", note=p))]
    mf, tr, last = mido.MidiFile(ticks_per_beat=480), mido.MidiTrack(), 0  # default 120 bpm -> 960 ticks/s
    mf.tracks.append(tr)
    for t, _, msg in sorted(ev, key=lambda e: (e[0], e[1])):
        tk = int(round(t * 960))
        tr.append(msg.copy(time=tk - last))
        last = tk
    mf.save(path)


# ---------- polyphonic (CQT fallback; basic-pitch not installed - it would pin numpy<2 + TensorFlow) ----------
HARM = [(int(round(36 * np.log2(h))), w) for h, w in zip(range(1, 9), (1, .8, .65, .5, .4, .3, .25, .2))]  # CQT-bin offsets


def poly_detect(x, sr, hop=512, voices=6, thresh=0.25, min_len=0.08):
    """Iterative harmonic-sum salience + cancellation on a 36-bin/oct CQT. Returns note dicts (midi int pitch)."""
    tun = float(librosa.estimate_tuning(y=x, sr=sr))  # fraction of a semitone
    fmin = librosa.midi_to_hz(36 + tun)
    C = np.abs(librosa.cqt(x, sr=sr, hop_length=hop, fmin=fmin, n_bins=216, bins_per_octave=36))
    C /= C.max() + 1e-12
    R, T, K = C.copy(), C.shape[1], 72
    roll = np.zeros((K, T), bool)
    first = None
    ar = np.arange(T)
    for _ in range(voices):
        R3 = maximum_filter1d(R, 3, axis=0)
        S = np.zeros((K, T))
        for off, w in HARM:
            b = 3 * np.arange(K) + off
            ok = b < 216
            S[ok] += w * R3[b[ok]]
        S = np.sqrt(S * R3[3 * np.arange(K)])  # fundamental must exist: kills sub-octave/sub-harmonic ghosts (C3 for a C4+G4 pair)
        k = S.argmax(0)
        sk = S[k, ar]
        first = sk if first is None else first
        ok = (sk >= thresh) & (sk >= 0.25 * first)
        roll[k[ok], ar[ok]] = True
        for off, _w in HARM:  # cancel the picked note's partials
            for d in (-1, 0, 1):
                bb = 3 * k + off + d
                g = ok & (bb < 216) & (bb >= 0)
                R[bb[g], ar[g]] = 0
    roll = binary_closing(median_filter(roll, size=(1, 5)), np.ones((1, 5)))
    notes = []
    for k in range(K):
        t = 0
        while t < T:
            if roll[k, t]:
                u = t
                while u + 1 < T and roll[k, u + 1]:
                    u += 1
                if (u - t + 1) * hop / sr >= min_len:
                    notes.append(dict(start=t * hop / sr, end=(u + 1) * hop / sr, pitch=36 + k, src_pitch=36 + k,
                                      center=36 + k + tun, drift=None, gain_db=0.0))
                t = u + 1
            else:
                t += 1
    return sorted(notes, key=lambda d: (d["start"], d["pitch"]))


def poly_edit(x, sr, notes, n_fft=4096, hop=512, nh=16):
    """Move edited notes (pitch != src_pitch, or gain_db != 0): comb-mask the note's harmonics in the STFT over its time
    span, pitch-shift just that part, add it back to the rest. Limits: overlapping partials of other notes get dragged
    along/removed; transients stay behind; low notes < ~150 Hz blur (5 Hz bins)."""
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    fr = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    df, T = fr[1], S.shape[1]
    keep, moved = np.ones(S.shape), np.zeros(len(x))
    for nt in notes:
        d = nt["pitch"] - nt.get("src_pitch", nt["pitch"])
        g = nt.get("gain_db", 0.0)
        if not d and not g:
            continue
        f1 = librosa.midi_to_hz(nt.get("center", nt.get("src_pitch", nt["pitch"])))
        fm = np.zeros(len(fr))
        for h in range(1, nh + 1):
            if h * f1 > sr / 2 - 100:
                break
            wd = max(2.5 * df, h * f1 * 0.008)
            fm = np.maximum(fm, np.clip(1 - np.abs(fr - h * f1) / wd, 0, 1))
        a, b = int(nt["start"] * sr / hop), int(np.ceil(nt["end"] * sr / hop))
        tm = np.zeros(T)
        tm[a:b] = 1
        tm = np.convolve(tm, np.hanning(5) / np.hanning(5).sum(), "same")
        M = fm[:, None] * tm[None]
        keep *= 1 - M
        comp = librosa.istft(S * M, hop_length=hop, length=len(x))
        if d:
            comp = librosa.effects.pitch_shift(comp, sr=sr, n_steps=float(d))
        moved += comp * 10 ** (g / 20)
    return (librosa.istft(S * keep, hop_length=hop, length=len(x)) + moved).astype(np.float32)


# ---------- browser editor ----------
def load(path):
    x, sr = sf.read(path, dtype="float32")
    return (x.mean(1) if x.ndim > 1 else x), sr


def edit_server(inp, port=8765, key="C", scale="major"):
    import http.server
    x, sr = load(inp)
    f0 = detect(x, sr)
    m, v, t = auto_notes(f0, scale_pcs(key, scale))
    state = dict(notes=segment(m, v, t))
    base = os.path.splitext(inp)[0]
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "editor.html"), "rb").read()
    curve = [None if f <= 0 else round(float(librosa.hz_to_midi(f)), 2) for f in f0]

    class H(http.server.BaseHTTPRequestHandler):
        def send(self, body, ctype="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self.send(page, "text/html")
            elif p == "/api/state":
                self.send(json.dumps(dict(sr=sr, dur=len(x) / sr, notes=state["notes"], f0=curve, fp=FP, name=os.path.basename(inp))).encode())
            elif p in ("/audio/original.wav", "/audio/after.wav"):
                f = inp if "original" in p else base + ".edited.wav"
                if os.path.exists(f):
                    self.send(open(f, "rb").read(), "audio/wav")
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path == "/api/save":
                state["notes"] = body["notes"]
                json.dump({"sr": sr, "notes": body["notes"]}, open(base + ".notes.json", "w"), indent=1)
                self.send(json.dumps(dict(saved=base + ".notes.json")).encode())
            elif self.path == "/api/render":
                P = body.get("params", {})
                y, _ = render(x, sr, f0, body["notes"], P.get("speed", 0), P.get("humanize", 0), P.get("vibrato", 0),
                              P.get("formant", 0), P.get("flex", 0), P.get("throat", 0))
                sf.write(base + ".edited.wav", y, sr)
                self.send(json.dumps(dict(rendered=base + ".edited.wav", seconds=len(y) / sr)).encode())
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", port), H)  # loopback only
    print(f"ourtune editor: http://127.0.0.1:{srv.server_address[1]}/  (pid {os.getpid()}, Ctrl+C to stop)", flush=True)
    srv.serve_forever()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "edit":
        p = argparse.ArgumentParser(prog="ourtune edit")
        p.add_argument("cmd"), p.add_argument("inp")
        p.add_argument("--port", type=int, default=8765)
        p.add_argument("--key", default="C"), p.add_argument("--scale", default="major")
        a = p.parse_args(argv)
        return edit_server(a.inp, a.port, a.key, a.scale)
    if argv and argv[0] == "poly":  # detect polyphonic notes; optionally apply an edited notes file
        p = argparse.ArgumentParser(prog="ourtune poly")
        p.add_argument("cmd"), p.add_argument("inp")
        p.add_argument("--export-notes"), p.add_argument("--midi-out"), p.add_argument("--notes"), p.add_argument("--out")
        a = p.parse_args(argv)
        x, sr = load(a.inp)
        notes = json.load(open(a.notes))["notes"] if a.notes else poly_detect(x, sr)
        if a.export_notes:
            json.dump({"sr": sr, "poly": True, "notes": notes}, open(a.export_notes, "w"), indent=1)
        if a.midi_out:
            write_midi(notes, a.midi_out)
        if a.out:
            sf.write(a.out, poly_edit(x, sr, notes), sr)
        return print(f"{len(notes)} poly notes")
    p = argparse.ArgumentParser(prog="ourtune")
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--key", default="C")
    p.add_argument("--scale", default="major", help="|".join(SCALES) + " or custom semitone list e.g. 0,2,4,7,9")
    p.add_argument("--speed", type=float, default=0, help="retune ms: 0 = hard tune .. 400 natural")
    p.add_argument("--humanize", nargs="?", const=1.0, type=float, default=0.0)
    p.add_argument("--vibrato", type=float, default=0.0, help="0 flatten .. 1 keep original vibrato/drift")
    p.add_argument("--formant", nargs="+", default=["preserve"], help="preserve | shift N (semitones)")
    p.add_argument("--throat", type=float, default=0.0, help="throat length %%: + longer/deeper, - shorter/brighter (pitch untouched)")
    p.add_argument("--flex", type=float, default=0.0, help="Flex-Tune: only correct frames within this many cents of target")
    p.add_argument("--no-correct", action="store_true", help="keep sung pitch (for formant/timing/gain-only edits)")
    p.add_argument("--harmony", nargs="+", type=int, help="scale degrees, e.g. 3 5 -3 (third up, fifth up, third down)")
    p.add_argument("--stems", help="with --harmony: dir for per-voice wavs (out = mix)")
    p.add_argument("--midi", help="MIDI file = target notes")
    p.add_argument("--export-notes", help="write detected note blobs to JSON")
    p.add_argument("--notes", help="render from edited notes JSON (pitch, drift, tstart/tend, gain_db)")
    a = p.parse_args(argv)
    x, sr = load(a.inp)
    fs = float(a.formant[1]) if a.formant[0] == "shift" else 0.0
    notes = json.load(open(a.notes))["notes"] if a.notes else None
    y, notes, f0, _ = tune(x, sr, a.key, a.scale, a.speed, a.humanize, a.vibrato, fs, a.midi, notes, a.flex, a.throat, not a.no_correct)
    if a.harmony:
        stems, y = harmony(x, sr, f0, notes, a.key, a.scale, a.harmony, speed=a.speed, humanize=a.humanize, formant=fs, flex=a.flex, throat=a.throat)
        if a.stems:
            os.makedirs(a.stems, exist_ok=True)
            for d, s_ in zip(a.harmony, stems):
                sf.write(os.path.join(a.stems, f"harmony_{d}.wav"), s_, sr)
    sf.write(a.out, y, sr)
    if a.export_notes:
        json.dump({"sr": sr, "notes": notes}, open(a.export_notes, "w"), indent=1)
    print(f"{len(notes)} notes -> {a.out}")


if __name__ == "__main__":
    main()
