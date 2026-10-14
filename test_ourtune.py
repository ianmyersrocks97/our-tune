import numpy as np
from demo import synth, measure, SR
from ourtune import tune, scale_pcs


def test_hard_tune_within_10_cents():
    pcs = scale_pcs("C", "major")
    x, _ = synth([(60.35, .6), (63.7, .6), (67.25, .6), (68.6, .6)])
    y, notes, _, _ = tune(x, SR, "C", "major", speed=0, vibrato=0)
    before, after = measure(x, pcs), measure(y, pcs)
    assert len(notes) >= 4
    assert np.percentile(after, 90) <= 10, (np.percentile(after, 90), after.mean())  # p90 skips glide frames
    assert np.median(after) <= 5 and after.mean() < before.mean()


# ---- extended features: one small check each ----
import json, librosa, pyworld as pw
from ourtune import render, detect, harmony, poly_detect, poly_edit, write_midi, read_midi, segment, auto_notes

STEADY = [(60.0, .7), (62.0, .7), (64.0, .7)]


def med_midi(y, t0, t1):
    f0, _ = pw.harvest(y.astype(np.float64), SR, frame_period=5.0)
    f = f0[int(t0 * 200):int(t1 * 200)]
    return float(np.median(librosa.hz_to_midi(f[f > 0])))


def env_centroid(y):
    x64 = y.astype(np.float64)
    f0, t = pw.harvest(x64, SR, frame_period=5.0)
    sp = pw.cheaptrick(x64, f0, t, SR)[f0 > 0].mean(0)
    fr = np.linspace(0, SR / 2, len(sp))
    return float((fr * sp).sum() / sp.sum())


def test_flex_tune_leaves_far_notes_alone():
    pcs = scale_pcs("C", "major")
    x, _ = synth([(60.2, .6), (61.4, .6)], vib_cents=0)  # 20c off C vs 60c off D
    y = tune(x, SR, speed=0, vibrato=0, flex=40)[0]
    assert abs(med_midi(y, .2, .5) - 60) < .06            # near note snapped
    assert abs(med_midi(y, .8, 1.1) - 61.4) < .06         # far note untouched
    y2 = tune(x, SR, speed=0, vibrato=0)[0]
    assert abs(med_midi(y2, .8, 1.1) - 62) < .06           # without flex it is corrected


def test_formant_and_throat_move_envelope_not_pitch():
    x, _ = synth(STEADY, vib_cents=0)
    c0 = env_centroid(tune(x, SR, correct=False)[0])
    up = tune(x, SR, correct=False, formant=4)[0]
    dn = tune(x, SR, correct=False, throat=25)[0]  # longer tract = formants down
    assert env_centroid(up) > c0 * 1.1 and env_centroid(dn) < c0 * .92
    assert abs(med_midi(up, .2, .6) - 60) < .1 and abs(med_midi(dn, .2, .6) - 60) < .1


def test_timing_edit_moves_note():
    x, _ = synth(STEADY, vib_cents=0)
    f0 = detect(x, SR)
    notes = segment(*auto_notes(f0, scale_pcs("C", "major")))
    notes[2].update(tstart=notes[2]["start"] + .4, tend=notes[2]["end"] + .5)  # E: starts 0.4 s later, 0.1 s longer
    y = render(x, SR, f0, notes, vibrato=1)[0]
    assert abs(len(y) / SR - (len(x) / SR + .5)) < .02
    assert abs(med_midi(y, 1.0, 1.3) - 62) < .1            # D now holds through where E used to start (1.4)
    assert abs(med_midi(y, 2.0, 2.4) - 64) < .1


def test_gain_edit_in_db():
    x, _ = synth(STEADY, vib_cents=0)
    f0 = detect(x, SR)
    notes = segment(*auto_notes(f0, scale_pcs("C", "major")))
    notes[1]["gain_db"] = -6
    y, y0 = render(x, SR, f0, notes, vibrato=1)[0], render(x, SR, f0, segment(*auto_notes(f0, scale_pcs("C", "major"))), vibrato=1)[0]
    rms = lambda a, t0, t1: np.sqrt(np.mean(a[int(t0 * SR):int(t1 * SR)] ** 2))
    assert abs(20 * np.log10(rms(y, .9, 1.2) / rms(y0, .9, 1.2)) + 6) < .7
    assert abs(20 * np.log10(rms(y, .2, .5) / rms(y0, .2, .5))) < .3


def test_harmony_diatonic_third_and_fifth():
    x, _ = synth(STEADY, vib_cents=0)
    f0 = detect(x, SR)
    notes = segment(*auto_notes(f0, scale_pcs("C", "major")))
    stems, mix = harmony(x, SR, f0, notes, degrees=(3, 5, -3))
    want = {0: (64, 65, 67), 1: (67, 69, 71), 2: (57, 59, 60)}  # C,D,E -> third up E,F,G | fifth up G,A,B | third below A,B,C
    for v, w in want.items():
        for k, (t0, t1) in enumerate([(.2, .5), (.9, 1.2), (1.6, 1.9)]):
            assert abs(med_midi(stems[v], t0, t1) - w[k]) < .2, (v, k)
    assert np.abs(mix).max() <= 1.0


def chord(midis, dur=1.0, extra=()):
    t = np.arange(int(dur * SR)) / SR
    y = sum(sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * h * t) / h for h in range(1, 7)) for m in midis)
    return (0.3 * y / np.abs(y).max()).astype(np.float32)


def test_poly_detect_chord_midi_and_move_note(tmp_path):
    x = chord([60, 64, 67], 1.2)
    notes = poly_detect(x, SR)
    assert sorted({n["pitch"] for n in notes}) == [60, 64, 67], notes
    write_midi(notes, str(tmp_path / "t.mid"))
    assert sorted(p for _, _, p in read_midi(str(tmp_path / "t.mid"))) == [60, 64, 67]
    e = next(n for n in notes if n["pitch"] == 64)
    e["pitch"] = 65
    y = poly_edit(x, SR, notes)
    assert sorted({n["pitch"] for n in poly_detect(y, SR)}) == [60, 65, 67]
