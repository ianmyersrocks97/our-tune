//! Regression check: voiced input must never collapse to silence in the output (vlog review 2026-10-14).
use ourtune_dsp::*;

fn synth(sr: f32, secs: f32) -> Vec<f32> {
    // harmonic "voice", pitch glides 110 -> 220 Hz and back, with a short quiet gap in the middle
    let n = (sr * secs) as usize;
    let mut ph = 0.0f32;
    (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            let f = 110.0 + 110.0 * (0.5 - 0.5 * (std::f32::consts::TAU * t / secs).cos());
            ph += std::f32::consts::TAU * f / sr;
            let mut y = 0.0;
            for h in 1..12 {
                y += (h as f32 * ph).sin() / h as f32;
            }
            let g = if (t > secs * 0.5) && (t < secs * 0.5 + 0.05) { 0.02 } else { 1.0 };
            0.3 * y * g
        })
        .collect()
}

/// count 2 ms blocks where the input is loud but the output has collapsed to < 10% of it
fn collapses(p: &Params, low: bool) -> usize {
    let sr = 48000.0;
    let x = synth(sr, 4.0);
    let mut t = Tuner::new(sr);
    t.set_low_voice(low);
    let lat = t.latency();
    let mut y = Vec::new();
    for i in 0..x.len() + lat {
        y.push(t.process(p, if i < x.len() { x[i] } else { 0.0 }));
    }
    let y = &y[lat..];
    let b = 96;
    let skip = 4800; // warm-up
    let mut bad = 0;
    for k in (skip / b)..(x.len() / b) {
        let r = |v: &[f32]| (v[k * b..(k + 1) * b].iter().map(|s| s * s).sum::<f32>() / b as f32).sqrt();
        let (ri, ro) = (r(&x), r(y));
        if ri > 0.05 && ro < 0.1 * ri {
            bad += 1;
        }
    }
    bad
}

#[test]
fn no_dropouts_on_voiced_input() {
    for formant in [0.0f32, 2.7, 6.0, 12.0, -6.0] {
        for retune in [0.0f32, 40.0] {
            let p = Params { scale: 6, retune_ms: retune, formant_st: formant, ..Params::default() };
            let bad = collapses(&p, true);
            eprintln!("formant {formant:5.1} retune {retune:4.0}: collapsed 2 ms blocks = {bad}");
            assert_eq!(bad, 0, "dropouts at formant {formant} retune {retune}");
        }
    }
}
