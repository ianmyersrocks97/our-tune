//! offline harness: runs the exact realtime DSP over a wav (mono mix), compensates latency, writes a wav.
//! usage: harness in.wav out.wav [key=C] [scale=Major] [retune=0] [humanize=0] [flex=150] [formant=0] [mix=1]
use ourtune_dsp::*;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut r = hound::WavReader::open(&a[1]).expect("open");
    let spec = r.spec();
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => {
            let m = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.unwrap() as f32 / m).collect()
        }
    };
    let x: Vec<f32> = raw.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    let mut p = Params::default();
    let mut low = false;
    for kv in &a[3..] {
        let (k, v) = kv.split_once('=').unwrap();
        match k {
            "key" => p.key = KEY_NAMES.iter().position(|n| *n == v).expect("key") as u8,
            "scale" => p.scale = SCALE_NAMES.iter().position(|n| n.eq_ignore_ascii_case(v)).expect("scale") as u8,
            "retune" => p.retune_ms = v.parse().unwrap(),
            "humanize" => p.humanize = v.parse().unwrap(),
            "flex" => p.flex_cents = v.parse().unwrap(),
            "formant" => p.formant_st = v.parse().unwrap(),
            "low" => low = v == "1",
            "mix" => p.mix = v.parse().unwrap(),
            _ => panic!("unknown {k}"),
        }
    }
    let mut t = Tuner::new(spec.sample_rate as f32);
    t.set_low_voice(low);
    let lat = t.latency();
    let t0 = Instant::now();
    let mut y = Vec::with_capacity(x.len());
    for i in 0..x.len() + lat {
        y.push(t.process(&p, if i < x.len() { x[i] } else { 0.0 }));
    }
    let dt = t0.elapsed().as_secs_f64();
    let y = &y[lat..];
    let dur = x.len() as f64 / spec.sample_rate as f64;
    eprintln!("sr {} latency {} samples = {:.1} ms; {:.2}s audio in {:.3}s ({:.1}x realtime, {:.2}% of one core)",
        spec.sample_rate, lat, lat as f64 * 1000.0 / spec.sample_rate as f64, dur, dt, dur / dt, dt / dur * 100.0);
    let mut w = hound::WavWriter::create(&a[2], hound::WavSpec { channels: 1, sample_rate: spec.sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int }).unwrap();
    for s in y {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap();
    }
    w.finalize().unwrap();
}
