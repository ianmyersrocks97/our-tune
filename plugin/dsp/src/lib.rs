//! our-tune realtime DSP core: YIN pitch tracking + TD-PSOLA resynthesis (clean-room, written from the
//! public algorithm descriptions). One mono `Tuner` per channel. `process` never allocates or locks.
//!
//! Timeline (absolute sample indices, `n` = newest input sample):
//!  * every HOP samples YIN measures pitch; the retune smoother turns it into a "shift in cents" record
//!    stamped with the time at the centre of the analysed window;
//!  * an epoch tracker follows the waveform (correlation against the previous period) so grains are
//!    phase consistent; epochs are NOT glottal pulses, just consistently phased cut points;
//!  * synthesis marks are laid at spacing P/ratio; each mark overlap-adds a Hann grain (2 periods) taken
//!    at the newest epoch <= mark; the shift for that mark is interpolated from the records at the mark's
//!    own time, so the correction lines up with the audio it corrects (no lag error on vibrato);
//!  * output = accumulated grains / accumulated window weight, read L samples behind the input.
//! Latency L = 2 * Pmax (+guard), Pmax = 1/fmin (100 Hz normal -> ~21 ms, 65 Hz low voice -> ~31 ms).

pub const FMIN: f32 = 100.0; // normal range floor: latency 2/FMIN
pub const FMIN_LOW: f32 = 55.0; // "low voice" range floor: latency 2/FMIN_LOW (was 65; 2026-10-14 vlog review: 3-14% of Ian's voiced frames sit under 75 Hz)
/// YIN energy gate (RMS of the 16 kHz copy). Was 0.004 (-48 dBFS): 22% of Ian's in-word 10 ms frames were below that.
pub const GATE_RMS: f32 = 0.0015;
pub const FMAX: f32 = 900.0;
pub const SCALE_NAMES: [&str; 9] = [
    "Chromatic", "Major", "Minor", "Harmonic minor", "Major pentatonic", "Minor pentatonic", "Blues", "Dorian",
    "Mixolydian",
];
const SCALES: [&[u8]; 9] = [
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    &[0, 2, 4, 5, 7, 9, 11],
    &[0, 2, 3, 5, 7, 8, 10],
    &[0, 2, 3, 5, 7, 8, 11],
    &[0, 2, 4, 7, 9],
    &[0, 3, 5, 7, 10],
    &[0, 3, 5, 6, 7, 10],
    &[0, 2, 3, 5, 7, 9, 10],
    &[0, 2, 4, 5, 7, 9, 10],
];
pub const KEY_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub key: u8,         // 0 = C .. 11 = B
    pub scale: u8,       // index into SCALE_NAMES
    pub retune_ms: f32,  // 0 = hard robot .. 400 natural
    pub humanize: f32,   // 0..1: sustained notes retune slower
    pub flex_cents: f32, // only snap pitch within this many cents of a scale note; >=150 = off
    pub formant_st: f32, // throat/formant shift, semitones
    pub mix: f32,        // 0 dry .. 1 wet
    pub bypass: bool,
}
impl Default for Params {
    fn default() -> Self {
        Params { key: 0, scale: 0, retune_ms: 20.0, humanize: 0.0, flex_cents: 150.0, formant_st: 0.0, mix: 1.0, bypass: false }
    }
}

const RING: usize = 1 << 14;
const RM: i64 = (RING - 1) as i64;
const NREC: usize = 64;
const NEP: usize = 64;
const YW: usize = 128; // YIN integration window (decimated samples)
const RW: i64 = 384; // full-rate refinement window

#[derive(Clone, Copy, Default)]
struct Rec {
    center: i64,
    shift: f32,
    period: f32,
}

pub struct Tuner {
    sr: f32,
    dec: usize,
    hop: i64,
    lat: i64,
    fmin: f32,
    pmax: f32,
    pdef: f32,
    n: i64,
    inp: Vec<f32>,
    acc: Vec<f32>,
    wsum: Vec<f32>,
    dec_ring: Vec<f32>,
    dn: i64,
    dacc: f32,
    dcount: usize,
    diff: Vec<f32>,
    cmnd: Vec<f32>,
    recs: [Rec; NREC],
    nrec: usize,
    eps: [i64; NEP],
    nep: usize,
    midi_hist: [(f32, f32); 3],
    nhist: usize,
    was_voiced: bool,
    target: i32,
    hold_ms: f32,
    shift: f32,
    cur_p: f32,
    mark_pos: f64,
}

impl Tuner {
    pub fn new(sr: f32) -> Self {
        let dec = ((sr / 16000.0).round() as usize).max(1);
        let pmax = sr / FMIN;
        let taumax = (sr / dec as f32 / FMIN_LOW) as usize + 3;
        let pdef = sr * 0.008;
        let mut t = Tuner {
            sr,
            dec,
            hop: (dec * 80) as i64,
            lat: (2.0 * pmax) as i64 + 24,
            fmin: FMIN,
            pmax,
            pdef,
            n: -1,
            inp: vec![0.0; RING],
            acc: vec![0.0; RING],
            wsum: vec![0.0; RING],
            dec_ring: vec![0.0; 2048],
            dn: 0,
            dacc: 0.0,
            dcount: 0,
            diff: vec![0.0; taumax],
            cmnd: vec![0.0; taumax],
            recs: [Rec::default(); NREC],
            nrec: 1,
            eps: [0; NEP],
            nep: 1,
            midi_hist: [(0.0, 0.0); 3],
            nhist: 0,
            was_voiced: false,
            target: 0,
            hold_ms: 0.0,
            shift: 0.0,
            cur_p: pdef,
            mark_pos: 0.0,
        };
        t.recs[0] = Rec { center: 0, shift: 0.0, period: pdef };
        t
    }
    /// samples of delay the host must compensate
    pub fn latency(&self) -> usize {
        self.lat as usize
    }
    /// low voice = floor 65 Hz instead of 100 Hz; raises latency, clears state (no allocation)
    pub fn set_low_voice(&mut self, low: bool) {
        let fmin = if low { FMIN_LOW } else { FMIN };
        if fmin == self.fmin {
            return;
        }
        self.fmin = fmin;
        self.pmax = self.sr / fmin;
        self.lat = (2.0 * self.pmax) as i64 + 24;
        self.reset();
    }
    /// clear all signal state (no allocation)
    pub fn reset(&mut self) {
        self.inp.fill(0.0);
        self.acc.fill(0.0);
        self.wsum.fill(0.0);
        self.dec_ring.fill(0.0);
        self.n = -1;
        self.dn = 0;
        self.dacc = 0.0;
        self.dcount = 0;
        self.nrec = 1;
        self.recs[0] = Rec { center: 0, shift: 0.0, period: self.pdef };
        self.nep = 1;
        self.eps[0] = 0;
        self.nhist = 0;
        self.was_voiced = false;
        self.shift = 0.0;
        self.cur_p = self.pdef;
        self.mark_pos = 0.0;
    }

    #[inline]
    fn x(&self, i: i64) -> f32 {
        self.inp[(i & RM) as usize]
    }
    #[inline]
    fn xi(&self, p: f64) -> f32 {
        let i = p.floor();
        let f = (p - i) as f32;
        let a = self.x(i as i64);
        a + (self.x(i as i64 + 1) - a) * f
    }
    fn rec(&self, k: usize) -> Rec {
        self.recs[(self.nrec - 1 - k) % NREC] // k = 0 newest
    }

    pub fn process(&mut self, p: &Params, x: f32) -> f32 {
        self.n += 1;
        let n = self.n;
        self.inp[(n & RM) as usize] = x;
        self.dacc += x;
        self.dcount += 1;
        if self.dcount == self.dec {
            let l = self.dec_ring.len() as i64;
            self.dec_ring[(self.dn % l) as usize] = self.dacc / self.dec as f32;
            self.dn += 1;
            self.dacc = 0.0;
            self.dcount = 0;
        }
        if n % self.hop == self.hop - 1 {
            self.analyze(p);
        }
        self.track_epochs();
        self.place_marks(p);
        let idx = n - self.lat;
        if idx < 0 {
            return 0.0;
        }
        let i = (idx & RM) as usize;
        let ws = self.wsum[i];
        let dry = self.inp[i];
        // where no/too few grains cover this sample (period jumps, tracker restarts) fall back to the delayed dry
        // signal instead of fading to silence (a dropout)
        let cov = (ws / 0.25).min(1.0);
        let wet = dry + (self.acc[i] / ws.max(0.25) - dry) * cov;
        self.acc[i] = 0.0;
        self.wsum[i] = 0.0;
        if p.bypass {
            dry
        } else {
            dry + (wet - dry) * p.mix.clamp(0.0, 1.0)
        }
    }

    /// YIN on the decimated signal, refined at full rate; then the retune smoother; pushes a record.
    fn analyze(&mut self, p: &Params) {
        let srd = self.sr / self.dec as f32;
        let taumax = (srd / self.fmin) as usize + 1;
        let taumin = ((srd / FMAX) as usize).max(2);
        let need = (YW + taumax) as i64;
        let hop_ms = self.hop as f32 / self.sr * 1000.0;
        let mut period = 0.0f32;
        if self.dn >= need {
            let l = self.dec_ring.len() as i64;
            let base = self.dn - need;
            let ring = &self.dec_ring;
            let g = |i: i64| ring[((base + i) % l) as usize];
            let mut energy = 0.0f32;
            for j in 0..need {
                let v = g(j);
                energy += v * v;
            }
            if (energy / need as f32).sqrt() > GATE_RMS {
                let d = &mut self.diff;
                d[0] = 0.0;
                for tau in 1..=taumax {
                    let mut s = 0.0f32;
                    for j in 0..YW as i64 {
                        let df = g(need - 1 - j) - g(need - 1 - j - tau as i64);
                        s += df * df;
                    }
                    d[tau] = s;
                }
                let c = &mut self.cmnd;
                c[0] = 1.0;
                let mut run = 0.0f32;
                for tau in 1..=taumax {
                    run += d[tau];
                    c[tau] = d[tau] * tau as f32 / run.max(1e-9);
                }
                let mut best = 0usize;
                let mut t = taumin;
                while t <= taumax {
                    if c[t] < 0.15 {
                        while t < taumax && c[t + 1] < c[t] {
                            t += 1;
                        }
                        best = t;
                        break;
                    }
                    t += 1;
                }
                if best == 0 {
                    let mut m = taumin;
                    for t in taumin..=taumax {
                        if c[t] < c[m] {
                            m = t;
                        }
                    }
                    if c[m] < 0.22 {
                        best = m;
                    }
                }
                if best > 0 {
                    period = self.refine(best);
                }
            }
        }
        let center = self.n - ((RW as f32 + period.max(self.pdef)) / 2.0) as i64;
        let mut voiced = period > 0.0;
        let mut midi = 0.0f32;
        if voiced {
            let m = 69.0 + 12.0 * (self.sr / period / 440.0).log2();
            self.midi_hist = [self.midi_hist[1], self.midi_hist[2], (m, period)];
            self.nhist = (self.nhist + 1).min(3);
            if self.nhist == 3 {
                let mut h = self.midi_hist;
                h.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                midi = h[1].0;
                period = h[1].1;
            } else {
                midi = m;
            }
        } else {
            self.nhist = 0;
        }
        if voiced && !(midi > 20.0) {
            voiced = false;
        }
        if voiced {
            let key = p.key as i32;
            let mask = scale_mask(p.scale);
            let (mut cand, mut bd) = (self.target, f32::MAX);
            let r = midi.round() as i32;
            for dn in -3..=3 {
                let nn = r + dn;
                if mask[(nn - key).rem_euclid(12) as usize] {
                    let dd = (midi - nn as f32).abs();
                    if dd < bd {
                        bd = dd;
                        cand = nn;
                    }
                }
            }
            let cur_ok = self.was_voiced && mask[(self.target - key).rem_euclid(12) as usize];
            if !cur_ok {
                self.target = cand;
                self.hold_ms = 0.0;
                self.shift = 0.0;
            } else if cand != self.target && (midi - self.target as f32).abs() - bd > 0.3 {
                // hysteresis: vibrato on a note boundary must not flip the target every hop
                self.target = cand;
                self.hold_ms = 0.0;
            }
            self.hold_ms += hop_ms;
            let mut err = (self.target as f32 - midi) * 100.0;
            if p.flex_cents < 149.5 {
                err *= ((p.flex_cents + 20.0 - err.abs()) / 20.0).clamp(0.0, 1.0);
            }
            let sustain = (self.hold_ms / 250.0).min(1.0);
            let tau = p.retune_ms + p.humanize * 200.0 * sustain;
            let al = if tau <= 0.5 { 1.0 } else { 1.0 - (-hop_ms / tau).exp() };
            self.shift += al * (err - self.shift);
            self.cur_p = period;
        } else {
            self.shift *= (-hop_ms / 15.0).exp();
        }
        self.was_voiced = voiced;
        let per = if voiced { period } else { self.pdef };
        self.recs[self.nrec % NREC] = Rec { center, shift: self.shift, period: per };
        self.nrec += 1;
    }

    /// full-rate refinement around a decimated-domain lag
    fn refine(&self, tau_d: usize) -> f32 {
        let t0 = (tau_d * self.dec) as i64;
        let lo = (t0 - self.dec as i64).max(2);
        let hi = t0 + self.dec as i64;
        let mut vals = [0.0f32; 16];
        let mut best = (f32::MAX, lo);
        for t in lo..=hi {
            let mut s = 0.0f32;
            for j in 0..RW {
                let df = self.x(self.n - j) - self.x(self.n - j - t);
                s += df * df;
            }
            if t - lo < 16 {
                vals[(t - lo) as usize] = s;
            }
            if s < best.0 {
                best = (s, t);
            }
        }
        let k = (best.1 - lo) as usize;
        let mut off = 0.0;
        if k > 0 && best.1 < hi && k + 1 < 16 {
            let (a, b, c) = (vals[k - 1], vals[k], vals[k + 1]);
            let den = a - 2.0 * b + c;
            if den > 1e-12 {
                off = 0.5 * (a - c) / den;
            }
        }
        best.1 as f32 + off
    }

    fn cur_period(&self) -> f32 {
        if self.was_voiced { self.cur_p } else { self.pdef }
    }

    /// follow the waveform: each new epoch = best match of the previous period's segment near last+P
    fn track_epochs(&mut self) {
        loop {
            let last = self.eps[(self.nep - 1) % NEP];
            let per = self.cur_period();
            let pred = last + per.round() as i64;
            let r = ((per * 0.25) as i64).max(2);
            let h = ((per * 0.3) as i64).max(8);
            if pred + r + h > self.n {
                break;
            }
            let mut e = pred;
            if self.was_voiced {
                let mut best = (f32::MIN, pred);
                for s in pred - r..=pred + r {
                    let (mut c, mut en) = (0.0f32, 1e-9f32);
                    for i in -h..=h {
                        let b = self.x(s + i);
                        c += self.x(last + i) * b;
                        en += b * b;
                    }
                    let sc = c / en.sqrt();
                    if sc > best.0 {
                        best = (sc, s);
                    }
                }
                e = best.1;
            }
            self.eps[self.nep % NEP] = e;
            self.nep += 1;
        }
    }

    fn place_marks(&mut self, p: &Params) {
        let f = 2f64.powf(p.formant_st.clamp(-12.0, 12.0) as f64 / 12.0);
        loop {
            let ts = self.mark_pos.round() as i64;
            if ts + self.rec(0).period.min(self.pmax * 1.1) as i64 > self.n {
                break;
            }
            let mut k = 0;
            while k + 1 < NREC.min(self.nrec) && self.rec(k).center > ts {
                k += 1;
            }
            let a = self.rec(k);
            let (shift, per) = if k == 0 {
                (a.shift, a.period)
            } else {
                let b = self.rec(k - 1);
                let t = ((ts - a.center) as f32 / (b.center - a.center).max(1) as f32).clamp(0.0, 1.0);
                (a.shift + (b.shift - a.shift) * t, a.period + (b.period - a.period) * t)
            };
            let ratio = 2f32.powf(shift / 1200.0).clamp(0.5, 2.0);
            let mut epoch = None;
            for j in 0..self.nep.min(NEP) {
                let v = self.eps[(self.nep - 1 - j) % NEP];
                if v <= ts {
                    epoch = Some(v);
                    break;
                }
            }
            if let Some(e) = epoch {
                let wo = ((per as f64 / f.max(1.0)) as i64).clamp(8, (self.pmax * 1.2) as i64);
                for j in -wo..=wo {
                    let w = 0.5 * (1.0 + (std::f32::consts::PI * j as f32 / wo as f32).cos());
                    let v = self.xi(e as f64 + j as f64 * f);
                    let i = ((ts + j) & RM) as usize;
                    self.acc[i] += w * v;
                    self.wsum[i] += w;
                }
            }
            self.mark_pos += (per / ratio) as f64;
        }
    }
}

/// scale degrees relative to the key; callers index with (note - key) mod 12
fn scale_mask(scale: u8) -> [bool; 12] {
    let mut m = [false; 12];
    for &d in SCALES[(scale as usize).min(SCALES.len() - 1)] {
        m[d as usize] = true;
    }
    m
}
