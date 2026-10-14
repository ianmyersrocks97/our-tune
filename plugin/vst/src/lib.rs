//! our-tune VST3 + CLAP wrapper (nih-plug) around the shared ourtune_dsp core.
use nih_plug::prelude::*;
use ourtune_dsp::{Params as Dsp, Tuner};
use std::num::NonZeroU32;
use std::sync::Arc;

#[derive(Enum, PartialEq, Clone, Copy)]
enum Key {
    C, #[name = "C#"] Cs, D, #[name = "D#"] Ds, E, F, #[name = "F#"] Fs, G, #[name = "G#"] Gs, A, #[name = "A#"] As, B,
}
#[derive(Enum, PartialEq, Clone, Copy)]
enum Scale {
    Chromatic, Major, Minor,
    #[name = "Harmonic minor"] HarmonicMinor,
    #[name = "Major pentatonic"] MajorPent,
    #[name = "Minor pentatonic"] MinorPent,
    Blues, Dorian, Mixolydian,
}

#[derive(Params)]
struct OurTuneParams {
    #[id = "key"] key: EnumParam<Key>,
    #[id = "scale"] scale: EnumParam<Scale>,
    #[id = "speed"] retune: FloatParam,
    #[id = "human"] humanize: FloatParam,
    #[id = "flex"] flex: FloatParam,
    #[id = "formant"] formant: FloatParam,
    #[id = "mix"] mix: FloatParam,
    #[id = "low"] low_voice: BoolParam,
    #[id = "bypass"] bypass: BoolParam,
}

impl Default for OurTuneParams {
    fn default() -> Self {
        Self {
            key: EnumParam::new("Key", Key::C),
            scale: EnumParam::new("Scale", Scale::Chromatic),
            retune: FloatParam::new("Retune speed", 20.0, FloatRange::Skewed { min: 0.0, max: 400.0, factor: FloatRange::skew_factor(-1.5) })
                .with_unit(" ms").with_step_size(1.0),
            humanize: FloatParam::new("Humanize", 0.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit(" %").with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            flex: FloatParam::new("Flex-Tune range", 150.0, FloatRange::Linear { min: 10.0, max: 150.0 })
                .with_unit(" cents").with_value_to_string(Arc::new(|v| if v >= 149.5 { "off".into() } else { format!("{v:.0}") })),
            formant: FloatParam::new("Formant shift", 0.0, FloatRange::Linear { min: -12.0, max: 12.0 })
                .with_unit(" st").with_step_size(0.1),
            mix: FloatParam::new("Mix", 1.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            low_voice: BoolParam::new("Low voice range", false),
            bypass: BoolParam::new("Bypass", false).make_bypass(),
        }
    }
}

struct OurTune {
    params: Arc<OurTuneParams>,
    tuners: Vec<Tuner>,
    low: bool,
}
impl Default for OurTune {
    fn default() -> Self {
        Self { params: Arc::new(OurTuneParams::default()), tuners: Vec::new(), low: false }
    }
}

impl Plugin for OurTune {
    const NAME: &'static str = "our-tune";
    const VENDOR: &'static str = "MYR5 Studio";
    const URL: &'static str = "https://github.com/";
    const EMAIL: &'static str = "ianmyersrocks97@gmail.com";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout { main_input_channels: NonZeroU32::new(1), main_output_channels: NonZeroU32::new(1), ..AudioIOLayout::const_default() },
        AudioIOLayout { main_input_channels: NonZeroU32::new(2), main_output_channels: NonZeroU32::new(2), ..AudioIOLayout::const_default() },
    ];
    type SysExMessage = ();
    type BackgroundTask = ();
    fn params(&self) -> Arc<dyn Params> { self.params.clone() }

    fn initialize(&mut self, layout: &AudioIOLayout, cfg: &BufferConfig, ctx: &mut impl InitContext<Self>) -> bool {
        let ch = layout.main_input_channels.map_or(1, |c| c.get()) as usize;
        self.low = self.params.low_voice.value();
        self.tuners = (0..ch).map(|_| { let mut t = Tuner::new(cfg.sample_rate); t.set_low_voice(self.low); t }).collect();
        ctx.set_latency_samples(self.tuners[0].latency() as u32);
        true
    }
    fn reset(&mut self) { for t in &mut self.tuners { t.reset(); } }

    fn process(&mut self, buffer: &mut Buffer, _aux: &mut AuxiliaryBuffers, ctx: &mut impl ProcessContext<Self>) -> ProcessStatus {
        let p = &self.params;
        let low = p.low_voice.value();
        if low != self.low {
            self.low = low;
            for t in &mut self.tuners { t.set_low_voice(low); }
            ctx.set_latency_samples(self.tuners[0].latency() as u32);
        }
        let d = Dsp {
            key: p.key.value() as u8,
            scale: p.scale.value() as u8,
            retune_ms: p.retune.value(),
            humanize: p.humanize.value(),
            flex_cents: p.flex.value(),
            formant_st: p.formant.value(),
            mix: p.mix.value(),
            bypass: p.bypass.value(),
        };
        for (ch, samples) in buffer.as_slice().iter_mut().enumerate() {
            let t = &mut self.tuners[ch];
            for s in samples.iter_mut() { *s = t.process(&d, *s); }
        }
        ProcessStatus::Normal
    }
}

impl ClapPlugin for OurTune {
    const CLAP_ID: &'static str = "studio.myr5.our-tune";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Low-latency monophonic pitch correction (YIN + TD-PSOLA)");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[ClapFeature::AudioEffect, ClapFeature::PitchShifter, ClapFeature::Mono, ClapFeature::Stereo];
}
impl Vst3Plugin for OurTune {
    const VST3_CLASS_ID: [u8; 16] = *b"MYR5ourtuneAutoT";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Fx, Vst3SubCategory::PitchShift];
}

nih_export_clap!(OurTune);
nih_export_vst3!(OurTune);
