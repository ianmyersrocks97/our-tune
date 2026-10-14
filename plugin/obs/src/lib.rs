//! our-tune as a native OBS Studio audio filter (OBS 32 hosts VST2 only, not VST3).
//! Hand-written FFI for the few libobs entry points we need (layouts checked against libobs 32 headers);
//! linked with raw-dylib so no import library / OBS SDK is needed to build.
#![allow(non_camel_case_types, clippy::missing_safety_doc)]
use ourtune_dsp::{Params as Dsp, Tuner, KEY_NAMES, SCALE_NAMES};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

type obs_data_t = c_void;
type obs_properties_t = c_void;
type obs_property_t = c_void;
type obs_source_t = c_void;
type obs_module_t = c_void;

#[repr(C)]
struct obs_audio_data {
    data: [*mut f32; 8],
    frames: u32,
    timestamp: u64,
}
#[repr(C)]
struct obs_audio_info {
    samples_per_sec: u32,
    speakers: c_int,
}

/// prefix of struct obs_source_info up to `audio_mix` (libobs 32); obs_register_source_s is told this size
#[repr(C)]
struct obs_source_info {
    id: *const c_char,
    type_: c_int,
    output_flags: u32,
    get_name: Option<unsafe extern "C" fn(*mut c_void) -> *const c_char>,
    create: Option<unsafe extern "C" fn(*mut obs_data_t, *mut obs_source_t) -> *mut c_void>,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    get_width: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    get_height: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    get_defaults: Option<unsafe extern "C" fn(*mut obs_data_t)>,
    get_properties: Option<unsafe extern "C" fn(*mut c_void) -> *mut obs_properties_t>,
    update: Option<unsafe extern "C" fn(*mut c_void, *mut obs_data_t)>,
    activate: Option<unsafe extern "C" fn(*mut c_void)>,
    deactivate: Option<unsafe extern "C" fn(*mut c_void)>,
    show: Option<unsafe extern "C" fn(*mut c_void)>,
    hide: Option<unsafe extern "C" fn(*mut c_void)>,
    video_tick: Option<unsafe extern "C" fn(*mut c_void, f32)>,
    video_render: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    filter_video: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void>,
    filter_audio: Option<unsafe extern "C" fn(*mut c_void, *mut obs_audio_data) -> *mut obs_audio_data>,
    enum_active_sources: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void)>,
    save: Option<unsafe extern "C" fn(*mut c_void, *mut obs_data_t)>,
    load: Option<unsafe extern "C" fn(*mut c_void, *mut obs_data_t)>,
    mouse_click: *const c_void,
    mouse_move: *const c_void,
    mouse_wheel: *const c_void,
    focus: *const c_void,
    key_click: *const c_void,
    filter_remove: *const c_void,
    type_data: *mut c_void,
    free_type_data: *const c_void,
    audio_render: *const c_void,
    enum_all_sources: *const c_void,
    transition_start: *const c_void,
    transition_stop: *const c_void,
    get_defaults2: *const c_void,
    get_properties2: *const c_void,
    audio_mix: *const c_void,
}
unsafe impl Sync for obs_source_info {}

#[link(name = "obs", kind = "raw-dylib")]
extern "C" {
    fn obs_register_source_s(info: *const obs_source_info, size: usize);
    fn obs_get_audio_info(oai: *mut obs_audio_info) -> bool;
    fn obs_data_get_int(d: *mut obs_data_t, name: *const c_char) -> i64;
    fn obs_data_get_double(d: *mut obs_data_t, name: *const c_char) -> f64;
    fn obs_data_get_bool(d: *mut obs_data_t, name: *const c_char) -> bool;
    fn obs_data_set_default_int(d: *mut obs_data_t, name: *const c_char, v: i64);
    fn obs_data_set_default_double(d: *mut obs_data_t, name: *const c_char, v: f64);
    fn obs_data_set_default_bool(d: *mut obs_data_t, name: *const c_char, v: bool);
    fn obs_properties_create() -> *mut obs_properties_t;
    fn obs_properties_add_list(p: *mut obs_properties_t, name: *const c_char, desc: *const c_char, ty: c_int, fmt: c_int) -> *mut obs_property_t;
    fn obs_property_list_add_int(p: *mut obs_property_t, name: *const c_char, v: i64) -> usize;
    fn obs_properties_add_float_slider(p: *mut obs_properties_t, name: *const c_char, desc: *const c_char, min: f64, max: f64, step: f64) -> *mut obs_property_t;
    fn obs_properties_add_bool(p: *mut obs_properties_t, name: *const c_char, desc: *const c_char) -> *mut obs_property_t;
    fn blog(level: c_int, fmt: *const c_char, ...);
}

const COMBO_TYPE_LIST: c_int = 2;
const COMBO_FORMAT_INT: c_int = 1;
const SOURCE_TYPE_FILTER: c_int = 1;
const SOURCE_AUDIO: u32 = 1 << 1;
const LOG_INFO: c_int = 300;

macro_rules! c {
    ($s:expr) => {
        concat!($s, "\0").as_ptr() as *const c_char
    };
}

// settings shared between the UI thread (update) and the audio thread (filter_audio)
const N: usize = 9;
struct Filter {
    v: [AtomicU32; N],
    tuners: Vec<Tuner>,
    low: bool,
}
const K_KEY: usize = 0;
const K_SCALE: usize = 1;
const K_SPEED: usize = 2;
const K_HUMAN: usize = 3;
const K_FLEX: usize = 4;
const K_FORMANT: usize = 5;
const K_MIX: usize = 6;
const K_LOW: usize = 7;
const K_BYPASS: usize = 8;

unsafe fn load(f: &Filter, s: *mut obs_data_t) {
    let set = |i: usize, x: f32| f.v[i].store(x.to_bits(), Relaxed);
    set(K_KEY, obs_data_get_int(s, c!("key")) as f32);
    set(K_SCALE, obs_data_get_int(s, c!("scale")) as f32);
    set(K_SPEED, obs_data_get_double(s, c!("speed")) as f32);
    set(K_HUMAN, obs_data_get_double(s, c!("humanize")) as f32);
    set(K_FLEX, obs_data_get_double(s, c!("flex")) as f32);
    set(K_FORMANT, obs_data_get_double(s, c!("formant")) as f32);
    set(K_MIX, obs_data_get_double(s, c!("mix")) as f32);
    set(K_LOW, obs_data_get_bool(s, c!("low")) as u8 as f32);
    set(K_BYPASS, obs_data_get_bool(s, c!("bypass")) as u8 as f32);
}

unsafe extern "C" fn get_name(_: *mut c_void) -> *const c_char {
    c!("our-tune (pitch correction)")
}

unsafe extern "C" fn create(settings: *mut obs_data_t, _src: *mut obs_source_t) -> *mut c_void {
    let mut oai = obs_audio_info { samples_per_sec: 48000, speakers: 2 };
    obs_get_audio_info(&mut oai);
    let ch = match oai.speakers {
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 5,
        6 => 6,
        8 => 8,
        _ => 2,
    };
    let f = Box::new(Filter {
        v: Default::default(),
        tuners: (0..ch).map(|_| Tuner::new(oai.samples_per_sec as f32)).collect(),
        low: false,
    });
    load(&f, settings);
    Box::into_raw(f) as *mut c_void
}

unsafe extern "C" fn destroy(data: *mut c_void) {
    drop(Box::from_raw(data as *mut Filter));
}

unsafe extern "C" fn update(data: *mut c_void, settings: *mut obs_data_t) {
    load(&*(data as *mut Filter), settings);
}

unsafe extern "C" fn defaults(s: *mut obs_data_t) {
    obs_data_set_default_int(s, c!("key"), 0);
    obs_data_set_default_int(s, c!("scale"), 0);
    obs_data_set_default_double(s, c!("speed"), 20.0);
    obs_data_set_default_double(s, c!("humanize"), 0.0);
    obs_data_set_default_double(s, c!("flex"), 150.0);
    obs_data_set_default_double(s, c!("formant"), 0.0);
    obs_data_set_default_double(s, c!("mix"), 100.0);
    obs_data_set_default_bool(s, c!("low"), false);
    obs_data_set_default_bool(s, c!("bypass"), false);
}

unsafe extern "C" fn properties(_: *mut c_void) -> *mut obs_properties_t {
    let p = obs_properties_create();
    let key = obs_properties_add_list(p, c!("key"), c!("Key"), COMBO_TYPE_LIST, COMBO_FORMAT_INT);
    for (i, n) in KEY_NAMES.iter().enumerate() {
        obs_property_list_add_int(key, std::ffi::CString::new(*n).unwrap().as_ptr(), i as i64);
    }
    let sc = obs_properties_add_list(p, c!("scale"), c!("Scale"), COMBO_TYPE_LIST, COMBO_FORMAT_INT);
    for (i, n) in SCALE_NAMES.iter().enumerate() {
        obs_property_list_add_int(sc, std::ffi::CString::new(*n).unwrap().as_ptr(), i as i64);
    }
    obs_properties_add_float_slider(p, c!("speed"), c!("Retune speed, ms (0 = hard robot)"), 0.0, 400.0, 1.0);
    obs_properties_add_float_slider(p, c!("humanize"), c!("Humanize (0-1: sustained notes retune slower)"), 0.0, 1.0, 0.01);
    obs_properties_add_float_slider(p, c!("flex"), c!("Flex-Tune range, cents (150 = off)"), 10.0, 150.0, 1.0);
    obs_properties_add_float_slider(p, c!("formant"), c!("Formant / throat shift, semitones"), -12.0, 12.0, 0.1);
    obs_properties_add_float_slider(p, c!("mix"), c!("Mix % (100 = fully tuned)"), 0.0, 100.0, 1.0);
    obs_properties_add_bool(p, c!("low"), c!("Low voice range (down to 65 Hz, +10 ms latency)"));
    obs_properties_add_bool(p, c!("bypass"), c!("Bypass (keeps the delay)"));
    p
}

unsafe extern "C" fn filter_audio(data: *mut c_void, audio: *mut obs_audio_data) -> *mut obs_audio_data {
    let f = &mut *(data as *mut Filter);
    let g = |i: usize| f32::from_bits(f.v[i].load(Relaxed));
    let low = g(K_LOW) > 0.5;
    if low != f.low {
        f.low = low;
        for t in &mut f.tuners {
            t.set_low_voice(low);
        }
    }
    let d = Dsp {
        key: g(K_KEY) as u8,
        scale: g(K_SCALE) as u8,
        retune_ms: g(K_SPEED),
        humanize: g(K_HUMAN),
        flex_cents: g(K_FLEX),
        formant_st: g(K_FORMANT),
        mix: g(K_MIX) / 100.0,
        bypass: g(K_BYPASS) > 0.5,
    };
    let a = &mut *audio;
    for (ch, t) in f.tuners.iter_mut().enumerate() {
        let ptr = a.data[ch];
        if ptr.is_null() {
            continue;
        }
        let buf = std::slice::from_raw_parts_mut(ptr, a.frames as usize);
        for s in buf {
            *s = t.process(&d, *s);
        }
    }
    audio
}

static INFO: obs_source_info = obs_source_info {
    id: c!("our_tune_filter"),
    type_: SOURCE_TYPE_FILTER,
    output_flags: SOURCE_AUDIO,
    get_name: Some(get_name),
    create: Some(create),
    destroy: Some(destroy),
    get_width: None,
    get_height: None,
    get_defaults: Some(defaults),
    get_properties: Some(properties),
    update: Some(update),
    activate: None,
    deactivate: None,
    show: None,
    hide: None,
    video_tick: None,
    video_render: None,
    filter_video: None,
    filter_audio: Some(filter_audio),
    enum_active_sources: None,
    save: None,
    load: None,
    mouse_click: std::ptr::null(),
    mouse_move: std::ptr::null(),
    mouse_wheel: std::ptr::null(),
    focus: std::ptr::null(),
    key_click: std::ptr::null(),
    filter_remove: std::ptr::null(),
    type_data: std::ptr::null_mut(),
    free_type_data: std::ptr::null(),
    audio_render: std::ptr::null(),
    enum_all_sources: std::ptr::null(),
    transition_start: std::ptr::null(),
    transition_stop: std::ptr::null(),
    get_defaults2: std::ptr::null(),
    get_properties2: std::ptr::null(),
    audio_mix: std::ptr::null(),
};

static mut MODULE: *mut obs_module_t = std::ptr::null_mut();

#[no_mangle]
pub unsafe extern "C" fn obs_module_set_pointer(m: *mut obs_module_t) {
    MODULE = m;
}
#[no_mangle]
pub extern "C" fn obs_module_ver() -> u32 {
    (32 << 24) | (0 << 16) | 0 // built against libobs 32.0 headers
}
#[no_mangle]
pub unsafe extern "C" fn obs_module_load() -> bool {
    obs_register_source_s(&INFO, std::mem::size_of::<obs_source_info>());
    blog(LOG_INFO, c!("[our-tune] loaded (audio filter 'our_tune_filter')"));
    true
}
#[no_mangle]
pub extern "C" fn obs_module_name() -> *const c_char {
    c!("our-tune")
}
#[no_mangle]
pub extern "C" fn obs_module_description() -> *const c_char {
    c!("Real-time pitch correction audio filter (YIN + TD-PSOLA)")
}

#[allow(dead_code)]
fn _unused(_: &CStr) {}
