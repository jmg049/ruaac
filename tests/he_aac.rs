//! HE-AAC: spectral band replication and parametric stereo, on committed streams (two seconds and
//! less of synthetic signals, encoded with fdk-aac as ADTS, which does not signal either tool).

#![cfg(feature = "he-aac")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

mod common;

use std::path::Path;

use common::{adts_frames, diff, ffmpeg_available, ffmpeg_decode, match_channels};
use ruaac::{AacDecoder, AudioSpecificConfig, ChannelPosition, SbrSignal, SbrStatus};

/// Name, output rate, output channels, parametric stereo.
const STREAMS: [(&str, u32, usize, bool); 4] = [
    ("he_v1_stereo_44100", 44_100, 2, false),
    ("he_v1_mono_48000", 48_000, 1, false),
    ("he_v2_48000", 48_000, 2, true),
    ("he_v1_5.1_48000", 48_000, 6, false),
];

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.aac"))
}

/// The config that the ADTS headers give, and the access units.
fn open(data: &[u8]) -> (AudioSpecificConfig, Vec<&[u8]>) {
    let frames = adts_frames(data);
    let f = &frames[0];
    (
        AudioSpecificConfig::from_adts(f.profile, f.sampling_index, f.channel_config).unwrap(),
        frames.iter().map(|f| f.payload).collect(),
    )
}

/// The output of each access unit, planar.
fn decode(dec: &mut AacDecoder, units: &[&[u8]]) -> Vec<Vec<f32>> {
    let mut pcm = vec![0.0; dec.channels() * dec.frame_length()];
    units
        .iter()
        .map(|u| {
            dec.decode(u, &mut pcm).unwrap();
            pcm.clone()
        })
        .collect()
}

/// Channel `c` of the whole output.
fn channel(frames: &[Vec<f32>], channels: usize, c: usize) -> Vec<f32> {
    frames
        .iter()
        .flat_map(|f| f.chunks_exact(f.len() / channels).nth(c).unwrap().to_vec())
        .collect()
}

/// Amplitude of the tone at `hz`.
fn tone(x: &[f32], rate: u32, hz: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &v) in x.iter().enumerate() {
        let a = 2.0 * std::f64::consts::PI * hz * n as f64 / f64::from(rate);
        re += f64::from(v) * a.cos();
        im += f64::from(v) * a.sin();
    }
    2.0 * re.hypot(im) / x.len() as f64
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum()
}

#[test]
fn streams_decode_at_the_full_rate() {
    for (name, rate, channels, ps) in STREAMS {
        let data = std::fs::read(fixture(name)).unwrap();
        let (plain, units) = open(&data);
        assert_eq!(plain.sbr(), SbrSignal::NotSignalled);
        assert_eq!(plain.sample_rate() * 2, rate);

        // As ADTS describes it: the core alone, and the decoder says so.
        let mut core = AacDecoder::new(&plain).unwrap();
        let mut pcm = vec![0.0; core.channels() * 1024];
        let info = core.decode(units[0], &mut pcm).unwrap();
        assert_eq!((info.sbr, info.samples), (SbrStatus::NotDecoded, 1024), "{name}");

        let config = plain.detect_sbr(units.iter().copied()).unwrap();
        assert_eq!(config.sbr(), SbrSignal::Present { sample_rate: rate, ps }, "{name}");
        assert_eq!((config.output_sample_rate(), config.channels()), (rate, channels));
        let mut dec = AacDecoder::new(&config).unwrap();
        assert_eq!(
            (dec.sample_rate(), dec.frame_length(), dec.channels()),
            (rate, 2048, channels)
        );
        assert_eq!(dec.channel_layout(), config.channel_layout());
        let mut pcm = vec![0.0; channels * 2048];
        let info = dec.decode(units[0], &mut pcm).unwrap();
        assert_eq!((info.samples, info.channels, info.sample_rate), (2048, channels, rate));
        assert_eq!(info.sbr, SbrStatus::Decoded);
        assert!(dec.decode(units[1], &mut pcm[1..]).is_err(), "a short buffer");
    }
}

#[test]
fn high_band_and_stereo_image_are_rebuilt() {
    // Left 440 and 9000 Hz, right 660 and 11000 Hz. The core carries nothing above about 8 kHz.
    let data = std::fs::read(fixture("he_v1_stereo_44100")).unwrap();
    let (config, units) = open(&data);
    let config = config.detect_sbr(units.iter().copied()).unwrap();
    let frames = decode(&mut AacDecoder::new(&config).unwrap(), &units);
    let (left, right) = (channel(&frames, 2, 0), channel(&frames, 2, 1));
    let (left, right) = (&left[20_000..60_000], &right[20_000..60_000]);
    assert!((tone(left, 44_100, 440.0) / 0.25 - 1.0).abs() < 0.05);
    assert!((tone(right, 44_100, 660.0) / 0.25 - 1.0).abs() < 0.05);
    // A copied-up band has the energy of the original, not its exact frequencies.
    let above = |x: &[f32]| {
        (70..100)
            .map(|h| tone(&x[..4096], 44_100, f64::from(h) * 120.0).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    assert!(above(left) > 0.01, "{}", above(left));

    // Parametric stereo tells the channels apart from one.
    let data = std::fs::read(fixture("he_v2_48000")).unwrap();
    let (config, units) = open(&data);
    assert_eq!(config.channels(), 1);
    let config = config.detect_sbr(units.iter().copied()).unwrap();
    assert_eq!(
        config.channel_layout(),
        [ChannelPosition::FrontLeft, ChannelPosition::FrontRight]
    );
    let frames = decode(&mut AacDecoder::new(&config).unwrap(), &units);
    let (left, right) = (channel(&frames, 2, 0), channel(&frames, 2, 1));
    let (left, right) = (&left[20_000..60_000], &right[20_000..60_000]);
    let difference: Vec<f32> = left.iter().zip(right).map(|(l, r)| l - r).collect();
    assert!(energy(&difference) > 0.05 * energy(left));
}

#[test]
fn output_equals_ffmpeg() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not found; skipping");
        return;
    }
    for (name, _, channels, _) in STREAMS {
        let path = fixture(name);
        let data = std::fs::read(&path).unwrap();
        let (config, units) = open(&data);
        let config = config.detect_sbr(units.iter().copied()).unwrap();
        let mut ours = Vec::new();
        for frame in decode(&mut AacDecoder::new(&config).unwrap(), &units) {
            let n = frame.len() / channels;
            ours.extend(
                (0..n)
                    .flat_map(|i| (0..channels).map(move |c| (c, i)))
                    .map(|(c, i)| frame[c * n + i]),
            );
        }
        let mut theirs = ffmpeg_decode(&path, channels);
        if theirs.len() == 2 * ours.len() {
            // ffmpeg gives an unsignalled mono stream two equal channels, in case stereo follows.
            theirs = theirs.iter().step_by(2).copied().collect();
        }
        let theirs = match_channels(&ours, &theirs, channels);
        // The first unit's stereo factors start from different values.
        let skip = 2 * 2048 * channels;
        let d = diff(&ours[skip..], &theirs[skip..]);
        eprintln!("{name}: max abs {:e} snr {:.1} dB", d.max_abs, d.snr_db);
        assert_eq!(ours.len(), theirs.len(), "{name}");
        // Rounding differs most where a pure tone makes the prediction of 4.6.18.6.2 ill-conditioned.
        assert!(
            d.max_abs < 1e-3 && d.snr_db > 60.0,
            "{name}: {:e}, {:.1} dB",
            d.max_abs,
            d.snr_db
        );
    }
}

#[test]
fn signalling_decides_the_output() {
    let data = std::fs::read(fixture("he_v1_stereo_44100")).unwrap();
    let (plain, units) = open(&data);
    // Object type 5 over a 22.05 kHz stereo core, at 44.1 kHz and at the core's own rate.
    let explicit = |rate_index: u32| {
        let bits = (5 << 27) | (7 << 23) | (2 << 19) | (rate_index << 15) | (2 << 10);
        AudioSpecificConfig::parse(&bits.to_be_bytes()).unwrap()
    };
    let full = explicit(4);
    assert_eq!(full.output_sample_rate(), 44_100);
    let detected = plain.detect_sbr(units.iter().copied()).unwrap();
    let a = decode(&mut AacDecoder::new(&full).unwrap(), &units);
    assert_eq!(a, decode(&mut AacDecoder::new(&detected).unwrap(), &units));
    assert_eq!(full.detect_sbr(units.iter().copied()).unwrap(), full);

    let same = explicit(7);
    assert_eq!((same.output_sample_rate(), same.frame_length()), (22_050, 1024));
    let b = decode(&mut AacDecoder::new(&same).unwrap(), &units);
    // Both hold the same tone; the lower rate has every second sample's worth of it.
    let (a, b) = (channel(&a, 2, 0), channel(&b, 2, 0));
    assert_eq!(a.len(), 2 * b.len());
    let (x, y) = (
        tone(&a[20_000..60_000], 44_100, 440.0),
        tone(&b[10_000..30_000], 22_050, 440.0),
    );
    assert!((x / y - 1.0).abs() < 1e-3, "{x} {y}");

    // SBR data is enough to know the rate, also where its header has yet to come.
    let late = units[1..]
        .iter()
        .copied()
        .find(|u| plain.detect_sbr([*u]).unwrap().output_sample_rate() != 44_100);
    assert_eq!(late, None);

    // A config that rules SBR out is believed, and plain AAC-LC stays plain.
    let lc = AudioSpecificConfig::lc(22_050, 2).unwrap();
    assert_eq!(lc.detect_sbr(units.iter().copied()).unwrap(), lc);
    let data = std::fs::read(fixture("stereo_44100_nopns")).unwrap();
    let (plain, units) = open(&data);
    assert_eq!(plain.detect_sbr(units).unwrap(), plain);
}

#[test]
fn seeks_come_back_to_the_signal() {
    for (name, _, channels, _) in STREAMS {
        let data = std::fs::read(fixture(name)).unwrap();
        let (config, units) = open(&data);
        let config = config.detect_sbr(units.iter().copied()).unwrap();
        let mut dec = AacDecoder::new(&config).unwrap();
        let full = decode(&mut dec, &units);
        let preroll = dec.seek_preroll().min(units.len() - 2);
        let target = units.len() - 1;
        dec.reset();
        let part = decode(&mut dec, &units[target - preroll..]);
        // The noise differs, so the frames are close and equally loud, not equal.
        for c in 0..channels {
            let (a, b) = (
                channel(&part[preroll..], channels, c),
                channel(&full[target..], channels, c),
            );
            let (error, loud) = (a.iter().zip(&b).map(|(x, y)| x - y).collect::<Vec<_>>(), energy(&b));
            assert!(
                energy(&error) <= 0.1 * loud + 1e-9,
                "{name} {c}: {} {loud}",
                energy(&error)
            );
            assert!((energy(&a) - loud).abs() <= 0.1 * loud + 1e-9, "{name} {c}");
        }
    }
}

#[test]
fn damaged_streams_do_no_harm() {
    let mut random = 0x2545_F491u32;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random as usize
    };
    for (name, _, channels, _) in STREAMS {
        let data = std::fs::read(fixture(name)).unwrap();
        let (config, units) = open(&data);
        let config = config.detect_sbr(units.iter().copied()).unwrap();
        for _ in 0..20 {
            let mut dec = AacDecoder::new(&config).unwrap();
            let mut pcm = vec![0.0; channels * 2048];
            for unit in &units {
                let mut unit = unit.to_vec();
                for _ in 0..next() % 4 {
                    let at = next() % unit.len();
                    unit[at] ^= 1 << (next() % 8);
                }
                if next() % 16 == 0 {
                    unit.truncate(next() % unit.len());
                }
                if dec.decode(&unit, &mut pcm).is_ok() {
                    assert!(pcm.iter().all(|v| v.is_finite()), "{name}");
                }
            }
        }
    }
}
