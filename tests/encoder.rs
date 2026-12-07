//! Encoder: round trips through ruaac's own decoder and ffmpeg's.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

mod common;

use common::*;
use ruaac::{ENCODER_DELAY, EncoderOptions};

fn sine_sweep(rate: u32, channels: usize, frames: usize) -> Vec<f32> {
    let mut pcm = vec![0.0f32; channels * frames];
    for c in 0..channels {
        for n in 0..frames {
            let t = n as f32 / rate as f32;
            let f0 = 200.0 + 100.0 * c as f32;
            let click = if (n % 13_000) < 40 {
                0.5 * (n as f32 * 0.9).sin()
            } else {
                0.0
            };
            pcm[c * frames + n] = 0.3 * (2.0 * std::f32::consts::PI * (f0 + 400.0 * t) * t).sin() + click;
        }
    }
    pcm
}

fn snr_db(reference: &[f32], test: &[f32]) -> f64 {
    let mut s = 0.0f64;
    let mut e = 0.0f64;
    for (a, b) in reference.iter().zip(test) {
        s += (*a as f64).powi(2);
        e += ((a - b) as f64).powi(2);
    }
    10.0 * (s / e.max(1e-30)).log10()
}

/// Decodes with ruaac and returns planar output with priming and padding removed.
fn decode_trimmed(config: &ruaac::AudioSpecificConfig, aus: &[Vec<u8>], frames: usize) -> Vec<f32> {
    let (channels, interleaved) = ruaac_decode_aus(&config.to_bytes(), aus);
    let total = interleaved.len() / channels;
    assert_eq!(total, aus.len() * 1024);
    let p = planar(&interleaved, channels);
    let mut out = Vec::new();
    for c in 0..channels {
        out.extend_from_slice(&p[c * total + ENCODER_DELAY..c * total + ENCODER_DELAY + frames]);
    }
    out
}

#[test]
fn round_trip_is_frame_exact_and_close() {
    for &(rate, channels, bitrate) in &[(44100u32, 1usize, 64_000u32), (48000, 2, 128_000), (32000, 2, 96_000)] {
        for &frames in &[1usize, 1000, 1024, 1025, 48_000] {
            let pcm = sine_sweep(rate, channels, frames);
            let (config, aus, padding) = ruaac_encode(
                &pcm,
                channels,
                frames,
                &EncoderOptions::new(rate, channels).bitrate(bitrate),
            );
            assert_eq!(
                aus.len() as u64 * 1024,
                ENCODER_DELAY as u64 + frames as u64 + padding,
                "{rate} {channels} {frames}"
            );
            assert!(padding < 1024);
            let out = decode_trimmed(&config, &aus, frames);
            if frames >= 48_000 {
                let snr = snr_db(&pcm, &out);
                eprintln!(
                    "{rate} Hz {channels} ch {bitrate} b/s: SNR {snr:.1} dB, {} bytes",
                    aus.iter().map(Vec::len).sum::<usize>()
                );
                assert!(snr > 10.0, "snr {snr}");
            }
        }
    }
}

/// ffmpeg decodes ruaac's streams without errors and to the same samples as ruaac's decoder.
#[test]
fn ffmpeg_decodes_our_streams_identically() {
    if !ffmpeg_available() {
        return;
    }
    let mut inputs: Vec<(String, u32, usize, Vec<f32>)> = Vec::new();
    for &(rate, ch) in &[
        (44100u32, 1usize),
        (48000, 2),
        (16000, 1),
        (22050, 2),
        (96000, 2),
        (8000, 1),
    ] {
        inputs.push((
            format!("sweep_{rate}_{ch}"),
            rate,
            ch,
            sine_sweep(rate, ch, rate as usize * 3),
        ));
    }
    let real = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../audio_samples_qoe/visqol/testdata/conformance_testdata_subset/castanets48_stereo.wav");
    if real.exists() {
        let x = ffmpeg_read(&real, &[]);
        let frames = x.len() / 2;
        inputs.push(("castanets".into(), 48000, 2, planar(&x, 2)));
        let _ = frames;
    }
    let six: Vec<f32> = (0..6)
        .flat_map(|c| {
            sine_sweep(48000, 1, 96000)
                .into_iter()
                .map(move |v| v * (0.5 + 0.1 * c as f32))
        })
        .collect();
    inputs.push(("sweep_48000_6".into(), 48000, 6, six));
    for (name, rate, ch, pcm) in inputs {
        let frames = pcm.len() / ch;
        for bitrate in [32_000u32 * ch as u32, 64_000 * ch as u32, 160_000 * ch as u32] {
            let opts = EncoderOptions::new(rate, ch).bitrate(bitrate.min(rate * ch as u32 * 5));
            let (config, aus, _) = ruaac_encode(&pcm, ch, frames, &opts);
            let adts = adts_wrap(&config, &aus);
            let path = scratch().join(format!("ruaac_enc_{name}_{bitrate}.aac"));
            std::fs::write(&path, &adts).unwrap();
            let (_, ours) = ruaac_decode(&adts);
            let theirs = match_channels(&ours, &ffmpeg_decode(&path, ch), ch);
            let d = diff(&ours, &theirs);
            let secs = frames as f64 / rate as f64;
            eprintln!(
                "{name} {bitrate}: {:.0} b/s actual, ffmpeg max abs diff {:e}",
                adts.len() as f64 * 8.0 / secs,
                d.max_abs
            );
            assert_eq!(d.len_a, d.len_b, "{name}");
            // TNS filters are recursive, so float rounding differences between the two decoders
            // grow slightly in TNS frames.
            assert!(d.max_abs < 5e-4, "{name} {bitrate}: {:e}", d.max_abs);
        }
    }
}

#[test]
fn rejects_bad_options_and_input() {
    use ruaac::{AacEncoder, EncodeError};
    assert_eq!(
        AacEncoder::new(&EncoderOptions::new(44_000, 2)).err(),
        Some(EncodeError::InvalidSampleRate)
    );
    assert_eq!(
        AacEncoder::new(&EncoderOptions::new(44_100, 7)).err(),
        Some(EncodeError::InvalidChannels)
    );
    assert_eq!(
        AacEncoder::new(&EncoderOptions::new(44_100, 0)).err(),
        Some(EncodeError::InvalidChannels)
    );
    assert_eq!(
        AacEncoder::new(&EncoderOptions::new(44_100, 2).bitrate(1000)).err(),
        Some(EncodeError::InvalidBitrate)
    );
    assert_eq!(
        AacEncoder::new(&EncoderOptions::new(44_100, 1).bitrate(10_000_000)).err(),
        Some(EncodeError::InvalidBitrate)
    );
    assert_eq!(
        AacEncoder::new(&EncoderOptions::new(44_100, 1).quality(0)).err(),
        Some(EncodeError::InvalidBitrate)
    );
    let mut enc = AacEncoder::new(&EncoderOptions::new(44_100, 2)).unwrap();
    let mut out = Vec::new();
    assert_eq!(enc.encode(&[0.0; 3], &mut out), Err(EncodeError::InvalidInput));
    assert_eq!(enc.encode(&[0.0; 4096], &mut out), Err(EncodeError::InvalidInput));
    assert_eq!(enc.encode(&[], &mut out), Err(EncodeError::InvalidInput));
    enc.encode(&[0.0; 100], &mut out).unwrap();
    assert_eq!(enc.encode(&[0.0; 2048], &mut out), Err(EncodeError::InvalidInput));
}

/// Non-finite and out-of-range input encodes to a valid stream without panicking.
#[test]
fn hostile_input_encodes_to_a_valid_stream() {
    let frames = 8192;
    let mut pcm: Vec<f32> = (0..2 * frames)
        .map(|i| ((i * 7919) % 1000) as f32 / 100.0 - 5.0)
        .collect();
    pcm[10] = f32::NAN;
    pcm[5000] = f32::INFINITY;
    pcm[9000] = f32::NEG_INFINITY;
    pcm[12000] = 1e30;
    for opts in [
        EncoderOptions::new(48000, 2).bitrate(64_000),
        EncoderOptions::new(48000, 2).quality(10),
    ] {
        let (config, aus, _) = ruaac_encode(&pcm, 2, frames, &opts);
        let (_, out) = ruaac_decode_aus(&config.to_bytes(), &aus);
        assert!(out.iter().all(|v| v.is_finite()));
        for au in &aus {
            assert!(au.len() * 8 <= 6144 * 2);
        }
    }
}

/// Multichannel layouts and quality mode round trip.
#[test]
fn multichannel_and_quality_round_trip() {
    for &ch in &[3usize, 4, 5, 6, 8] {
        let frames = 20_000;
        let pcm: Vec<f32> = (0..ch)
            .flat_map(|c| {
                sine_sweep(48000, 1, frames)
                    .into_iter()
                    .map(move |v| v * (0.4 + 0.1 * c as f32))
            })
            .collect();
        for opts in [
            EncoderOptions::new(48000, ch),
            EncoderOptions::new(48000, ch).quality(5),
        ] {
            let (config, aus, padding) = ruaac_encode(&pcm, ch, frames, &opts);
            assert_eq!(config.channels(), ch);
            assert_eq!(aus.len() as u64 * 1024, (ENCODER_DELAY + frames) as u64 + padding);
            let out = decode_trimmed(&config, &aus, frames);
            // The LFE channel (last, for 6 and 8 channels) is band-limited; check the others.
            let full = if ch >= 6 { ch - 1 } else { ch };
            let snr = snr_db(&pcm[..full * frames], &out[..full * frames]);
            assert!(snr > 8.0, "{ch} channels {opts:?}: snr {snr}");
        }
    }
}

/// Regression (fuzz finding): one huge sample in quality mode made an access unit larger than
/// the 6144 bits per channel the decoder buffer allows.
#[test]
fn huge_sample_in_quality_mode_fits_the_decoder_buffer() {
    let pcm = [f32::from_bits(0xCFFF_FFFF)];
    let (config, aus, _) = ruaac_encode(&pcm, 1, 1, &EncoderOptions::new(16000, 1).quality(8));
    for au in &aus {
        assert!(au.len() * 8 <= 6144, "{} bits", au.len() * 8);
    }
    let (_, out) = ruaac_decode_aus(&config.to_bytes(), &aus);
    assert!(out.iter().all(|v| v.is_finite()));
}
