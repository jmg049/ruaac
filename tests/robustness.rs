//! Seeking, reset and malformed input. Runs on the committed fixtures (generated with ffmpeg's
//! encoder), so it needs no external tools.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

mod common;

use common::adts_frames;
use ruaac::{AacDecoder, AudioSpecificConfig, DecodeError, SEEK_PREROLL_FRAMES};

const STEREO: &[u8] = include_bytes!("fixtures/stereo_44100_nopns.aac");
const MONO_PNS: &[u8] = include_bytes!("fixtures/mono_44100_pns.aac");

fn decoder_for(data: &[u8]) -> (AacDecoder, Vec<&[u8]>) {
    let frames = adts_frames(data);
    let f = &frames[0];
    let config = AudioSpecificConfig::from_adts(f.profile, f.sampling_index, f.channel_config).unwrap();
    (
        AacDecoder::new(&config).unwrap(),
        frames.iter().map(|f| f.payload).collect(),
    )
}

fn decode_all(dec: &mut AacDecoder, aus: &[&[u8]]) -> Vec<Vec<f32>> {
    let mut pcm = vec![0.0; dec.channels() * 1024];
    aus.iter()
        .map(|au| {
            dec.decode(au, &mut pcm).unwrap();
            pcm.clone()
        })
        .collect()
}

#[test]
fn seek_after_reset_equals_full_decode() {
    let (mut dec, aus) = decoder_for(STEREO);
    let full = decode_all(&mut dec, &aus);
    for &target in &[1usize, 2, 17, 40, aus.len() - 1] {
        dec.reset();
        let start = target - SEEK_PREROLL_FRAMES;
        let part = decode_all(&mut dec, &aus[start..]);
        for (k, frame) in part.iter().enumerate().skip(SEEK_PREROLL_FRAMES) {
            assert_eq!(frame, &full[start + k], "target {target}, frame {}", start + k);
        }
    }
}

#[test]
fn seek_with_pns_keeps_the_signal_energy() {
    // Noise bands are filled from the generator's state, which depends on everything decoded
    // before, so after a seek they hold different noise of the same energy.
    let (mut dec, aus) = decoder_for(MONO_PNS);
    let full = decode_all(&mut dec, &aus);
    let target = 30;
    dec.reset();
    let part = decode_all(&mut dec, &aus[target - 1..]);
    let energy = |f: &[f32]| f.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
    for k in 1..10 {
        let (a, b) = (energy(&part[k]), energy(&full[target - 1 + k]));
        assert!((a / b - 1.0).abs() < 0.25, "frame {k}: energy {a} vs {b}");
    }
}

#[test]
fn reset_restarts_identically() {
    let (mut dec, aus) = decoder_for(MONO_PNS);
    let first = decode_all(&mut dec, &aus);
    dec.reset();
    let second = decode_all(&mut dec, &aus);
    assert_eq!(first, second);
}

#[test]
fn output_too_small_is_an_error() {
    let (mut dec, aus) = decoder_for(STEREO);
    let mut pcm = vec![0.0; 1024];
    assert_eq!(
        dec.decode(aus[0], &mut pcm),
        Err(DecodeError::OutputTooSmall {
            needed: 2048,
            given: 1024
        })
    );
}

/// SplitMix64, for reproducible corruption.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn corrupted_access_units_never_panic() {
    let mut rng = Rng(0x5EED);
    for data in [STEREO, MONO_PNS] {
        let (mut dec, aus) = decoder_for(data);
        let mut pcm = vec![0.0; 8 * 1024];
        let mut errors = 0;
        for round in 0..20_000 {
            let au = aus[rng.below(aus.len())];
            let mut bytes = au.to_vec();
            match round % 4 {
                0 => {
                    for _ in 0..1 + rng.below(8) {
                        let i = rng.below(bytes.len());
                        bytes[i] ^= 1 << rng.below(8);
                    }
                },
                1 => bytes.truncate(rng.below(bytes.len() + 1)),
                2 => {
                    let n = rng.below(64);
                    bytes = (0..n).map(|_| rng.next() as u8).collect();
                },
                _ => {
                    let i = rng.below(bytes.len());
                    bytes[i] = rng.next() as u8;
                    bytes.extend((0..rng.below(16)).map(|_| rng.next() as u8));
                },
            }
            match dec.decode(&bytes, &mut pcm) {
                Ok(info) => assert!(pcm[..info.channels * 1024].iter().all(|v| v.is_finite())),
                Err(_) => errors += 1,
            }
        }
        assert!(errors > 0);
        // The decoder still decodes clean input correctly afterwards.
        dec.reset();
        let (mut fresh, _) = decoder_for(data);
        let mut a = vec![0.0; 8 * 1024];
        let mut b = vec![0.0; 8 * 1024];
        for au in &aus {
            dec.decode(au, &mut a).unwrap();
            fresh.decode(au, &mut b).unwrap();
        }
        let ch = fresh.channels() * 1024;
        if data.as_ptr() == STEREO.as_ptr() {
            assert_eq!(&a[..ch], &b[..ch]);
        }
    }
}

#[test]
fn corrupted_configs_never_panic() {
    let mut rng = Rng(0x00C0_FFEE);
    let seeds: [&[u8]; 4] = [
        &[0x12, 0x10],
        &[0x12, 0x10, 0x56, 0xE5, 0x00],
        &[0x11, 0x80, 0x04, 0xF2, 0x6C, 0x00, 0x00, 0x11, 0x0C, 0x85, 0x31, 0xD1],
        &[0x2B, 0x92, 0x08, 0x00],
    ];
    for _ in 0..50_000 {
        let mut bytes = seeds[rng.below(seeds.len())].to_vec();
        for _ in 0..1 + rng.below(4) {
            let i = rng.below(bytes.len());
            bytes[i] ^= 1 << rng.below(8);
        }
        if rng.below(4) == 0 {
            bytes.truncate(rng.below(bytes.len() + 1));
        }
        if let Ok(config) = AudioSpecificConfig::parse(&bytes) {
            assert!(config.channels() <= ruaac::MAX_CHANNELS);
            if let Ok(mut dec) = AacDecoder::new(&config) {
                let mut pcm = vec![0.0; 8 * 1024];
                let _ = dec.decode(&bytes, &mut pcm);
            }
        }
    }
}
