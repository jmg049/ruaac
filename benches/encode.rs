//! Encode speed: ten minutes of stereo 44.1 kHz at 128 kb/s through ruaac from memory, and the
//! same PCM through `ffmpeg -c:a aac -b:a 128k` (its native encoder), in one Criterion run.
//!
//! The input is the ViSQOL guitar recording from the sibling `audio_samples_qoe` checkout looped
//! to ten minutes, or a synthetic signal without it. Without ffmpeg only ruaac is measured.
//!
//! `cargo bench --bench encode`

// `criterion_group!` generates an undocumented function.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use ruaac::{AacEncoder, EncoderOptions};

type BoxError = Box<dyn std::error::Error>;

const RATE: u32 = 44_100;
const SECONDS: usize = 600;

fn ffmpeg_ok() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Interleaved stereo input, from the test recording when available.
fn input() -> Result<(Vec<f32>, Option<PathBuf>), BoxError> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bench-data");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("stereo_44100_10min.f32");
    let real = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../audio_samples_qoe/visqol/testdata/conformance_testdata_subset/guitar48_stereo.wav");
    if !path.exists() && real.exists() && ffmpeg_ok() {
        let status = Command::new("ffmpeg")
            .args(["-y", "-hide_banner", "-loglevel", "error", "-stream_loop", "-1", "-i"])
            .arg(&real)
            .args(["-t", "600", "-ar", "44100", "-ac", "2", "-f", "f32le"])
            .arg(&path)
            .status()?;
        if !status.success() {
            return Err("ffmpeg could not make the bench input".into());
        }
    }
    if path.exists() {
        let bytes = std::fs::read(&path)?;
        let pcm = bytes
            .chunks_exact(4)
            .filter_map(|b| b.try_into().ok().map(f32::from_le_bytes))
            .collect();
        return Ok((pcm, Some(path)));
    }
    let pcm = (0..RATE as usize * SECONDS * 2)
        .map(|i| {
            let t = (i / 2) as f32 / RATE as f32;
            0.3 * (2.0 * std::f32::consts::PI * (220.0 + 30.0 * (i % 2) as f32) * t).sin()
        })
        .collect();
    Ok((pcm, None))
}

/// Encodes the whole input; returns the number of bytes written.
fn encode(pcm: &[f32]) -> Result<usize, BoxError> {
    let mut enc = AacEncoder::new(&EncoderOptions::new(RATE, 2).bitrate(128_000))?;
    let mut planar = vec![0.0f32; 2048];
    let mut au = Vec::new();
    let mut bytes = 0;
    for frame in pcm.chunks(2048) {
        let n = frame.len() / 2;
        planar.resize(2 * n, 0.0);
        for (i, s) in frame.chunks_exact(2).enumerate() {
            if let [a, b] = s {
                if let Some(d) = planar.get_mut(i) {
                    *d = *a;
                }
                if let Some(d) = planar.get_mut(n + i) {
                    *d = *b;
                }
            }
        }
        if enc.encode(&planar, &mut au)? {
            bytes += au.len();
        }
    }
    while enc.finish(&mut au)? {
        bytes += au.len();
    }
    Ok(bytes)
}

fn bench(c: &mut Criterion) {
    let (pcm, path) = match input() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("bench setup failed: {e}");
            return;
        },
    };
    let mut group = c.benchmark_group("encode_10min_stereo_44100_128k");
    group.sample_size(10).measurement_time(Duration::from_secs(30));
    group.throughput(Throughput::Elements((pcm.len() / 2) as u64));
    let mut failures = 0usize;
    group.bench_function("ruaac", |b| {
        b.iter(|| {
            if encode(black_box(&pcm)).is_err() {
                failures += 1;
            }
        });
    });
    if let (Some(path), true) = (path, ffmpeg_ok()) {
        group.bench_function("ffmpeg_cli_aac", |b| {
            b.iter(|| {
                let ok = Command::new("ffmpeg")
                    .args([
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "f32le",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-i",
                    ])
                    .arg(&path)
                    .args(["-c:a", "aac", "-b:a", "128k", "-f", "adts", "-"])
                    .stdout(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success());
                if !ok {
                    failures += 1;
                }
            });
        });
    }
    group.finish();
    if failures > 0 {
        eprintln!("{failures} failures during the bench");
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
