//! Decode speed: ten minutes of stereo 44.1 kHz AAC-LC at 128 kb/s, from memory, through ruaac,
//! and the same file through `ffmpeg -i file.aac -f f32le -` (its native decoder, one thread and
//! default threads), measured in the same Criterion run so the samples interleave.
//!
//! The input is made with ffmpeg's encoder from the ViSQOL test recordings in the sibling
//! `audio_samples_qoe` checkout when present (looped to ten minutes), else from a synthetic
//! signal. Without ffmpeg the bench prints a note and measures nothing.
//!
//! `cargo bench --bench decode`

// `criterion_group!` generates an undocumented function.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use ruaac::{AacDecoder, AudioSpecificConfig};

type BoxError = Box<dyn std::error::Error>;

fn ffmpeg_ok() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Builds (once) the ten-minute test file and returns its path.
fn input_file() -> Result<PathBuf, BoxError> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bench-data");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("stereo_44100_128k_10min.aac");
    if path.exists() {
        return Ok(path);
    }
    let real = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../audio_samples_qoe/visqol/testdata/conformance_testdata_subset/guitar48_stereo.wav");
    let tmp = dir.join("tmp.aac");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-hide_banner", "-loglevel", "error"]);
    if real.exists() {
        cmd.args(["-stream_loop", "-1", "-i"]).arg(&real);
    } else {
        cmd.args([
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.3*sin(2*PI*t*(200+20*t))|0.3*sin(2*PI*t*(300+10*t)):s=44100",
        ]);
    }
    cmd.args([
        "-t", "600", "-ar", "44100", "-ac", "2", "-c:a", "aac", "-b:a", "128k", "-f", "adts",
    ])
    .arg(&tmp);
    let status = cmd.status()?;
    if !status.success() {
        return Err("ffmpeg could not encode the bench input".into());
    }
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Splits an ADTS stream into raw data blocks and builds the config from the first header.
fn access_units(data: &[u8]) -> Result<(AudioSpecificConfig, Vec<&[u8]>), BoxError> {
    let mut aus = Vec::new();
    let mut config = None;
    let mut pos = 0;
    while let Some(h) = data.get(pos..pos + 7) {
        let h: [u8; 7] = h.try_into()?;
        let len = (usize::from(h[3] & 3) << 11) | (usize::from(h[4]) << 3) | (usize::from(h[5]) >> 5);
        let header = if h[1] & 1 == 1 { 7 } else { 9 };
        if config.is_none() {
            config = Some(AudioSpecificConfig::from_adts(
                h[2] >> 6,
                (h[2] >> 2) & 15,
                ((h[2] & 1) << 2) | (h[3] >> 6),
            )?);
        }
        aus.push(data.get(pos + header..pos + len).ok_or("truncated ADTS frame")?);
        pos += len;
    }
    Ok((config.ok_or("empty stream")?, aus))
}

fn run_ffmpeg(path: &Path, threads: Option<&str>) -> Result<(), BoxError> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if let Some(t) = threads {
        cmd.args(["-threads", t]);
    }
    let status = cmd
        .args(["-c:a", "aac", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-c:a", "pcm_f32le", "-"])
        .stdout(Stdio::null())
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err("ffmpeg failed".into())
    }
}

fn setup() -> Result<(PathBuf, Vec<u8>), BoxError> {
    let path = input_file()?;
    let data = std::fs::read(&path)?;
    Ok((path, data))
}

fn bench(c: &mut Criterion) {
    if !ffmpeg_ok() {
        eprintln!("ffmpeg not found: the decode bench needs it to make its input");
        return;
    }
    let (path, data) = match setup() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("bench setup failed: {e}");
            return;
        },
    };
    let (config, aus) = match access_units(&data) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("bench input unreadable: {e}");
            return;
        },
    };
    let mut group = c.benchmark_group("decode_10min_stereo_44100_128k");
    group.sample_size(10).measurement_time(Duration::from_secs(20));
    group.throughput(Throughput::Elements((aus.len() * 1024) as u64));
    let mut failures = 0usize;
    group.bench_function("ruaac", |b| {
        let Ok(mut dec) = AacDecoder::new(&config) else { return };
        let mut pcm = vec![0.0f32; dec.channels() * 1024];
        b.iter(|| {
            dec.reset();
            for au in &aus {
                if dec.decode(black_box(au), &mut pcm).is_err() {
                    failures += 1;
                }
            }
            black_box(&pcm);
        });
    });
    group.bench_function("ffmpeg_cli_threads_1", |b| {
        b.iter(|| {
            if run_ffmpeg(&path, Some("1")).is_err() {
                failures += 1;
            }
        });
    });
    group.bench_function("ffmpeg_cli_default", |b| {
        b.iter(|| {
            if run_ffmpeg(&path, None).is_err() {
                failures += 1;
            }
        });
    });
    group.finish();
    if failures > 0 {
        eprintln!("{failures} decode failures during the bench");
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
