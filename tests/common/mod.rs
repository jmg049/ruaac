//! Test support: ffmpeg as an encoder and reference decoder, and minimal ADTS framing.
//!
//! Container parsing here exists only for tests; the crate itself takes raw access units.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use ruaac::{AacDecoder, AudioSpecificConfig};

/// Scratch directory for generated files.
pub fn scratch() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ruaac-corpus");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
}

/// Runs ffmpeg with `args` (after `-y -hide_banner -loglevel error`), panicking on failure.
pub fn ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error"])
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
}

/// Encodes `input_args` (lavfi source or file input arguments) to an ADTS file named `name` with
/// the extra encoder arguments, unless it already exists. Returns its path.
pub fn encode_adts(name: &str, input_args: &[&str], encoder_args: &[&str]) -> PathBuf {
    let path = scratch().join(format!("{name}.aac"));
    if !path.exists() {
        let tmp = scratch().join(format!("{name}.tmp.aac"));
        let mut args: Vec<&str> = input_args.to_vec();
        args.extend_from_slice(&["-c:a", "aac"]);
        args.extend_from_slice(encoder_args);
        args.extend_from_slice(&["-f", "adts", tmp.to_str().unwrap()]);
        ffmpeg(&args);
        std::fs::rename(&tmp, &path).unwrap();
    }
    path
}

/// Decodes a file with ffmpeg's native decoder to interleaved f32. Returns (channels, samples).
pub fn ffmpeg_decode(path: &Path, channels: usize) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-c:a", "aac", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-c:a", "pcm_f32le", "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = channels;
    out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// One ADTS frame: the header fields the decoder needs and the raw data block.
pub struct AdtsFrame<'a> {
    pub profile: u8,
    pub sampling_index: u8,
    pub channel_config: u8,
    pub payload: &'a [u8],
}

/// Splits an ADTS stream into frames (one raw data block per frame).
pub fn adts_frames(data: &[u8]) -> Vec<AdtsFrame<'_>> {
    let mut frames = Vec::new();
    let mut pos = 0;
    while pos + 7 <= data.len() {
        let h = &data[pos..];
        assert!(h[0] == 0xFF && h[1] & 0xF0 == 0xF0, "lost ADTS sync at {pos}");
        let protection_absent = h[1] & 1 == 1;
        let profile = h[2] >> 6;
        let sampling_index = (h[2] >> 2) & 0xF;
        let channel_config = ((h[2] & 1) << 2) | (h[3] >> 6);
        let frame_len = (((h[3] & 3) as usize) << 11) | ((h[4] as usize) << 3) | ((h[5] as usize) >> 5);
        let blocks = (h[6] & 3) as usize + 1;
        assert_eq!(blocks, 1, "multi-block ADTS frames are not used by the tests");
        let header = if protection_absent { 7 } else { 9 };
        frames.push(AdtsFrame { profile, sampling_index, channel_config, payload: &data[pos + header..pos + frame_len] });
        pos += frame_len;
    }
    frames
}

/// Decodes an ADTS stream with ruaac. Returns (channels, interleaved samples).
pub fn ruaac_decode(data: &[u8]) -> (usize, Vec<f32>) {
    let frames = adts_frames(data);
    let f0 = &frames[0];
    let config = AudioSpecificConfig::from_adts(f0.profile, f0.sampling_index, f0.channel_config).unwrap();
    let mut dec = AacDecoder::new(&config).unwrap();
    let mut planar = vec![0.0f32; 8 * 1024];
    let mut out = Vec::new();
    let mut channels = dec.channels();
    for (i, f) in frames.iter().enumerate() {
        let info = dec.decode(f.payload, &mut planar).unwrap_or_else(|e| panic!("frame {i}: {e}"));
        channels = info.channels;
        for n in 0..info.samples {
            for c in 0..channels {
                out.push(planar[c * 1024 + n]);
            }
        }
    }
    (channels, out)
}

/// Statistics of the difference between two signals.
pub struct Diff {
    pub max_abs: f32,
    pub snr_db: f64,
    pub len_a: usize,
    pub len_b: usize,
}

pub fn diff(a: &[f32], b: &[f32]) -> Diff {
    let n = a.len().min(b.len());
    let mut max_abs = 0.0f32;
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for i in 0..n {
        let d = a[i] - b[i];
        max_abs = max_abs.max(d.abs());
        sig += (b[i] as f64).powi(2);
        err += (d as f64).powi(2);
    }
    let snr_db = if err == 0.0 { f64::INFINITY } else { 10.0 * (sig / err).log10() };
    Diff { max_abs, snr_db, len_a: a.len(), len_b: b.len() }
}
