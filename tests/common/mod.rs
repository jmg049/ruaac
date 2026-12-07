//! Test support: ffmpeg as an encoder and reference decoder, and minimal ADTS framing.
//!
//! Container parsing here exists only for tests; the crate itself takes raw access units.

#![allow(
    dead_code,
    clippy::needless_range_loop,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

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
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Runs ffmpeg with `args` (after `-y -hide_banner -loglevel error`), panicking on failure.
pub fn ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ffmpeg {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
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
    out.stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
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
        frames.push(AdtsFrame {
            profile,
            sampling_index,
            channel_config,
            payload: &data[pos + header..pos + frame_len],
        });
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
        let info = dec
            .decode(f.payload, &mut planar)
            .unwrap_or_else(|e| panic!("frame {i}: {e}"));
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
    let snr_db = if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    };
    Diff {
        max_abs,
        snr_db,
        len_a: a.len(),
        len_b: b.len(),
    }
}

/// Reorders the channels of `theirs` (interleaved) to best match `ours`: ffmpeg outputs its own
/// channel order while ruaac keeps the AAC element order.
pub fn match_channels(ours: &[f32], theirs: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return theirs.to_vec();
    }
    let frames = ours.len().min(theirs.len()) / channels;
    let err = |a: usize, b: usize| -> f64 {
        (0..frames)
            .map(|n| ((ours[n * channels + a] - theirs[n * channels + b]) as f64).powi(2))
            .sum()
    };
    let mut map = vec![0; channels];
    let mut used = vec![false; channels];
    for a in 0..channels {
        let best = (0..channels)
            .filter(|&b| !used[b])
            .min_by(|&x, &y| err(a, x).total_cmp(&err(a, y)))
            .unwrap();
        used[best] = true;
        map[a] = best;
    }
    let total = theirs.len() / channels;
    let mut out = Vec::with_capacity(theirs.len());
    for n in 0..total {
        for a in 0..channels {
            out.push(theirs[n * channels + map[a]]);
        }
    }
    out
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Child boxes of a box payload: (type, payload).
fn boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 8 <= data.len() {
        let mut size = be32(&data[pos..]) as usize;
        let kind: [u8; 4] = data[pos + 4..pos + 8].try_into().unwrap();
        let mut header = 8;
        if size == 1 {
            size = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len() - pos;
        }
        out.push((kind, &data[pos + header..pos + size]));
        pos += size;
    }
    out
}

fn child<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> &'a [u8] {
    let mut cur = data;
    for kind in path {
        cur = boxes(cur)
            .into_iter()
            .find(|(k, _)| k == *kind)
            .unwrap_or_else(|| panic!("no {:?}", kind))
            .1;
    }
    cur
}

/// Reads an MPEG-4 descriptor length (up to four 7-bit groups).
fn desc_len(d: &[u8], pos: &mut usize) -> usize {
    let mut len = 0;
    for _ in 0..4 {
        let b = d[*pos];
        *pos += 1;
        len = (len << 7) | (b & 0x7F) as usize;
        if b & 0x80 == 0 {
            break;
        }
    }
    len
}

/// The AudioSpecificConfig and access units of the first audio track of an MP4 file.
pub fn mp4_access_units(file: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let moov = child(file, &[b"moov"]);
    let trak = boxes(moov)
        .into_iter()
        .filter(|(k, _)| k == b"trak")
        .map(|(_, t)| t)
        .find(|t| &child(t, &[b"mdia", b"hdlr"])[8..12] == b"soun")
        .unwrap();
    let stbl = child(trak, &[b"mdia", b"minf", b"stbl"]);
    // stsd: version/flags, count, then the mp4a sample entry (28 bytes of fields before children).
    let stsd = child(stbl, &[b"stsd"]);
    let entry = boxes(&stsd[8..])[0].1;
    let esds = child(&entry[28..], &[b"esds"]);
    // Walk descriptors: ES_Descriptor (3) > DecoderConfigDescriptor (4) > DecoderSpecificInfo (5).
    let d = &esds[4..];
    let mut pos = 0;
    assert_eq!(d[pos], 3);
    pos += 1;
    desc_len(d, &mut pos);
    let flags = d[pos + 2];
    pos += 3;
    if flags & 0x80 != 0 {
        pos += 2;
    }
    if flags & 0x40 != 0 {
        pos += 1 + d[pos] as usize;
    }
    if flags & 0x20 != 0 {
        pos += 2;
    }
    assert_eq!(d[pos], 4);
    pos += 1;
    desc_len(d, &mut pos);
    pos += 13;
    assert_eq!(d[pos], 5);
    pos += 1;
    let len = desc_len(d, &mut pos);
    let asc = d[pos..pos + len].to_vec();

    let stsz = child(stbl, &[b"stsz"]);
    let fixed = be32(&stsz[4..]) as usize;
    let count = be32(&stsz[8..]) as usize;
    let sizes: Vec<usize> = (0..count)
        .map(|i| {
            if fixed != 0 {
                fixed
            } else {
                be32(&stsz[12 + 4 * i..]) as usize
            }
        })
        .collect();
    let offsets: Vec<u64> = if let Some((_, stco)) = boxes(stbl).into_iter().find(|(k, _)| k == b"stco") {
        (0..be32(&stco[4..]) as usize)
            .map(|i| be32(&stco[8 + 4 * i..]) as u64)
            .collect()
    } else {
        let co64 = child(stbl, &[b"co64"]);
        (0..be32(&co64[4..]) as usize)
            .map(|i| u64::from_be_bytes(co64[8 + 8 * i..16 + 8 * i].try_into().unwrap()))
            .collect()
    };
    let stsc = child(stbl, &[b"stsc"]);
    let runs: Vec<(usize, usize)> = (0..be32(&stsc[4..]) as usize)
        .map(|i| (be32(&stsc[8 + 12 * i..]) as usize, be32(&stsc[12 + 12 * i..]) as usize))
        .collect();
    let mut aus = Vec::with_capacity(count);
    let mut sample = 0;
    for (chunk, &off) in offsets.iter().enumerate() {
        let per = runs.iter().rev().find(|(first, _)| *first <= chunk + 1).unwrap().1;
        let mut p = off as usize;
        for _ in 0..per {
            if sample == count {
                break;
            }
            aus.push(file[p..p + sizes[sample]].to_vec());
            p += sizes[sample];
            sample += 1;
        }
    }
    assert_eq!(aus.len(), count);
    (asc, aus)
}

/// Decodes raw access units with ruaac. Returns (channels, interleaved samples).
pub fn ruaac_decode_aus(asc: &[u8], aus: &[Vec<u8>]) -> (usize, Vec<f32>) {
    let config = AudioSpecificConfig::parse(asc).unwrap();
    let mut dec = AacDecoder::new(&config).unwrap();
    let channels = dec.channels();
    let mut planar = vec![0.0f32; channels * 1024];
    let mut out = Vec::new();
    for (i, au) in aus.iter().enumerate() {
        let info = dec
            .decode(au, &mut planar)
            .unwrap_or_else(|e| panic!("access unit {i}: {e}"));
        for n in 0..info.samples {
            for c in 0..channels {
                out.push(planar[c * 1024 + n]);
            }
        }
    }
    (channels, out)
}

/// Encodes to an MP4 (M4A) file, unless it already exists.
pub fn encode_mp4(name: &str, input_args: &[&str], encoder_args: &[&str]) -> PathBuf {
    let path = scratch().join(format!("{name}.m4a"));
    if !path.exists() {
        let tmp = scratch().join(format!("{name}.tmp.m4a"));
        let mut args: Vec<&str> = input_args.to_vec();
        args.extend_from_slice(&["-c:a", "aac"]);
        args.extend_from_slice(encoder_args);
        args.extend_from_slice(&["-f", "mp4", tmp.to_str().unwrap()]);
        ffmpeg(&args);
        std::fs::rename(&tmp, &path).unwrap();
    }
    path
}

/// Decodes an MP4 with ffmpeg without applying the edit list, so every access unit's output is
/// kept (the same samples ruaac returns).
pub fn ffmpeg_decode_mp4_raw(path: &Path) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-ignore_editlist",
            "1",
            "-c:a",
            "aac",
            "-i",
        ])
        .arg(path)
        .args(["-f", "f32le", "-c:a", "pcm_f32le", "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Reads a PCM WAV (16 or 24-bit integer, or 32-bit float). Returns (channels, interleaved samples
/// in [-1, 1]).
pub fn read_wav(path: &Path) -> (usize, Vec<f32>) {
    let data = std::fs::read(path).unwrap();
    assert_eq!(&data[0..4], b"RIFF");
    let mut pos = 12;
    let (mut channels, mut bits, mut format) = (0usize, 0u16, 0u16);
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &data[pos + 8..(pos + 8 + size).min(data.len())];
        if id == b"fmt " {
            format = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]) as usize;
            bits = u16::from_le_bytes([body[14], body[15]]);
            if format == 0xFFFE {
                format = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            let samples = match (format, bits) {
                (1, 16) => body
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect(),
                (1, 24) => body
                    .chunks_exact(3)
                    .map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0)
                    .collect(),
                (3, 32) => body
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
                other => panic!("unsupported wav format {other:?}"),
            };
            return (channels, samples);
        }
        pos += 8 + size + (size & 1);
    }
    panic!("no data chunk");
}

/// Encodes planar input (channel `c` at `pcm[c * frames..]`) with ruaac. Returns the config and
/// the access units.
pub fn ruaac_encode(
    pcm: &[f32],
    channels: usize,
    frames: usize,
    options: &ruaac::EncoderOptions,
) -> (AudioSpecificConfig, Vec<Vec<u8>>, u64) {
    let mut enc = ruaac::AacEncoder::new(options).unwrap();
    let mut aus = Vec::new();
    let mut au = Vec::new();
    let mut frame = vec![0.0f32; channels * 1024];
    let mut pos = 0;
    while pos < frames {
        let n = (frames - pos).min(1024);
        frame.resize(channels * n, 0.0);
        for c in 0..channels {
            frame[c * n..(c + 1) * n].copy_from_slice(&pcm[c * frames + pos..c * frames + pos + n]);
        }
        if enc.encode(&frame, &mut au).unwrap() {
            aus.push(au.clone());
        }
        pos += n;
    }
    while enc.finish(&mut au).unwrap() {
        aus.push(au.clone());
    }
    (enc.config().clone(), aus, enc.padding())
}

/// Wraps access units in ADTS frames (no CRC).
pub fn adts_wrap(config: &AudioSpecificConfig, aus: &[Vec<u8>]) -> Vec<u8> {
    let sfi = config.sampling_frequency_index().unwrap() as u32;
    let ch = config.channel_configuration() as u32;
    let mut out = Vec::new();
    for au in aus {
        let len = (au.len() + 7) as u32;
        let h: u64 = (0xFFF << 44) | (1 << 40) // sync, MPEG-4, layer 0, protection absent
            | (1 << 38) // profile LC (object type 2 - 1)
            | ((sfi as u64) << 34)
            | ((ch as u64) << 30)
            | ((len as u64) << 13)
            | (0x7FF << 2);
        out.extend_from_slice(&h.to_be_bytes()[1..8]);
        out.extend_from_slice(au);
    }
    out
}

/// Deinterleaves `channels`-channel interleaved samples into planar.
pub fn planar(interleaved: &[f32], channels: usize) -> Vec<f32> {
    let frames = interleaved.len() / channels;
    let mut out = vec![0.0; interleaved.len()];
    for n in 0..frames {
        for c in 0..channels {
            out[c * frames + n] = interleaved[n * channels + c];
        }
    }
    out
}

/// Decodes a WAV or other file to interleaved f32 at its own rate with ffmpeg (for test input).
pub fn ffmpeg_read(path: &Path, extra: &[&str]) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(extra)
        .args(["-f", "f32le", "-c:a", "pcm_f32le", "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}
