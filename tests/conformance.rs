//! ISO/IEC 14496-26 conformance bitstreams. The streams are not in the repository: set
//! `RUAAC_CONFORMANCE_DIR` to a folder of the `compressedMp4` files (`al*.mp4`) and, optionally,
//! `RUAAC_CONFORMANCE_REF` to a folder of the matching reference WAV files. Without a reference
//! file, the stream is compared with ffmpeg's decoder.
//!
//! A stream passes if it meets the standard's accuracy criteria against its reference waveform or
//! matches ffmpeg within 1e-5. The two cover different cases: the PNS streams (al18, al19) can only
//! match ffmpeg, whose noise generator ruaac shares, and al03 (window sequence transitions without
//! the usual start and stop windows) matches only the reference, because ffmpeg adapts its windows
//! where the standard does not. Streams that use features ruaac does not implement (960-sample
//! frames) are listed, not failed.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

mod common;

use common::*;

#[test]
fn conformance_streams() {
    let Some(dir) = std::env::var_os("RUAAC_CONFORMANCE_DIR") else {
        eprintln!("RUAAC_CONFORMANCE_DIR not set; skipping");
        return;
    };
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "mp4"))
        .collect();
    files.sort();
    let mut failures = Vec::new();
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let file = std::fs::read(&path).unwrap();
        let Some((asc, aus)) = std::panic::catch_unwind(|| mp4_access_units(&file)).ok() else {
            eprintln!("{name}: no AAC track");
            continue;
        };
        let config = match ruaac::AudioSpecificConfig::parse(&asc) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{name}: unsupported config {asc:02x?}: {e}");
                continue;
            },
        };
        let mut dec = ruaac::AacDecoder::new(&config).unwrap();
        let channels = dec.channels();
        let mut planar = vec![0.0f32; channels.max(1) * 1024];
        let mut ours = Vec::new();
        let mut error = None;
        for (i, au) in aus.iter().enumerate() {
            match dec.decode(au, &mut planar) {
                Ok(info) => {
                    for n in 0..1024 {
                        for c in 0..info.channels {
                            ours.push(planar[c * 1024 + n]);
                        }
                    }
                },
                Err(e) => {
                    error = Some(format!("access unit {i}: {e}"));
                    break;
                },
            }
        }
        if let Some(e) = error {
            eprintln!("{name}: {e}");
            if !e.contains("not supported") {
                failures.push(name);
            }
            continue;
        }
        let mut reference_pass = false;
        if let Some(refdir) = std::env::var_os("RUAAC_CONFORMANCE_REF") {
            if let Some(result) = compare_reference(std::path::Path::new(&refdir), &name, channels, &ours) {
                eprintln!("{name}: reference: {result}");
                reference_pass = result.ends_with("PASS");
            }
        }
        let theirs = ffmpeg_decode_mp4_raw(&path);
        let theirs = match_channels(&ours, &theirs, channels);
        let d = diff(&ours, &theirs);
        eprintln!(
            "{name}: {} Hz {}ch sbr {:?} len {}/{} max abs {:e} snr {:.1} dB",
            config.sample_rate(),
            channels,
            config.sbr(),
            d.len_a,
            d.len_b,
            d.max_abs,
            d.snr_db
        );
        let ffmpeg_pass = d.len_a == d.len_b && d.max_abs <= 1e-5;
        if !reference_pass && !ffmpeg_pass {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "failures: {failures:?}");
}

/// Compares with the ISO reference waveform(s): one WAV for the stream, or one per channel
/// (`_f00`, `_b01`, `_l00`, ...). The reference starts at some offset into ruaac's output (the
/// reference decoder drops its start-up delay); the offset is found by search. Criteria of
/// ISO/IEC 14496-26 for 16-bit accuracy: RMS error at most 2^-15/sqrt(12) of full scale and
/// maximum error at most 2^-14.
fn compare_reference(dir: &std::path::Path, name: &str, channels: usize, ours: &[f32]) -> Option<String> {
    let stem = name.trim_end_matches(".mp4");
    let single = dir.join(format!("{stem}.wav"));
    let mut refs: Vec<Vec<f32>> = Vec::new();
    if single.exists() {
        let (ch, data) = read_wav(&single);
        for c in 0..ch {
            refs.push(data.iter().skip(c).step_by(ch).copied().collect());
        }
    } else {
        let mut per: Vec<_> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let f = p.file_name().unwrap().to_string_lossy().to_string();
                f.starts_with(&format!("{stem}_")) && f.ends_with(".wav") && f.len() == stem.len() + 8
            })
            .collect();
        // Decoder output order: front, side, back, then LFE channels, each numbered in order.
        let rank = |p: &std::path::PathBuf| {
            let f = p.file_name().unwrap().to_string_lossy().to_string();
            let tail = &f[stem.len() + 1..f.len() - 4];
            let group = "fsbl".find(&tail[..1]).unwrap_or(4);
            (group, tail[1..].parse::<u32>().unwrap_or(0))
        };
        per.sort_by_key(rank);
        if per.is_empty() {
            return None;
        }
        for p in per {
            refs.push(read_wav(&p).1);
        }
    }
    if refs.len() != channels {
        return Some(format!("reference has {} channels, stream {channels} FAIL", refs.len()));
    }
    let frames = ours.len() / channels;
    let ch_of = |c: usize| -> Vec<f32> { (0..frames).map(|n| ours[n * channels + c]).collect() };
    let mine: Vec<Vec<f32>> = (0..channels).map(ch_of).collect();
    // The offset into ruaac's output: searched on the loudest reference channel; reference
    // channel k is output channel k.
    let loud = (0..channels)
        .max_by(|&a, &b| {
            let e = |c: usize| refs[c].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
            e(a).total_cmp(&e(b))
        })
        .unwrap();
    let err = |c: usize, off: usize| -> (f64, f32) {
        let (m, r) = (&mine[c], &refs[c]);
        let n = r.len().min(m.len().saturating_sub(off));
        let mut e = 0.0f64;
        let mut mx = 0.0f32;
        for i in 0..n {
            let d = m[off + i] - r[i];
            e += f64::from(d) * f64::from(d);
            mx = mx.max(d.abs());
        }
        ((e / n.max(1) as f64).sqrt(), mx)
    };
    let offset_found = (0..=2048usize.min(mine[loud].len()))
        .min_by(|&a, &b| err(loud, a).0.total_cmp(&err(loud, b).0))
        .unwrap();
    let mut worst_rms = 0.0f64;
    let mut worst_max = 0.0f32;
    for c in 0..channels {
        let (rms, mx) = err(c, offset_found);
        worst_rms = worst_rms.max(rms);
        worst_max = worst_max.max(mx);
    }
    let rms_limit = 2f64.powi(-15) / 12f64.sqrt();
    let pass = worst_rms <= rms_limit && worst_max <= 2f32.powi(-14);
    Some(format!(
        "offset {offset_found} rms {:.3e} (limit {:.3e}) max {:.3e} (limit {:.3e}) {}",
        worst_rms,
        rms_limit,
        worst_max,
        2f32.powi(-14),
        if pass { "PASS" } else { "FAIL" }
    ))
}
