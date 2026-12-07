//! Sample-by-sample comparison with ffmpeg's native AAC decoder on ffmpeg-encoded streams.
//! Skipped when ffmpeg is not installed.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

mod common;

use common::*;

fn check(name: &str, input: &[&str], enc: &[&str], tol: f32) {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not found; skipping {name}");
        return;
    }
    let path = encode_adts(name, input, enc);
    let data = std::fs::read(&path).unwrap();
    let (channels, ours) = ruaac_decode(&data);
    let theirs = ffmpeg_decode(&path, channels);
    let theirs = match_channels(&ours, &theirs, channels);
    let d = diff(&ours, &theirs);
    eprintln!(
        "{name}: channels {channels} len ours {} ffmpeg {} max abs {:e} snr {:.1} dB",
        d.len_a, d.len_b, d.max_abs, d.snr_db
    );
    if std::env::var_os("RUAAC_EXPLORE").is_some() {
        return;
    }
    assert_eq!(d.len_a, d.len_b, "{name}: length differs");
    assert!(d.max_abs <= tol, "{name}: max abs diff {:e} above {tol:e}", d.max_abs);
}

#[test]
fn mono_sine_44100_no_pns() {
    check(
        "mono_sine_44100",
        &["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2"],
        &[
            "-b:a", "96k", "-aac_pns", "0", "-aac_tns", "0", "-aac_is", "0", "-aac_ms", "0",
        ],
        1e-5,
    );
}

/// Tolerance for streams without PNS: float evaluation order only.
const TOL: f32 = 2e-6;
const NO_PNS: &[&str] = &["-aac_pns", "0"];

fn sweep(rate: u32, channels: u32, secs: u32) -> String {
    // A different sweep per channel, plus a click train for transients (short windows).
    let exprs: Vec<String> = (0..channels)
        .map(|c| {
            format!(
                "0.4*sin(2*PI*t*({f0}+{k}*t))+0.3*lt(mod(t\\,0.37)\\,0.002)*sin(2*PI*3000*t)",
                f0 = 100 + 50 * c,
                k = rate / 8 / secs
            )
        })
        .collect();
    format!("aevalsrc={}:s={rate}:d={secs}", exprs.join("|"))
}

#[test]
fn sample_rates_mono_and_stereo() {
    for &rate in &[
        8000u32, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    ] {
        for &ch in &[1u32, 2] {
            let src = sweep(rate, ch, 3);
            let br = format!("{}k", 32 * ch * (rate / 8000).clamp(1, 6));
            let name = format!("sweep_{rate}_{ch}ch_nopns");
            let mut enc = vec!["-b:a", br.as_str()];
            enc.extend_from_slice(NO_PNS);
            check(&name, &["-f", "lavfi", "-i", &src], &enc, TOL);
        }
    }
}

#[test]
fn multichannel() {
    for &(ch, layout) in &[(3u32, "3.0"), (4, "4.0"), (5, "5.0"), (6, "5.1")] {
        let src = sweep(48000, ch, 3);
        let name = format!("sweep_48000_{ch}ch_nopns");
        let br = format!("{}k", 64 * ch);
        let mut enc = vec!["-b:a", br.as_str(), "-channel_layout", layout];
        enc.extend_from_slice(NO_PNS);
        check(&name, &["-f", "lavfi", "-i", &src], &enc, TOL);
    }
}

#[test]
fn bitrates_and_coder_options() {
    let src = sweep(44100, 2, 4);
    for br in ["32k", "64k", "128k", "256k", "320k"] {
        for (tag, opts) in [
            ("default", &[][..]),
            ("fast", &["-aac_coder", "fast"][..]),
            ("noms", &["-aac_ms", "0"][..]),
            ("tns", &["-aac_tns", "1"][..]),
            ("is", &["-aac_is", "1"][..]),
        ] {
            let name = format!("sweep_44100_2ch_{br}_{tag}_nopns");
            let mut enc = vec!["-b:a", br];
            enc.extend_from_slice(opts);
            enc.extend_from_slice(NO_PNS);
            check(&name, &["-f", "lavfi", "-i", &src], &enc, TOL);
        }
    }
}

fn check_mp4(name: &str, input: &[&str], enc: &[&str], tol: f32) {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not found; skipping {name}");
        return;
    }
    let path = encode_mp4(name, input, enc);
    let file = std::fs::read(&path).unwrap();
    let (asc, aus) = mp4_access_units(&file);
    let (channels, ours) = ruaac_decode_aus(&asc, &aus);
    let theirs = ffmpeg_decode_mp4_raw(&path);
    let theirs = match_channels(&ours, &theirs, channels);
    let d = diff(&ours, &theirs);
    eprintln!(
        "{name}: asc {asc:02x?} channels {channels} len ours {} ffmpeg {} max abs {:e} snr {:.1} dB",
        d.len_a, d.len_b, d.max_abs, d.snr_db
    );
    if std::env::var_os("RUAAC_EXPLORE").is_some() {
        return;
    }
    assert_eq!(d.len_a, d.len_b, "{name}: length differs");
    assert!(d.max_abs <= tol, "{name}: max abs diff {:e} above {tol:e}", d.max_abs);
}

#[test]
fn mp4_stereo_and_surround() {
    for &(ch, layout) in &[(1u32, "mono"), (2, "stereo"), (6, "5.1"), (8, "7.1")] {
        let src = sweep(44100, ch, 3);
        let name = format!("mp4_44100_{ch}ch_nopns");
        let br = format!("{}k", 64 * ch);
        let mut enc = vec!["-b:a", br.as_str(), "-channel_layout", layout];
        enc.extend_from_slice(NO_PNS);
        check_mp4(&name, &["-f", "lavfi", "-i", &src], &enc, TOL);
    }
}

/// Real recordings from the sibling ViSQOL test data, when present.
fn real_audio() -> Vec<std::path::PathBuf> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../audio_samples_qoe/visqol/testdata/conformance_testdata_subset");
    let mut files: Vec<_> = [
        "castanets48_stereo",
        "glock48_stereo",
        "guitar48_stereo",
        "harpsichord48_stereo",
        "moonlight48_stereo",
        "sopr48_stereo",
        "steely48_stereo",
        "contrabassoon48_stereo",
        "ravel48_stereo",
    ]
    .iter()
    .map(|n| dir.join(format!("{n}.wav")))
    .filter(|p| p.exists())
    .collect();
    let speech =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio_samples_qoe/visqol/testdata/clean_speech");
    if let Ok(rd) = std::fs::read_dir(speech) {
        let mut v: Vec<_> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        v.sort();
        files.extend(v.into_iter().take(2));
    }
    files
}

#[test]
fn real_audio_without_pns() {
    for path in real_audio() {
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        for br in ["48k", "128k", "256k"] {
            let name = format!("real_{stem}_{br}_nopns");
            let mut enc = vec!["-b:a", br];
            enc.extend_from_slice(NO_PNS);
            check(&name, &["-i", path.to_str().unwrap()], &enc, TOL);
        }
        // Mono and other rates by resampling the same material.
        for (rate, ch) in [("16000", "1"), ("22050", "2"), ("32000", "1")] {
            let name = format!("real_{stem}_{rate}_{ch}ch_nopns");
            let mut enc = vec!["-ar", rate, "-ac", ch, "-b:a", "64k"];
            enc.extend_from_slice(NO_PNS);
            check(&name, &["-i", path.to_str().unwrap()], &enc, TOL);
        }
    }
}

/// Streams with PNS. ruaac's noise generator produces the same sequence as ffmpeg's native decoder,
/// so these match closely too; the bound is looser than [`TOL`] because a stream that signals
/// correlated noise (M/S set on a band that is noise in both channels) decodes to the standard's
/// correlated noise in ruaac and to independent noise in ffmpeg.
fn check_pns(name: &str, input: &[&str], enc: &[&str], min_snr: f64) {
    if !ffmpeg_available() {
        return;
    }
    let path = encode_adts(name, input, enc);
    let data = std::fs::read(&path).unwrap();
    let (channels, ours) = ruaac_decode(&data);
    let theirs = match_channels(&ours, &ffmpeg_decode(&path, channels), channels);
    let d = diff(&ours, &theirs);
    let e_ours: f64 = ours.iter().map(|&v| (v as f64).powi(2)).sum();
    let e_theirs: f64 = theirs.iter().map(|&v| (v as f64).powi(2)).sum();
    let energy_db = 10.0 * (e_ours / e_theirs).log10();
    eprintln!(
        "{name}: snr {:.1} dB, energy ratio {energy_db:.3} dB, max abs {:e}",
        d.snr_db, d.max_abs
    );
    if std::env::var_os("RUAAC_EXPLORE").is_some() {
        return;
    }
    assert_eq!(d.len_a, d.len_b);
    assert!(d.snr_db >= min_snr, "{name}: snr {:.1} dB below {min_snr}", d.snr_db);
    assert!(energy_db.abs() < 0.1, "{name}: energy differs by {energy_db:.3} dB");
}

#[test]
fn pns_streams() {
    for path in real_audio() {
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        for br in ["32k", "64k"] {
            check_pns(
                &format!("real_{stem}_{br}_pns"),
                &["-i", path.to_str().unwrap()],
                &["-b:a", br],
                100.0,
            );
        }
    }
    check_pns(
        "noise_pns",
        &["-f", "lavfi", "-i", "anoisesrc=d=3:c=pink:r=44100:a=0.3"],
        &["-b:a", "48k", "-ac", "2"],
        100.0,
    );
}
