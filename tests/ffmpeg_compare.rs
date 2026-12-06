//! Sample-by-sample comparison with ffmpeg's native AAC decoder on ffmpeg-encoded streams.
//! Skipped when ffmpeg is not installed.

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
    let d = diff(&ours, &theirs);
    eprintln!("{name}: channels {channels} len ours {} ffmpeg {} max abs {:e} snr {:.1} dB", d.len_a, d.len_b, d.max_abs, d.snr_db);
    assert_eq!(d.len_a, d.len_b, "{name}: length differs");
    assert!(d.max_abs <= tol, "{name}: max abs diff {:e} above {tol:e}", d.max_abs);
}

#[test]
fn mono_sine_44100_no_pns() {
    check(
        "mono_sine_44100",
        &["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2"],
        &["-b:a", "96k", "-aac_pns", "0", "-aac_tns", "0", "-aac_is", "0", "-aac_ms", "0"],
        1e-5,
    );
}
