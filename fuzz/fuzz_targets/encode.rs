//! Encoding arbitrary samples (any bit pattern, NaN and infinities included). The first byte picks
//! channels, rate control and sampling rate; every access unit must decode.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&head, rest)) = data.split_first() else { return };
    let channels = [1usize, 2, 3, 6][usize::from(head & 3)];
    let rate = [8000u32, 16000, 44100, 48000][usize::from((head >> 2) & 3)];
    let options = ruaac::EncoderOptions::new(rate, channels);
    let options = if head & 0x10 != 0 { options.quality(1 + (head >> 5) % 10) } else { options };
    let Ok(mut encoder) = ruaac::AacEncoder::new(&options) else { return };
    let Ok(mut decoder) = ruaac::AacDecoder::new(encoder.config()) else { return };
    let samples: Vec<f32> = rest.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut pcm = vec![0.0f32; channels * 1024];
    let mut au = Vec::new();
    let mut check = |au: &[u8]| {
        assert!(au.len() * 8 <= 6144 * channels);
        assert!(decoder.decode(au, &mut pcm).is_ok());
    };
    for frame in samples.chunks(channels * 1024) {
        let n = frame.len() / channels;
        if n == 0 {
            break;
        }
        if encoder.encode(&frame[..n * channels], &mut au).unwrap_or(false) {
            check(&au);
        }
        if n < 1024 {
            break;
        }
    }
    while encoder.finish(&mut au).unwrap_or(false) {
        check(&au);
    }
});
