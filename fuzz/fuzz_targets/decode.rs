//! Access-unit decoding. The first byte picks a configuration (sampling index, channel
//! configuration); the rest is split into access units at 0xFF 0xF1 markers so one input
//! exercises the decoder state across several frames.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&head, rest)) = data.split_first() else { return };
    let channel_config = [1u8, 2, 3, 4, 5, 6, 7, 0][usize::from(head & 7)];
    let sampling_index = (head >> 3) % 13;
    let Ok(config) = ruaac::AudioSpecificConfig::from_adts(1, sampling_index, channel_config) else { return };
    let Ok(mut decoder) = ruaac::AacDecoder::new(&config) else { return };
    let mut pcm = vec![0.0f32; ruaac::MAX_CHANNELS * 1024];
    let mut start = 0;
    let mut i = 0;
    while i <= rest.len() {
        let boundary = i == rest.len() || (i + 1 < rest.len() && rest[i] == 0xFF && rest[i + 1] == 0xF1);
        if boundary && i > start {
            if let Ok(info) = decoder.decode(&rest[start..i], &mut pcm) {
                assert!(pcm[..info.channels * 1024].iter().all(|v| v.is_finite()));
            }
            start = i + 2;
            i += 1;
        }
        i += 1;
    }
});
