//! AudioSpecificConfig parsing, serialisation and decoder construction.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(config) = ruaac::AudioSpecificConfig::parse(data) {
        assert!(config.channels() <= ruaac::MAX_CHANNELS);
        let again = ruaac::AudioSpecificConfig::parse(&config.to_bytes());
        assert!(again.is_ok(), "{config:?} does not round-trip");
        let _ = ruaac::AacDecoder::new(&config);
    }
});
