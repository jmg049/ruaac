//! HE-AAC without the `he-aac` feature: refused where the config signals it, found where it does not.

#![cfg(not(feature = "he-aac"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

mod common;

use common::adts_frames;
use ruaac::{AacDecoder, AudioSpecificConfig, ConfigError, SbrSignal, SbrStatus, Unsupported};

#[test]
fn he_aac_is_refused_by_name() {
    for data in [
        &include_bytes!("fixtures/he_v1_stereo_44100.aac")[..],
        &include_bytes!("fixtures/he_v2_48000.aac")[..],
    ] {
        let frames = adts_frames(data);
        let f = &frames[0];
        let plain = AudioSpecificConfig::from_adts(f.profile, f.sampling_index, f.channel_config).unwrap();
        // The core decodes, and says that it is not everything.
        let mut decoder = AacDecoder::new(&plain).unwrap();
        let mut pcm = vec![0.0; decoder.channels() * 1024];
        assert_eq!(decoder.decode(f.payload, &mut pcm).unwrap().sbr, SbrStatus::NotDecoded);

        let config = plain.detect_sbr(frames.iter().map(|f| f.payload)).unwrap();
        assert!(matches!(config.sbr(), SbrSignal::Present { .. }));
        assert_eq!(config.output_sample_rate(), 2 * plain.sample_rate());
        let error = AacDecoder::new(&config).err().unwrap();
        assert_eq!(error, ConfigError::Unsupported(Unsupported::HeAac));
        assert!(error.to_string().contains("`he-aac` feature"), "{error}");
    }
    // Object type 5 in an MP4 file's config.
    let signalled = AudioSpecificConfig::parse(&[0x2B, 0x92, 0x08, 0x00]).unwrap();
    assert!(matches!(signalled.sbr(), SbrSignal::Present { .. }));
    assert!(AacDecoder::new(&signalled).is_err());
    // Plain AAC-LC is left alone.
    let frames = adts_frames(include_bytes!("fixtures/stereo_44100_nopns.aac"));
    let plain = AudioSpecificConfig::from_adts(1, frames[0].sampling_index, frames[0].channel_config).unwrap();
    assert_eq!(plain.detect_sbr(frames.iter().map(|f| f.payload)).unwrap(), plain);
}
