# Changelog

All notable changes to this project will be documented in this file.

## 0.2.0 - 2026-12-16

### Added

- `he-aac` feature, off by default because some patents on it may still be in force (see the README): HE-AAC and HE-AAC v2 decoding, spectral band replication and parametric stereo (the HE-AAC v2 profile's version: 20 parameter bands, no phase parameters), at twice the core's rate or, where the config asks for it, at the core's own. Output equals ffmpeg's to rounding (94 dB or better on 96 real-audio streams from 16 to 96 kHz, mono to 5.1), and decoding is 1.1 to 1.2 times as fast as libavcodec
- `AudioSpecificConfig::detect_sbr`: finds SBR and parametric stereo in a stream that does not signal them, as no ADTS stream does
- `AudioSpecificConfig::output_sample_rate`, `AacDecoder::seek_preroll` and `SbrStatus::Decoded`

### Changed

- A config that signals SBR gives the complete signal with the `he-aac` feature: 2048 samples a channel for each access unit, at the full rate, and two channels with parametric stereo. `frame_length`, `channels`, `channel_layout` and `FrameInfo` say so; size buffers with them, not with `FRAME_LENGTH`. Without the feature `AacDecoder::new` returns `Unsupported::HeAac`. Such streams came out at half their rate, without the high band

## 0.1.0 - 2026-12-15

### Added

- `AacDecoder`: decodes AAC-LC access units (ISO/IEC 14496-3 `raw_data_block()`) to planar `f32` PCM. Single channel, channel pair and LFE elements; data stream, fill and program config elements; every window sequence and both window shapes; the eleven spectral codebooks with escapes; pulse data; TNS; mid/side and intensity stereo; perceptual noise substitution; coupling channel elements, dependently switched (before or after the targets' TNS) and independently switched; channel configurations 1 to 7, 11, 12 and 14 or a program config element with up to 93 channels (`MAX_CHANNELS`). `reset` for seeking, `SEEK_PREROLL_FRAMES`, `FrameInfo` per access unit
- `AudioSpecificConfig`: `parse` (object types 2, 5 and 29 over an AAC-LC core, explicit sampling frequencies, program config elements, backward-compatible SBR and PS signalling), `from_adts` for ADTS header fields, `lc` for a new stream, and `to_bytes`
- HE-AAC streams decode as their AAC-LC core; `SbrSignal` (from the config) and `SbrStatus` (per access unit, from fill elements) report SBR data that was not applied
- `AacEncoder` with `EncoderOptions` and `RateControl` (feature `std`, or `libm` without std): AAC-LC encoding of planar `f32` frames to raw access units, mono to 5.1 and 7.1. Block switching with transient detection, a band-wise psychoacoustic model with a level-referenced threshold in quiet, mid/side per band, TNS on long windows, perceptual noise substitution, noise-target scalefactors from measured quantisation error against a weighted masking threshold, refined by a rate-distortion trellis over neighbouring scalefactors that counts the scalefactor codewords, a rate loop over one global factor and bit price, codebook and section choice by dynamic programming over every codebook, a bit reservoir; constant bit rate or constant quality. `ENCODER_DELAY` (1024) and `AacEncoder::padding` give the gapless numbers; `AudioSpecificConfig::lc` and `to_bytes` give the config for the container
- Decoding is 1.5 times as fast as libavcodec's native decoder: one Huffman lookup per spectral codeword with its values and signs, dequantisation by table rows, an AVX2 and FMA IMDCT kernel chosen at run time
- Errors: `EncodeError`, and `ConfigError`, `DecodeError` and `Unsupported` for 960-sample frames, AAC Main, LTP, SSR and the error-resilient object types
