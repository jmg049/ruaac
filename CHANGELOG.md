# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

### Added

- `AacDecoder`: decodes AAC-LC access units (ISO/IEC 14496-3 `raw_data_block()`) to planar `f32` PCM. Single channel, channel pair and LFE elements; data stream, fill and program config elements; every window sequence and both window shapes; the eleven spectral codebooks with escapes; pulse data; TNS; mid/side and intensity stereo; perceptual noise substitution; channel configurations 1 to 7, 11, 12 and 14 or a program config element, up to eight channels. `reset` for seeking, `SEEK_PREROLL_FRAMES`, `FrameInfo` per access unit
- `AudioSpecificConfig`: `parse` (object types 2, 5 and 29 over an AAC-LC core, explicit sampling frequencies, program config elements, backward-compatible SBR and PS signalling), `from_adts` for ADTS header fields, `lc` for a new stream, and `to_bytes`
- HE-AAC streams decode as their AAC-LC core; `SbrSignal` (from the config) and `SbrStatus` (per access unit, from fill elements) report SBR data that was not applied
- Errors: `ConfigError`, `DecodeError` and `Unsupported` for coupling channel elements, 960-sample frames, AAC Main, LTP, SSR and the error-resilient object types
