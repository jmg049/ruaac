# ruaac

[![MSRV](https://img.shields.io/badge/rustc-1.85%2B-orange.svg)](https://blog.rust-lang.org/2025/02/20/Rust-1.85.0.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure-Rust AAC-LC decoder and encoder ([ISO/IEC 14496-3](https://www.iso.org/standard/76383.html))
for raw access units: the payload of an MP4 sample or an ADTS frame. No C, no FFI. The decoder is
`no_std` + `alloc` with no dependencies; the encoder needs `std` (default) or the `libm` feature.

> Passes the ISO/IEC 14496-26 AAC-LC conformance streams it supports, and matches ffmpeg's native
> decoder sample for sample (within 6e-7) on a corpus of music, speech and test signals.

## Overview

- Decodes AAC-LC completely: single channel, channel pair and LFE elements, every window sequence
  and both window shapes, all eleven spectral codebooks with escapes, pulse data, TNS, mid/side
  and intensity stereo, perceptual noise substitution, and channel layouts up to 7.1 (channel
  configurations 1 to 7, 11, 12 and 14, or a program config element).
- HE-AAC (SBR, PS) streams decode as their AAC-LC core at the core sampling rate, and the decoder
  reports that SBR data was present and not applied. Coupling channel elements, AAC Main, LTP, SSR,
  960-sample frames and the error-resilient and low-delay object types return an `Unsupported`
  error.
- Containers are not this crate's business: MP4/M4A, ADTS and CAF parsing belong to the caller
  (in this workspace, `audio_samples_io`).
- Untrusted input never panics. Every length, band limit, codebook number, escape, pulse position
  and filter order is checked once while parsing; the dequantiser, TNS filter and IMDCT then run
  without checks. `unsafe` is limited to a few proven sites ([`docs/unsafe.md`](docs/unsafe.md)),
  all exercised under Miri. Fuzz targets cover config parsing and access-unit decoding.
- Needs Rust 1.85 or newer.

## Use

```toml
[dependencies]
ruaac = "0.1"
```

```rust
use ruaac::{AacDecoder, AudioSpecificConfig};

// From the AudioSpecificConfig of an MP4 `esds` box (here: LC, 44.1 kHz, stereo) ...
let config = AudioSpecificConfig::parse(&[0x12, 0x10])?;
// ... or from the fields of an ADTS header: profile, sampling index, channel configuration.
let config = AudioSpecificConfig::from_adts(1, 4, 2)?;

let mut decoder = AacDecoder::new(&config)?;
let mut pcm = vec![0.0f32; decoder.channels() * decoder.frame_length()];
for access_unit in access_units {
    let info = decoder.decode(access_unit, &mut pcm)?;
    // pcm holds planar f32: channel c in pcm[c * 1024..(c + 1) * 1024]
}
```

Output is planar `f32` in AAC channel order; `decoder.channel_layout()` names each channel
(for 5.1: centre, left, right, back left, back right, LFE).

### Gapless playback and seeking

The decoder returns 1024 samples per channel for every access unit, the first included. Encoders
delay their input (ffmpeg by 1024 samples, Apple by 2112); the container records that priming and
the end padding (`iTunSMPB` or an MP4 edit list), and the container layer trims them.

To seek, call `reset()`, decode `SEEK_PREROLL_FRAMES` (one) access unit before the target and
discard its output. From then on the output equals a decode from the start of the stream, except in
noise-substituted (PNS) bands, which hold different noise of the same energy.

### Perceptual noise substitution

PNS bands are filled from a deterministic generator, so a stream always decodes to the same
samples. The generator is the one ffmpeg's native decoder uses, so ruaac matches ffmpeg in noise
bands too, except where a stream signals correlated noise in a channel pair, which ruaac decodes as
the standard defines and ffmpeg does not. Against any other decoder (the ISO reference, fdk-aac,
Apple's) noise bands cannot match sample for sample; only their energy can.

## Encoding

```rust
use ruaac::{AacEncoder, EncoderOptions};

let mut encoder = AacEncoder::new(&EncoderOptions::new(48_000, 2).bitrate(128_000))?;
let asc = encoder.config().to_bytes(); // AudioSpecificConfig for the MP4 `esds` box
let mut au = Vec::new();
for frame in planar_frames {           // channel c at frame[c * 1024..(c + 1) * 1024]
    if encoder.encode(frame, &mut au)? {
        // au holds one access unit
    }
}
while encoder.finish(&mut au)? {
    // the last access units
}
let (priming, padding) = (encoder.priming(), encoder.padding()); // for iTunSMPB or an edit list
```

The encoder: sine windows with block switching on detected transients (grouped short windows),
a band-wise psychoacoustic model in the manner of ISO/IEC 13818-7 model 2 (Bark-domain
spreading, tonality-dependent signal-to-mask ratio, pre-echo control), mid/side per band, TNS on
long windows, scalefactors predicted from the masking threshold with one global offset searched
to fit the frame's bit budget, codebooks and sections chosen by dynamic programming, and a bit
reservoir. Rate control is a constant bit rate (`bitrate`) or constant quality (`quality`, 1 to
10). Mono to 5.1 (channel configurations 1 to 6) and 7.1 (configuration 7), in AAC channel order.
No PNS, intensity stereo or pulse data yet.

Quality against ffmpeg 8's native `aac` encoder at the same bit rate, ViSQOL v3 (audio mode)
MOS-LQO on the ViSQOL test recordings, both streams decoded by ffmpeg with the 1024 priming
samples removed:

| Item (48 kHz stereo) | 64 kb/s ruaac / ffmpeg | 96 kb/s | 128 kb/s |
|---|---|---|---|
| castanets | 4.06 / 4.08 | 4.51 / 4.15 | 4.61 / 4.50 |
| glockenspiel | 4.44 / 4.39 | 4.67 / 4.49 | 4.70 / 4.53 |
| guitar | 4.20 / 3.98 | 4.39 / 4.19 | 4.47 / 4.45 |
| harpsichord | 4.18 / 4.03 | 4.50 / 4.25 | 4.60 / 4.51 |
| piano (moonlight) | 4.64 / 4.65 | 4.68 / 4.68 | 4.70 / 4.70 |
| soprano | 4.18 / 3.75 | 4.38 / 3.93 | 4.50 / 4.35 |
| pop mix (steely) | 3.63 / 3.95 | 4.08 / 4.08 | 4.29 / 4.32 |

Speech (16 kHz mono, scored at 48 kHz): 4.50 / 4.51 at 24 kb/s, 4.58 / 4.57 at 32 kb/s, 4.68 / 4.69
at 48 kb/s. ruaac scores higher on most music, lower on the pop mix at 64 kb/s, and about the same
on speech. Its waveform SNR is lower than ffmpeg's in every case (for example 11 dB against 22 dB
on the guitar at 128 kb/s): it spends bits where the masking model and ViSQOL say they are heard,
including quiet high-frequency detail, rather than on waveform accuracy. libfdk_aac was not
available for comparison. Every stream the tests produce decodes in ffmpeg to the same samples as
in ruaac (within 2e-7, or 1.2e-4 where TNS's recursive filter amplifies float rounding).

Encode speed, ten minutes of stereo 44.1 kHz at 128 kb/s, interleaved runs: ruaac 2.5 s (median
of 5, `examples/encode_adts`), ffmpeg's encoder 7.3 s (one thread or default threads).
`cargo bench --bench encode` repeats the comparison.

## Conformance and accuracy

Checked against the ISO/IEC 14496-26 conformance bitstreams (the free `compressedMp4` and
`referencesWav` packages; not committed, see `tests/conformance.rs`): every AAC-LC stream with
1024-sample frames, eight channels or fewer and no coupling channels decodes, and those with
reference waveforms meet the standard's 16-bit accuracy criteria with large margins (RMS error
about 3.5e-8 of full scale against a limit of 8.8e-6). The two PNS streams match ffmpeg instead,
as explained above.

Against ffmpeg's native decoder on ffmpeg-encoded streams (8 to 96 kHz, mono to 7.1, 32 to
320 kb/s, ADTS and MP4, synthetic signals, music and speech): maximum absolute difference 6e-7,
about 135 dB SNR. `cargo test` runs these comparisons when ffmpeg is installed.

## Performance

Ten minutes of stereo 44.1 kHz AAC-LC at 128 kb/s (25 841 access units), decoded from memory on
one core, against ffmpeg 8's native decoder on the same file, runs interleaved on a shared
machine (median and interquartile range of 15 runs each):

| Decoder | Median | IQR | CPU time |
|---|---|---|---|
| ruaac (`examples/decode_adts`, including reading the file) | 269 ms | 267-278 ms | 265 ms |
| `ffmpeg -threads 1 -i f.aac -f f32le /dev/null` | 293 ms | 282-338 ms | about 610 ms |
| `ffmpeg -threads 1 -i f.aac -f null -` | 282 ms | 267-319 ms | about 600 ms |

ruaac matches ffmpeg's wall time on one thread while using less than half its CPU time (ffmpeg
runs demuxing and output in threads of their own); Python's AAC readers (`torchaudio`, `pydub`,
`audioread`) all go through ffmpeg. The IMDCT uses AVX when the CPU has it, chosen at run time,
with results identical to the baseline build. `cargo bench --bench decode` repeats the
comparison with Criterion.

## Patents

The MPEG-2 and MPEG-4 AAC-LC patents from the 1990s have expired in most jurisdictions. Some
HE-AAC (SBR and PS) patents may still be in force; this crate implements AAC-LC only, encodes no
SBR or PS and does not apply them when decoding. Via LA still licenses AAC; check your own situation if you ship a product.

## License

MIT, see [LICENSE](LICENSE). The Huffman codebooks and scalefactor band tables are the values of
ISO/IEC 14496-3, read from the reference software published with ISO/IEC 14496-5.
