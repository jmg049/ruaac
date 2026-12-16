# ruaac

[![MSRV](https://img.shields.io/badge/rustc-1.85%2B-orange.svg)](https://blog.rust-lang.org/2025/02/20/Rust-1.85.0.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure-Rust AAC-LC and HE-AAC decoder, and AAC-LC encoder ([ISO/IEC 14496-3](https://www.iso.org/standard/76383.html))
for raw access units: the payload of an MP4 sample or an ADTS frame. No C, no FFI. The decoder is
`no_std` + `alloc` with no dependencies; the encoder needs `std` (default) or the `libm` feature.

> Passes the ISO/IEC 14496-26 AAC-LC conformance streams it supports, and matches ffmpeg's native
> decoder sample for sample (within 6e-7) on a corpus of music, speech and test signals.

## Overview

- Decodes AAC-LC completely: single channel, channel pair and LFE elements, every window sequence
  and both window shapes, all eleven spectral codebooks with escapes, pulse data, TNS, mid/side
  and intensity stereo, perceptual noise substitution, coupling channel elements (dependent and
  independent switching), and channel configurations 1 to 7, 11, 12 and 14 or a program config
  element with up to 93 channels.
- Decodes HE-AAC (spectral band replication, SBR) and HE-AAC v2 (parametric stereo, PS, in the
  profile's version with 20 parameter bands) at the full rate, with the `he-aac` feature. It is off
  by default; see [Patents](#patents). `detect_sbr` finds both in streams that do not signal them,
  which ADTS never does. Without the feature, a config that signals them is an `Unsupported` error.
- AAC Main, LTP, SSR, 960-sample frames and the error-resilient and low-delay object types return
  an `Unsupported` error.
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
ruaac = "0.2"
# or, to decode HE-AAC too:
# ruaac = { version = "0.2", features = ["he-aac"] }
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
spreading, tonality-dependent signal-to-mask ratio, pre-echo control, a threshold in quiet at
96 dB SPL for full scale that follows the running peak level), mid/side per band, TNS on long
windows and perceptual noise substitution for noise-like high bands. Each band first gets a
noise-target scalefactor, the coarsest whose measured quantisation error stays within its allowed
noise: the masking threshold times one global factor, weighted by the band's lines per Bark and
capped at half the band's energy so audible bands are not left empty. Around that target each band
has nine candidate scalefactors, measured for distortion and bits; a trellis over the bands picks
among them to minimise the noise-to-threshold ratio (weighted by Bark width) plus a bit price,
counting the scalefactor codewords, which are sent as differences. The global factor and the price
are searched together to fit each frame's budget; codebooks and sections are chosen by dynamic
programming over every codebook, and a bit reservoir carries unused bits forward. Rate control is
a constant bit rate (`bitrate`) or constant quality (`quality`, 1 to 10; about 55 to 70 kb/s at 1
and 320 to 390 kb/s at 10 for stereo music, rising with every step). Mono to 5.1 (channel
configurations 1 to 6) and 7.1 (configuration 7), in AAC channel order. No intensity stereo or
pulse data (intensity stereo was tried from 6 kHz at up to 32 kb/s per channel and lowered
ViSQOL by 0.07 to 0.10).

Quality against ffmpeg 9's native `aac` encoder, 15 stereo items (speech, castanets,
glockenspiel, guitar, harpsichord, piano, soprano, a dense pop mix, two orchestral pieces,
contrabassoon, synthetic electronic, applause and tones) and 6 mono items (speech and three music
downmixes) at 32 to 64 kb/s. Measures: ViSQOL v3 audio mode (MOS-LQO), a total noise-to-mask ratio
from an independent masking model (Johnston offsets, Schroeder spreading, threshold in quiet;
lower is better), SNR, segmental SNR, and noise before attacks. Mean ruaac / ffmpeg, with wins,
ties and losses of ruaac per item (ties: 0.05 MOS, 0.5 dB):

| kb/s | items | ViSQOL | NMR dB | SNR dB | segmental SNR dB | pre-echo dB |
|---|---|---|---|---|---|---|
| 32 (mono) | 6 | 4.10 / 4.01 (3-2-1) | 8.6 / 8.5 (2-1-3) | 13.2 / 15.6 (0-1-5) | 15.3 / 16.6 (0-1-5) | -12.1 / -11.5 (3-0-3) |
| 48 | 21 | 3.85 / 3.92 (8-3-10) | 7.5 / 8.5 (12-0-9) | 13.8 / 12.9 (11-0-10) | 16.6 / 14.0 (11-0-10) | -12.6 / -10.2 (9-2-7) |
| 64 | 21 | 4.06 / 4.07 (5-6-10) | 4.6 / 5.1 (7-5-9) | 16.7 / 18.6 (1-6-14) | 19.8 / 20.1 (5-2-14) | -15.5 / -16.3 (6-4-8) |
| 96 | 15 | 4.19 / 4.10 (8-5-2) | 2.0 / 1.1 (5-4-6) | 19.1 / 22.2 (1-1-13) | 22.6 / 24.8 (1-2-12) | -17.7 / -19.2 (4-3-5) |
| 128 | 15 | 4.35 / 4.33 (5-7-3) | -2.1 / -2.8 (7-1-7) | 22.9 / 25.7 (2-2-11) | 25.8 / 27.5 (1-5-9) | -20.7 / -21.9 (5-2-5) |
| 192 | 15 | 4.50 / 4.60 (0-5-10) | -9.3 / -7.7 (12-1-2) | 29.1 / 31.0 (2-1-12) | 30.1 / 30.6 (0-9-6) | -24.2 / -27.4 (3-0-9) |

ruaac holds its bit rate exactly; ffmpeg undershoots by 4 to 6 % on music and most on mono speech
(27 kb/s for 32). At ffmpeg's measured rate per item, ruaac's noise-to-mask ratio is 0.9 dB worse
at 32 kb/s, 0.7 at 64, 1.9 at 96 and 2.1 at 128, and better by 0.5 at 48 and level at 192; ViSQOL
at that rate is 0.03 higher at 32 and 96, 0.02 to 0.09 lower at 48, 64 and 128 and 0.13 lower at
192.
The remaining gaps are waveform SNR from 64 kb/s up, noise before attacks from 64 kb/s up, and
ViSQOL at 192 kb/s. Against faac 2.1, ruaac has the lower noise-to-mask ratio at every rate (by 3
to 8 dB) and the higher ViSQOL at 32, 64 and 96 kb/s. libfdk_aac was not available for
comparison. Every stream the tests produce decodes in ffmpeg to the same samples as in ruaac
(within 2e-7, or 1.2e-4 where TNS's recursive filter amplifies float rounding).

Encode speed, ten minutes of stereo 44.1 kHz at 128 kb/s, interleaved runs: ruaac 2.1 s (median
of 5, `examples/encode_adts`), ffmpeg's encoder 7.2 s (one thread).
`cargo bench --bench encode` repeats the comparison.

## Conformance and accuracy

Checked against the ISO/IEC 14496-26 conformance bitstreams (the free `compressedMp4` and
`referencesWav` packages; not committed, see `tests/conformance.rs`): every AAC-LC stream with
1024-sample frames decodes, including the coupling channel streams (al07) and the 48-channel
streams (al08), and those with
reference waveforms meet the standard's 16-bit accuracy criteria with large margins (RMS error
about 3.5e-8 of full scale against a limit of 8.8e-6). The two PNS streams match ffmpeg instead,
as explained above.

Against ffmpeg's native decoder on ffmpeg-encoded streams (8 to 96 kHz, mono to 7.1, 32 to
320 kb/s, ADTS and MP4, synthetic signals, music and speech): maximum absolute difference 6e-7,
about 135 dB SNR. `cargo test` runs these comparisons when ffmpeg is installed.

HE-AAC against ffmpeg on 96 streams of music from fdk-aac (v1 and v2, 16 to 96 kHz, mono to 5.1,
16 to 160 kb/s): equal lengths, maximum absolute difference 8e-6, SNR at least 94 dB after the
first two access units. Pure tones make SBR's prediction ill-conditioned, and there the two differ
by up to 3e-4.

## Performance

Ten minutes of AAC-LC at 44.1 kHz (25 841 access units), decoded on one core of an i7-13700KF
against ffmpeg 9's native decoder, eleven interleaved runs each, median (interquartile range).
"Decode only" is the decode loop from memory: ruaac's `examples/decode_adts`, and libavcodec's
`aac` decoder called in-process with one thread on packets read beforehand. "Process" is the whole
command, file reading included; the ffmpeg command line runs demuxing, decoding and output in
threads of their own even with `-threads 1`.

| Stream | ruaac decode only | libavcodec decode only | ruaac process | `ffmpeg -threads 1` | `ffmpeg` default threads |
|---|---|---|---|---|---|
| stereo 128 kb/s | 115 ms (112-121) | 181 ms (180-183) | 126 ms | 316 ms | 354 ms |
| stereo 256 kb/s | 171 ms (165-247) | 250 ms (249-254) | 182 ms | 426 ms | 434 ms |
| 5.1 384 kb/s | 298 ms (297-305) | 438 ms (436-442) | 308 ms | 595 ms | 606 ms |

HE-AAC, two minutes of stereo at 48 kHz, decode only, best of nine runs on the same machine:

| Stream | ruaac | libavcodec |
|---|---|---|
| v1, 64 kb/s | 63 ms | 74 ms |
| v2, 32 kb/s | 65 ms | 71 ms |

ruaac decodes AAC-LC 1.5 times as fast as libavcodec's decoder and 2 to 2.5 times as fast as the ffmpeg
command line. The spectral decoder reads each Huffman codeword with one table lookup that carries
its values, sign count and lengths, two codewords per refill of a register bit cache, and
dequantises through rows of `|q|^(4/3)` with sign masks. The IMDCT has an AVX2 and FMA kernel
(an AVX build and a baseline build otherwise), chosen at run time; the FMA kernel agrees with the
baseline to float rounding. Python's AAC readers (`torchaudio`, `pydub`, `audioread`) all go
through ffmpeg. `cargo bench --bench decode` repeats the comparison with Criterion.

## Patents

The MPEG-2 and MPEG-4 AAC-LC patents from the 1990s have expired in most jurisdictions.

HE-AAC is newer. As of December 2026, Google Patents shows most SBR and parametric stereo patents as
expired, but some as active in the United States into late 2027, such as US 8,116,460 and
US 7,933,415. Its decoding is therefore behind the `he-aac` feature, which is off by default, and
none of that code is compiled without it. This crate does not encode HE-AAC.

Via LA still licenses AAC, HE-AAC included, to makers of products that encode or decode it. This is
not legal advice: check your own situation before you ship a product, above all with `he-aac` on.

## License

MIT, see [LICENSE](LICENSE). The Huffman codebooks and scalefactor band tables are the values of
ISO/IEC 14496-3, read from the reference software published with ISO/IEC 14496-5.
