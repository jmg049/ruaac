//! A pure-Rust AAC-LC and HE-AAC decoder, and AAC-LC encoder, for raw access units (ISO/IEC 14496-3).
//!
//! `ruaac` decodes the access units an MP4 sample or an ADTS frame carries into floating-point
//! PCM, and encodes PCM into such access units. It knows nothing about containers: the caller
//! extracts or stores access units and the `AudioSpecificConfig` (or the ADTS header fields).
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use ruaac::{AacDecoder, AudioSpecificConfig};
//!
//! let config = AudioSpecificConfig::parse(&[0x12, 0x10])?; // LC, 44.1 kHz, stereo
//! let mut decoder = AacDecoder::new(&config)?;
//! let mut pcm = vec![0.0f32; decoder.channels() * decoder.frame_length()];
//! // An access unit holding one channel pair element of silence and the END element.
//! let silent_frame = [0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E];
//! let info = decoder.decode(&silent_frame, &mut pcm)?;
//! assert_eq!(info.samples, 1024);
//! let left = &pcm[..1024];
//! let right = &pcm[1024..2048];
//! assert!(left.iter().chain(right).all(|&s| s == 0.0));
//! # Ok(()) }
//! ```
//!
//! # Encoding
//!
//! [`AacEncoder`] takes planar `f32` frames of 1024 samples per channel and returns one access unit
//! per frame, with [`AacEncoder::config`] for the container. A decode of its output starts with
//! [`ENCODER_DELAY`] priming samples and ends with [`AacEncoder::padding`] padding samples; with
//! both recorded, a write then read returns exactly the samples written.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use ruaac::{AacDecoder, AacEncoder, EncoderOptions};
//!
//! let mut encoder = AacEncoder::new(&EncoderOptions::new(44_100, 1).bitrate(96_000))?;
//! let tone: Vec<f32> = (0..4096).map(|n| 0.5 * (n as f32 * 0.05).sin()).collect();
//! let mut units = Vec::new();
//! let mut au = Vec::new();
//! for frame in tone.chunks(1024) {
//!     if encoder.encode(frame, &mut au)? {
//!         units.push(au.clone());
//!     }
//! }
//! while encoder.finish(&mut au)? {
//!     units.push(au.clone());
//! }
//! let mut decoder = AacDecoder::new(encoder.config())?;
//! let mut pcm = vec![0.0f32; 1024];
//! let mut decoded = Vec::new();
//! for au in &units {
//!     decoder.decode(au, &mut pcm)?;
//!     decoded.extend_from_slice(&pcm);
//! }
//! let start = ruaac::ENCODER_DELAY;
//! let decoded = &decoded[start..start + tone.len()];
//! assert_eq!(decoded.len() as u64 + start as u64 + encoder.padding(), units.len() as u64 * 1024);
//! # Ok(()) }
//! ```
//!
//! The encoder needs the default `std` feature, or `libm` without `std`; the decoder needs
//! neither.
//!
//! # What is decoded
//!
//! AAC-LC (audio object type 2) completely: single channel, channel pair and LFE elements, data
//! stream, fill and program config elements, all window sequences and both window shapes, the
//! eleven spectral codebooks with escapes, pulse data, TNS, mid/side and intensity stereo,
//! perceptual noise substitution, and channel configurations 1 to 7, 11, 12 and 14 or a program
//! config element with up to [`MAX_CHANNELS`] channels, and coupling channel elements. AAC Main
//! prediction, LTP, SSR and the error-resilient and low-delay object types return
//! [`Unsupported`] errors.
//!
//! With the `he-aac` feature, which is off by default, also HE-AAC (object type 5: AAC-LC with
//! spectral band replication, SBR) and HE-AAC v2 (object type 29: with parametric stereo, PS, too),
//! at the full rate. The core of such a stream runs at half the rate; [`AacDecoder::frame_length`]
//! is then 2048 and [`AacDecoder::sample_rate`] the full rate. The decoder does this when the config
//! signals SBR. Many streams do not signal it, ADTS never, so pass a stream's first access units to
//! [`AudioSpecificConfig::detect_sbr`] and build the decoder from the config it returns. Parametric
//! stereo is the version of the HE-AAC v2 profile: 20 parameter bands, without the phase
//! parameters.
//!
//! Without the feature, [`AacDecoder::new`] refuses a config that signals SBR
//! ([`Unsupported::HeAac`]). A stream that does not signal it decodes as its core, and every
//! [`FrameInfo`] says [`SbrStatus::NotDecoded`].
//!
//! # Output
//!
//! [`AacDecoder::decode`] writes planar `f32` samples, one block of [`AacDecoder::frame_length`]
//! samples per channel, in AAC channel order ([`AacDecoder::channel_layout`] names each channel). Full scale is
//! `[-1, 1]`; values may exceed it slightly where the encoded signal clips.
//!
//! # Gapless playback and seeking
//!
//! The decoder outputs [`AacDecoder::frame_length`] samples for every access unit, including the first. AAC
//! encoders delay their input: the transform overlap of 1024 samples plus any look-ahead (ffmpeg's
//! encoder writes 1024 priming samples, Apple's 2112). The container records that priming and the
//! padding at the end (`iTunSMPB`, or an MP4 edit list); the container layer trims them from the
//! decoded output. The decoder adds no delay of its own beyond the overlap that the priming count
//! already includes.
//!
//! With SBR the output is a further 962 samples late (481 at the core's rate), which HE-AAC encoders
//! include in the priming they record.
//!
//! To seek, call [`AacDecoder::reset`], decode [`AacDecoder::seek_preroll`] access unit(s) before the
//! target and discard their output: the samples from then on equal those of a decode from the start
//! of the stream, except for noise that the decoder makes up (PNS and SBR).
//!
//! # Perceptual noise substitution
//!
//! PNS bands are filled from a deterministic pseudo-random generator, so a given stream always
//! decodes to the same samples. No two decoders share a generator, so the noise-filled bands of a
//! stream that uses PNS cannot match another decoder sample for sample; every other band does.
//!
//! # Safety
//!
//! Access units and configs are untrusted input. Every length, offset, band limit, codebook number,
//! escape and filter order is checked once while parsing; the dequantiser, TNS filter and IMDCT
//! then run over ranges proven by those checks. Malformed input returns an error and never panics.
//! The few `unsafe` blocks are listed in `docs/unsafe.md`.

#![cfg_attr(not(any(test, feature = "std")), no_std)]

extern crate alloc;

mod bits;
mod config;
mod cpu;
mod decode;
#[cfg(any(feature = "std", feature = "libm"))]
mod encode;
mod error;
#[cfg(any(feature = "std", feature = "libm"))]
mod fmath;
mod huffman;
mod mdct;
#[cfg(target_arch = "x86_64")]
mod mdct_avx2;
mod tables;
mod window;

pub use config::{AudioSpecificConfig, ChannelPosition, FRAME_LENGTH, MAX_CHANNELS, ProgramConfig, SbrSignal};
pub use decode::{AacDecoder, FrameInfo, SEEK_PREROLL_FRAMES, SbrStatus};
#[cfg(any(feature = "std", feature = "libm"))]
pub use encode::{AacEncoder, ENCODER_DELAY, EncoderOptions, RateControl};
pub use error::{ConfigError, DecodeError, EncodeError, Unsupported};
