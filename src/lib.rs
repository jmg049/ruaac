//! A pure-Rust AAC-LC decoder for raw access units (ISO/IEC 14496-3).
//!
//! `ruaac` decodes the access units an MP4 sample or an ADTS frame carries into floating-point
//! PCM. It knows nothing about containers: the caller extracts access units and the
//! `AudioSpecificConfig` (or the ADTS header fields) and hands them over.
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
//! # What is decoded
//!
//! AAC-LC (audio object type 2) completely: single channel, channel pair and LFE elements, data
//! stream, fill and program config elements, all window sequences and both window shapes, the
//! eleven spectral codebooks with escapes, pulse data, TNS, mid/side and intensity stereo,
//! perceptual noise substitution, and channel configurations 1 to 7, 11, 12 and 14 or a program
//! config element, up to eight channels. Coupling channel elements, AAC Main prediction, LTP, SSR
//! and the error-resilient and low-delay object types return [`Unsupported`] errors.
//!
//! HE-AAC (SBR and PS) streams decode as their AAC-LC core at the core sampling rate. The config
//! ([`AudioSpecificConfig::sbr`]) and each decoded frame ([`FrameInfo::sbr`]) report that SBR data is
//! present and was not applied.
//!
//! # Output
//!
//! [`AacDecoder::decode`] writes planar `f32` samples, one block of [`FRAME_LENGTH`] samples per
//! channel, in AAC channel order ([`AacDecoder::channel_layout`] names each channel). Full scale is
//! `[-1, 1]`; values may exceed it slightly where the encoded signal clips.
//!
//! # Gapless playback and seeking
//!
//! The decoder outputs [`FRAME_LENGTH`] samples for every access unit, including the first. AAC
//! encoders delay their input: the transform overlap of 1024 samples plus any look-ahead (ffmpeg's
//! encoder writes 1024 priming samples, Apple's 2112). The container records that priming and the
//! padding at the end (`iTunSMPB`, or an MP4 edit list); the container layer trims them from the
//! decoded output. The decoder adds no delay of its own beyond the overlap that the priming count
//! already includes.
//!
//! To seek, call [`AacDecoder::reset`], decode [`SEEK_PREROLL_FRAMES`] access unit(s) before the
//! target and discard their output: the samples from then on equal those of a decode from the start
//! of the stream.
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
mod tables;
mod window;

pub use config::{AudioSpecificConfig, ChannelPosition, FRAME_LENGTH, MAX_CHANNELS, ProgramConfig, SbrSignal};
pub use decode::{AacDecoder, FrameInfo, SEEK_PREROLL_FRAMES, SbrStatus};
#[cfg(any(feature = "std", feature = "libm"))]
pub use encode::{AacEncoder, ENCODER_DELAY, EncoderOptions, RateControl};
pub use error::{ConfigError, DecodeError, EncodeError, Unsupported};
