//! Error types.

use core::fmt;

/// A feature of the AAC family that this crate does not implement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unsupported {
    /// An audio object type other than AAC-LC (or HE-AAC v1/v2 over an AAC-LC core).
    /// The value is the object type number of ISO/IEC 14496-3 Table 1.17.
    ObjectType(u8),
    /// HE-AAC (SBR, with or without parametric stereo), which needs the `he-aac` feature.
    HeAac,
    /// A frame length of 960 samples (`frameLengthFlag` set).
    FrameLength960,
    /// Channel configuration 13 (22.2) or a reserved configuration.
    ChannelConfiguration(u8),
    /// Main-profile prediction or long-term prediction data in an individual channel stream.
    Prediction,
    /// SSR gain control data.
    GainControl,
    /// `dependsOnCoreCoder` or an extension flag that selects a scalable or error-resilient layout.
    CoreCoder,
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unsupported::ObjectType(t) => write!(f, "audio object type {t} is not supported (AAC-LC and HE-AAC only)"),
            Unsupported::HeAac => f.write_str("HE-AAC needs the `he-aac` feature"),
            Unsupported::FrameLength960 => f.write_str("960-sample frames are not supported"),
            Unsupported::ChannelConfiguration(c) => write!(f, "channel configuration {c} is not supported"),
            Unsupported::Prediction => f.write_str("prediction data (AAC Main or LTP) is not supported"),
            Unsupported::GainControl => f.write_str("gain control data (AAC SSR) is not supported"),
            Unsupported::CoreCoder => f.write_str("scalable or core-coder configurations are not supported"),
        }
    }
}

/// An error from parsing an `AudioSpecificConfig`, ADTS header fields or a program config element,
/// or from building a decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// The data ended before the configuration was complete.
    Truncated,
    /// The sampling frequency index is reserved, or an explicit sampling frequency is zero.
    InvalidSampleRate,
    /// The configuration describes no channels, or more than [`MAX_CHANNELS`](crate::MAX_CHANNELS).
    InvalidChannels,
    /// A program config element is malformed.
    InvalidProgramConfig,
    /// The configuration asks for a feature this crate does not implement.
    Unsupported(Unsupported),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Truncated => f.write_str("audio specific config is truncated"),
            ConfigError::InvalidSampleRate => f.write_str("invalid sampling frequency"),
            ConfigError::InvalidChannels => f.write_str("invalid channel count or layout"),
            ConfigError::InvalidProgramConfig => f.write_str("malformed program config element"),
            ConfigError::Unsupported(u) => u.fmt(f),
        }
    }
}

impl core::error::Error for ConfigError {}

impl From<Unsupported> for ConfigError {
    fn from(u: Unsupported) -> Self {
        ConfigError::Unsupported(u)
    }
}

/// An error from decoding one access unit.
///
/// After an error the decoder stays usable: the next access unit decodes normally, although the
/// overlap from the failed frame is lost (the output of the next frame starts from silence on that
/// side, as after [`AacDecoder::reset`](crate::AacDecoder::reset)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The syntax read past the end of the access unit.
    Truncated,
    /// A syntax element holds a value the standard does not allow. The string names it.
    Malformed(&'static str),
    /// The access unit holds more channels, or other elements, than the configured channel layout.
    LayoutMismatch,
    /// The stream has channel configuration 0 and no program config element has described the layout
    /// yet.
    MissingLayout,
    /// The output slice is shorter than `channels * frame_length`.
    OutputTooSmall {
        /// Samples needed.
        needed: usize,
        /// Samples given.
        given: usize,
    },
    /// The access unit uses a feature this crate does not implement.
    Unsupported(Unsupported),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Truncated => f.write_str("access unit is truncated"),
            DecodeError::Malformed(what) => write!(f, "malformed access unit: {what}"),
            DecodeError::LayoutMismatch => f.write_str("access unit does not match the channel layout"),
            DecodeError::MissingLayout => f.write_str("no channel layout: channel configuration 0 without a PCE"),
            DecodeError::OutputTooSmall { needed, given } => {
                write!(f, "output buffer holds {given} samples, {needed} needed")
            },
            DecodeError::Unsupported(u) => u.fmt(f),
        }
    }
}

impl core::error::Error for DecodeError {}

impl From<Unsupported> for DecodeError {
    fn from(u: Unsupported) -> Self {
        DecodeError::Unsupported(u)
    }
}

/// An error from building or running an [`AacEncoder`](crate::AacEncoder).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// The sampling frequency is not one of the thirteen AAC rates.
    InvalidSampleRate,
    /// The channel count is not 1 to 6 or 8.
    InvalidChannels,
    /// The bit rate is below 200 bits per channel per frame or above the decoder buffer limit
    /// (6144 bits per channel per frame), or the quality is outside 1 to 10.
    InvalidBitrate,
    /// The input is not a whole number of samples per channel, holds more than 1024 per channel,
    /// or follows a short final frame.
    InvalidInput,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            EncodeError::InvalidSampleRate => "sampling frequency must be one of the AAC rates (8 to 96 kHz)",
            EncodeError::InvalidChannels => "channel count must be 1 to 6 or 8",
            EncodeError::InvalidBitrate => "bit rate or quality out of range",
            EncodeError::InvalidInput => "input must be 1 to 1024 samples per channel, planar",
        })
    }
}

impl core::error::Error for EncodeError {}
