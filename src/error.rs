//! Error types.

use core::fmt;

/// A feature of the AAC family that this crate does not implement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unsupported {
    /// An audio object type other than AAC-LC (or HE-AAC v1/v2 over an AAC-LC core).
    /// The value is the object type number of ISO/IEC 14496-3 Table 1.17.
    ObjectType(u8),
    /// A frame length of 960 samples (`frameLengthFlag` set).
    FrameLength960,
    /// Channel configuration 13 (22.2) or a reserved configuration.
    ChannelConfiguration(u8),
    /// A coupling channel element (CCE).
    CouplingChannel,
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
            Unsupported::ObjectType(t) => write!(f, "audio object type {t} is not supported (AAC-LC only)"),
            Unsupported::FrameLength960 => f.write_str("960-sample frames are not supported"),
            Unsupported::ChannelConfiguration(c) => write!(f, "channel configuration {c} is not supported"),
            Unsupported::CouplingChannel => f.write_str("coupling channel elements are not supported"),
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
