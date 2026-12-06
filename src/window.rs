//! Window sequences and window shapes (ISO/IEC 14496-3 4.6.11), shared by decoding and encoding.

use crate::tables::generated::{KBD_LONG, KBD_SHORT, SINE_LONG, SINE_SHORT};

/// `window_sequence` (Table 4.110).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum WindowSequence {
    /// One long window.
    #[default]
    OnlyLong,
    /// Long window followed by a transition to short windows.
    LongStart,
    /// Eight short windows.
    EightShort,
    /// Transition from short windows back to a long window.
    LongStop,
}

impl WindowSequence {
    /// The sequence for a 2-bit `window_sequence` field.
    pub(crate) fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::OnlyLong,
            1 => Self::LongStart,
            2 => Self::EightShort,
            _ => Self::LongStop,
        }
    }

    /// The 2-bit field value.
    #[allow(dead_code)]
    pub(crate) fn bits(self) -> u32 {
        match self {
            Self::OnlyLong => 0,
            Self::LongStart => 1,
            Self::EightShort => 2,
            Self::LongStop => 3,
        }
    }
}

/// `window_shape`: sine (0) or Kaiser-Bessel derived (1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum WindowShape {
    /// Sine window.
    #[default]
    Sine,
    /// Kaiser-Bessel-derived window.
    Kbd,
}

impl WindowShape {
    /// Rising half of the long window (1024 values).
    pub(crate) fn long(self) -> &'static [f32; 1024] {
        match self {
            Self::Sine => &SINE_LONG,
            Self::Kbd => &KBD_LONG,
        }
    }

    /// Rising half of the short window (128 values).
    pub(crate) fn short(self) -> &'static [f32; 128] {
        match self {
            Self::Sine => &SINE_SHORT,
            Self::Kbd => &KBD_SHORT,
        }
    }
}
