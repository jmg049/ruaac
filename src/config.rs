//! `AudioSpecificConfig` (ISO/IEC 14496-3 1.6.2.1), program config elements (4.4.1.1) and channel
//! layouts.

use alloc::vec;
use alloc::vec::Vec;

use crate::bits::{BitReader, BitWriter, PADDING};
#[cfg(not(feature = "he-aac"))]
use crate::decode::SbrStatus;
use crate::decode::{AacDecoder, STEREO};
use crate::error::{ConfigError, Unsupported};
use crate::tables::{SAMPLE_RATES, sampling_index_for_rate};

/// Most output channels a stream can have: a program config element describes up to 15 front,
/// 15 side and 15 back elements, each a channel pair, and 3 LFE channels.
pub const MAX_CHANNELS: usize = 93;

/// Samples per channel in one AAC-LC access unit. With SBR the output is twice as long
/// ([`AacDecoder::frame_length`]).
pub const FRAME_LENGTH: usize = 1024;

/// AAC-LC audio object type.
pub(crate) const AOT_LC: u8 = 2;
/// SBR audio object type (HE-AAC v1).
const AOT_SBR: u8 = 5;
/// PS audio object type (HE-AAC v2).
const AOT_PS: u8 = 29;

/// Loudspeaker position of a decoded channel.
///
/// Positions follow the names of ISO/IEC 14496-3 Table 1.19 and the program config element's
/// front, side and back groups, mapped onto the WAVE channel-mask vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChannelPosition {
    /// Front centre.
    FrontCenter,
    /// Front left.
    FrontLeft,
    /// Front right.
    FrontRight,
    /// Front left of centre (the inner front pair of channel configuration 7).
    FrontLeftOfCenter,
    /// Front right of centre.
    FrontRightOfCenter,
    /// Side left.
    SideLeft,
    /// Side right.
    SideRight,
    /// Back (rear surround) left.
    BackLeft,
    /// Back (rear surround) right.
    BackRight,
    /// Back centre.
    BackCenter,
    /// Low-frequency effects.
    Lfe,
    /// Top front left (vertical height).
    TopFrontLeft,
    /// Top front right (vertical height).
    TopFrontRight,
    /// A channel whose position the configuration does not state.
    Unknown,
}

/// Kind of a syntactic element that carries channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ElementKind {
    /// Single channel element.
    Sce,
    /// Channel pair element.
    Cpe,
    /// Low-frequency effects element.
    Lfe,
}

/// One channel-carrying element of a layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) kind: ElementKind,
    /// Element instance tag the stream must use, if the layout came from a PCE.
    pub(crate) tag: Option<u8>,
    /// First output channel of the element.
    pub(crate) channel: usize,
    /// Program config element group: 0 front, 1 side, 2 back, 3 LFE.
    pub(crate) group: u8,
}

/// The channel layout of a stream: its elements in output order and the position of each channel.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct Layout {
    pub(crate) slots: Vec<Slot>,
    pub(crate) positions: Vec<ChannelPosition>,
    /// The coupling channel elements a program config element lists, as their 5-bit fields
    /// (`cc_element_is_ind_sw` and the instance tag).
    pub(crate) cc: Vec<u8>,
}

impl Layout {
    fn push(&mut self, kind: ElementKind, tag: Option<u8>, positions: &[ChannelPosition]) {
        let group = match positions.first() {
            Some(ChannelPosition::SideLeft | ChannelPosition::SideRight) => 1,
            Some(ChannelPosition::BackLeft | ChannelPosition::BackRight | ChannelPosition::BackCenter) => 2,
            Some(ChannelPosition::Lfe) => 3,
            _ => 0,
        };
        self.push_group(kind, tag, positions, group);
    }

    fn push_group(&mut self, kind: ElementKind, tag: Option<u8>, positions: &[ChannelPosition], group: u8) {
        self.slots.push(Slot {
            kind,
            tag,
            channel: self.positions.len(),
            group,
        });
        self.positions.extend_from_slice(positions);
    }

    /// The layout lists coupling channel elements.
    pub(crate) fn coupling(&self) -> bool {
        !self.cc.is_empty()
    }

    /// The layout of channel configuration `config` (Table 1.19), or `None` for configuration 0.
    fn for_configuration(config: u8) -> Result<Option<Self>, ConfigError> {
        use ChannelPosition::{
            BackCenter, BackLeft, BackRight, FrontCenter, FrontLeft, FrontLeftOfCenter, FrontRight, FrontRightOfCenter,
            SideLeft, SideRight, TopFrontLeft, TopFrontRight,
        };
        use ElementKind::{Cpe, Sce};
        let mut l = Layout::default();
        let front = |l: &mut Layout| {
            l.push(Sce, None, &[FrontCenter]);
            l.push(Cpe, None, &[FrontLeft, FrontRight]);
        };
        match config {
            0 => return Ok(None),
            1 => l.push(Sce, None, &[FrontCenter]),
            2 => l.push(Cpe, None, &[FrontLeft, FrontRight]),
            3 => front(&mut l),
            4 => {
                front(&mut l);
                l.push(Sce, None, &[BackCenter]);
            },
            5 | 6 => {
                front(&mut l);
                l.push(Cpe, None, &[BackLeft, BackRight]);
                if config == 6 {
                    l.push(ElementKind::Lfe, None, &[ChannelPosition::Lfe]);
                }
            },
            7 => {
                l.push(Sce, None, &[FrontCenter]);
                l.push(Cpe, None, &[FrontLeftOfCenter, FrontRightOfCenter]);
                l.push(Cpe, None, &[FrontLeft, FrontRight]);
                l.push(Cpe, None, &[BackLeft, BackRight]);
                l.push(ElementKind::Lfe, None, &[ChannelPosition::Lfe]);
            },
            11 => {
                front(&mut l);
                l.push(Cpe, None, &[SideLeft, SideRight]);
                l.push(Sce, None, &[BackCenter]);
                l.push(ElementKind::Lfe, None, &[ChannelPosition::Lfe]);
            },
            12 => {
                front(&mut l);
                l.push(Cpe, None, &[SideLeft, SideRight]);
                l.push(Cpe, None, &[BackLeft, BackRight]);
                l.push(ElementKind::Lfe, None, &[ChannelPosition::Lfe]);
            },
            14 => {
                front(&mut l);
                l.push(Cpe, None, &[BackLeft, BackRight]);
                l.push(ElementKind::Lfe, None, &[ChannelPosition::Lfe]);
                l.push(Cpe, None, &[TopFrontLeft, TopFrontRight]);
            },
            c => return Err(Unsupported::ChannelConfiguration(c).into()),
        }
        Ok(Some(l))
    }
}

/// A program config element (ISO/IEC 14496-3 4.4.1.1): an explicit channel layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramConfig {
    pub(crate) element_instance_tag: u8,
    pub(crate) object_type: u8,
    pub(crate) sampling_frequency_index: u8,
    pub(crate) layout: Layout,
}

impl ProgramConfig {
    /// The element instance tag of the PCE.
    #[must_use]
    pub fn element_instance_tag(&self) -> u8 {
        self.element_instance_tag
    }

    /// The audio object type the PCE names (its 2-bit `object_type` field plus one).
    #[must_use]
    pub fn object_type(&self) -> u8 {
        self.object_type + 1
    }

    /// The sampling frequency index the PCE names.
    #[must_use]
    pub fn sampling_frequency_index(&self) -> u8 {
        self.sampling_frequency_index
    }

    /// Positions of the channels the PCE describes, in decoder output order.
    #[must_use]
    pub fn channel_layout(&self) -> &[ChannelPosition] {
        &self.layout.positions
    }

    /// Parses a PCE that starts at the reader's position. Byte alignment of the comment field is
    /// relative to the start of the reader's buffer, as the standard defines it for both the
    /// `AudioSpecificConfig` and the raw data block.
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self, ConfigError> {
        use ChannelPosition::*;
        let element_instance_tag = br.read(4) as u8;
        let object_type = br.read(2) as u8;
        let sampling_frequency_index = br.read(4) as u8;
        let num_front = br.read(4);
        let num_side = br.read(4);
        let num_back = br.read(4);
        let num_lfe = br.read(2);
        let num_assoc = br.read(3);
        let num_cc = br.read(4);
        if br.bit() {
            br.skip(4); // mono_mixdown_element_number
        }
        if br.bit() {
            br.skip(4); // stereo_mixdown_element_number
        }
        if br.bit() {
            br.skip(3); // matrix_mixdown_idx, pseudo_surround_enable
        }
        let mut layout = Layout::default();
        let mut groups = [(num_front, 0u8), (num_side, 1), (num_back, 2)];
        for (count, group) in &mut groups {
            let mut sce_seen = 0u32;
            let mut cpe_seen = 0u32;
            for _ in 0..*count {
                let is_cpe = br.bit();
                let tag = Some(br.read(4) as u8);
                if is_cpe {
                    let pair = match (*group, cpe_seen) {
                        (0, 0) => [FrontLeft, FrontRight],
                        (0, 1) => [FrontLeftOfCenter, FrontRightOfCenter],
                        (1, 0) => [SideLeft, SideRight],
                        (2, 0) => [BackLeft, BackRight],
                        _ => [Unknown, Unknown],
                    };
                    cpe_seen += 1;
                    layout.push_group(ElementKind::Cpe, tag, &pair, *group);
                } else {
                    let pos = match (*group, sce_seen) {
                        (0, 0) => FrontCenter,
                        (2, 0) => BackCenter,
                        _ => Unknown,
                    };
                    sce_seen += 1;
                    layout.push_group(ElementKind::Sce, tag, &[pos], *group);
                }
            }
        }
        for _ in 0..num_lfe {
            let tag = Some(br.read(4) as u8);
            layout.push(ElementKind::Lfe, tag, &[Lfe]);
        }
        br.skip(4 * num_assoc as usize);
        layout.cc = (0..num_cc).map(|_| br.read(5) as u8).collect();
        br.byte_align();
        let comment_bytes = br.read(8) as usize;
        br.skip(8 * comment_bytes);
        if br.overrun() {
            return Err(ConfigError::Truncated);
        }
        if layout.positions.is_empty() || layout.positions.len() > MAX_CHANNELS {
            return Err(ConfigError::InvalidChannels);
        }
        Ok(Self {
            element_instance_tag,
            object_type,
            sampling_frequency_index,
            layout,
        })
    }
}

/// How the configuration signals spectral band replication (HE-AAC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SbrSignal {
    /// The configuration says nothing about SBR. The stream may still carry SBR data (implicit
    /// signalling): [`AudioSpecificConfig::detect_sbr`] finds it, and a decoder reports it per access
    /// unit in [`FrameInfo::sbr`](crate::FrameInfo::sbr).
    NotSignalled,
    /// The configuration states that the stream has no SBR data.
    Absent,
    /// The stream carries SBR data, as the configuration states (explicit signalling) or
    /// [`AudioSpecificConfig::detect_sbr`] found. The decoder applies it.
    Present {
        /// Output sampling frequency once SBR is applied (normally twice the core rate).
        sample_rate: u32,
        /// Parametric stereo is signalled too (HE-AAC v2).
        ps: bool,
    },
}

/// A parsed `AudioSpecificConfig` for an AAC-LC stream, with or without HE-AAC extensions.
///
/// Build one with [`parse`](Self::parse) (from an MP4 `esds` descriptor, a Matroska `CodecPrivate`
/// or any other carrier of the raw config), [`from_adts`](Self::from_adts) (from the fields of an
/// ADTS header) or [`lc`](Self::lc) (for a stream to be encoded), then pass it to
/// [`AacDecoder::new`](crate::AacDecoder::new).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSpecificConfig {
    pub(crate) signalled_object_type: u8,
    pub(crate) sampling_frequency_index: Option<u8>,
    pub(crate) sample_rate: u32,
    /// Index of the band and TNS tables for `sample_rate`.
    pub(crate) table_index: usize,
    pub(crate) channel_configuration: u8,
    pub(crate) layout: Option<Layout>,
    pub(crate) program_config: Option<ProgramConfig>,
    pub(crate) sbr: SbrSignal,
}

impl AudioSpecificConfig {
    /// Parses an `AudioSpecificConfig` (ISO/IEC 14496-3 1.6.2.1).
    ///
    /// Accepts audio object type 2 (AAC-LC), and 5 or 29 (HE-AAC v1 and v2) over an AAC-LC core.
    /// Reads the explicit sampling frequency (index 15), the program config element of channel
    /// configuration 0, and the backward-compatible SBR and PS extension signalling after the
    /// `GASpecificConfig`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Truncated`] if the data ends early, [`ConfigError::InvalidSampleRate`] for a
    /// reserved sampling frequency index, [`ConfigError::InvalidChannels`] or
    /// [`ConfigError::InvalidProgramConfig`] for a bad layout, and [`ConfigError::Unsupported`] for
    /// other object types, 960-sample frames, core-coder dependence and channel configuration 13.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // AAC-LC, 44.1 kHz, stereo: the two bytes an MP4 `esds` box carries.
    /// let config = ruaac::AudioSpecificConfig::parse(&[0x12, 0x10])?;
    /// assert_eq!(config.sample_rate(), 44100);
    /// assert_eq!(config.channels(), 2);
    /// # Ok(()) }
    /// ```
    pub fn parse(data: &[u8]) -> Result<Self, ConfigError> {
        // The config is short (a PCE adds at most a few hundred bytes); copy it into a padded buffer.
        let mut buf = Vec::with_capacity(data.len() + PADDING);
        buf.extend_from_slice(data);
        buf.resize(data.len() + PADDING, 0);
        let mut br = BitReader::new(&buf, data.len()).ok_or(ConfigError::Truncated)?;
        let config = Self::read(&mut br)?;
        if br.overrun() {
            return Err(ConfigError::Truncated);
        }
        Ok(config)
    }

    fn read(br: &mut BitReader<'_>) -> Result<Self, ConfigError> {
        let mut aot = read_object_type(br);
        let signalled_object_type = aot;
        let (mut sampling_frequency_index, mut sample_rate) = read_sampling_frequency(br)?;
        let channel_configuration = br.read(4) as u8;
        let mut sbr = SbrSignal::NotSignalled;
        if aot == AOT_SBR || aot == AOT_PS {
            let (_, ext_rate) = read_sampling_frequency(br)?;
            sbr = SbrSignal::Present {
                sample_rate: ext_rate,
                ps: aot == AOT_PS,
            };
            aot = read_object_type(br);
        }
        if br.overrun() {
            return Err(ConfigError::Truncated);
        }
        if aot != AOT_LC {
            return Err(Unsupported::ObjectType(aot).into());
        }
        // GASpecificConfig
        if br.bit() {
            return Err(Unsupported::FrameLength960.into());
        }
        if br.bit() {
            return Err(Unsupported::CoreCoder.into());
        }
        let extension_flag = br.bit();
        let mut program_config = None;
        if channel_configuration == 0 {
            let pce = ProgramConfig::read(br).map_err(|e| match e {
                ConfigError::Truncated => ConfigError::Truncated,
                ConfigError::InvalidChannels => ConfigError::InvalidChannels,
                _ => ConfigError::InvalidProgramConfig,
            })?;
            program_config = Some(pce);
        }
        if extension_flag {
            // extensionFlag3 for AAC-LC; reserved for future versions.
            br.skip(1);
        }
        if br.overrun() {
            return Err(ConfigError::Truncated);
        }
        // Backward-compatible extension signalling (1.6.2.1, syncExtensionType 0x2b7 and 0x548).
        if !matches!(sbr, SbrSignal::Present { .. }) && br.remaining() >= 16 && br.peek(11) == 0x2B7 {
            br.skip(11);
            let ext_aot = read_object_type(br);
            if ext_aot == AOT_SBR {
                if br.bit() {
                    let (_, ext_rate) = read_sampling_frequency(br)?;
                    let mut ps = false;
                    if br.remaining() >= 12 && br.peek(11) == 0x548 {
                        br.skip(11);
                        ps = br.bit();
                    }
                    sbr = SbrSignal::Present {
                        sample_rate: ext_rate,
                        ps,
                    };
                } else {
                    sbr = SbrSignal::Absent;
                }
            }
            if br.overrun() {
                return Err(ConfigError::Truncated);
            }
        }
        if sample_rate == 0 {
            return Err(ConfigError::InvalidSampleRate);
        }
        let table_index = match sampling_frequency_index {
            Some(i) => usize::from(i),
            None => sampling_index_for_rate(sample_rate),
        };
        // A standard rate given explicitly uses the same tables as its index.
        if sampling_frequency_index.is_none() {
            if let Some(i) = SAMPLE_RATES.iter().position(|&r| r == sample_rate) {
                sampling_frequency_index = Some(i as u8);
                sample_rate = SAMPLE_RATES.get(i).copied().unwrap_or(sample_rate);
            }
        }
        let layout = match &program_config {
            Some(pce) => Some(pce.layout.clone()),
            None => Layout::for_configuration(channel_configuration)?,
        };
        Ok(Self {
            signalled_object_type,
            sampling_frequency_index,
            sample_rate,
            table_index,
            channel_configuration,
            layout,
            program_config,
            sbr,
        })
    }

    /// Builds the configuration that the fields of an ADTS header describe.
    ///
    /// `profile` is the header's 2-bit `profile_ObjectType` field (1 for AAC-LC),
    /// `sampling_frequency_index` its 4-bit index and `channel_configuration` its 3-bit field. With
    /// channel configuration 0 the layout comes from the program config element the stream carries
    /// in its first raw data block.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Unsupported`] unless `profile` is 1 (AAC-LC), [`ConfigError::InvalidSampleRate`]
    /// for an index above 12.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let config = ruaac::AudioSpecificConfig::from_adts(1, 4, 2)?; // LC, 44.1 kHz, stereo
    /// assert_eq!(config.sample_rate(), 44100);
    /// # Ok(()) }
    /// ```
    pub fn from_adts(
        profile: u8,
        sampling_frequency_index: u8,
        channel_configuration: u8,
    ) -> Result<Self, ConfigError> {
        let aot = profile.saturating_add(1);
        if aot != AOT_LC {
            return Err(Unsupported::ObjectType(aot).into());
        }
        let sample_rate = *SAMPLE_RATES
            .get(usize::from(sampling_frequency_index))
            .ok_or(ConfigError::InvalidSampleRate)?;
        if channel_configuration > 7 {
            return Err(Unsupported::ChannelConfiguration(channel_configuration).into());
        }
        let layout = Layout::for_configuration(channel_configuration)?;
        Ok(Self {
            signalled_object_type: AOT_LC,
            sampling_frequency_index: Some(sampling_frequency_index),
            sample_rate,
            table_index: usize::from(sampling_frequency_index),
            channel_configuration,
            layout,
            program_config: None,
            sbr: SbrSignal::NotSignalled,
        })
    }

    /// An AAC-LC configuration for one of the thirteen standard sampling frequencies and a channel
    /// configuration from Table 1.19 (1 to 7, 11, 12 or 14).
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSampleRate`] for a rate outside the standard list,
    /// [`ConfigError::InvalidChannels`] for configuration 0, and [`ConfigError::Unsupported`] for
    /// configuration 13 or a reserved one.
    pub fn lc(sample_rate: u32, channel_configuration: u8) -> Result<Self, ConfigError> {
        let index = SAMPLE_RATES
            .iter()
            .position(|&r| r == sample_rate)
            .ok_or(ConfigError::InvalidSampleRate)?;
        let layout = Layout::for_configuration(channel_configuration)?.ok_or(ConfigError::InvalidChannels)?;
        Ok(Self {
            signalled_object_type: AOT_LC,
            sampling_frequency_index: Some(index as u8),
            sample_rate,
            table_index: index,
            channel_configuration,
            layout: Some(layout),
            program_config: None,
            sbr: SbrSignal::Absent,
        })
    }

    /// Serialises the configuration as an `AudioSpecificConfig`, as an MP4 `esds` box or Matroska
    /// `CodecPrivate` stores it.
    ///
    /// Writes the object type the config signals (2, 5 or 29), the sampling frequency (by index, or
    /// explicitly when the rate has no index), the channel configuration, the `GASpecificConfig` and,
    /// for channel configuration 0, the program config element. A config whose SBR signalling is
    /// [`SbrSignal::Absent`] or [`SbrSignal::NotSignalled`] is written as plain AAC-LC.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        let write_rate = |w: &mut BitWriter, index: Option<u8>, rate: u32| match index {
            Some(i) => w.write(u32::from(i), 4),
            None => {
                w.write(15, 4);
                w.write(rate, 24);
            },
        };
        match self.sbr {
            SbrSignal::Present { sample_rate, ps } => {
                w.write(u32::from(if ps { AOT_PS } else { AOT_SBR }), 5);
                write_rate(&mut w, self.sampling_frequency_index, self.sample_rate);
                w.write(u32::from(self.channel_configuration), 4);
                let ext_index = SAMPLE_RATES.iter().position(|&r| r == sample_rate).map(|i| i as u8);
                write_rate(&mut w, ext_index, sample_rate);
                w.write(u32::from(AOT_LC), 5);
            },
            _ => {
                w.write(u32::from(AOT_LC), 5);
                write_rate(&mut w, self.sampling_frequency_index, self.sample_rate);
                w.write(u32::from(self.channel_configuration), 4);
            },
        }
        w.write(0, 3); // frameLengthFlag, dependsOnCoreCoder, extensionFlag
        if let Some(pce) = &self.program_config {
            write_pce(&mut w, pce);
        }
        w.finish()
    }

    /// Looks for SBR and parametric stereo data in a stream's first access units, and returns the
    /// config with what it found.
    ///
    /// ADTS has no field for HE-AAC, and an MP4 file may leave it out or state SBR without the
    /// parametric stereo, so a decoder built from such a config gives the core alone, or one channel
    /// where there should be two. Pass the access units from the start of the stream, or from any
    /// point in it. A file starts with everything needed; for a stream joined in the middle, pass
    /// about a second's worth, since the headers are repeated only now and then. Reading stops at the
    /// first access unit that settles it.
    ///
    /// A config that rules SBR out ([`SbrSignal::Absent`]) is returned as it is. Access units that do
    /// not decode are passed over.
    ///
    /// Without the `he-aac` feature this finds SBR but not parametric stereo, and
    /// [`AacDecoder::new`](crate::AacDecoder::new) refuses the config.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use ruaac::{AacDecoder, AudioSpecificConfig, SbrSignal};
    ///
    /// let config = AudioSpecificConfig::from_adts(1, 7, 1)?; // LC, 22.05 kHz, mono
    /// let units: [&[u8]; 1] = [&[0x00, 0x00, 0x00, 0x07]]; // plain AAC-LC
    /// let config = config.detect_sbr(units)?;
    /// assert_eq!(config.sbr(), SbrSignal::NotSignalled);
    /// let decoder = AacDecoder::new(&config)?;
    /// # Ok(()) }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`AacDecoder::new`](crate::AacDecoder::new).
    pub fn detect_sbr<'a>(&self, access_units: impl IntoIterator<Item = &'a [u8]>) -> Result<Self, ConfigError> {
        let (sample_rate, ps) = match self.sbr {
            SbrSignal::Absent => return Ok(self.clone()),
            SbrSignal::NotSignalled => (self.sample_rate.saturating_mul(2), false),
            SbrSignal::Present { sample_rate, ps } => (sample_rate, ps),
        };
        let with = |ps| Self {
            sbr: SbrSignal::Present { sample_rate, ps },
            ..self.clone()
        };
        if ps {
            return Ok(self.clone());
        }
        self.search_sbr(access_units, with)
    }

    /// The search of [`detect_sbr`](Self::detect_sbr), by decoding; `with` gives the config with SBR,
    /// and with parametric stereo or not.
    #[cfg(feature = "he-aac")]
    fn search_sbr<'a>(
        &self,
        access_units: impl IntoIterator<Item = &'a [u8]>,
        with: impl Fn(bool) -> Self,
    ) -> Result<Self, ConfigError> {
        // Parametric stereo needs a mono core; the layout may still be unknown.
        let mut decoder = AacDecoder::new(&with(false))?;
        let mut out = vec![0.0; MAX_CHANNELS * 2 * FRAME_LENGTH];
        for unit in access_units {
            if decoder.decode(unit, &mut out).is_err() {
                continue;
            }
            let (_, header, ps) = decoder.found();
            if header && (ps || decoder.channels() != 1) {
                return Ok(with(ps && decoder.channels() == 1));
            }
        }
        Ok(if decoder.found().0 { with(false) } else { self.clone() })
    }

    /// Without the decoder for it, the search stops at the first SBR data.
    #[cfg(not(feature = "he-aac"))]
    fn search_sbr<'a>(
        &self,
        access_units: impl IntoIterator<Item = &'a [u8]>,
        with: impl Fn(bool) -> Self,
    ) -> Result<Self, ConfigError> {
        let mut decoder = AacDecoder::new(&Self {
            sbr: SbrSignal::NotSignalled,
            ..self.clone()
        })?;
        let mut out = vec![0.0; MAX_CHANNELS * FRAME_LENGTH];
        let found = access_units
            .into_iter()
            .any(|unit| matches!(decoder.decode(unit, &mut out), Ok(info) if info.sbr == SbrStatus::NotDecoded));
        Ok(if found { with(false) } else { self.clone() })
    }

    /// The audio object type the config signals: 2 (AAC-LC), 5 (HE-AAC) or 29 (HE-AAC v2). The core
    /// decoded by this crate is AAC-LC in every case.
    #[must_use]
    pub fn object_type(&self) -> u8 {
        self.signalled_object_type
    }

    /// Sampling frequency of the AAC-LC core in Hz. With SBR, the output has the
    /// [`output_sample_rate`](Self::output_sample_rate).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Sampling frequency of the decoder's output in Hz: with SBR twice the core's, unless the config
    /// asks for the core's own rate (downsampled SBR).
    #[must_use]
    pub fn output_sample_rate(&self) -> u32 {
        if self.frame_length() == FRAME_LENGTH {
            self.sample_rate
        } else {
            self.sample_rate.saturating_mul(2)
        }
    }

    /// Whether the decoder makes two channels of a mono core.
    pub(crate) fn parametric_stereo(&self) -> bool {
        matches!(self.sbr, SbrSignal::Present { ps: true, .. })
            && self.layout.as_ref().is_some_and(|l| l.positions.len() == 1)
    }

    /// The sampling frequency index, or `None` for an explicit frequency outside the standard list.
    #[must_use]
    pub fn sampling_frequency_index(&self) -> Option<u8> {
        self.sampling_frequency_index
    }

    /// The channel configuration field (Table 1.19); 0 means the layout is in a program config
    /// element.
    #[must_use]
    pub fn channel_configuration(&self) -> u8 {
        self.channel_configuration
    }

    /// Number of output channels, or 0 for channel configuration 0 when the layout will come from a
    /// PCE inside the stream (ADTS).
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channel_layout().len()
    }

    /// Positions of the output channels, in decoder output order (the AAC element order, for
    /// example centre, left, right, surround left, surround right, LFE for 5.1). Empty when the
    /// layout will come from a PCE inside the stream.
    #[must_use]
    pub fn channel_layout(&self) -> &[ChannelPosition] {
        if self.parametric_stereo() {
            return &STEREO;
        }
        self.layout.as_ref().map_or(&[], |l| &l.positions)
    }

    /// The program config element of channel configuration 0.
    #[must_use]
    pub fn program_config(&self) -> Option<&ProgramConfig> {
        self.program_config.as_ref()
    }

    /// Samples per channel the decoder gives for one access unit: [`FRAME_LENGTH`] (1024), or twice
    /// that with SBR.
    #[must_use]
    pub fn frame_length(&self) -> usize {
        match self.sbr {
            SbrSignal::Present { sample_rate, .. } if sample_rate > self.sample_rate => 2 * FRAME_LENGTH,
            _ => FRAME_LENGTH,
        }
    }

    /// How the config signals SBR (HE-AAC).
    #[must_use]
    pub fn sbr(&self) -> SbrSignal {
        self.sbr
    }
}

fn read_object_type(br: &mut BitReader<'_>) -> u8 {
    let aot = br.read(5) as u8;
    if aot == 31 { 32 + br.read(6) as u8 } else { aot }
}

fn read_sampling_frequency(br: &mut BitReader<'_>) -> Result<(Option<u8>, u32), ConfigError> {
    let index = br.read(4) as u8;
    if index == 15 {
        let rate = br.read(24);
        if rate == 0 {
            return Err(ConfigError::InvalidSampleRate);
        }
        return Ok((None, rate));
    }
    let rate = *SAMPLE_RATES
        .get(usize::from(index))
        .ok_or(ConfigError::InvalidSampleRate)?;
    Ok((Some(index), rate))
}

fn write_pce(w: &mut BitWriter, pce: &ProgramConfig) {
    let slots = &pce.layout.slots;
    let group_of = |s: &Slot| -> u8 { s.group };
    let n = |g: u8| slots.iter().filter(|s| group_of(s) == g).count() as u32;
    w.write(u32::from(pce.element_instance_tag), 4);
    w.write(u32::from(pce.object_type), 2);
    w.write(u32::from(pce.sampling_frequency_index), 4);
    w.write(n(0), 4);
    w.write(n(1), 4);
    w.write(n(2), 4);
    w.write(n(3), 2);
    w.write(0, 3); // num_assoc_data_elements
    w.write(pce.layout.cc.len().min(15) as u32, 4); // num_valid_cc_elements
    w.write(0, 3); // mono, stereo and matrix mixdown absent
    for g in 0..3 {
        for s in slots.iter().filter(|s| group_of(s) == g) {
            w.bit(s.kind == ElementKind::Cpe);
            w.write(u32::from(s.tag.unwrap_or(0)), 4);
        }
    }
    for s in slots.iter().filter(|s| group_of(s) == 3) {
        w.write(u32::from(s.tag.unwrap_or(0)), 4);
    }
    for &cc in pce.layout.cc.iter().take(15) {
        w.write(u32::from(cc), 5);
    }
    // byte_alignment() relative to the start of the AudioSpecificConfig.
    let pad = (8 - w.len_bits() % 8) % 8;
    w.write(0, pad as u32);
    w.write(0, 8); // comment_field_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program config element with 39 channels, several elements per group without a named
    /// position, and a coupling channel element: written back with every element in its group
    /// (fuzz finding: grouping by position put them all in the front group).
    #[test]
    fn large_program_config_round_trips() {
        let bytes = [
            0x11, 0x80, 0x10, 0x56, 0xe5, 0x00, 0x6c, 0x00, 0x08, 0xca, 0x31, 0x74, 0xad, 0xaf, 0x8c, 0xeb, 0x12, 0x10,
            0x56, 0xe5, 0xd3, 0x8d, 0x73, 0x00,
        ];
        let c = AudioSpecificConfig::parse(&bytes).unwrap();
        assert_eq!(c.channels(), 39);
        let again = AudioSpecificConfig::parse(&c.to_bytes()).unwrap();
        assert_eq!(again.layout, c.layout);
    }

    #[test]
    fn parses_lc_stereo_44100() {
        let c = AudioSpecificConfig::parse(&[0x12, 0x10]).unwrap();
        assert_eq!(c.object_type(), 2);
        assert_eq!(c.sample_rate(), 44100);
        assert_eq!(c.sampling_frequency_index(), Some(4));
        assert_eq!(c.channels(), 2);
        assert_eq!(
            c.channel_layout(),
            &[ChannelPosition::FrontLeft, ChannelPosition::FrontRight]
        );
        assert_eq!(c.sbr(), SbrSignal::NotSignalled);
        assert_eq!(c.to_bytes(), vec![0x12, 0x10]);
    }

    #[test]
    fn parses_he_aac_explicit() {
        // AOT 5, 24 kHz core (index 6), stereo, extension 48 kHz (index 3), core AOT 2.
        let mut w = BitWriter::new();
        w.write(5, 5);
        w.write(6, 4);
        w.write(2, 4);
        w.write(3, 4);
        w.write(2, 5);
        w.write(0, 3);
        let c = AudioSpecificConfig::parse(&w.finish()).unwrap();
        assert_eq!(c.sample_rate(), 24000);
        assert_eq!(
            c.sbr(),
            SbrSignal::Present {
                sample_rate: 48000,
                ps: false
            }
        );
        assert_eq!(c.object_type(), 5);
        assert_eq!(AudioSpecificConfig::parse(&c.to_bytes()).unwrap(), c);
    }

    #[test]
    fn parses_backward_compatible_sbr_and_ps() {
        let mut w = BitWriter::new();
        w.write(2, 5);
        w.write(6, 4);
        w.write(1, 4);
        w.write(0, 3);
        w.write(0x2B7, 11);
        w.write(5, 5);
        w.write(1, 1);
        w.write(3, 4);
        w.write(0x548, 11);
        w.write(1, 1);
        let c = AudioSpecificConfig::parse(&w.finish()).unwrap();
        assert_eq!(
            c.sbr(),
            SbrSignal::Present {
                sample_rate: 48000,
                ps: true
            }
        );
        assert_eq!(c.object_type(), 2);
    }

    #[test]
    fn explicit_frequency() {
        let mut w = BitWriter::new();
        w.write(2, 5);
        w.write(15, 4);
        w.write(44100, 24);
        w.write(1, 4);
        w.write(0, 3);
        let c = AudioSpecificConfig::parse(&w.finish()).unwrap();
        assert_eq!(c.sample_rate(), 44100);
        assert_eq!(c.sampling_frequency_index(), Some(4));
        let mut w = BitWriter::new();
        w.write(2, 5);
        w.write(15, 4);
        w.write(40000, 24);
        w.write(1, 4);
        w.write(0, 3);
        let c = AudioSpecificConfig::parse(&w.finish()).unwrap();
        assert_eq!(c.sample_rate(), 40000);
        assert_eq!(c.sampling_frequency_index(), None);
        assert_eq!(c.table_index, 4);
        assert_eq!(AudioSpecificConfig::parse(&c.to_bytes()).unwrap(), c);
    }

    #[test]
    fn rejects_unsupported_and_truncated() {
        assert_eq!(
            AudioSpecificConfig::parse(&[0x0A, 0x10]),
            Err(ConfigError::Unsupported(Unsupported::ObjectType(1)))
        );
        assert_eq!(AudioSpecificConfig::parse(&[0x12]), Err(ConfigError::Truncated));
        assert_eq!(AudioSpecificConfig::parse(&[]), Err(ConfigError::Truncated));
        // frameLengthFlag set
        assert_eq!(
            AudioSpecificConfig::parse(&[0x12, 0x14]),
            Err(ConfigError::Unsupported(Unsupported::FrameLength960))
        );
        // Sampling index 13 is reserved.
        assert_eq!(
            AudioSpecificConfig::parse(&[0x16, 0x90]),
            Err(ConfigError::InvalidSampleRate)
        );
        // Channel configuration 13.
        assert_eq!(
            AudioSpecificConfig::parse(&[0x12, 0x68]),
            Err(ConfigError::Unsupported(Unsupported::ChannelConfiguration(13)))
        );
    }

    #[test]
    fn pce_round_trip() {
        let mut w = BitWriter::new();
        w.write(2, 5);
        w.write(3, 4);
        w.write(0, 4);
        w.write(0, 3);
        // PCE: tag 0, LC, index 3, front 2 (SCE, CPE), side 0, back 1 (CPE), lfe 1.
        w.write(0, 4);
        w.write(1, 2);
        w.write(3, 4);
        w.write(2, 4);
        w.write(0, 4);
        w.write(1, 4);
        w.write(1, 2);
        w.write(0, 3);
        w.write(0, 4);
        w.write(0, 3);
        w.write(0, 1);
        w.write(0, 4);
        w.write(1, 1);
        w.write(0, 4);
        w.write(1, 1);
        w.write(1, 4);
        w.write(2, 4);
        let pad = (8 - w.len_bits() % 8) % 8;
        w.write(0, pad as u32);
        w.write(0, 8);
        let bytes = w.finish();
        let c = AudioSpecificConfig::parse(&bytes).unwrap();
        use ChannelPosition::*;
        assert_eq!(
            c.channel_layout(),
            &[FrontCenter, FrontLeft, FrontRight, BackLeft, BackRight, Lfe]
        );
        assert_eq!(c.to_bytes(), bytes);
    }

    #[test]
    fn adts_fields() {
        let c = AudioSpecificConfig::from_adts(1, 3, 6).unwrap();
        assert_eq!(c.channels(), 6);
        assert_eq!(c.sample_rate(), 48000);
        assert!(AudioSpecificConfig::from_adts(0, 3, 2).is_err());
        assert!(AudioSpecificConfig::from_adts(1, 13, 2).is_err());
        assert_eq!(AudioSpecificConfig::from_adts(1, 3, 0).unwrap().channels(), 0);
    }
}
