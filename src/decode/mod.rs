//! The AAC decoder: `raw_data_block()` parsing (ISO/IEC 14496-3 4.4.2.1) and the per-element decode
//! pipeline.
//!
//! Per channel element: parse the ICS (or the pair) with every check done at parse time
//! ([`ics`]), then PNS, mid/side, intensity stereo and TNS ([`tools`]), then the filterbank
//! ([`synth`]) straight into the caller's output. With SBR, the filterbank writes the core's samples
//! to a buffer instead, and [`sbr`] makes the output of them at the end of the access unit, with the
//! payloads of the fill elements.

mod coupling;
mod ics;
#[cfg(feature = "he-aac")]
mod sbr;
#[cfg(not(feature = "he-aac"))]
#[path = "sbr_off.rs"]
mod sbr;
mod spectral;
mod synth;
pub(crate) mod tools;

use alloc::boxed::Box;
use alloc::vec::Vec;

use self::coupling::Cce;
use self::ics::{BANDS, Ics, IcsInfo};
use self::sbr::Sbr;
use self::synth::{ChannelState, Synth};
use self::tools::{MsMask, Noise};
use crate::bits::{BitReader, PADDING};
use crate::config::{
    AudioSpecificConfig, ChannelPosition, ElementKind, FRAME_LENGTH, Layout, MAX_CHANNELS, ProgramConfig, SbrSignal,
};
use crate::error::{ConfigError, DecodeError, Unsupported};
use crate::tables::{BAND_LAYOUTS, BandLayout};

/// Access units to decode and discard before the target after a seek and [`AacDecoder::reset`].
///
/// One access unit rebuilds the transform overlap, so the output from the second access unit on
/// equals that of a decode from the start of the stream. HE-AAC needs more:
/// [`AacDecoder::seek_preroll`] gives the number for a decoder.
pub const SEEK_PREROLL_FRAMES: usize = 1;

/// Whether an access unit carried spectral band replication (HE-AAC) data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SbrStatus {
    /// No SBR data: the output is the complete signal.
    Absent,
    /// SBR data is present and was not applied, because the decoder's config does not signal it: the
    /// output is the AAC-LC core at the core sampling rate, without the high band. Build the decoder
    /// from the config that [`AudioSpecificConfig::detect_sbr`] returns to apply it.
    NotDecoded,
    /// The config signals SBR, and the `he-aac` feature is on: the output is the complete signal at the full rate.
    Decoded,
}

/// What one call to [`AacDecoder::decode`] produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameInfo {
    /// Samples written per channel: [`AacDecoder::frame_length`].
    pub samples: usize,
    /// Channels written.
    pub channels: usize,
    /// Sampling frequency of the output in Hz.
    pub sample_rate: u32,
    /// Whether the access unit carried SBR data.
    pub sbr: SbrStatus,
}

const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_CCE: u32 = 2;
const ID_LFE: u32 = 3;
const ID_DSE: u32 = 4;
const ID_PCE: u32 = 5;
const ID_FIL: u32 = 6;
const ID_END: u32 = 7;

/// `extension_type` values of SBR payloads in a fill element (Table 4.121).
const EXT_SBR_DATA: u32 = 13;
const EXT_SBR_DATA_CRC: u32 = 14;

/// The layout that parametric stereo makes of one channel.
pub(crate) const STEREO: [ChannelPosition; 2] = [ChannelPosition::FrontLeft, ChannelPosition::FrontRight];

/// A decoder for one AAC-LC or HE-AAC stream.
///
/// Holds the transform overlap of every channel and scratch space allocated once in
/// [`new`](Self::new); [`decode`](Self::decode) allocates nothing (except once, when a stream with
/// channel configuration 0 first describes its layout in a program config element).
pub struct AacDecoder {
    config: AudioSpecificConfig,
    bands: &'static BandLayout,
    layout: Option<Layout>,
    buf: Vec<u8>,
    ics: [Box<Ics>; 2],
    ms: Box<MsMask>,
    noise: Noise,
    noise_saved: Box<[u32; BANDS]>,
    synth: Box<Synth>,
    channels: Vec<ChannelState>,
    /// State of the decode with coupling channels (streams whose program config element lists
    /// them, or that carried one), which holds every channel's spectrum until the end of the
    /// access unit.
    coupling: Option<Box<Coupling>>,
    /// A coupling channel appeared without a program config element listing one: decode with
    /// coupling from the next access unit.
    coupling_next: bool,
    /// SBR, when the config signals it.
    sbr: Option<Box<Sbr>>,
}

/// Spectra and coupling channels of one access unit, for the decode with coupling.
struct Coupling {
    /// The spectrum of each output channel.
    store: Vec<Box<Ics>>,
    /// The access unit's channel elements in bitstream order: kind, instance tag, first channel.
    elements: Vec<(ElementKind, u8, usize)>,
    /// Coupling channel elements by instance tag (created when first seen).
    cce: Vec<Option<Box<Cce>>>,
}

impl Coupling {
    fn new(bands: &'static BandLayout, channels: usize) -> Self {
        Self {
            store: (0..channels).map(|_| Box::new(Ics::new(bands))).collect(),
            elements: Vec::with_capacity(channels),
            cce: (0..16).map(|_| None).collect(),
        }
    }
}

impl AacDecoder {
    /// Creates a decoder for the stream `config` describes.
    ///
    /// # Errors
    ///
    /// [`Unsupported::HeAac`](crate::Unsupported::HeAac) if the config signals SBR and the `he-aac`
    /// feature is off. [`ConfigError::InvalidSampleRate`] if the config's band tables cannot be found (a config
    /// built by this crate always has them).
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let config = ruaac::AudioSpecificConfig::from_adts(1, 3, 1)?; // LC, 48 kHz, mono
    /// let decoder = ruaac::AacDecoder::new(&config)?;
    /// assert_eq!(decoder.channels(), 1);
    /// assert_eq!(decoder.sample_rate(), 48000);
    /// # Ok(()) }
    /// ```
    pub fn new(config: &AudioSpecificConfig) -> Result<Self, ConfigError> {
        if cfg!(not(feature = "he-aac")) && matches!(config.sbr, SbrSignal::Present { .. }) {
            return Err(Unsupported::HeAac.into());
        }
        let bands = BAND_LAYOUTS
            .get(config.table_index)
            .ok_or(ConfigError::InvalidSampleRate)?;
        let layout = config.layout.clone();
        let channels = layout.as_ref().map_or(0, |l| l.positions.len());
        let coupling = layout
            .as_ref()
            .filter(|l| l.coupling())
            .map(|_| Box::new(Coupling::new(bands, channels)));
        Ok(Self {
            config: config.clone(),
            bands,
            layout,
            buf: Vec::new(),
            ics: [Box::new(Ics::new(bands)), Box::new(Ics::new(bands))],
            ms: Box::new(MsMask {
                present: 0,
                used: [false; BANDS],
            }),
            noise: Noise { state: Noise::SEED },
            noise_saved: Box::new([0; BANDS]),
            synth: Box::new(Synth::new()),
            channels: (0..channels).map(|_| ChannelState::new()).collect(),
            coupling,
            coupling_next: false,
            sbr: Sbr::new(config).map(Box::new),
        })
    }

    /// The config the decoder was built from.
    #[must_use]
    pub fn config(&self) -> &AudioSpecificConfig {
        &self.config
    }

    /// Output channels: the layout's channel count, or 0 while a stream with channel configuration
    /// 0 has not yet described its layout in a program config element.
    #[must_use]
    pub fn channels(&self) -> usize {
        match &self.sbr {
            Some(s) if s.is_stereo() => 2,
            _ => self.channels.len(),
        }
    }

    /// Output sampling frequency in Hz: with SBR the full rate, twice the AAC-LC core's.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.config.output_sample_rate()
    }

    /// Samples per channel per access unit: [`FRAME_LENGTH`], or twice that with SBR.
    #[must_use]
    pub fn frame_length(&self) -> usize {
        self.config.frame_length()
    }

    /// Access units to decode and discard before the target after a seek and [`reset`](Self::reset):
    /// [`SEEK_PREROLL_FRAMES`], or more with SBR, whose envelopes are coded as differences from one
    /// access unit to the next for a while.
    ///
    /// With SBR, the low band then equals that of a decode from the start. So does the high band's
    /// envelope, if the stream coded one without such differences in those access units; until it
    /// does, the high band is silent. Its noise differs, as with PNS.
    #[must_use]
    pub fn seek_preroll(&self) -> usize {
        if self.sbr.is_some() {
            sbr::SEEK_PREROLL
        } else {
            SEEK_PREROLL_FRAMES
        }
    }

    /// Position of each output channel, in output order (AAC element order).
    #[must_use]
    pub fn channel_layout(&self) -> &[ChannelPosition] {
        match &self.sbr {
            Some(s) if s.is_stereo() => &STEREO,
            _ => self.layout.as_ref().map_or(&[], |l| &l.positions),
        }
    }

    /// Clears the transform overlap, window state and SBR signal, as at the start of a stream, and
    /// keeps the SBR headers, which a stream may send only once. Call it before decoding from a new
    /// position after a seek (see [`seek_preroll`](Self::seek_preroll)).
    pub fn reset(&mut self) {
        for c in &mut self.channels {
            c.reset();
        }
        if let Some(cp) = &mut self.coupling {
            for cce in cp.cce.iter_mut().flatten() {
                cce.state.reset();
            }
        }
        if let Some(sbr) = &mut self.sbr {
            sbr.reset();
        }
        self.noise = Noise { state: Noise::SEED };
    }

    /// Decodes one access unit (one `raw_data_block()`) into `out`.
    ///
    /// `out` receives planar samples: with `n` the [`frame_length`](Self::frame_length), channel `c`
    /// is in `out[c * n..(c + 1) * n]`, for [`channels`](Self::channels) channels, so it must hold
    /// at least `channels() * n` values. Malformed SBR data is not an error: the high band is then
    /// missing from that access unit.
    ///
    /// # Errors
    ///
    /// [`DecodeError::OutputTooSmall`] if `out` is too short; [`DecodeError::Truncated`],
    /// [`DecodeError::Malformed`] or [`DecodeError::LayoutMismatch`] for a damaged or inconsistent
    /// access unit; [`DecodeError::MissingLayout`] for channel configuration 0 before any program
    /// config element; [`DecodeError::Unsupported`] for prediction or gain
    /// control. After an error the contents of `out` are unspecified and the decoder can continue
    /// with the next access unit.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let config = ruaac::AudioSpecificConfig::parse(&[0x11, 0x88])?; // LC, 48 kHz, mono
    /// let mut decoder = ruaac::AacDecoder::new(&config)?;
    /// let mut pcm = vec![0.0f32; 1024];
    /// // A single channel element of silence followed by the END element.
    /// let info = decoder.decode(&[0x00, 0x00, 0x00, 0x07], &mut pcm)?;
    /// assert_eq!((info.samples, info.channels), (1024, 1));
    /// # Ok(()) }
    /// ```
    pub fn decode(&mut self, access_unit: &[u8], out: &mut [f32]) -> Result<FrameInfo, DecodeError> {
        let Some(sbr) = &mut self.sbr else {
            return self.decode_core(access_unit, out);
        };
        // The core goes to a buffer of its own; with the layout still to come, the largest.
        let channels = match self.channels.len() {
            0 => MAX_CHANNELS,
            n => n,
        };
        let mut core = sbr.begin(channels);
        let result = self.decode_core(access_unit, &mut core);
        let (channels, samples, sample_rate) = (self.channels(), self.frame_length(), self.sample_rate());
        if let Some(sbr) = &mut self.sbr {
            sbr.end(core);
            result?;
            if out.len() < channels * samples {
                return Err(DecodeError::OutputTooSmall {
                    needed: channels * samples,
                    given: out.len(),
                });
            }
            sbr.run(out);
            return Ok(FrameInfo {
                samples,
                channels,
                sample_rate,
                sbr: SbrStatus::Decoded,
            });
        }
        result
    }

    /// Whether the stream has sent SBR data, an SBR header, and parametric stereo, so far. For a
    /// decoder whose config signals SBR.
    #[cfg(feature = "he-aac")]
    pub(crate) fn found(&self) -> (bool, bool, bool) {
        self.sbr.as_ref().map_or((false, false, false), |s| s.found())
    }

    /// Decodes the AAC-LC core of one access unit into `out`, 1024 samples a channel.
    fn decode_core(&mut self, access_unit: &[u8], out: &mut [f32]) -> Result<FrameInfo, DecodeError> {
        let channels = self.channels.len();
        if channels > 0 && out.len() < channels * FRAME_LENGTH {
            return Err(DecodeError::OutputTooSmall {
                needed: channels * FRAME_LENGTH,
                given: out.len(),
            });
        }
        self.buf.clear();
        self.buf.extend_from_slice(access_unit);
        self.buf.resize(access_unit.len() + PADDING, 0);
        let buf = core::mem::take(&mut self.buf);
        if self.coupling_next && self.coupling.is_none() && !self.channels.is_empty() {
            self.coupling = Some(Box::new(Coupling::new(self.bands, self.channels.len())));
        }
        let result = match self.coupling.take() {
            None => self.decode_block(&buf, access_unit.len(), out),
            Some(mut cp) => {
                let r = self.decode_block_coupled(&buf, access_unit.len(), out, &mut cp);
                self.coupling = Some(cp);
                r
            },
        };
        self.buf = buf;
        result
    }

    fn decode_block(&mut self, buf: &[u8], len: usize, out: &mut [f32]) -> Result<FrameInfo, DecodeError> {
        let mut br = BitReader::new(buf, len).ok_or(DecodeError::Truncated)?;
        let mut sbr = SbrStatus::Absent;
        // The channels that a fill element's SBR data is for.
        let mut last = None;
        let mut seen = [0usize; 3];
        let mut filled = 0u128;
        loop {
            if br.overrun() {
                return Err(DecodeError::Truncated);
            }
            let id = br.read(3);
            match id {
                ID_SCE | ID_LFE => {
                    let tag = br.read(4) as u8;
                    let kind = if id == ID_SCE {
                        ElementKind::Sce
                    } else {
                        ElementKind::Lfe
                    };
                    let ch = self.slot(kind, tag, &mut seen)?;
                    last = (id == ID_SCE).then_some((ch, false));
                    let [a, _] = &mut self.ics;
                    a.read(&mut br, self.bands, None)?;
                    tools::pns(a, &mut self.noise, &mut self.noise_saved, None);
                    tools::tns(a);
                    self.output(0, ch, out)?;
                    filled |= 1 << ch;
                },
                ID_CPE => {
                    let tag = br.read(4) as u8;
                    let ch = self.slot(ElementKind::Cpe, tag, &mut seen)?;
                    last = Some((ch, true));
                    self.read_pair(&mut br)?;
                    self.output(0, ch, out)?;
                    self.output(1, ch + 1, out)?;
                    filled |= 3 << ch;
                },
                ID_CCE => {
                    last = None;
                    // Not listed by a program config element: read it to stay in step, and
                    // decode with coupling from the next access unit.
                    br.skip(4); // element_instance_tag
                    let mut cce = Cce::new(self.bands);
                    cce.read(&mut br, self.bands)?;
                    self.coupling_next = true;
                },
                ID_DSE => skip_data_stream(&mut br),
                ID_PCE => {
                    let pce = ProgramConfig::read(&mut br).map_err(|e| match e {
                        ConfigError::Truncated => DecodeError::Truncated,
                        _ => DecodeError::Malformed("invalid program config element"),
                    })?;
                    if self.layout.is_none() {
                        self.adopt_layout(pce.layout, out.len())?;
                    }
                },
                ID_FIL => self.read_fill(&mut br, &mut sbr, last),
                _ => {
                    debug_assert_eq!(id, ID_END);
                    break;
                },
            }
        }
        if br.overrun() {
            return Err(DecodeError::Truncated);
        }
        let channels = self.channels.len();
        if channels == 0 {
            return Err(DecodeError::MissingLayout);
        }
        // Channels the access unit did not carry decode to silence and lose their overlap.
        for ch in 0..channels {
            if filled & (1 << ch) == 0 {
                if let Some(dst) = out.get_mut(ch * FRAME_LENGTH..(ch + 1) * FRAME_LENGTH) {
                    dst.fill(0.0);
                }
                if let Some(state) = self.channels.get_mut(ch) {
                    state.reset();
                }
            }
        }
        Ok(FrameInfo {
            samples: FRAME_LENGTH,
            channels,
            sample_rate: self.config.sample_rate,
            sbr,
        })
    }

    /// Reads a channel pair element after its tag and applies the stereo tools.
    fn read_pair(&mut self, br: &mut BitReader<'_>) -> Result<(), DecodeError> {
        let [l, r] = &mut self.ics;
        read_pair_into(
            br,
            self.bands,
            l,
            r,
            &mut self.ms,
            &mut self.noise,
            &mut self.noise_saved,
        )?;
        tools::tns(l);
        tools::tns(r);
        Ok(())
    }

    /// The first output channel of the next element of `kind` with instance `tag`.
    fn slot(&self, kind: ElementKind, tag: u8, seen: &mut [usize; 3]) -> Result<usize, DecodeError> {
        let layout = self.layout.as_ref().ok_or(DecodeError::MissingLayout)?;
        let k = match kind {
            ElementKind::Sce => 0,
            ElementKind::Cpe => 1,
            ElementKind::Lfe => 2,
        };
        let n = seen.get(k).copied().unwrap_or(0);
        if let Some(s) = seen.get_mut(k) {
            *s += 1;
        }
        // A PCE layout names the instance tags; a channel configuration matches by order.
        let by_tag = layout.slots.iter().find(|s| s.kind == kind && s.tag == Some(tag));
        let by_order = || layout.slots.iter().filter(|s| s.kind == kind).nth(n);
        by_tag
            .or_else(by_order)
            .map(|s| s.channel)
            .ok_or(DecodeError::LayoutMismatch)
    }

    fn adopt_layout(&mut self, layout: Layout, out_len: usize) -> Result<(), DecodeError> {
        let channels = layout.positions.len();
        if out_len < channels * FRAME_LENGTH {
            return Err(DecodeError::OutputTooSmall {
                needed: channels * FRAME_LENGTH,
                given: out_len,
            });
        }
        self.channels = (0..channels).map(|_| ChannelState::new()).collect();
        if layout.coupling() || self.coupling_next {
            self.coupling = Some(Box::new(Coupling::new(self.bands, channels)));
        }
        if let Some(sbr) = &mut self.sbr {
            sbr.adopt(&layout);
        }
        self.layout = Some(layout);
        Ok(())
    }

    /// Reads a fill element after its id. SBR data goes to the element of `channel`, the first
    /// channel of the element before and whether it is a pair, and is noted in `status`.
    fn read_fill(&mut self, br: &mut BitReader<'_>, status: &mut SbrStatus, channel: Option<(usize, bool)>) {
        let mut count = br.read(4) as usize;
        if count == 15 {
            count += br.read(8) as usize;
            count -= 1;
        }
        let end = br.pos() + 8 * count;
        if count > 0 {
            let extension = br.read(4);
            if extension == EXT_SBR_DATA || extension == EXT_SBR_DATA_CRC {
                *status = SbrStatus::NotDecoded;
                if let (Some(sbr), Some((ch, pair))) = (&mut self.sbr, channel) {
                    sbr.read(br, ch, extension == EXT_SBR_DATA_CRC, pair, end);
                }
            }
        }
        br.set_pos(end);
    }

    /// Runs the filterbank of ICS scratch `which` into output channel `ch`.
    fn output(&mut self, which: usize, ch: usize, out: &mut [f32]) -> Result<(), DecodeError> {
        let ics = self.ics.get(which).ok_or(DecodeError::LayoutMismatch)?;
        let state = self.channels.get_mut(ch).ok_or(DecodeError::LayoutMismatch)?;
        let given = out.len();
        let dst: &mut [f32; FRAME_LENGTH] = out
            .get_mut(ch * FRAME_LENGTH..(ch + 1) * FRAME_LENGTH)
            .and_then(|s| s.try_into().ok())
            .ok_or(DecodeError::OutputTooSmall {
                needed: (ch + 1) * FRAME_LENGTH,
                given,
            })?;
        self.synth.run(ics, state, dst);
        Ok(())
    }
}

/// Skips a data stream element after its id.
fn skip_data_stream(br: &mut BitReader<'_>) {
    br.skip(4);
    let align = br.bit();
    let mut count = br.read(8) as usize;
    if count == 255 {
        count += br.read(8) as usize;
    }
    if align {
        br.byte_align();
    }
    br.skip(8 * count);
}

/// Reads a channel pair element after its tag into `l` and `r` and applies PNS, mid/side and
/// intensity stereo (TNS is left to the caller).
fn read_pair_into(
    br: &mut BitReader<'_>,
    bands: &'static BandLayout,
    l: &mut Ics,
    r: &mut Ics,
    ms: &mut MsMask,
    noise: &mut Noise,
    noise_saved: &mut [u32; BANDS],
) -> Result<(), DecodeError> {
    let common = br.bit();
    ms.present = 0;
    let mut info = None;
    if common {
        let i = IcsInfo::read(br, bands)?;
        ms.present = br.read(2) as u8;
        if ms.present == 3 {
            return Err(DecodeError::Malformed("reserved ms_mask_present value 3"));
        }
        if ms.present == 1 {
            for g in 0..i.num_groups {
                for sfb in 0..i.max_sfb {
                    if let Some(u) = ms.used.get_mut(g * ics::GROUP_STRIDE + sfb) {
                        *u = br.bit();
                    }
                }
            }
        }
        info = Some(i);
    }
    l.read(br, bands, info)?;
    r.read(br, bands, info)?;
    tools::pns(l, noise, noise_saved, None);
    if common {
        tools::pns(r, noise, noise_saved, Some((l, ms)));
        tools::mid_side(l, r, ms);
        tools::intensity(l, r, ms);
    } else {
        tools::pns(r, noise, noise_saved, None);
        let off = MsMask {
            present: 0,
            used: [false; BANDS],
        };
        tools::intensity(l, r, &off);
    }
    Ok(())
}

impl AacDecoder {
    /// [`decode_block`](Self::decode_block) for streams with coupling channels: every channel's
    /// spectrum is kept until the end of the access unit; then each coupling channel is filtered
    /// (TNS) and, if independently switched, synthesised; then each channel takes its dependent
    /// coupling before and after its TNS, is synthesised, and takes its independent coupling.
    fn decode_block_coupled(
        &mut self,
        buf: &[u8],
        len: usize,
        out: &mut [f32],
        cp: &mut Coupling,
    ) -> Result<FrameInfo, DecodeError> {
        let mut br = BitReader::new(buf, len).ok_or(DecodeError::Truncated)?;
        let mut sbr = SbrStatus::Absent;
        // The channels that a fill element's SBR data is for.
        let mut last = None;
        let mut seen = [0usize; 3];
        let mut filled = 0u128;
        cp.elements.clear();
        for cce in cp.cce.iter_mut().flatten() {
            cce.present = false;
        }
        loop {
            if br.overrun() {
                return Err(DecodeError::Truncated);
            }
            let id = br.read(3);
            match id {
                ID_SCE | ID_LFE => {
                    let tag = br.read(4) as u8;
                    let kind = if id == ID_SCE {
                        ElementKind::Sce
                    } else {
                        ElementKind::Lfe
                    };
                    let ch = self.slot(kind, tag, &mut seen)?;
                    last = (id == ID_SCE).then_some((ch, false));
                    let a = cp.store.get_mut(ch).ok_or(DecodeError::LayoutMismatch)?;
                    a.read(&mut br, self.bands, None)?;
                    tools::pns(a, &mut self.noise, &mut self.noise_saved, None);
                    cp.elements.push((kind, tag, ch));
                    filled |= 1 << ch;
                },
                ID_CPE => {
                    let tag = br.read(4) as u8;
                    let ch = self.slot(ElementKind::Cpe, tag, &mut seen)?;
                    last = Some((ch, true));
                    let pair = cp.store.get_mut(ch..ch + 2).ok_or(DecodeError::LayoutMismatch)?;
                    let [l, r] = pair else {
                        return Err(DecodeError::LayoutMismatch);
                    };
                    read_pair_into(
                        &mut br,
                        self.bands,
                        l,
                        r,
                        &mut self.ms,
                        &mut self.noise,
                        &mut self.noise_saved,
                    )?;
                    cp.elements.push((ElementKind::Cpe, tag, ch));
                    filled |= 3 << ch;
                },
                ID_CCE => {
                    last = None;
                    let tag = usize::from(br.read(4) as u8);
                    let slot = cp.cce.get_mut(tag).ok_or(DecodeError::LayoutMismatch)?;
                    let cce = slot.get_or_insert_with(|| Box::new(Cce::new(self.bands)));
                    if cce.present {
                        return Err(DecodeError::Malformed("coupling channel element repeated"));
                    }
                    cce.read(&mut br, self.bands)?;
                    tools::pns(&mut cce.ics, &mut self.noise, &mut self.noise_saved, None);
                },
                ID_DSE => skip_data_stream(&mut br),
                ID_PCE => {
                    ProgramConfig::read(&mut br).map_err(|e| match e {
                        ConfigError::Truncated => DecodeError::Truncated,
                        _ => DecodeError::Malformed("invalid program config element"),
                    })?;
                },
                ID_FIL => self.read_fill(&mut br, &mut sbr, last),
                _ => break,
            }
        }
        if br.overrun() {
            return Err(DecodeError::Truncated);
        }
        let channels = self.channels.len();
        if channels == 0 {
            return Err(DecodeError::MissingLayout);
        }
        for cce in cp.cce.iter_mut().flatten().filter(|c| c.present) {
            tools::tns(&mut cce.ics);
            if cce.independent {
                self.synth.run(&cce.ics, &mut cce.state, &mut cce.time);
            }
        }
        // Coupling, TNS and synthesis per channel.
        for e in 0..cp.elements.len() {
            let Some(&(kind, tag, first)) = cp.elements.get(e) else {
                continue;
            };
            let count = if kind == ElementKind::Cpe { 2 } else { 1 };
            for j in 0..count {
                let ch = first + j;
                let Coupling { store, cce, .. } = &mut *cp;
                let ics = store.get_mut(ch).ok_or(DecodeError::LayoutMismatch)?;
                for after_tns in [false, true] {
                    if after_tns {
                        tools::tns(ics);
                    }
                    for c in cce
                        .iter()
                        .flatten()
                        .filter(|c| c.present && !c.independent && c.after_tns == after_tns)
                    {
                        for list in target_lists(c, kind, tag, j) {
                            coupling::add_spectrum(c, list, ics);
                        }
                    }
                }
                let state = self.channels.get_mut(ch).ok_or(DecodeError::LayoutMismatch)?;
                let given = out.len();
                let dst: &mut [f32; FRAME_LENGTH] = out
                    .get_mut(ch * FRAME_LENGTH..(ch + 1) * FRAME_LENGTH)
                    .and_then(|s| s.try_into().ok())
                    .ok_or(DecodeError::OutputTooSmall {
                        needed: (ch + 1) * FRAME_LENGTH,
                        given,
                    })?;
                self.synth.run(ics, state, dst);
                for c in cce.iter().flatten().filter(|c| c.present && c.independent) {
                    for list in target_lists(c, kind, tag, j) {
                        coupling::add_time(c, list, dst);
                    }
                }
            }
        }
        for ch in 0..channels {
            if filled & (1 << ch) == 0 {
                if let Some(dst) = out.get_mut(ch * FRAME_LENGTH..(ch + 1) * FRAME_LENGTH) {
                    dst.fill(0.0);
                }
                if let Some(state) = self.channels.get_mut(ch) {
                    state.reset();
                }
            }
        }
        Ok(FrameInfo {
            samples: FRAME_LENGTH,
            channels,
            sample_rate: self.config.sample_rate,
            sbr,
        })
    }
}

/// The gain lists coupling channel `c` applies to channel `j` (0 or 1) of the element `kind`
/// with instance tag `tag`.
fn target_lists(c: &Cce, kind: ElementKind, tag: u8, j: usize) -> impl Iterator<Item = usize> + '_ {
    c.targets.iter().take(c.num_targets).filter_map(move |t| {
        let matches = kind != ElementKind::Lfe && t.is_cpe == (kind == ElementKind::Cpe) && t.tag == tag;
        let list = if j == 0 { t.left } else { t.right };
        list.filter(|_| matches).map(usize::from)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Splits the ADTS fixture into raw data blocks.
    fn fixture_frames(data: &[u8]) -> (AudioSpecificConfig, Vec<&[u8]>) {
        let mut frames = Vec::new();
        let mut pos = 0;
        let mut config = None;
        while pos + 7 <= data.len() {
            let h = &data[pos..];
            let len = (usize::from(h[3] & 3) << 11) | (usize::from(h[4]) << 3) | (usize::from(h[5]) >> 5);
            let header = if h[1] & 1 == 1 { 7 } else { 9 };
            if config.is_none() {
                config = Some(
                    AudioSpecificConfig::from_adts(h[2] >> 6, (h[2] >> 2) & 15, ((h[2] & 1) << 2) | (h[3] >> 6))
                        .unwrap(),
                );
            }
            frames.push(&data[pos + header..pos + len]);
            pos += len;
        }
        (config.unwrap(), frames)
    }

    /// Decodes real access units (long and short windows, TNS, M/S, PNS), which runs every
    /// `unsafe` kernel; small enough for Miri.
    #[test]
    fn decodes_fixture_frames() {
        for data in [
            &include_bytes!("../../tests/fixtures/stereo_44100_nopns.aac")[..],
            &include_bytes!("../../tests/fixtures/mono_44100_pns.aac")[..],
        ] {
            let (config, frames) = fixture_frames(data);
            let mut dec = AacDecoder::new(&config).unwrap();
            let mut pcm = vec![0.0f32; dec.channels() * FRAME_LENGTH];
            let take = if cfg!(miri) { 3 } else { frames.len() };
            let mut energy = 0.0f64;
            for f in frames.iter().take(take) {
                dec.decode(f, &mut pcm).unwrap();
                energy += pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
            }
            assert!(energy > 0.0);
        }
    }

    /// An empty single channel element followed by `count` coupling channel elements with tag 0
    /// (independently switched or not) that target it with an empty spectrum, then END.
    fn sce_with_cce(independent: bool, count: usize) -> Vec<u8> {
        let mut w = crate::bits::BitWriter::new();
        let empty_ics = |w: &mut crate::bits::BitWriter| {
            w.write(100, 8); // global_gain
            w.write(0, 1); // ics_reserved_bit
            w.write(0, 2); // ONLY_LONG
            w.write(0, 1); // sine
            w.write(0, 6); // max_sfb
            w.write(0, 1); // predictor_data_present
            w.write(0, 3); // pulse, tns, gain control
        };
        w.write(ID_SCE, 3);
        w.write(0, 4);
        empty_ics(&mut w);
        for _ in 0..count {
            w.write(ID_CCE, 3);
            w.write(0, 4); // tag
            w.write(u32::from(independent), 1);
            w.write(0, 3); // one coupled element
            w.write(0, 1); // a single channel element
            w.write(0, 4); // with tag 0
            w.write(0, 1); // cc_domain
            w.write(0, 1); // gain_element_sign
            w.write(0, 2); // gain_element_scale
            empty_ics(&mut w);
        }
        w.write(ID_END, 3);
        w.finish()
    }

    #[test]
    fn coupling_channel_without_program_config() {
        let config = AudioSpecificConfig::from_adts(1, 3, 1).unwrap();
        for independent in [false, true] {
            let mut dec = AacDecoder::new(&config).unwrap();
            let mut pcm = vec![1.0f32; FRAME_LENGTH];
            let au = sce_with_cce(independent, 1);
            // The first access unit reads the coupling channel and switches the decoder over.
            dec.decode(&au, &mut pcm).unwrap();
            assert!(dec.coupling_next && dec.coupling.is_none());
            for _ in 0..3 {
                pcm.fill(1.0);
                dec.decode(&au, &mut pcm).unwrap();
                assert!(dec.coupling.is_some());
                assert!(pcm.iter().all(|&v| v == 0.0));
            }
            dec.reset();
            dec.decode(&au, &mut pcm).unwrap();
        }
    }

    #[test]
    fn rejects_repeated_coupling_channel() {
        let config = AudioSpecificConfig::from_adts(1, 3, 1).unwrap();
        let mut dec = AacDecoder::new(&config).unwrap();
        let mut pcm = vec![0.0f32; FRAME_LENGTH];
        dec.decode(&sce_with_cce(false, 1), &mut pcm).unwrap();
        assert_eq!(
            dec.decode(&sce_with_cce(false, 2), &mut pcm),
            Err(DecodeError::Malformed("coupling channel element repeated"))
        );
        // The decoder carries on.
        dec.decode(&sce_with_cce(false, 1), &mut pcm).unwrap();
    }

    #[test]
    fn detects_implicit_sbr_in_fill_element() {
        let config = AudioSpecificConfig::from_adts(1, 3, 1).unwrap();
        let mut dec = AacDecoder::new(&config).unwrap();
        let mut pcm = vec![0.0f32; FRAME_LENGTH];
        // silent SCE, FIL with count 1 and extension type 13 (SBR), END
        let mut w = crate::bits::BitWriter::new();
        w.write(0, 3);
        w.write(0, 4);
        w.write(0, 8 + 1 + 2 + 1 + 6 + 1 + 3);
        w.write(6, 3);
        w.write(1, 4);
        w.write(13 << 4, 8);
        w.write(7, 3);
        let au = w.finish();
        let info = dec.decode(&au, &mut pcm).unwrap();
        assert_eq!(info.sbr, SbrStatus::NotDecoded);
        assert_eq!(
            dec.decode(&[0x00, 0x00, 0x00, 0x07], &mut pcm).unwrap().sbr,
            SbrStatus::Absent
        );
    }

    #[test]
    fn pce_in_stream_sets_the_layout() {
        let config = AudioSpecificConfig::from_adts(1, 3, 0).unwrap();
        let mut dec = AacDecoder::new(&config).unwrap();
        assert_eq!(dec.channels(), 0);
        let mut pcm = vec![0.0f32; 2 * FRAME_LENGTH];
        assert_eq!(
            dec.decode(&[0x00, 0x00, 0x00, 0x07], &mut pcm),
            Err(DecodeError::MissingLayout)
        );
        // PCE with one front CPE, then a silent CPE, then END.
        let mut w = crate::bits::BitWriter::new();
        w.write(5, 3);
        w.write(0, 4); // tag
        w.write(1, 2); // object type LC
        w.write(3, 4); // sampling index
        w.write(1, 4); // front
        w.write(0, 4 + 4 + 2 + 3 + 4); // side, back, lfe, assoc, cc
        w.write(0, 3); // mixdowns
        w.write(1, 1); // is_cpe
        w.write(0, 4); // tag
        let pad = (8 - w.len_bits() % 8) % 8;
        w.write(0, pad as u32);
        w.write(0, 8); // comment bytes
        w.write(1, 3); // CPE
        w.write(0, 4);
        w.write(0, 1);
        for _ in 0..2 {
            w.write(0, 8 + 1 + 2 + 1 + 6 + 1 + 3);
        }
        w.write(7, 3);
        let info = dec.decode(&w.finish(), &mut pcm).unwrap();
        assert_eq!(info.channels, 2);
        assert_eq!(
            dec.channel_layout(),
            &[ChannelPosition::FrontLeft, ChannelPosition::FrontRight]
        );
    }
}
