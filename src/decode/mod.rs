//! The AAC-LC decoder: `raw_data_block()` parsing (ISO/IEC 14496-3 4.4.2.1) and the per-element
//! decode pipeline.
//!
//! Per channel element: parse the ICS (or the pair) with every check done at parse time
//! ([`ics`]), then PNS, mid/side, intensity stereo and TNS ([`tools`]), then the filterbank
//! ([`synth`]) straight into the caller's output. An SBR decoder will plug in after the filterbank,
//! fed from the FIL elements' extension payloads that [`AacDecoder::decode`] already locates.

mod ics;
mod spectral;
mod synth;
pub(crate) mod tools;

use alloc::boxed::Box;
use alloc::vec::Vec;

use self::ics::{BANDS, Ics, IcsInfo};
use self::synth::{ChannelState, Synth};
use self::tools::{MsMask, Noise};
use crate::bits::{BitReader, PADDING};
use crate::config::{
    AudioSpecificConfig, ChannelPosition, ElementKind, FRAME_LENGTH, Layout, ProgramConfig, SbrSignal,
};
use crate::error::{ConfigError, DecodeError, Unsupported};
use crate::tables::{BAND_LAYOUTS, BandLayout};

/// Access units to decode and discard before the target after a seek and [`AacDecoder::reset`].
///
/// One access unit rebuilds the transform overlap, so the output from the second access unit on
/// equals that of a decode from the start of the stream.
pub const SEEK_PREROLL_FRAMES: usize = 1;

/// Whether an access unit carried spectral band replication (HE-AAC) data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SbrStatus {
    /// No SBR data: the output is the complete signal.
    Absent,
    /// SBR data is present (signalled by the config or found in a fill element) and was not
    /// applied: the output is the AAC-LC core at the core sampling rate, without the high band.
    NotDecoded,
}

/// What one call to [`AacDecoder::decode`] produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameInfo {
    /// Samples written per channel: always [`FRAME_LENGTH`].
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

/// A decoder for one AAC-LC stream.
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
}

impl AacDecoder {
    /// Creates a decoder for the stream `config` describes.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSampleRate`] if the config's band tables cannot be found (a config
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
        let bands = BAND_LAYOUTS
            .get(config.table_index)
            .ok_or(ConfigError::InvalidSampleRate)?;
        let layout = config.layout.clone();
        let channels = layout.as_ref().map_or(0, |l| l.positions.len());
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
        self.channels.len()
    }

    /// Output sampling frequency in Hz (the AAC-LC core rate).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Samples per channel per access unit: [`FRAME_LENGTH`].
    #[must_use]
    pub fn frame_length(&self) -> usize {
        FRAME_LENGTH
    }

    /// Position of each output channel, in output order (AAC element order).
    #[must_use]
    pub fn channel_layout(&self) -> &[ChannelPosition] {
        self.layout.as_ref().map_or(&[], |l| &l.positions)
    }

    /// Clears the transform overlap and window state, as at the start of a stream. Call it before
    /// decoding from a new position after a seek (see [`SEEK_PREROLL_FRAMES`]).
    pub fn reset(&mut self) {
        for c in &mut self.channels {
            c.reset();
        }
        self.noise = Noise { state: Noise::SEED };
    }

    /// Decodes one access unit (one `raw_data_block()`) into `out`.
    ///
    /// `out` receives planar samples: channel `c` in `out[c * 1024..(c + 1) * 1024]`, for
    /// [`channels`](Self::channels) channels, so it must hold at least `channels() * 1024` values.
    ///
    /// # Errors
    ///
    /// [`DecodeError::OutputTooSmall`] if `out` is too short; [`DecodeError::Truncated`],
    /// [`DecodeError::Malformed`] or [`DecodeError::LayoutMismatch`] for a damaged or inconsistent
    /// access unit; [`DecodeError::MissingLayout`] for channel configuration 0 before any program
    /// config element; [`DecodeError::Unsupported`] for coupling channels, prediction or gain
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
        let result = self.decode_block(&buf, access_unit.len(), out);
        self.buf = buf;
        result
    }

    fn decode_block(&mut self, buf: &[u8], len: usize, out: &mut [f32]) -> Result<FrameInfo, DecodeError> {
        let mut br = BitReader::new(buf, len).ok_or(DecodeError::Truncated)?;
        let mut sbr = match self.config.sbr {
            SbrSignal::Present { .. } => SbrStatus::NotDecoded,
            _ => SbrStatus::Absent,
        };
        let mut seen = [0usize; 3];
        let mut filled = 0u32;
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
                    self.read_pair(&mut br)?;
                    self.output(0, ch, out)?;
                    self.output(1, ch + 1, out)?;
                    filled |= 3 << ch;
                },
                ID_CCE => return Err(Unsupported::CouplingChannel.into()),
                ID_DSE => {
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
                },
                ID_PCE => {
                    let pce = ProgramConfig::read(&mut br).map_err(|e| match e {
                        ConfigError::Truncated => DecodeError::Truncated,
                        _ => DecodeError::Malformed("invalid program config element"),
                    })?;
                    if self.layout.is_none() {
                        self.adopt_layout(pce.layout, out.len())?;
                    }
                },
                ID_FIL => {
                    let mut count = br.read(4) as usize;
                    if count == 15 {
                        count += br.read(8) as usize;
                        count -= 1;
                    }
                    if count > 0 {
                        let ext = br.peek(4);
                        if ext == EXT_SBR_DATA || ext == EXT_SBR_DATA_CRC {
                            sbr = SbrStatus::NotDecoded;
                        }
                    }
                    br.skip(8 * count);
                },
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
        let common = br.bit();
        let [l, r] = &mut self.ics;
        self.ms.present = 0;
        let mut info = None;
        if common {
            let i = IcsInfo::read(br, self.bands)?;
            self.ms.present = br.read(2) as u8;
            if self.ms.present == 3 {
                return Err(DecodeError::Malformed("reserved ms_mask_present value 3"));
            }
            if self.ms.present == 1 {
                for g in 0..i.num_groups {
                    for sfb in 0..i.max_sfb {
                        if let Some(u) = self.ms.used.get_mut(g * ics::GROUP_STRIDE + sfb) {
                            *u = br.bit();
                        }
                    }
                }
            }
            info = Some(i);
        }
        l.read(br, self.bands, info)?;
        r.read(br, self.bands, info)?;
        tools::pns(l, &mut self.noise, &mut self.noise_saved, None);
        if common {
            tools::pns(r, &mut self.noise, &mut self.noise_saved, Some((l, &self.ms)));
            tools::mid_side(l, r, &self.ms);
            tools::intensity(l, r, &self.ms);
        } else {
            tools::pns(r, &mut self.noise, &mut self.noise_saved, None);
            let off = MsMask {
                present: 0,
                used: [false; BANDS],
            };
            tools::intensity(l, r, &off);
        }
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
        self.layout = Some(layout);
        Ok(())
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

    #[test]
    fn rejects_coupling_channel_element() {
        let config = AudioSpecificConfig::from_adts(1, 3, 1).unwrap();
        let mut dec = AacDecoder::new(&config).unwrap();
        let mut pcm = vec![0.0f32; FRAME_LENGTH];
        // id 2 (CCE)
        assert_eq!(
            dec.decode(&[0x40, 0, 0, 0], &mut pcm),
            Err(DecodeError::Unsupported(Unsupported::CouplingChannel))
        );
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
