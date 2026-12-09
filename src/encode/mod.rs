//! The AAC-LC encoder.
//!
//! Per access unit: the input (one frame ahead of the output, so the next block's transients are
//! known) is windowed by the window sequence and transformed by the MDCT; the psychoacoustic model
//! ([`psy`]) gives each band a masking threshold; channel pairs choose mid/side per band; each
//! band's allowed noise is its threshold times a global factor (and times its lines per Bark, the
//! bit-optimal weighting), capped at half the band's energy so no audible band is left empty;
//! noise-like high bands that would be coded that coarsely are sent as noise (PNS); each band's
//! scalefactor is the coarsest whose measured quantisation error meets its allowance; the global
//! factor is searched so the frame fits its bit budget; codebooks and sections are chosen by
//! dynamic programming; the bit reservoir carries unused bits to later frames.

mod channel;
mod psy;
mod quant;
mod tns;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use self::channel::{
    channel_payload_bits, ics_info_bits, ms_mask_bits, quantise_channel, write_ics, write_ics_info, write_ms_mask,
};
use self::psy::{BandAnalysis, BandModel, TransientDetector};
use self::quant::StepTable;
use crate::bits::BitWriter;
use crate::config::{AudioSpecificConfig, ElementKind, FRAME_LENGTH};
use crate::error::EncodeError;
use crate::mdct::Imdct;
use crate::tables::{BAND_LAYOUTS, BandLayout};
use crate::window::WindowSequence;

/// Samples the encoder delays its input by: a decoded stream starts with this many samples before
/// the first input sample (the transform overlap). The container records it as priming
/// (`iTunSMPB`, or the media time of an MP4 edit list).
pub const ENCODER_DELAY: usize = 1024;

/// Input samples are clamped to `[-INPUT_LIMIT, INPUT_LIMIT]` (+18 dB over full scale).
const INPUT_LIMIT: f32 = 8.0;

/// Most bits one channel may spend in an access unit (the decoder input buffer of ISO/IEC 14496-3).
const MAX_BITS_PER_CHANNEL: u32 = 6144;

/// How the encoder spends bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RateControl {
    /// A constant average bit rate in bits per second, held over a few frames by the bit
    /// reservoir.
    Bitrate(u32),
    /// Constant quality, 1 (smallest) to 10 (best); the bit rate follows the signal.
    Quality(u8),
}

/// Encoder settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderOptions {
    sample_rate: u32,
    channels: usize,
    rate: RateControl,
    bandwidth: Option<u32>,
}

impl EncoderOptions {
    /// Settings for `channels` channels at `sample_rate`, with a default bit rate of 64 kb/s per
    /// channel (LFE excluded). `channels` is 1 to 6 or 8 (channel configurations 1 to 7); the
    /// input channel order is the AAC order, the one [`AacDecoder`](crate::AacDecoder) outputs
    /// (for 5.1: centre, left, right, back left, back right, LFE).
    #[must_use]
    pub fn new(sample_rate: u32, channels: usize) -> Self {
        let full = if channels >= 6 { channels - 1 } else { channels };
        Self {
            sample_rate,
            channels,
            rate: RateControl::Bitrate(64_000 * full as u32),
            bandwidth: None,
        }
    }

    /// Constant average bit rate in bits per second.
    #[must_use]
    pub fn bitrate(mut self, bits_per_second: u32) -> Self {
        self.rate = RateControl::Bitrate(bits_per_second);
        self
    }

    /// Constant quality, 1 to 10.
    #[must_use]
    pub fn quality(mut self, quality: u8) -> Self {
        self.rate = RateControl::Quality(quality);
        self
    }

    /// Audio bandwidth in Hz; the default follows the bit rate per channel.
    #[must_use]
    pub fn bandwidth(mut self, hz: u32) -> Self {
        self.bandwidth = Some(hz);
        self
    }
}

/// One frame of analysis for one channel.
struct ChannelFrame {
    seq: WindowSequence,
    num_groups: usize,
    group_len: [u8; 8],
    max_sfb: usize,
    /// Spectrum, window `w` at `w * 128`.
    spec: [f32; 1024],
    /// `|x|^(3/4)` of `spec`.
    xa: [f32; 1024],
    analysis: BandAnalysis,
    /// Predicted scalefactor of each band before the global offset (`g * 16 + b`).
    base_sf: [i32; 128],
    /// Smallest scalefactor that keeps the band's values within 8191.
    min_sf: [i32; 128],
    /// Bands the model leaves empty (fully masked).
    masked: [bool; 128],
    /// Chosen scalefactors, quantised values and codebooks.
    sf: [i32; 128],
    q: [i32; 1024],
    book: [u8; 128],
    /// Mid/side flag per band (written from the first channel of a pair; the second holds a copy).
    ms: [bool; 128],
    /// Bands coded as noise (PNS) and their energies (`2 log2` of the band energy).
    noise: [bool; 128],
    noise_nrg: [i32; 128],
    /// Bits of section data, scalefactors and spectral data at the last quantisation.
    payload_bits: u32,
    /// TNS filter of this frame (long windows only).
    tns: Option<tns::TnsFilter>,
    /// Distortions already measured this frame: `(scalefactor, distortion)` per band, a ring of
    /// `memo_len` entries.
    memo: [[(i16, f32); 6]; 128],
    memo_len: [u8; 128],
    /// The scalefactor each band's `q` was quantised with this frame (`i32::MIN`: none yet) and
    /// its largest magnitude; the scalefactor its codebook costs `cost_row` were counted for.
    /// The rate search revisits most bands at an unchanged scalefactor.
    q_sf: [i32; 128],
    q_max: [i32; 128],
    /// Each band's last searched scalefactor and the offset it was searched at (start of the next
    /// search; `i32::MIN`: none this frame).
    last_search: [(i32, i32); 128],
    cost_sf: [i32; 128],
    cost_row: [[u32; 16]; 128],
    /// Pre-echo control: thresholds of the previous long frame.
    prev_threshold: [f32; 64],
    prev_long: bool,
}

impl ChannelFrame {
    fn new() -> Self {
        Self {
            seq: WindowSequence::OnlyLong,
            num_groups: 1,
            group_len: [1, 0, 0, 0, 0, 0, 0, 0],
            max_sfb: 0,
            spec: [0.0; 1024],
            xa: [0.0; 1024],
            analysis: BandAnalysis::new(),
            base_sf: [0; 128],
            min_sf: [0; 128],
            masked: [false; 128],
            sf: [0; 128],
            q: [0; 1024],
            book: [0; 128],
            ms: [false; 128],
            noise: [false; 128],
            noise_nrg: [0; 128],
            payload_bits: 0,
            tns: None,
            memo: [[(0, 0.0); 6]; 128],
            memo_len: [0; 128],
            q_sf: [i32::MIN; 128],
            q_max: [0; 128],
            last_search: [(i32::MIN, 0); 128],
            cost_sf: [i32::MIN; 128],
            cost_row: [[0; 16]; 128],
            prev_threshold: [0.0; 64],
            prev_long: false,
        }
    }

    fn is_short(&self) -> bool {
        self.seq == WindowSequence::EightShort
    }
}

/// Per-channel input and block-switching state.
struct ChannelState {
    /// Input samples `[(m-1)*1024, (m+2)*1024)` when access unit `m` is encoded.
    buf: [f32; 3072],
    detector: TransientDetector,
    /// The next block uses short windows; the attack's short window.
    next_short: Option<usize>,
    prev_seq: WindowSequence,
    frame: Box<ChannelFrame>,
}

/// An AAC-LC encoder.
///
/// Feed planar frames of 1024 samples per channel to [`encode`](Self::encode); each call after
/// the first writes one access unit (the encoder looks one frame ahead). After the last input
/// call [`finish`](Self::finish) until it returns `false` to flush the rest. The decoded stream
/// then starts with [`ENCODER_DELAY`] samples of priming, holds every input sample, and ends with
/// [`padding`](Self::padding) samples of padding: with those two numbers recorded by the
/// container, a decode returns exactly the samples encoded.
pub struct AacEncoder {
    config: AudioSpecificConfig,
    bands: &'static BandLayout,
    channels: Vec<ChannelState>,
    /// Elements in bitstream order: kind and first channel.
    elements: Vec<(ElementKind, usize)>,
    long_model: BandModel,
    short_model: BandModel,
    steps: StepTable,
    mdct: Box<Imdct>,
    rate: RateControl,
    /// Highest coded band for long and short windows (bandwidth limit), and for the LFE.
    max_sfb_long: usize,
    max_sfb_short: usize,
    max_sfb_lfe: usize,
    /// Average bits per access unit, reservoir fill and size (bit-rate mode).
    mean_bits: u32,
    reservoir: i64,
    reservoir_max: i64,
    /// Offset of the previous frame, the search's starting point.
    last_offset: i32,
    /// Running input peak, and the factor it puts on the threshold in quiet.
    peak: f32,
    ath_scale: f32,
    /// Offset and size of the last quantisation of this frame (every channel holds its result).
    last_eval: Option<(i32, u32)>,
    frames_in: u64,
    samples_in: u64,
    units_out: u64,
    input_done: bool,
    flushed: bool,
    scratch: Vec<i32>,
}

impl AacEncoder {
    /// Creates an encoder.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidSampleRate`] unless the rate is one of the thirteen AAC rates (8 to
    /// 96 kHz), [`EncodeError::InvalidChannels`] for a channel count other than 1 to 6 or 8, and
    /// [`EncodeError::InvalidBitrate`] for a bit rate the format cannot carry or a quality outside
    /// 1 to 10.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use ruaac::{AacEncoder, EncoderOptions};
    ///
    /// let mut encoder = AacEncoder::new(&EncoderOptions::new(48_000, 2).bitrate(128_000))?;
    /// let silence = vec![0.0f32; 2 * 1024]; // planar: left then right
    /// let mut au = Vec::new();
    /// encoder.encode(&silence, &mut au)?; // fills the look-ahead
    /// assert!(encoder.encode(&silence, &mut au)?); // one access unit
    /// let asc = encoder.config().to_bytes(); // for the MP4 `esds` box
    /// assert_eq!(asc, [0x11, 0x90]);
    /// # Ok(()) }
    /// ```
    pub fn new(options: &EncoderOptions) -> Result<Self, EncodeError> {
        let channel_configuration = match options.channels {
            1..=6 => options.channels as u8,
            8 => 7,
            _ => return Err(EncodeError::InvalidChannels),
        };
        let config = AudioSpecificConfig::lc(options.sample_rate, channel_configuration)
            .map_err(|_| EncodeError::InvalidSampleRate)?;
        let bands = BAND_LAYOUTS
            .get(config.table_index)
            .ok_or(EncodeError::InvalidSampleRate)?;
        let layout = config.layout.as_ref().ok_or(EncodeError::InvalidChannels)?;
        let elements: Vec<(ElementKind, usize)> = layout.slots.iter().map(|s| (s.kind, s.channel)).collect();
        let lfe_count = elements.iter().filter(|e| e.0 == ElementKind::Lfe).count();
        let full_channels = (options.channels - lfe_count).max(1) as u32;
        let sr = options.sample_rate;
        let max_bits = MAX_BITS_PER_CHANNEL * options.channels as u32;
        let (mean_bits, per_channel_rate) = match options.rate {
            RateControl::Bitrate(b) => {
                let mean = (u64::from(b) * 1024 / u64::from(sr)) as u32;
                if mean < 200 * options.channels as u32 || mean > max_bits {
                    return Err(EncodeError::InvalidBitrate);
                }
                (mean, b / full_channels)
            },
            RateControl::Quality(q) => {
                if !(1..=10).contains(&q) {
                    return Err(EncodeError::InvalidBitrate);
                }
                (max_bits, 16_000 + 16_000 * u32::from(q))
            },
        };
        let bandwidth = options
            .bandwidth
            .unwrap_or_else(|| default_bandwidth(per_channel_rate))
            .min(sr / 2);
        let band_limit = |edges: &[u16], bins: u32| {
            edges
                .iter()
                .skip(1)
                .position(|&e| u64::from(e) * u64::from(sr) / (2 * u64::from(bins)) >= u64::from(bandwidth))
                .map_or(edges.len() - 1, |p| p + 1)
        };
        let max_sfb_long = band_limit(bands.long, 1024);
        let max_sfb_short = band_limit(bands.short, 128);
        let max_sfb_lfe = bands
            .long
            .iter()
            .position(|&e| u64::from(e) * u64::from(sr) / 2048 >= 240)
            .unwrap_or(1)
            .max(1);

        let mut mdct = Box::new(Imdct::new());
        let (fs_long, fs_short) = full_scale_energy(&mut mdct);
        let long_model = BandModel::new(bands.long, 1024, sr, fs_long);
        let short_model = BandModel::new(bands.short, 128, sr, fs_short);
        let reservoir_max = i64::from(max_bits.saturating_sub(mean_bits));
        Ok(Self {
            config,
            bands,
            channels: (0..options.channels)
                .map(|_| ChannelState {
                    buf: [0.0; 3072],
                    detector: TransientDetector::new(),
                    next_short: None,
                    prev_seq: WindowSequence::OnlyLong,
                    frame: Box::new(ChannelFrame::new()),
                })
                .collect(),
            elements,
            long_model,
            short_model,
            steps: StepTable::new(),
            mdct,
            rate: options.rate,
            max_sfb_long,
            max_sfb_short,
            max_sfb_lfe,
            mean_bits,
            reservoir: 0,
            reservoir_max,
            last_offset: 0,
            peak: 0.0,
            ath_scale: 1.0,
            last_eval: None,
            frames_in: 0,
            samples_in: 0,
            units_out: 0,
            input_done: false,
            flushed: false,
            scratch: vec![0; 1024],
        })
    }

    /// The `AudioSpecificConfig` of the stream, for the container (MP4 `esds`, ADTS header
    /// fields).
    #[must_use]
    pub fn config(&self) -> &AudioSpecificConfig {
        &self.config
    }

    /// Number of input channels.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels.len()
    }

    /// Input sampling frequency in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Samples per channel per access unit: [`FRAME_LENGTH`].
    #[must_use]
    pub fn frame_length(&self) -> usize {
        FRAME_LENGTH
    }

    /// Priming samples at the start of the decoded stream: [`ENCODER_DELAY`].
    #[must_use]
    pub fn priming(&self) -> usize {
        ENCODER_DELAY
    }

    /// Samples per channel given to [`encode`](Self::encode) so far.
    #[must_use]
    pub fn samples_in(&self) -> u64 {
        self.samples_in
    }

    /// Access units written so far.
    #[must_use]
    pub fn access_units(&self) -> u64 {
        self.units_out
    }

    /// Padding samples at the end of the decoded stream, after the last input sample: the access
    /// units written times 1024, minus the priming and the input. Final once
    /// [`finish`](Self::finish) has returned `false`.
    #[must_use]
    pub fn padding(&self) -> u64 {
        (self.units_out * FRAME_LENGTH as u64).saturating_sub(ENCODER_DELAY as u64 + self.samples_in)
    }

    /// Encodes one frame of planar input: channel `c` in `pcm[c * n..(c + 1) * n]` with `n`
    /// samples per channel (`pcm.len() = channels * n`). `n` is 1024 except in the last call,
    /// which may be shorter. Full scale is `[-1, 1]`.
    ///
    /// Clears `out` and, except on the very first call, writes one access unit into it and
    /// returns `true`.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] if `pcm.len()` is not a multiple of the channel count, holds
    /// more than 1024 samples per channel, or follows a short final frame.
    pub fn encode(&mut self, pcm: &[f32], out: &mut Vec<u8>) -> Result<bool, EncodeError> {
        let ch = self.channels.len();
        if self.input_done || pcm.len() % ch != 0 || pcm.len() / ch > FRAME_LENGTH || pcm.is_empty() {
            return Err(EncodeError::InvalidInput);
        }
        let n = pcm.len() / ch;
        if n < FRAME_LENGTH {
            self.input_done = true;
        }
        self.samples_in += n as u64;
        for (c, state) in self.channels.iter_mut().enumerate() {
            state.buf.copy_within(1024.., 0);
            let tail = state.buf.get_mut(2048..).unwrap_or(&mut []);
            tail.fill(0.0);
            if let Some(src) = pcm.get(c * n..(c + 1) * n) {
                for (d, &s) in tail.iter_mut().zip(src) {
                    // Out-of-range input is clamped so every frame stays encodable; NaN becomes 0.
                    *d = if s.is_nan() {
                        0.0
                    } else {
                        s.clamp(-INPUT_LIMIT, INPUT_LIMIT)
                    };
                }
            }
        }
        self.frames_in += 1;
        out.clear();
        if self.frames_in < 2 {
            return Ok(false);
        }
        self.encode_unit(out)?;
        Ok(true)
    }

    /// Flushes the encoder after the last [`encode`](Self::encode) call. Each call clears `out`
    /// and writes one more access unit and returns `true`, until every input sample is covered;
    /// then it returns `false` and writes nothing.
    ///
    /// # Errors
    ///
    /// None in practice; the signature leaves room for the encoder's internal checks.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<bool, EncodeError> {
        out.clear();
        self.input_done = true;
        let needed = (ENCODER_DELAY as u64 + self.samples_in).div_ceil(FRAME_LENGTH as u64);
        if self.flushed || self.units_out >= needed {
            self.flushed = true;
            return Ok(false);
        }
        for state in &mut self.channels {
            state.buf.copy_within(1024.., 0);
            if let Some(tail) = state.buf.get_mut(2048..) {
                tail.fill(0.0);
            }
        }
        self.frames_in += 1;
        self.encode_unit(out)?;
        Ok(true)
    }

    /// Encodes access unit `m` from the buffered input.
    fn encode_unit(&mut self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.analyse();
        self.last_eval = None;
        let budget = self.frame_budget();
        let offset = self.rate_loop(budget);
        self.last_offset = offset;
        let mut w = BitWriter::new();
        self.write_raw_data_block(&mut w, budget);
        let bytes = w.finish();
        let used = bytes.len() as i64 * 8;
        if let RateControl::Bitrate(_) = self.rate {
            self.reservoir = (self.reservoir + i64::from(self.mean_bits) - used).min(self.reservoir_max);
        }
        out.extend_from_slice(&bytes);
        self.units_out += 1;
        Ok(())
    }

    /// Block switching, windowing, MDCT and the psychoacoustic model for every channel.
    fn analyse(&mut self) {
        // Running peak of the input (new samples and look-ahead) for the threshold in quiet.
        let mut peak = self.peak * psy::PEAK_DECAY;
        for state in &self.channels {
            for &x in state.buf.get(1024..).unwrap_or(&[]) {
                peak = peak.max(x.abs());
            }
        }
        self.peak = peak;
        self.ath_scale = (peak * peak).clamp(psy::ATH_MAX_LOWERING, 1.0);
        // Block switching is decided per element so that a channel pair shares its windows.
        let elements = self.elements.clone();
        for &(kind, first) in &elements {
            let count = if kind == ElementKind::Cpe { 2 } else { 1 };
            let mut attack: Option<usize> = None;
            let mut short_now = false;
            for c in first..first + count {
                let Some(state) = self.channels.get_mut(c) else {
                    continue;
                };
                short_now |= state.next_short.is_some();
                let a = state.detector.attack(state.buf.get(1472..2624).unwrap_or(&[]));
                if kind != ElementKind::Lfe {
                    attack = match (attack, a) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (x, y) => x.or(y),
                    };
                }
            }
            for c in first..first + count {
                let Some(state) = self.channels.get_mut(c) else {
                    continue;
                };
                let prev = state.prev_seq;
                let short_next = attack.is_some();
                let seq = if kind == ElementKind::Lfe {
                    WindowSequence::OnlyLong
                } else if short_now || (prev == WindowSequence::EightShort && short_next) {
                    WindowSequence::EightShort
                } else if short_next {
                    WindowSequence::LongStart
                } else if prev == WindowSequence::EightShort || prev == WindowSequence::LongStart {
                    WindowSequence::LongStop
                } else {
                    WindowSequence::OnlyLong
                };
                let groups = state.next_short.map(|a| psy::short_groups(Some(a)));
                state.next_short = if short_next { attack.or(Some(0)) } else { None };
                // A start window must be followed by short windows.
                if seq == WindowSequence::LongStart && state.next_short.is_none() {
                    state.next_short = Some(0);
                }
                if seq == WindowSequence::EightShort
                    && state.next_short.is_none()
                    && prev == WindowSequence::EightShort
                    && short_next
                {
                    state.next_short = Some(0);
                }
                state.prev_seq = seq;
                let f = &mut state.frame;
                f.seq = seq;
                if seq == WindowSequence::EightShort {
                    let (n, len) = groups.unwrap_or_else(|| psy::short_groups(None));
                    f.num_groups = n;
                    f.group_len = len;
                    f.max_sfb = self.max_sfb_short;
                } else {
                    f.num_groups = 1;
                    f.group_len = [1, 0, 0, 0, 0, 0, 0, 0];
                    f.max_sfb = if kind == ElementKind::Lfe {
                        self.max_sfb_lfe
                    } else {
                        self.max_sfb_long
                    };
                }
                transform(&mut self.mdct, &state.buf, f);
                f.tns = if seq == WindowSequence::EightShort || kind == ElementKind::Lfe {
                    None
                } else {
                    let limit = usize::from(self.bands.tns_max_long).min(f.max_sfb);
                    tns::analyse(&mut f.spec, self.bands.long, limit, self.config.sample_rate)
                };
            }
        }
        for c in 0..self.channels.len() {
            self.psy(c);
        }
        for &(kind, first) in &elements {
            if kind == ElementKind::Cpe {
                self.mid_side(first);
            }
        }
        for c in 0..self.channels.len() {
            self.predict_scalefactors(c);
        }
    }

    /// Band energies and thresholds of channel `c`.
    fn psy(&mut self, c: usize) {
        let Some(state) = self.channels.get_mut(c) else { return };
        let f = &mut state.frame;
        let short = f.is_short();
        let edges = psy::layout_edges(self.bands, short);
        let model = if short { &self.short_model } else { &self.long_model };
        let ath_scale = self.ath_scale;
        let mut window = 0usize;
        for g in 0..f.num_groups {
            let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
            let mut energy = [0.0f32; 64];
            let mut peak = [0.0f32; 64];
            let mut width = [0.0f32; 64];
            for (b, e) in edges.windows(2).enumerate().take(model.num_swb) {
                let (Some(&lo), Some(&hi)) = (e.first(), e.last()) else {
                    continue;
                };
                let (lo, hi) = (usize::from(lo), usize::from(hi));
                let (mut en, mut pk, mut logs) = (0.0f32, 0.0f32, 0.0f32);
                for w in window..window + glen {
                    for &x in f.spec.get(w * 128 + lo..w * 128 + hi).unwrap_or(&[]) {
                        en += x * x;
                        pk = pk.max(x * x);
                        logs += approx_log2(x * x + 1e-6);
                    }
                }
                let n = ((hi - lo) * glen) as f32;
                if let (Some(a), Some(p), Some(wd)) = (energy.get_mut(b), peak.get_mut(b), width.get_mut(b)) {
                    *a = en;
                    *p = pk;
                    *wd = n;
                }
                if let Some(fl) = f.analysis.flatness.get_mut(g * 16 + b) {
                    *fl = if en > 0.0 {
                        crate::fmath::exp2f(logs / n) * n / en
                    } else {
                        0.0
                    };
                }
            }
            let mut thr = [0.0f32; 64];
            psy::thresholds(
                model,
                &energy,
                &peak,
                &width,
                f.max_sfb,
                ath_scale * glen as f32,
                &mut thr,
            );
            for b in 0..f.max_sfb.min(64) {
                let i = g * 16 + b;
                let mut t = thr.get(b).copied().unwrap_or(0.0);
                if !short {
                    if f.prev_long {
                        t = t.min(2.0 * f.prev_threshold.get(b).copied().unwrap_or(f32::INFINITY));
                    }
                    if let Some(p) = f.prev_threshold.get_mut(b) {
                        *p = t;
                    }
                }
                if let (Some(e), Some(th)) = (f.analysis.energy.get_mut(i), f.analysis.threshold.get_mut(i)) {
                    *e = energy.get(b).copied().unwrap_or(0.0);
                    *th = t;
                }
            }
            window += glen;
        }
        f.prev_long = !short;
    }

    /// Mid/side decision and transform for the pair starting at channel `first`: per band, M/S is
    /// used when its estimated perceptual entropy is lower than that of left/right.
    fn mid_side(&mut self, first: usize) {
        let (a, b) = self.channels.split_at_mut(first + 1);
        let (Some(l), Some(r)) = (a.last_mut(), b.first_mut()) else {
            return;
        };
        let (l, r) = (&mut l.frame, &mut r.frame);
        let short = l.is_short();
        let edges = psy::layout_edges(self.bands, short);
        let mut window = 0usize;
        for g in 0..l.num_groups {
            let glen = usize::from(l.group_len.get(g).copied().unwrap_or(0));
            for (sfb, e) in edges.windows(2).enumerate().take(l.max_sfb) {
                let i = g * 16 + sfb;
                let (Some(&lo), Some(&hi)) = (e.first(), e.last()) else {
                    continue;
                };
                let (lo, hi) = (usize::from(lo), usize::from(hi));
                let (el, er) = (
                    l.analysis.energy.get(i).copied().unwrap_or(0.0),
                    r.analysis.energy.get(i).copied().unwrap_or(0.0),
                );
                let (tl, tr) = (
                    l.analysis.threshold.get(i).copied().unwrap_or(1.0),
                    r.analysis.threshold.get(i).copied().unwrap_or(1.0),
                );
                let (mut em, mut es) = (0.0f32, 0.0f32);
                for w in window..window + glen {
                    let range = w * 128 + lo..w * 128 + hi;
                    for (&x, &y) in l
                        .spec
                        .get(range.clone())
                        .unwrap_or(&[])
                        .iter()
                        .zip(r.spec.get(range).unwrap_or(&[]))
                    {
                        let m = 0.5 * (x + y);
                        let s = 0.5 * (x - y);
                        em += m * m;
                        es += s * s;
                    }
                }
                let tm = tl.min(tr) * 0.5;
                let pe = |e: f32, t: f32| if e > t { crate::fmath::log2f(e / t) } else { 0.0 };
                let use_ms = pe(em, tm) + pe(es, tm) < pe(el, tl) + pe(er, tr);
                if let Some(m) = l.ms_used_mut(i) {
                    *m = use_ms;
                }
                // The right channel keeps a copy so its own band decisions can see it.
                if let Some(m) = r.ms_used_mut(i) {
                    *m = use_ms;
                }
                if use_ms {
                    for w in window..window + glen {
                        let range = w * 128 + lo..w * 128 + hi;
                        if let (Some(xs), Some(ys)) = (l.spec.get_mut(range.clone()), r.spec.get_mut(range)) {
                            for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
                                let m = 0.5 * (*x + *y);
                                let s = 0.5 * (*x - *y);
                                *x = m;
                                *y = s;
                            }
                        }
                    }
                    for (f, e) in [(&mut *l, em), (&mut *r, es)] {
                        if let (Some(en), Some(th)) = (f.analysis.energy.get_mut(i), f.analysis.threshold.get_mut(i)) {
                            *en = e;
                            *th = tm;
                        }
                    }
                }
            }
            window += glen;
        }
    }

    /// Predicts each band's scalefactor from its threshold: the noise of the quantiser at
    /// scalefactor `s` is about `(4/27) * 2^(3(s - 100)/8) * sum(sqrt|x|)`, set equal to the
    /// threshold.
    fn predict_scalefactors(&mut self, c: usize) {
        let Some(state) = self.channels.get_mut(c) else { return };
        let f = &mut state.frame;
        f.memo_len = [0; 128];
        f.q_sf = [i32::MIN; 128];
        f.last_search = [(i32::MIN, 0); 128];
        f.cost_sf = [i32::MIN; 128];
        for (x, a) in f.spec.iter().zip(f.xa.iter_mut()) {
            let r = crate::fmath::sqrtf(x.abs());
            *a = r * crate::fmath::sqrtf(r);
        }
        let short = f.is_short();
        let edges = psy::layout_edges(self.bands, short);
        let mut window = 0usize;
        for g in 0..f.num_groups {
            let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
            for (sfb, e) in edges.windows(2).enumerate().take(f.max_sfb) {
                let i = g * 16 + sfb;
                let (Some(&lo), Some(&hi)) = (e.first(), e.last()) else {
                    continue;
                };
                let (lo, hi) = (usize::from(lo), usize::from(hi));
                let mut s_half = 0.0f32;
                let mut xa_max = 0.0f32;
                for w in window..window + glen {
                    let r = w * 128 + lo..w * 128 + hi;
                    for (&x, &a) in f
                        .spec
                        .get(r.clone())
                        .unwrap_or(&[])
                        .iter()
                        .zip(f.xa.get(r).unwrap_or(&[]))
                    {
                        s_half += crate::fmath::sqrtf(x.abs());
                        xa_max = xa_max.max(a);
                    }
                }
                let energy = f.analysis.energy.get(i).copied().unwrap_or(0.0);
                let thr = f.analysis.threshold.get(i).copied().unwrap_or(0.0).max(1e-9);
                let masked = energy <= 0.0 || s_half <= 0.0;
                let base = if masked {
                    255
                } else {
                    let s = 100.0 + (8.0 / 3.0) * crate::fmath::log2f(thr * 27.0 / (4.0 * s_half));
                    s.clamp(0.0, 255.0) as i32
                };
                let min_sf = if xa_max > 0.0 {
                    crate::fmath::ceilf(100.0 + crate::fmath::log2f(xa_max / 8190.0) / 0.1875).clamp(0.0, 255.0) as i32
                } else {
                    0
                };
                if let (Some(b), Some(m), Some(k)) = (f.base_sf.get_mut(i), f.min_sf.get_mut(i), f.masked.get_mut(i)) {
                    *b = base;
                    *m = min_sf;
                    *k = masked;
                }
            }
            window += glen;
        }
    }

    /// Bits available for this access unit.
    fn frame_budget(&self) -> u32 {
        // Leave room for byte alignment.
        let max_bits = MAX_BITS_PER_CHANNEL * self.channels.len() as u32 - 8;
        match self.rate {
            RateControl::Quality(_) => max_bits,
            RateControl::Bitrate(_) => {
                let mean = i64::from(self.mean_bits);
                let short = self.channels.iter().any(|c| c.frame.is_short());
                let mut extra = (self.reservoir - self.reservoir_max / 2) / 2;
                if short {
                    extra += self.reservoir / 2;
                }
                let budget = (mean + extra).clamp(mean / 2, mean + self.reservoir);
                budget.clamp(0, i64::from(max_bits)) as u32
            },
        }
    }

    /// Finds the global scalefactor offset whose frame fits the budget (bit-rate mode) or
    /// matches the quality (quality mode), and leaves every channel quantised with it.
    fn rate_loop(&mut self, budget: u32) -> i32 {
        if let RateControl::Quality(q) = self.rate {
            let mut offset = 14 - 3 * i32::from(q);
            // Respect the decoder buffer even in quality mode.
            while self.frame_bits(offset) > budget && offset < 160 {
                offset += 4;
            }
            self.fit(offset, budget);
            return offset;
        }
        // Smallest offset (finest quantisation) that fits: bracket it by steps growing from the
        // previous frame's offset, then bisect.
        let (min_off, max_off) = (-60i32, 160i32);
        let start = self.last_offset.clamp(min_off, max_off);
        let (mut lo, mut hi);
        if self.frame_bits(start) <= budget {
            // Fits: walk down until it does not.
            hi = start;
            let mut step = 2;
            loop {
                let next = (hi - step).max(min_off);
                if next == hi {
                    lo = hi;
                    break;
                }
                if self.frame_bits(next) <= budget {
                    hi = next;
                    step *= 2;
                } else {
                    lo = next + 1;
                    break;
                }
            }
        } else {
            lo = start + 1;
            let mut step = 2;
            loop {
                let next = (lo - 1 + step).min(max_off);
                if self.frame_bits(next) <= budget || next == max_off {
                    hi = next;
                    break;
                }
                lo = next + 1;
                step *= 2;
            }
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.frame_bits(mid) <= budget {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        // Leave every channel quantised at the chosen offset (the search's last evaluation may
        // have been another one).
        self.fit(hi, budget);
        hi
    }

    /// Quantises at `offset` and, if the frame still exceeds `budget`, drops upper bands until it
    /// fits (as a last resort down to an empty frame).
    fn fit(&mut self, offset: i32, budget: u32) {
        // The search usually ends on this offset, leaving every channel quantised with it.
        let mut bits = match self.last_eval {
            Some((o, b)) if o == offset => b,
            _ => self.frame_bits(offset),
        };
        let mut cut = 0;
        while bits > budget && cut < 64 {
            cut += 1;
            for state in &mut self.channels {
                let f = &mut state.frame;
                f.max_sfb = if cut == 64 {
                    0
                } else {
                    f.max_sfb.saturating_sub(1).max(1)
                };
            }
            bits = self.frame_bits(offset);
        }
    }

    /// Quantises every channel with `offset` and returns the exact size of the access unit in
    /// bits, before byte alignment and fill.
    fn frame_bits(&mut self, offset: i32) -> u32 {
        let bits = self.count_frame_bits(offset);
        self.last_eval = Some((offset, bits));
        bits
    }

    fn count_frame_bits(&mut self, offset: i32) -> u32 {
        let mut bits = 3; // END
        let elements = self.elements.clone();
        for &(kind, first) in &elements {
            bits += 3 + 4;
            let count = if kind == ElementKind::Cpe { 2 } else { 1 };
            if kind == ElementKind::Cpe {
                bits += 1;
                let f = &self.channels.get(first).map(|s| &s.frame);
                if let Some(f) = f {
                    bits += ics_info_bits(f) + 2 + ms_mask_bits(f);
                }
            }
            for c in first..first + count {
                let Some(state) = self.channels.get_mut(c) else {
                    continue;
                };
                let model = if state.frame.is_short() {
                    &self.short_model
                } else {
                    &self.long_model
                };
                quantise_channel(
                    &self.steps,
                    self.bands,
                    model,
                    self.config.sample_rate,
                    self.ath_scale,
                    &mut state.frame,
                    offset,
                    &mut self.scratch,
                );
                let f = &state.frame;
                bits += 8 + 3; // global gain, pulse, tns, gain control flags
                bits += f.tns.map_or(0, |t| t.bits());
                if kind != ElementKind::Cpe {
                    bits += ics_info_bits(f);
                }
                bits += channel_payload_bits(f, self.bands);
            }
        }
        bits
    }

    fn write_raw_data_block(&mut self, w: &mut BitWriter, budget: u32) {
        let elements = self.elements.clone();
        let mut tags = [0u32; 3];
        for &(kind, first) in &elements {
            let (id, k) = match kind {
                ElementKind::Sce => (0, 0),
                ElementKind::Cpe => (1, 1),
                ElementKind::Lfe => (3, 2),
            };
            w.write(id, 3);
            let tag = tags.get(k).copied().unwrap_or(0);
            w.write(tag, 4);
            if let Some(t) = tags.get_mut(k) {
                *t += 1;
            }
            if kind == ElementKind::Cpe {
                let (Some(l), Some(r)) = (self.channels.get(first), self.channels.get(first + 1)) else {
                    continue;
                };
                w.bit(true); // common_window
                write_ics_info(w, &l.frame);
                write_ms_mask(w, &l.frame);
                write_ics(w, &l.frame, self.bands, false);
                write_ics(w, &r.frame, self.bands, false);
            } else if let Some(s) = self.channels.get(first) {
                write_ics(w, &s.frame, self.bands, true);
            }
        }
        // Fill: in bit-rate mode, spend what the reservoir cannot hold.
        if let RateControl::Bitrate(_) = self.rate {
            let used = (w.len_bits() + 3).div_ceil(8) * 8;
            let after = self.reservoir + i64::from(self.mean_bits) - used as i64;
            let mut excess_bytes = ((after - self.reservoir_max).max(0) / 8) as usize;
            let _ = budget;
            while excess_bytes > 1 {
                // A fill element costs 7 bits of header (plus 8 for counts over 14).
                let payload = (excess_bytes - 2).min(269);
                if payload == 0 {
                    break;
                }
                w.write(6, 3);
                if payload < 15 {
                    w.write(payload as u32, 4);
                } else {
                    w.write(15, 4);
                    w.write((payload - 14) as u32, 8);
                }
                // extension_type EXT_FILL (0) and fill_nibble, then fill bytes.
                w.write(0, 8);
                for _ in 1..payload {
                    w.write(0xA5, 8);
                }
                excess_bytes = excess_bytes.saturating_sub(payload + 2);
            }
        }
        w.write(7, 3); // END
    }
}

/// Highest coded frequency for a bit rate per channel. Within it, the threshold in quiet and the
/// rate loop decide which bands carry data.
fn default_bandwidth(per_channel: u32) -> u32 {
    match per_channel {
        0..=16_000 => 7_000,
        16_001..=24_000 => 10_000 + (per_channel - 16_000) / 4,
        24_001..=32_000 => 12_000 + (per_channel - 24_000) / 2,
        32_001..=48_000 => 16_000 + (per_channel - 32_000) * 3 / 16,
        _ => 20_000,
    }
}

/// MDCT energy of a full-scale sine, for long and short blocks (calibrates the threshold in
/// quiet).
fn full_scale_energy(mdct: &mut Imdct) -> (f64, f64) {
    let long = {
        let mut x = [0.0f32; 2048];
        for (n, v) in x.iter_mut().enumerate() {
            let w = window_long(n);
            *v = w * crate::fmath::sin(core::f64::consts::PI * 2.0 * 100.5 * n as f64 / 2048.0) as f32;
        }
        let mut spec = [0.0f32; 1024];
        mdct.forward_long(&x, &mut spec, 65536.0);
        spec.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
    };
    let short = {
        let mut x = [0.0f32; 256];
        for (n, v) in x.iter_mut().enumerate() {
            let w = window_short(n);
            *v = w * crate::fmath::sin(core::f64::consts::PI * 2.0 * 12.5 * n as f64 / 256.0) as f32;
        }
        let mut spec = [0.0f32; 128];
        mdct.forward_short(&x, &mut spec, 65536.0);
        spec.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
    };
    (long, short)
}

/// `log2(x)` for positive normal `x` from the float's bits (error below 0.09), for the spectral
/// flatness, which needs only a rough value.
#[inline]
fn approx_log2(x: f32) -> f32 {
    x.to_bits() as f32 * (1.0 / (1 << 23) as f32) - 127.0
}

fn window_long(n: usize) -> f32 {
    let t = &crate::tables::generated::SINE_LONG;
    if n < 1024 {
        t.get(n).copied().unwrap_or(0.0)
    } else {
        t.get(2047 - n).copied().unwrap_or(0.0)
    }
}

fn window_short(n: usize) -> f32 {
    let t = &crate::tables::generated::SINE_SHORT;
    if n < 128 {
        t.get(n).copied().unwrap_or(0.0)
    } else {
        t.get(255 - n).copied().unwrap_or(0.0)
    }
}

/// Windows the block `[0, 2048)` of `buf` by the frame's sequence (sine windows throughout) and
/// transforms it. Spectral values are in the decoder's 16-bit scale (input `[-1, 1]` times
/// 32768, with the MDCT's factor 2).
fn transform(mdct: &mut Imdct, buf: &[f32; 3072], f: &mut ChannelFrame) {
    const SCALE: f32 = 65536.0;
    if f.seq == WindowSequence::EightShort {
        for w in 0..8 {
            let mut x = [0.0f32; 256];
            for (n, v) in x.iter_mut().enumerate() {
                *v = buf.get(448 + 128 * w + n).copied().unwrap_or(0.0) * window_short(n);
            }
            let mut spec = [0.0f32; 128];
            mdct.forward_short(&x, &mut spec, SCALE);
            if let Some(dst) = f.spec.get_mut(w * 128..w * 128 + 128) {
                dst.copy_from_slice(&spec);
            }
        }
        return;
    }
    let mut x = [0.0f32; 2048];
    for (n, v) in x.iter_mut().enumerate() {
        let w = match (f.seq, n) {
            (WindowSequence::LongStop, 0..448) => 0.0,
            (WindowSequence::LongStop, 448..576) => window_short(n - 448),
            (WindowSequence::LongStop, 576..1024) => 1.0,
            (WindowSequence::LongStart, 1024..1472) => 1.0,
            (WindowSequence::LongStart, 1472..1600) => window_short(n - 1472 + 128),
            (WindowSequence::LongStart, 1600..) => 0.0,
            _ => window_long(n),
        };
        *v = buf.get(n).copied().unwrap_or(0.0) * w;
    }
    mdct.forward_long(&x, &mut f.spec, SCALE);
}

impl ChannelFrame {
    /// The mid/side flag of band `i` (kept on the first channel of a pair).
    fn ms_used_mut(&mut self, i: usize) -> Option<&mut bool> {
        self.ms.get_mut(i)
    }
}
