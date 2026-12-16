//! Spectral band replication and parametric stereo (ISO/IEC 14496-3 4.6.18 and 8.6.4): the tools
//! that make HE-AAC of an AAC-LC core at half the rate.
//!
//! Each channel element has an [`Element`]. While an access unit is parsed, the element reads the
//! payload of the fill element that follows its channels ([`Element::read`]); then it turns the
//! core's samples into the output ([`Element::run`]): a 32-band analysis, the high band copied up
//! from the low one and scaled to the coded envelopes ([`high`]), a second channel made from the
//! first ([`stereo`]), and a 64-band synthesis ([`qmf`]).
//!
//! The payload is checked while it is read. One that is malformed gives a frame without a high
//! band, not an error: the core's samples are still good.

/// Defines `$name`, which runs `$imp`, compiled for AVX2 and FMA where the CPU has them.
macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident, $avx:ident, $imp:ident, ($($arg:ident: $ty:ty),*)) => {
        $(#[$doc])*
        pub(super) fn $name($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                /// The same code with AVX2 and FMA enabled.
                #[target_feature(enable = "avx2,fma")]
                #[allow(unsafe_code)]
                unsafe fn $avx($($arg: $ty),*) {
                    $imp($($arg),*);
                }
                if crate::cpu::has_avx2_fma() {
                    // SAFETY: `has_avx2_fma` checked that the CPU and the OS support AVX2 and FMA,
                    // the only requirement of the function.
                    #[allow(unsafe_code)]
                    unsafe {
                        $avx($($arg),*);
                    }
                    return;
                }
            }
            $imp($($arg),*);
        }
    };
}

/// Rows of eight to columns.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // fixed sizes
fn transpose(x: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    // Three rounds of interleaving the first half of the rows with the second.
    let mut a = *x;
    for _ in 0..3 {
        let mut b = [[0.0f32; 8]; 8];
        for r in 0..4 {
            let (p, q) = (a[r], a[r + 4]);
            b[2 * r] = [p[0], q[0], p[1], q[1], p[2], q[2], p[3], q[3]];
            b[2 * r + 1] = [p[4], q[4], p[5], q[5], p[6], q[6], p[7], q[7]];
        }
        a = b;
    }
    a
}

/// `a * b`, value by value.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // fixed sizes
fn times(a: &[f32; 8], b: &[f32; 8]) -> [f32; 8] {
    let mut v = [0.0; 8];
    for l in 0..8 {
        v[l] = a[l] * b[l];
    }
    v
}

/// The eight values of `x` from `at` on.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // callers stay eight below the end
fn eight(x: &[f32], at: usize) -> [f32; 8] {
    let mut v = [0.0; 8];
    v.copy_from_slice(&x[at..at + 8]);
    v
}

mod bands;
mod high;
mod huffman;
mod math;
mod qmf;
mod stereo;
mod syntax;

use alloc::boxed::Box;
use alloc::vec::Vec;

use self::bands::{Header, Tables};
use self::high::{Channel, Frame};
use self::qmf::Bands;
use self::stereo::Stereo;
use self::syntax::{ChannelData, Read, read_pair, read_single};
use crate::bits::BitReader;
use crate::config::{AudioSpecificConfig, ElementKind, FRAME_LENGTH, Layout, SbrSignal};

/// `bs_extension_id` of parametric stereo.
const EXTENSION_PS: u32 = 2;

/// Access units to decode before the target after a seek, when SBR is applied. The envelopes are
/// coded as differences to the access unit before until one that stands alone, and encoders write
/// such a one at least this often.
pub(super) const SEEK_PREROLL: usize = 32;

/// SBR of every channel element.
pub(super) struct Sbr {
    /// Each element's kind and first core channel.
    elements: Vec<(ElementKind, usize, Element)>,
    /// The core's samples, planar.
    core: Vec<f32>,
    scratch: Box<Scratch>,
    /// Output samples per channel in an access unit.
    length: usize,
    /// Two channels come out of a single one.
    stereo: bool,
    rate: u32,
}

impl Sbr {
    pub(super) fn new(config: &AudioSpecificConfig) -> Option<Self> {
        let SbrSignal::Present { .. } = config.sbr else {
            return None;
        };
        let mut me = Self {
            elements: Vec::new(),
            core: Vec::new(),
            scratch: Box::new(Scratch::new()),
            length: config.frame_length(),
            stereo: false,
            rate: config.sample_rate,
        };
        if let Some(layout) = &config.layout {
            me.adopt(layout);
        }
        me.stereo = config.parametric_stereo();
        Some(me)
    }

    pub(super) fn adopt(&mut self, layout: &Layout) {
        self.elements = layout
            .slots
            .iter()
            .map(|s| (s.kind, s.channel, Element::new(self.rate)))
            .collect();
    }

    fn element(&mut self, channel: usize) -> Option<&mut Element> {
        self.elements
            .iter_mut()
            .find(|(_, first, _)| *first == channel)
            .map(|(_, _, e)| e)
    }

    /// Whether two channels come out of a single one.
    pub(super) fn is_stereo(&self) -> bool {
        self.stereo
    }

    /// Clears the signal, after a seek.
    pub(super) fn reset(&mut self) {
        for (_, _, element) in &mut self.elements {
            element.reset();
        }
    }

    /// Starts an access unit. Returns the buffer for the samples of `channels` core channels, which
    /// [`end`](Self::end) takes back.
    pub(super) fn begin(&mut self, channels: usize) -> Vec<f32> {
        for (_, _, element) in &mut self.elements {
            element.begin();
        }
        let mut core = core::mem::take(&mut self.core);
        core.resize(channels * FRAME_LENGTH, 0.0);
        core
    }

    /// Takes the core's samples.
    pub(super) fn end(&mut self, core: Vec<f32>) {
        self.core = core;
    }

    /// Reads the payload of a fill element that follows the element of core channel `channel`; see
    /// [`Element::read`].
    pub(super) fn read(&mut self, br: &mut BitReader<'_>, channel: usize, crc: bool, pair: bool, end: usize) {
        if let Some(element) = self.element(channel) {
            element.read(br, crc, pair, end);
        }
    }

    /// Whether the stream has sent SBR data, an SBR header, and parametric stereo, so far.
    pub(super) fn found(&self) -> (bool, bool, bool) {
        let any = |f: fn(&Element) -> bool| self.elements.iter().any(|(_, _, e)| f(e));
        (
            any(Element::has_data),
            any(Element::has_header),
            any(Element::has_stereo),
        )
    }

    /// Makes the output of every channel from the core's samples.
    pub(super) fn run(&mut self, out: &mut [f32]) {
        let Self {
            elements,
            core,
            scratch,
            length,
            stereo,
            ..
        } = self;
        for (kind, first, element) in elements {
            let mut outputs = out.chunks_exact_mut(*length).skip(*first);
            let mut inputs = core
                .chunks_exact_mut(FRAME_LENGTH)
                .skip(*first)
                .filter_map(|c| <&mut [f32; FRAME_LENGTH]>::try_from(c).ok());
            if *kind == ElementKind::Cpe {
                for c in 0..2 {
                    if let (Some(input), Some(output)) = (inputs.next(), outputs.next()) {
                        element.run_channel(c, input, output, scratch);
                    }
                }
                element.finish();
            } else if let (Some(input), Some(output)) = (inputs.next(), outputs.next()) {
                let second = if *stereo { outputs.next() } else { None };
                element.run_single(input, output, second, scratch);
            }
        }
    }
}

/// SBR state of one channel element.
pub(super) struct Element {
    /// The core's rate doubled.
    rate: u32,
    header: Option<Header>,
    tables: Option<Box<Tables>>,
    /// The tables changed since the last frame with a high band.
    reset: bool,
    /// This access unit's payload can be applied.
    ready: bool,
    /// The stream has sent a payload.
    seen: bool,
    data: [Box<ChannelData>; 2],
    channels: [Box<Channel>; 2],
    stereo: Box<Stereo>,
}

/// Buffers shared by the elements.
pub(super) struct Scratch {
    work: high::Work,
    stereo: stereo::Work,
    spectrum: [Bands<64>; 2],
}

impl Scratch {
    pub(super) const fn new() -> Self {
        Self {
            work: high::Work::new(),
            stereo: stereo::Work::new(),
            spectrum: [const { Bands::new() }; 2],
        }
    }
}

impl Element {
    /// The element of a core at `rate` Hz.
    pub(super) fn new(rate: u32) -> Self {
        Self {
            rate: rate.saturating_mul(2),
            header: None,
            tables: None,
            reset: false,
            ready: false,
            seen: false,
            data: [Box::new(ChannelData::new()), Box::new(ChannelData::new())],
            channels: [Box::new(Channel::new()), Box::new(Channel::new())],
            stereo: Box::new(Stereo::new()),
        }
    }

    /// Clears the signal, after a seek, and keeps the headers.
    pub(super) fn reset(&mut self) {
        for d in &mut self.data {
            d.reset();
        }
        for c in &mut self.channels {
            **c = Channel::new();
        }
        self.stereo.reset();
        self.ready = false;
    }

    /// Whether the stream has sent a parametric stereo header.
    pub(super) fn has_stereo(&self) -> bool {
        self.stereo.started
    }

    /// Whether the stream has sent SBR data, with a header or without.
    pub(super) fn has_data(&self) -> bool {
        self.seen
    }

    /// Whether the stream has sent a valid SBR header.
    pub(super) fn has_header(&self) -> bool {
        self.tables.is_some()
    }

    /// Reads `sbr_extension_data()` after its extension type, for one channel or a `pair`, up to
    /// bit `end` of the access unit.
    pub(super) fn read(&mut self, br: &mut BitReader<'_>, crc: bool, pair: bool, end: usize) {
        self.ready = false;
        self.seen = true;
        if crc {
            br.skip(10);
        }
        if br.bit() {
            let header = Header::read(br);
            if self.header.is_none_or(|h| !h.same_bands(&header)) || self.tables.is_none() {
                self.tables = Tables::new(&header, self.rate).map(Box::new);
                self.reset = true;
            } else if let Some(t) = &mut self.tables {
                t.limit(header.limiter_bands);
            }
            self.header = Some(header);
        }
        let (Some(header), Some(tables)) = (&self.header, &self.tables) else {
            return;
        };
        let [a, b] = &mut self.data;
        let read = if pair {
            read_pair(br, header, tables, a, b)
        } else {
            read_single(br, header, tables, a)
        };
        let Some(read) = read.filter(|_| br.pos() <= end) else {
            // The differences of the next frames have lost what they refer to.
            a.unanchored = true;
            b.unanchored = true;
            return;
        };
        self.ready = matches!(read, Read::Ready);
        // Extended data.
        if br.bit() {
            let mut bytes = br.read(4) as usize;
            if bytes == 15 {
                bytes += br.read(8) as usize;
            }
            let stop = br.pos() + 8 * bytes;
            while br.pos() + 7 < stop && stop <= end {
                if br.read(2) != EXTENSION_PS || pair {
                    break;
                }
                if self.stereo.read(br).is_none() || br.pos() > stop {
                    break;
                }
            }
        }
    }

    /// Makes the output of one channel, or of two from parametric stereo, from the core's samples.
    /// `out` and `second` hold 2048 samples, or 1024 to keep the core's rate.
    pub(super) fn run_single(
        &mut self,
        core: &mut [f32; 1024],
        out: &mut [f32],
        second: Option<&mut [f32]>,
        scratch: &mut Scratch,
    ) {
        self.spectrum(0, core, scratch);
        let Scratch {
            spectrum, stereo: work, ..
        } = scratch;
        let [left, right] = spectrum;
        let [a, b] = &mut self.channels;
        match second {
            Some(second) if self.stereo.started => {
                stereo::run(&mut self.stereo, left, right, work);
                synthesise(a, left, out);
                synthesise(b, right, second);
            },
            // Both channels are the mono signal until the stereo parameters start. The second
            // synthesis runs too, so that it can take over.
            Some(second) => {
                synthesise(a, left, out);
                synthesise(b, left, second);
            },
            None => synthesise(a, left, out),
        }
        self.finish();
    }

    /// Makes one channel (0 or 1) of a pair. Call [`finish`](Self::finish) after the second.
    pub(super) fn run_channel(&mut self, c: usize, core: &mut [f32; 1024], out: &mut [f32], scratch: &mut Scratch) {
        self.spectrum(c, core, scratch);
        let [left, _] = &scratch.spectrum;
        if let Some(channel) = self.channels.get_mut(c) {
            synthesise(channel, left, out);
        }
    }

    /// Starts an access unit.
    pub(super) fn begin(&mut self) {
        self.ready = false;
    }

    /// Ends the access unit.
    pub(super) fn finish(&mut self) {
        if self.ready {
            self.reset = false;
        }
        self.ready = false;
    }

    /// The full spectrum of channel `c` into the first spectrum buffer.
    fn spectrum(&mut self, c: usize, core: &mut [f32; 1024], scratch: &mut Scratch) {
        let (Some(channel), Some(data)) = (self.channels.get_mut(c), self.data.get(c)) else {
            return;
        };
        let frame = match (&self.header, &self.tables) {
            (Some(header), Some(tables)) if self.ready => Some(Frame {
                header,
                tables,
                data,
                reset: self.reset,
            }),
            _ => None,
        };
        let [left, _] = &mut scratch.spectrum;
        high::run(channel, core, frame.as_ref(), &mut scratch.work, left);
    }
}

/// Synthesises one channel at the rate that `out`'s length asks for.
fn synthesise(channel: &mut Channel, spectrum: &Bands<64>, out: &mut [f32]) {
    if let Ok(out) = <&mut [f32; 2048]>::try_from(&mut *out) {
        qmf::synthesis(&mut channel.synthesis, spectrum, out);
    } else if let Ok(out) = <&mut [f32; 1024]>::try_from(out) {
        qmf::synthesis32(&mut channel.synthesis, spectrum, out);
    }
}
