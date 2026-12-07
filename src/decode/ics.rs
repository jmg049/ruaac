//! Individual channel stream: `ics_info`, section data, scalefactors, pulse data, TNS data and
//! spectral data (ISO/IEC 14496-3 4.4.2.7 and 4.6.2 to 4.6.4).
//!
//! Validation boundary: everything a stream can put out of range is checked here, once per ICS,
//! while parsing: `max_sfb` against the band count of the window type, section lengths against
//! `max_sfb`, codebook numbers, scalefactors against `0..=255`, escape lengths (so `|q| <= 8191`),
//! pulse positions against the frame, and TNS filter counts and orders. The dequantiser, TNS
//! filter and filterbank then run on the proven ranges.

use crate::bits::BitReader;
use crate::error::{DecodeError, Unsupported};
use crate::huffman::{SCALEFACTOR, SPECTRAL, VALUES_SHIFT};
use crate::tables::BandLayout;
use crate::tables::generated::POW43;
use crate::window::{WindowSequence, WindowShape};

/// Codebook numbers with a meaning beyond spectral data (Table 4.152).
pub(crate) const ZERO_HCB: u8 = 0;
pub(crate) const ESC_HCB: u8 = 11;
pub(crate) const NOISE_HCB: u8 = 13;
pub(crate) const INTENSITY_HCB2: u8 = 14;
pub(crate) const INTENSITY_HCB: u8 = 15;

/// Stride between window groups in the per-band arrays. A long window has one group of up to 51
/// bands; a short window has up to 8 groups of up to 15 bands, so `g * 16 + sfb < 128` always.
pub(crate) const GROUP_STRIDE: usize = 16;
/// Size of the per-band arrays.
pub(crate) const BANDS: usize = 8 * GROUP_STRIDE;

/// Largest TNS order of AAC-LC for long and short windows (Table 4.155 note, 4.6.9.1).
const TNS_MAX_ORDER_LONG: usize = 12;
const TNS_MAX_ORDER_SHORT: usize = 7;

/// `ics_info()`, with the band tables of its window type.
#[derive(Clone, Copy)]
pub(crate) struct IcsInfo {
    pub(crate) seq: WindowSequence,
    pub(crate) shape: WindowShape,
    /// Number of transmitted bands, proven `<= num_swb`.
    pub(crate) max_sfb: usize,
    pub(crate) num_groups: usize,
    /// Windows in each group; the first `num_groups` sum to 8 for short windows, 1 otherwise.
    pub(crate) group_len: [u8; 8],
    /// Band edges for this window type (`num_swb + 1` values).
    pub(crate) swb: &'static [u16],
    /// TNS_MAX_BANDS for this window type, `<= num_swb`.
    pub(crate) tns_max_bands: usize,
}

impl IcsInfo {
    /// A long-window info with no bands, the state before the first frame.
    pub(crate) fn empty(layout: &'static BandLayout) -> Self {
        Self {
            seq: WindowSequence::OnlyLong,
            shape: WindowShape::Sine,
            max_sfb: 0,
            num_groups: 1,
            group_len: [1, 0, 0, 0, 0, 0, 0, 0],
            swb: layout.long,
            tns_max_bands: usize::from(layout.tns_max_long),
        }
    }

    pub(crate) fn is_short(&self) -> bool {
        self.seq == WindowSequence::EightShort
    }

    /// Edges of band `sfb` as coefficient offsets within one window. `sfb < max_sfb` is the caller's
    /// proof obligation; it is then below `num_swb` and both edges exist.
    #[inline(always)]
    pub(crate) fn band(&self, sfb: usize) -> (usize, usize) {
        match (self.swb.get(sfb), self.swb.get(sfb + 1)) {
            (Some(&a), Some(&b)) => (usize::from(a), usize::from(b)),
            _ => (0, 0),
        }
    }

    /// Coefficient offset of band edge `x` (`x <= num_swb`; larger values give 0).
    #[inline]
    pub(crate) fn edge(&self, x: usize) -> usize {
        self.swb.get(x).map_or(0, |&e| usize::from(e))
    }

    /// Reads `ics_info()`.
    pub(crate) fn read(br: &mut BitReader<'_>, layout: &'static BandLayout) -> Result<Self, DecodeError> {
        br.skip(1); // ics_reserved_bit
        let seq = WindowSequence::from_bits(br.read(2));
        let shape = if br.bit() { WindowShape::Kbd } else { WindowShape::Sine };
        let mut info = Self::empty(layout);
        info.seq = seq;
        info.shape = shape;
        if seq == WindowSequence::EightShort {
            info.max_sfb = br.read(4) as usize;
            let grouping = br.read(7);
            info.num_groups = 1;
            info.group_len = [1, 0, 0, 0, 0, 0, 0, 0];
            for i in 0..7 {
                if grouping & (1 << (6 - i)) != 0 {
                    if let Some(g) = info.group_len.get_mut(info.num_groups - 1) {
                        *g += 1;
                    }
                } else {
                    if let Some(g) = info.group_len.get_mut(info.num_groups) {
                        *g = 1;
                    }
                    info.num_groups += 1;
                }
            }
            info.swb = layout.short;
            info.tns_max_bands = usize::from(layout.tns_max_short);
        } else {
            info.max_sfb = br.read(6) as usize;
            if br.bit() {
                return Err(Unsupported::Prediction.into());
            }
        }
        if info.max_sfb > info.swb.len() - 1 {
            return Err(DecodeError::Malformed(
                "max_sfb exceeds the number of scalefactor bands",
            ));
        }
        Ok(info)
    }
}

/// One TNS filter as transmitted.
#[derive(Clone, Copy, Default)]
pub(crate) struct TnsFilter {
    /// Length in bands.
    pub(crate) length: u8,
    /// Order, proven `<= 12` (long) or `<= 7` (short).
    pub(crate) order: u8,
    /// True for downward filtering.
    pub(crate) downward: bool,
    /// Reflection coefficients, already dequantised.
    pub(crate) coef: [f32; TNS_MAX_ORDER_LONG],
}

/// `tns_data()` for one channel: up to 3 filters for a long window, 1 per short window.
#[derive(Clone, Copy, Default)]
pub(crate) struct Tns {
    pub(crate) present: bool,
    pub(crate) n_filt: [u8; 8],
    pub(crate) filt: [[TnsFilter; 3]; 8],
}

/// `pulse_data()`.
#[derive(Clone, Copy, Default)]
struct Pulse {
    count: usize,
    /// Absolute coefficient positions, proven `< 1024`.
    pos: [usize; 4],
    amp: [i32; 4],
}

/// The decoded content of one individual channel stream.
pub(crate) struct Ics {
    pub(crate) info: IcsInfo,
    pub(crate) global_gain: i32,
    /// Codebook of each band, `g * GROUP_STRIDE + sfb`.
    pub(crate) band_type: [u8; BANDS],
    /// Scalefactor, intensity position or noise energy of each band.
    pub(crate) sf: [i32; BANDS],
    pub(crate) tns: Tns,
    /// Dequantised spectrum, window `w` at `w * 128`.
    pub(crate) coef: [f32; 1024],
}

impl Ics {
    pub(crate) fn new(layout: &'static BandLayout) -> Self {
        Self {
            info: IcsInfo::empty(layout),
            global_gain: 0,
            band_type: [0; BANDS],
            sf: [0; BANDS],
            tns: Tns::default(),
            coef: [0.0; 1024],
        }
    }

    /// Reads `individual_channel_stream()` and dequantises its spectrum into `coef`. With a common
    /// window, `common` is the `ics_info` read by the channel pair element.
    pub(crate) fn read(
        &mut self,
        br: &mut BitReader<'_>,
        layout: &'static BandLayout,
        common: Option<IcsInfo>,
    ) -> Result<(), DecodeError> {
        self.global_gain = br.read(8) as i32;
        self.info = match common {
            Some(info) => info,
            None => IcsInfo::read(br, layout)?,
        };
        self.read_section_data(br)?;
        self.read_scalefactors(br)?;
        let pulse = if br.bit() { Some(self.read_pulse(br)?) } else { None };
        self.tns.present = br.bit();
        if self.tns.present {
            self.read_tns(br)?;
        }
        if br.bit() {
            return Err(Unsupported::GainControl.into());
        }
        if br.overrun() {
            return Err(DecodeError::Truncated);
        }
        self.read_spectral(br, pulse.as_ref())
    }

    fn read_section_data(&mut self, br: &mut BitReader<'_>) -> Result<(), DecodeError> {
        let (bits, esc) = if self.info.is_short() { (3, 7) } else { (5, 31) };
        let max_sfb = self.info.max_sfb;
        for g in 0..self.info.num_groups {
            let row = g * GROUP_STRIDE;
            let mut k = 0;
            while k < max_sfb {
                let cb = br.read(4) as u8;
                if cb == 12 {
                    return Err(DecodeError::Malformed("reserved codebook 12"));
                }
                let mut len = 0;
                loop {
                    let incr = br.read(bits) as usize;
                    len += incr;
                    if k + len > max_sfb {
                        return Err(DecodeError::Malformed("section runs past max_sfb"));
                    }
                    if incr != esc {
                        break;
                    }
                }
                if len == 0 {
                    return Err(DecodeError::Malformed("empty section"));
                }
                if let Some(bands) = self.band_type.get_mut(row + k..row + k + len) {
                    bands.fill(cb);
                }
                k += len;
            }
            if let Some(bands) = self.band_type.get_mut(row + max_sfb..row + GROUP_STRIDE.max(max_sfb)) {
                bands.fill(ZERO_HCB);
            }
        }
        Ok(())
    }

    fn read_scalefactors(&mut self, br: &mut BitReader<'_>) -> Result<(), DecodeError> {
        let mut sf = self.global_gain;
        let mut is_pos = 0i32;
        let mut noise = self.global_gain - 90;
        let mut noise_first = true;
        for g in 0..self.info.num_groups {
            let row = g * GROUP_STRIDE;
            for sfb in 0..self.info.max_sfb {
                let i = row + sfb;
                let cb = self.band_type.get(i).copied().unwrap_or(ZERO_HCB);
                let value = match cb {
                    ZERO_HCB => 0,
                    INTENSITY_HCB | INTENSITY_HCB2 => {
                        is_pos += SCALEFACTOR.decode(br) as i32 - 60;
                        is_pos
                    },
                    NOISE_HCB => {
                        if noise_first {
                            noise_first = false;
                            noise += br.read(9) as i32 - 256;
                        } else {
                            noise += SCALEFACTOR.decode(br) as i32 - 60;
                        }
                        noise
                    },
                    _ => {
                        sf += SCALEFACTOR.decode(br) as i32 - 60;
                        if !(0..=255).contains(&sf) {
                            return Err(DecodeError::Malformed("scalefactor out of range"));
                        }
                        sf
                    },
                };
                if let Some(s) = self.sf.get_mut(i) {
                    *s = value;
                }
            }
        }
        Ok(())
    }

    fn read_pulse(&mut self, br: &mut BitReader<'_>) -> Result<Pulse, DecodeError> {
        if self.info.is_short() {
            return Err(DecodeError::Malformed("pulse data in a short window"));
        }
        let count = br.read(2) as usize + 1;
        let start_sfb = br.read(6) as usize;
        let mut k = match self.info.swb.get(start_sfb) {
            Some(&k) if start_sfb < self.info.swb.len() - 1 => usize::from(k),
            _ => return Err(DecodeError::Malformed("pulse_start_sfb out of range")),
        };
        let mut p = Pulse {
            count,
            ..Pulse::default()
        };
        for i in 0..count {
            k += br.read(5) as usize;
            if k >= 1024 {
                return Err(DecodeError::Malformed("pulse position out of range"));
            }
            if let (Some(pos), Some(amp)) = (p.pos.get_mut(i), p.amp.get_mut(i)) {
                *pos = k;
                *amp = br.read(4) as i32;
            }
        }
        Ok(p)
    }

    fn read_tns(&mut self, br: &mut BitReader<'_>) -> Result<(), DecodeError> {
        let short = self.info.is_short();
        let windows = if short { 8 } else { 1 };
        let (filt_bits, len_bits, order_bits, max_order) = if short {
            (1, 4, 3, TNS_MAX_ORDER_SHORT)
        } else {
            (2, 6, 5, TNS_MAX_ORDER_LONG)
        };
        for w in 0..windows {
            let n_filt = br.read(filt_bits) as u8;
            if let Some(n) = self.tns.n_filt.get_mut(w) {
                *n = n_filt;
            }
            if n_filt == 0 {
                continue;
            }
            let res4 = br.bit();
            let Some(filters) = self.tns.filt.get_mut(w) else {
                continue;
            };
            for f in filters.iter_mut().take(usize::from(n_filt)) {
                f.length = br.read(len_bits) as u8;
                let order = br.read(order_bits) as usize;
                if order > max_order {
                    return Err(DecodeError::Malformed("TNS order exceeds the AAC-LC maximum"));
                }
                f.order = order as u8;
                if order == 0 {
                    continue;
                }
                f.downward = br.bit();
                let compress = br.bit();
                let bits = 3 + u32::from(res4) - u32::from(compress);
                let table: &[f32] = if res4 {
                    &crate::tables::generated::TNS_COEF_RES4
                } else {
                    &crate::tables::generated::TNS_COEF_RES3
                };
                let bias = if res4 { 8 } else { 4 };
                for c in f.coef.iter_mut().take(order) {
                    let raw = br.read(bits) as i32;
                    // Sign-extend from `bits` bits.
                    let v = (raw << (32 - bits)) >> (32 - bits);
                    *c = table.get((v + bias) as usize).copied().unwrap_or(0.0);
                }
            }
        }
        Ok(())
    }

    /// Reads `spectral_data()` and dequantises it into `coef`: `sign(q) * |q|^(4/3) *
    /// 2^((sf - 100) / 4)` in spectral bands, zero elsewhere (noise and intensity bands are filled
    /// later). Pulses (long windows only) are added to the quantised values of the band they fall in.
    fn read_spectral(&mut self, br: &mut BitReader<'_>, pulse: Option<&Pulse>) -> Result<(), DecodeError> {
        let info = self.info;
        // Every coefficient is written below: decoded bands here, other bands as zeros, and the
        // range above `max_sfb` in each window after the loop.
        // Widest band: 96 coefficients (the last long band at 44.1 and 48 kHz).
        let mut q = [0i32; 128];
        let mut window = 0usize;
        for g in 0..info.num_groups {
            let glen = usize::from(info.group_len.get(g).copied().unwrap_or(0));
            let row = g * GROUP_STRIDE;
            for sfb in 0..info.max_sfb {
                let cb = self.band_type.get(row + sfb).copied().unwrap_or(ZERO_HCB);
                let (start, end) = info.band(sfb);
                if cb == ZERO_HCB || cb > ESC_HCB {
                    for w in window..window + glen {
                        if let Some(dst) = self.coef.get_mut(w * 128 + start..w * 128 + end) {
                            dst.fill(0.0);
                        }
                    }
                    continue;
                }
                let gain = pow2_quarter(self.sf.get(row + sfb).copied().unwrap_or(100) - 100);
                let Some(q) = q.get_mut(..end - start) else { continue };
                for w in window..window + glen {
                    let base = w * 128;
                    let Some(dst) = self.coef.get_mut(base + start..base + end) else {
                        continue;
                    };
                    let Some(p) = pulse else {
                        // Common case: decode and dequantise in one pass.
                        decode_band(br, cb, dst, |v| dequantise(v, gain))?;
                        continue;
                    };
                    decode_band(br, cb, q, |v| v)?;
                    for (&pos, &amp) in p.pos.iter().zip(&p.amp).take(p.count) {
                        if let Some(v) = pos.checked_sub(start).and_then(|i| q.get_mut(i)) {
                            *v += if *v > 0 { amp } else { -amp };
                            if v.unsigned_abs() > 8191 {
                                return Err(DecodeError::Malformed("pulse makes a quantised value exceed 8191"));
                            }
                        }
                    }
                    for (d, &v) in dst.iter_mut().zip(q.iter()) {
                        *d = dequantise(v, gain);
                    }
                }
            }
            window += glen;
        }
        let top = info.edge(info.max_sfb);
        if info.is_short() {
            for w in self.coef.chunks_exact_mut(128) {
                if let Some(dst) = w.get_mut(top..) {
                    dst.fill(0.0);
                }
            }
        } else if let Some(dst) = self.coef.get_mut(top..) {
            dst.fill(0.0);
        }
        if br.overrun() {
            return Err(DecodeError::Truncated);
        }
        Ok(())
    }
}

/// `2^(e / 4)` for any integer `e`, exact to f32 rounding (the exponent part is a power of two).
/// Exponents beyond the f32 range saturate to the smallest normal or largest finite power.
#[inline]
pub(crate) fn pow2_quarter(e: i32) -> f32 {
    const FRAC: [f32; 4] = [1.0, 1.189_207_1, core::f32::consts::SQRT_2, 1.681_792_8];
    let int = (e >> 2).clamp(-126, 127);
    let frac = match e & 3 {
        0 => FRAC[0],
        1 => FRAC[1],
        2 => FRAC[2],
        _ => FRAC[3],
    };
    f32::from_bits(((int + 127) as u32) << 23) * frac
}

/// Dequantises one value: `sign(q) * |q|^(4/3) * gain`. `|q| <= 8191` holds for every value
/// passed in: codebooks 1 to 10 give at most 12, escapes are capped at 8191 in [`read_escape`],
/// and pulses are checked where they are added.
#[inline(always)]
#[allow(unsafe_code)]
fn dequantise(q: i32, gain: f32) -> f32 {
    let a = q.unsigned_abs() as usize;
    debug_assert!(a < POW43.len());
    // SAFETY: `a <= 8191 < POW43.len()` by the bound stated above, which every producer of `q`
    // enforces at parse time.
    let mag = unsafe { *POW43.get_unchecked(a) } * gain;
    // The sign of `q` copied onto the magnitude without a branch (signs are unpredictable).
    f32::from_bits(mag.to_bits() ^ (q as u32 & 0x8000_0000))
}

/// Writes the four values of 4-tuple leaf `e` (books 1 to 4). For the unsigned books 3 and 4,
/// `bits` starts with the codeword and its sign bits follow it, one per nonzero magnitude.
#[inline(always)]
fn quad<T>(t: &mut [T], e: u32, bits: u64, unsigned: bool, out: &impl Fn(i32) -> T) {
    let mut s = bits << ((e >> 5) & 31);
    for (k, d) in t.iter_mut().enumerate() {
        let x = ((e >> (VALUES_SHIFT + 2 * k as u32)) & 3) as i32;
        *d = out(if unsigned {
            let nz = u32::from(x != 0);
            let neg = -(((s >> 63) as i32) & nz as i32);
            s <<= nz;
            (x ^ neg) - neg
        } else {
            x - 1
        });
    }
}

/// The two magnitudes of an unsigned pair leaf (books 7 to 11) with the signs that follow the
/// codeword in `bits`.
#[inline(always)]
fn pair_unsigned(e: u32, bits: u64) -> (i32, i32) {
    let y = ((e >> VALUES_SHIFT) & 31) as i32;
    let z = ((e >> (VALUES_SHIFT + 5)) & 31) as i32;
    let mut s = bits << ((e >> 5) & 31);
    let ny = u32::from(y != 0);
    let negy = -(((s >> 63) as i32) & ny as i32);
    s <<= ny;
    let negz = -(((s >> 63) as i32) & i32::from(z != 0));
    ((y ^ negy) - negy, (z ^ negz) - negz)
}

/// The next bits of the stream in a register, MSB first, refilled from a load issued before the
/// codewords that use the current bits are decoded, so the load is off the dependency chain.
///
/// Every bit of `cache` is either the stream's bit at that position or zero; the first `count` are
/// the stream's, and they end at bit position `end`.
struct BitCache {
    cache: u64,
    count: u32,
    end: usize,
}

impl BitCache {
    #[inline(always)]
    fn new(br: &BitReader<'_>, pos: usize) -> Self {
        Self {
            cache: br.word_at(pos),
            count: 57,
            end: pos + 57,
        }
    }

    /// Bit position of the first cached bit.
    #[inline(always)]
    fn pos(&self) -> usize {
        self.end - self.count as usize
    }

    /// The word that [`merge`](Self::merge) appends; load it before consuming.
    #[inline(always)]
    fn next(&self, br: &BitReader<'_>) -> u64 {
        br.word_at(self.end)
    }

    /// Drops `n` bits, `1 <= n <= count`.
    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.cache <<= n;
        self.count -= n;
    }

    /// Appends `w`, the word loaded by [`next`](Self::next) (at least 57 valid bits) before the
    /// last consumption. `count < 64` because every codeword consumes at least one bit; afterwards
    /// `count >= 57`.
    #[inline(always)]
    fn merge(&mut self, w: u64) {
        self.cache |= w >> self.count;
        let add = core::cmp::min(64 - self.count, 57);
        self.count += add;
        self.end += add as usize;
    }
}

/// Decodes the quantised values of one band of one window with spectral codebook `cb` (1..=11).
/// `dst.len()` is a multiple of 4 (every band width is), so the 4- and 2-tuples tile it.
///
/// Every leaf describes its whole codeword (length, sign bits, values), so a codeword costs one
/// table lookup and its sign bits come from the same cached word. Books 1 to 10 decode two
/// codewords (at most 20 bits each with their signs) per refill of the [`BitCache`]; book 11
/// decodes one at a time because of its escapes.
#[inline]
fn decode_band<T: Copy>(
    br: &mut BitReader<'_>,
    cb: u8,
    dst: &mut [T],
    out: impl Fn(i32) -> T,
) -> Result<(), DecodeError> {
    let Some(book) = SPECTRAL.get(usize::from(cb) - 1) else {
        return Ok(());
    };
    let mut c = BitCache::new(br, br.pos());
    match cb {
        1..=4 => {
            let unsigned = cb > 2;
            let mut eights = dst.chunks_exact_mut(8);
            for t in &mut eights {
                let next = c.next(br);
                let w1 = c.cache;
                let e1 = book.lookup(w1);
                c.consume(e1 & 31);
                let w2 = c.cache;
                let e2 = book.lookup(w2);
                c.consume(e2 & 31);
                c.merge(next);
                let (a, b) = t.split_at_mut(4);
                quad(a, e1, w1, unsigned, &out);
                quad(b, e2, w2, unsigned, &out);
            }
            for t in eights.into_remainder().chunks_exact_mut(4) {
                let next = c.next(br);
                let w = c.cache;
                let e = book.lookup(w);
                c.consume(e & 31);
                c.merge(next);
                quad(t, e, w, unsigned, &out);
            }
        },
        5..=10 => {
            let signed = cb < 7;
            let pair = |t: &mut [T], e: u32, w: u64| {
                let (y, z) = if signed {
                    (
                        ((e >> VALUES_SHIFT) & 15) as i32 - 4,
                        ((e >> (VALUES_SHIFT + 4)) & 15) as i32 - 4,
                    )
                } else {
                    pair_unsigned(e, w)
                };
                if let [a, b] = t {
                    *a = out(y);
                    *b = out(z);
                }
            };
            for t in dst.chunks_exact_mut(4) {
                let next = c.next(br);
                let w1 = c.cache;
                let e1 = book.lookup(w1);
                c.consume(e1 & 31);
                let w2 = c.cache;
                let e2 = book.lookup(w2);
                c.consume(e2 & 31);
                c.merge(next);
                let (a, b) = t.split_at_mut(2);
                pair(a, e1, w1);
                pair(b, e2, w2);
            }
        },
        _ => {
            for t in dst.chunks_exact_mut(2) {
                let next = c.next(br);
                let w = c.cache;
                let e = book.lookup(w);
                c.consume(e & 31);
                c.merge(next);
                let (mut y, mut z) = pair_unsigned(e, w);
                if y.abs() == 16 || z.abs() == 16 {
                    br.set_pos(c.pos());
                    if y.abs() == 16 {
                        y = y.signum() * read_escape(br)?;
                    }
                    if z.abs() == 16 {
                        z = z.signum() * read_escape(br)?;
                    }
                    c = BitCache::new(br, br.pos());
                }
                if let [a, b] = t {
                    *a = out(y);
                    *b = out(z);
                }
            }
        },
    }
    br.set_pos(c.pos());
    Ok(())
}

/// Reads an escape sequence (4.6.3.3): `N` one bits, a zero, then an `N + 4`-bit word. The value
/// is `2^(N+4) + word`; `N <= 8` keeps it at most 8191, as the standard requires.
#[inline]
fn read_escape(br: &mut BitReader<'_>) -> Result<i32, DecodeError> {
    let ones = (br.peek(9) << 23).leading_ones();
    if ones > 8 {
        return Err(DecodeError::Malformed("escape sequence longer than 13 bits"));
    }
    br.skip(ones as usize + 1);
    let n = ones + 4;
    Ok((1 << n) + br.read(n) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2_quarter_matches_powf() {
        for e in -400..400 {
            let want = 2f64.powf(e as f64 / 4.0);
            let got = pow2_quarter(e) as f64;
            if (-500.0..500.0).contains(&(e as f64)) && want > f32::MIN_POSITIVE as f64 && want < f32::MAX as f64 {
                assert!((got / want - 1.0).abs() < 1e-7, "e = {e}");
            }
        }
    }

    #[test]
    fn escape_values() {
        // N = 0: 0 then 4 bits 1010 -> 16 + 10 = 26
        let buf = [0b0101_0000u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 2).unwrap();
        assert_eq!(read_escape(&mut br).unwrap(), 26);
        // N = 8: eight ones, zero, 12 bits all ones -> 4096 + 4095
        let buf = [0xFFu8, 0x7F, 0xF8, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 3).unwrap();
        assert_eq!(read_escape(&mut br).unwrap(), 8191);
        // N = 9 is too long.
        let buf = [0xFFu8, 0xBF, 0xF8, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 3).unwrap();
        assert!(read_escape(&mut br).is_err());
    }
}
