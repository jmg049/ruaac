//! Individual channel stream: `ics_info`, section data, scalefactors, pulse data, TNS data and
//! spectral data (ISO/IEC 14496-3 4.4.2.7 and 4.6.2 to 4.6.4).
//!
//! Validation boundary: everything a stream can put out of range is checked here, once per ICS,
//! while parsing: `max_sfb` against the band count of the window type, section lengths against
//! `max_sfb`, codebook numbers, scalefactors against `0..=255`, escape lengths (so `|q| <= 8191`),
//! pulse positions against the frame, and TNS filter counts and orders. The dequantiser, TNS
//! filter and filterbank then run on the proven ranges.

use super::spectral::{decode_band, decode_band_f32, dequantise};
use crate::bits::BitReader;
use crate::error::{DecodeError, Unsupported};
use crate::huffman::SCALEFACTOR;
use crate::tables::BandLayout;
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
    /// Sections of the first window group as `(codebook, first band, end band)`; `num_sections`
    /// of them are valid and they tile `0..max_sfb`.
    sections: [(u8, u8, u8); 64],
    num_sections: usize,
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
            sections: [(0, 0, 0); 64],
            num_sections: 0,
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
        self.num_sections = 0;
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
                if g == 0 {
                    // At most `max_sfb <= 51` sections, each at least one band long.
                    if let Some(sec) = self.sections.get_mut(self.num_sections) {
                        *sec = (cb, k as u8, (k + len) as u8);
                        self.num_sections += 1;
                    }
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

    /// [`read_spectral`](Self::read_spectral) for a long window without pulses, the common case.
    /// The coefficients of a section (consecutive bands with one codebook) are contiguous, so a
    /// section decodes in one call, unscaled, and each band is then scaled by its gain.
    fn read_spectral_long(&mut self, br: &mut BitReader<'_>) -> Result<(), DecodeError> {
        let info = self.info;
        let sections = self.sections.get(..self.num_sections).unwrap_or(&[]);
        for &(cb, first, end) in sections {
            let (start, stop) = (info.edge(usize::from(first)), info.edge(usize::from(end)));
            let Some(dst) = self.coef.get_mut(start..stop) else {
                break;
            };
            if cb == ZERO_HCB || cb > ESC_HCB {
                dst.fill(0.0);
            } else {
                decode_band_f32(br, cb, dst, 1.0)?;
            }
        }
        // Scale every band, whatever its codebook: bands without spectral data hold zeros here,
        // and every gain is finite.
        for (b, &sf) in self.sf.iter().enumerate().take(info.max_sfb) {
            let gain = pow2_quarter(sf - 100);
            let (a, z) = info.band(b);
            if let Some(band) = self.coef.get_mut(a..z) {
                for v in band {
                    *v *= gain;
                }
            }
        }
        if let Some(dst) = self.coef.get_mut(info.edge(info.max_sfb)..) {
            dst.fill(0.0);
        }
        if br.overrun() {
            return Err(DecodeError::Truncated);
        }
        Ok(())
    }

    /// Reads `spectral_data()` and dequantises it into `coef`: `sign(q) * |q|^(4/3) *
    /// 2^((sf - 100) / 4)` in spectral bands, zero elsewhere (noise and intensity bands are filled
    /// later). Pulses (long windows only) are added to the quantised values of the band they fall in.
    fn read_spectral(&mut self, br: &mut BitReader<'_>, pulse: Option<&Pulse>) -> Result<(), DecodeError> {
        let info = self.info;
        if pulse.is_none() && !info.is_short() {
            return self.read_spectral_long(br);
        }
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
                        decode_band_f32(br, cb, dst, gain)?;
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
}
