//! The SBR header and the frequency band tables it selects (ISO/IEC 14496-3 4.6.18.3).

// Loops run over fixed-size arrays; every table is filled only after its length is checked.
#![allow(clippy::indexing_slicing)]

use super::math::{exp2, log2, round};
use crate::bits::BitReader;

/// Most bands of an envelope (Table 4.A, 4.6.18.3.6).
pub(super) const MAX_BANDS: usize = 48;
/// Most noise floor bands.
pub(super) const MAX_NOISE: usize = 5;
/// Most patches.
const MAX_PATCHES: usize = 5;

/// The fields of `sbr_header()` that choose the band tables: a change resets the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spectrum {
    start: u8,
    stop: u8,
    xover: u8,
    scale: u8,
    alter: bool,
    noise: u8,
}

/// `sbr_header()` (Table 4.63).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Header {
    /// Envelope steps of 3 dB, not 1.5 dB.
    pub(super) amp_res: bool,
    spectrum: Spectrum,
    pub(super) limiter_bands: u8,
    pub(super) limiter_gains: u8,
    pub(super) interpol_freq: bool,
    /// Gains are smoothed over time (`bs_smoothing_mode` is 0).
    pub(super) smooth: bool,
}

impl Header {
    pub(super) fn read(br: &mut BitReader<'_>) -> Self {
        let amp_res = br.bit();
        let start = br.read(4) as u8;
        let stop = br.read(4) as u8;
        let xover = br.read(3) as u8;
        br.skip(2);
        let (extra1, extra2) = (br.bit(), br.bit());
        let (scale, alter, noise) = if extra1 {
            (br.read(2) as u8, br.bit(), br.read(2) as u8)
        } else {
            (2, true, 2)
        };
        let (limiter_bands, limiter_gains, interpol_freq, no_smoothing) = if extra2 {
            (br.read(2) as u8, br.read(2) as u8, br.bit(), br.bit())
        } else {
            (2, 2, true, true)
        };
        Self {
            amp_res,
            spectrum: Spectrum {
                start,
                stop,
                xover,
                scale,
                alter,
                noise,
            },
            limiter_bands,
            limiter_gains,
            interpol_freq,
            smooth: !no_smoothing,
        }
    }

    /// Whether `other` selects the same band tables (apart from the limiter's).
    pub(super) fn same_bands(&self, other: &Self) -> bool {
        self.spectrum == other.spectrum
    }
}

/// A patch: `count` bands copied up from `start`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Patch {
    pub(super) start: usize,
    pub(super) count: usize,
}

/// The band tables, as band edges in QMF bands.
#[derive(Clone, Debug)]
pub(super) struct Tables {
    /// First band of the master table, the end of the bands a patch may copy from.
    pub(super) k0: usize,
    /// First band SBR fills.
    pub(super) kx: usize,
    /// Number of bands SBR fills.
    pub(super) m: usize,
    /// Edges of the low and high resolution envelope bands.
    edges: [[u8; MAX_BANDS + 1]; 2],
    /// Number of low and high resolution bands.
    pub(super) n: [usize; 2],
    noise: [u8; MAX_NOISE + 1],
    pub(super) n_noise: usize,
    limiter: [u8; MAX_BANDS / 2 + MAX_PATCHES + 2],
    n_limiter: usize,
    patches: [Patch; MAX_PATCHES + 1],
    n_patches: usize,
}

impl Tables {
    /// The edges of the envelope bands at low (`false`) or high resolution.
    #[inline]
    pub(super) fn envelope(&self, high: bool) -> &[u8] {
        let r = usize::from(high);
        &self.edges[r][..=self.n[r]]
    }

    #[inline]
    pub(super) fn noise(&self) -> &[u8] {
        &self.noise[..=self.n_noise]
    }

    #[inline]
    pub(super) fn limiter(&self) -> &[u8] {
        &self.limiter[..=self.n_limiter]
    }

    #[inline]
    pub(super) fn patches(&self) -> &[Patch] {
        &self.patches[..self.n_patches]
    }

    /// The tables `header` selects at `rate` Hz (twice the core's rate), or `None` if it breaks a
    /// rule of 4.6.18.3.6.
    pub(super) fn new(header: &Header, rate: u32) -> Option<Self> {
        let h = &header.spectrum;
        let (k0, k2) = limits(h, rate)?;
        let mut master = [0u8; MAX_BANDS + 1];
        let n_master = if h.scale == 0 {
            master_linear(h, k0, k2, &mut master)?
        } else {
            master_log(h, k0, k2, &mut master)?
        };

        let xover = usize::from(h.xover);
        let n_high = n_master.checked_sub(xover).filter(|&n| n > 0)?;
        let n_low = n_high.div_ceil(2);
        let mut edges = [[0u8; MAX_BANDS + 1]; 2];
        edges[1][..=n_high].copy_from_slice(&master[xover..=n_master]);
        let odd = n_high & 1;
        edges[0][0] = edges[1][0];
        for k in 1..=n_low {
            edges[0][k] = edges[1][2 * k - odd];
        }
        let kx = usize::from(edges[1][0]);
        let end = usize::from(edges[1][n_high]);
        if kx > 32 || end > 64 || end <= kx {
            return None;
        }
        let m = end - kx;

        let n_noise = if h.noise == 0 {
            1
        } else {
            round(f64::from(h.noise) * log2(k2 as f64 / kx as f64)).max(1) as usize
        };
        if n_noise > MAX_NOISE || n_noise > n_low {
            return None;
        }
        let mut noise = [0u8; MAX_NOISE + 1];
        noise[0] = edges[0][0];
        let mut at = 0;
        for (k, edge) in noise[1..=n_noise].iter_mut().enumerate() {
            at += (n_low - at) / (n_noise - k);
            *edge = edges[0][at];
        }

        let mut tables = Self {
            k0,
            kx,
            m,
            edges,
            n: [n_low, n_high],
            noise,
            n_noise,
            limiter: [0; MAX_BANDS / 2 + MAX_PATCHES + 2],
            n_limiter: 0,
            patches: [Patch::default(); MAX_PATCHES + 1],
            n_patches: 0,
        };
        tables.patch(&master[..=n_master], rate)?;
        tables.limit(header.limiter_bands);
        Some(tables)
    }

    /// The patches (4.6.18.6.3).
    fn patch(&mut self, master: &[u8], rate: u32) -> Option<()> {
        let end = self.kx + self.m;
        let last = master.len() - 1;
        let goal = (((1000 << 11) + rate / 2) / rate) as usize;
        let mut k = if goal < end {
            master.iter().position(|&f| usize::from(f) >= goal)?
        } else {
            last
        };
        let (mut msb, mut usb) = (self.k0, self.kx);
        let mut count;
        let mut turns = 0;
        loop {
            // Tables that make no progress are not valid.
            turns += 1;
            if turns > 4 * MAX_PATCHES {
                return None;
            }
            let mut sb;
            let mut odd;
            let mut i = k;
            loop {
                sb = usize::from(master[i]);
                odd = (sb + self.k0) & 1;
                if sb + odd < self.k0 + msb {
                    break;
                }
                i = i.checked_sub(1)?;
            }
            if self.n_patches > MAX_PATCHES {
                return None;
            }
            count = sb.saturating_sub(usb);
            if count > 0 {
                self.patches[self.n_patches] = Patch {
                    start: self.k0.checked_sub(odd + count)?,
                    count,
                };
                self.n_patches += 1;
                usb = sb;
                msb = sb;
            } else {
                msb = self.kx;
            }
            if usize::from(master[k]) < sb + 3 {
                k = last;
            }
            if sb == end {
                break;
            }
        }
        if self.n_patches > 1 && self.patches[self.n_patches - 1].count < 3 {
            self.n_patches -= 1;
        }
        (self.n_patches > 0 && self.n_patches <= MAX_PATCHES).then_some(())
    }

    /// The limiter bands (4.6.18.3.2.3), for `bs_limiter_bands`.
    pub(super) fn limit(&mut self, bands: u8) {
        let low = &self.edges[0][..=self.n[0]];
        if bands == 0 {
            self.limiter[0] = low[0];
            self.limiter[1] = low[self.n[0]];
            self.n_limiter = 1;
            return;
        }
        // 2^(0.49 / bands per octave), for 1.2, 2 and 3 of them.
        let ratio = [1.327_151_7f32, 1.185_092_8, 1.119_871_6][usize::from(bands - 1).min(2)];
        // Patch borders, and the low resolution edges merged with the inner ones.
        let mut borders = [0u8; MAX_PATCHES + 1];
        borders[0] = self.kx as u8;
        for k in 0..self.n_patches {
            borders[k + 1] = borders[k] + self.patches[k].count as u8;
        }
        let borders = &borders[..=self.n_patches];
        // The patches may stop short of the last edge, which stays too.
        let end = low[self.n[0]];
        let fixed = |edge: u8| edge == end || borders.contains(&edge);
        let mut all = [0u8; MAX_BANDS / 2 + MAX_PATCHES + 2];
        let mut len = low.len();
        all[..len].copy_from_slice(low);
        for &b in &borders[1..self.n_patches] {
            all[len] = b;
            len += 1;
        }
        all[..len].sort_unstable();
        // Edges closer than the ratio merge, but a patch border stays.
        let mut out = 0;
        self.limiter[0] = all[0];
        for &edge in &all[1..len] {
            let last = self.limiter[out];
            if f32::from(edge) >= f32::from(last) * ratio {
                out += 1;
                self.limiter[out] = edge;
            } else if edge == last || !fixed(edge) {
                // dropped
            } else if !fixed(last) {
                self.limiter[out] = edge;
            } else {
                out += 1;
                self.limiter[out] = edge;
            }
        }
        self.n_limiter = out;
    }
}

/// The first band `k0` and end `k2` of the master table (4.6.18.3.2.1).
fn limits(h: &Spectrum, rate: u32) -> Option<(usize, usize)> {
    const OFFSETS: [[i8; 16]; 6] = [
        [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
        [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
        [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
        [-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
        [-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20],
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24],
    ];
    // The rows are for 16, 22.05, 24, 32, 44.1 to 64 and 88.2 kHz up.
    let row = match rate {
        0..=19_000 => 0,
        19_001..=23_000 => 1,
        23_001..=27_000 => 2,
        27_001..=40_000 => 3,
        40_001..=75_000 => 4,
        _ => 5,
    };
    // `hz` in bands of `rate / 128` Hz, rounded.
    let band = |hz: u32| (((hz << 7) + (rate >> 1)) / rate) as i32;
    let (start, stop) = match rate {
        0..=31_999 => (band(3000), band(6000)),
        32_000..=63_999 => (band(4000), band(8000)),
        _ => (band(5000), band(10_000)),
    };
    let k0 = usize::try_from(start + i32::from(OFFSETS[row][usize::from(h.start & 15)])).ok()?;
    if k0 == 0 {
        return None;
    }
    let k2 = match h.stop {
        14 => 2 * k0,
        15 => 3 * k0,
        s => {
            let mut steps = [0u8; 13];
            split(stop as usize, 64, &mut steps)?;
            steps.sort_unstable();
            stop as usize
                + steps
                    .iter()
                    .take(usize::from(s))
                    .map(|&d| usize::from(d))
                    .sum::<usize>()
        },
    }
    .min(64);
    let most = match rate {
        0..=32_000 => 48,
        32_001..=44_100 => 35,
        _ => 32,
    };
    (k2 > k0 && k2 - k0 <= most).then_some((k0, k2))
}

/// The widths of `widths.len()` bands of equal ratio from `from` to `to`, edges rounded.
fn split(from: usize, to: usize, widths: &mut [u8]) -> Option<()> {
    let step = log2(to as f64 / from as f64) / widths.len() as f64;
    let mut last = from as i32;
    for (k, w) in widths.iter_mut().enumerate() {
        let edge = round(from as f64 * exp2(step * (k + 1) as f64));
        *w = u8::try_from(edge - last).ok()?;
        last = edge;
    }
    Some(())
}

/// The master table for `bs_freq_scale` 0: bands of one or two QMF bands.
fn master_linear(h: &Spectrum, k0: usize, k2: usize, master: &mut [u8; MAX_BANDS + 1]) -> Option<usize> {
    let span = k2 - k0;
    let (width, n) = if h.alter {
        (2usize, (span + 2) / 4 * 2)
    } else {
        (1, span / 2 * 2)
    };
    if n == 0 || n > MAX_BANDS {
        return None;
    }
    let mut widths = [width as i32; MAX_BANDS];
    let mut rest = span as i32 - (n * width) as i32;
    // The difference goes to the first bands, or to the last.
    let mut k = if rest < 0 { 0 } else { n - 1 };
    while rest != 0 {
        let d = rest.signum();
        widths[k] += d;
        rest -= d;
        k = if d < 0 { k + 1 } else { k.wrapping_sub(1) };
        if k >= n {
            break;
        }
    }
    master[0] = k0 as u8;
    for i in 0..n {
        master[i + 1] = u8::try_from(i32::from(master[i]) + widths[i]).ok()?;
    }
    (rest == 0 && widths[..n].iter().all(|&w| w > 0)).then_some(n)
}

/// The master table for `bs_freq_scale` 1 to 3: 12, 10 or 8 bands an octave.
fn master_log(h: &Spectrum, k0: usize, k2: usize, master: &mut [u8; MAX_BANDS + 1]) -> Option<usize> {
    let half = f64::from(7 - h.scale);
    let two = 49 * k2 > 110 * k0;
    let k1 = if two { 2 * k0 } else { k2 };
    let count = |bands: f64, from: usize, to: usize| 2 * round(bands * log2(to as f64 / from as f64)).max(0) as usize;
    let mut widths = [0u8; MAX_BANDS];

    let n0 = count(half, k0, k1);
    if n0 == 0 || n0 > MAX_BANDS {
        return None;
    }
    let (first, rest) = widths.split_at_mut(n0);
    split(k0, k1, first)?;
    first.sort_unstable();
    let mut n = n0;
    if two {
        let n1 = count(if h.alter { half / 1.3 } else { half }, k1, k2);
        if n1 == 0 || n1 > rest.len() {
            return None;
        }
        let second = &mut rest[..n1];
        split(k1, k2, second)?;
        second.sort_unstable();
        // No band of the second region is narrower than one of the first.
        if second[0] < first[n0 - 1] {
            let change = (first[n0 - 1] - second[0]).min((second[n1 - 1] - second[0]) / 2);
            second[0] += change;
            second[n1 - 1] -= change;
            second.sort_unstable();
        }
        n += n1;
    }
    master[0] = k0 as u8;
    for i in 0..n {
        if widths[i] == 0 {
            return None;
        }
        master[i + 1] = master[i].checked_add(widths[i])?;
    }
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every header at every rate gives tables that keep the decoder's bounds, or none.
    #[test]
    fn every_header_is_checked() {
        let mut valid = 0;
        for rate in [
            14_700u32, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200, 96_000, 176_400, 192_000,
        ] {
            for bits in (0..1u32 << 16).step_by(if cfg!(miri) { 997 } else { 1 }) {
                let header = Header {
                    amp_res: false,
                    spectrum: Spectrum {
                        start: (bits & 15) as u8,
                        stop: (bits >> 4 & 15) as u8,
                        xover: (bits >> 8 & 7) as u8,
                        scale: (bits >> 11 & 3) as u8,
                        alter: bits >> 13 & 1 == 1,
                        noise: (bits >> 14 & 3) as u8,
                    },
                    limiter_bands: (bits & 3) as u8,
                    limiter_gains: 0,
                    interpol_freq: true,
                    smooth: false,
                };
                let Some(t) = Tables::new(&header, rate) else { continue };
                valid += 1;
                let end = t.kx + t.m;
                assert!(t.k0 <= t.kx && t.kx <= 32 && end <= 64);
                for edges in [t.envelope(false), t.envelope(true), t.noise(), t.limiter()] {
                    assert!(edges.windows(2).all(|e| e[0] < e[1]), "{header:?} {edges:?}");
                    assert_eq!(
                        (usize::from(edges[0]), usize::from(edges[edges.len() - 1])),
                        (t.kx, end)
                    );
                }
                let filled: usize = t.patches().iter().map(|p| p.count).sum();
                assert!(filled <= t.m, "{header:?}");
                assert!(t.patches().iter().all(|p| p.start >= 1 && p.start + p.count <= t.k0));
            }
        }
        assert!(valid > if cfg!(miri) { 100 } else { 100_000 }, "{valid}");
    }
}
