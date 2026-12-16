//! `sbr_data()`: the grid, envelopes, noise floors and sinusoids of one frame (ISO/IEC 14496-3
//! 4.4.2.8 and 4.6.18.3.3 to 4.6.18.3.5).

// Indices are bounded by the band tables and by the envelope counts checked in `read_grid`.
#![allow(clippy::indexing_slicing)]

use super::bands::{Header, MAX_BANDS, MAX_NOISE, Tables};
use super::huffman as h;
use super::math::exp2_half;
use crate::bits::BitReader;

/// Most envelopes in a frame.
pub(super) const MAX_ENVELOPES: usize = 5;

/// The time grid of one frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct Grid {
    pub(super) envelopes: usize,
    /// Envelope borders, in units of two slots.
    pub(super) borders: [u8; MAX_ENVELOPES + 1],
    /// Whether each envelope has the high frequency resolution.
    pub(super) high: [bool; MAX_ENVELOPES],
    /// Noise floors: 1, or 2 that meet at `noise_border`.
    pub(super) noises: usize,
    pub(super) noise_border: u8,
    /// The envelope that starts with a transient.
    pub(super) transient: Option<usize>,
}

impl Grid {
    pub(super) const fn new() -> Self {
        Self {
            envelopes: 0,
            borders: [0; MAX_ENVELOPES + 1],
            high: [false; MAX_ENVELOPES],
            noises: 0,
            noise_border: 0,
            transient: None,
        }
    }

    /// The end of the last envelope, in units of two slots.
    pub(super) fn end(&self) -> usize {
        usize::from(self.borders[self.envelopes])
    }
}

/// One channel's data, with what the next frame's differences refer to.
pub(super) struct ChannelData {
    pub(super) grid: Grid,
    amp_res: bool,
    /// Envelope values as coded; the first row is the last envelope of the frame before.
    coded: [[i16; MAX_BANDS]; MAX_ENVELOPES + 1],
    /// Resolution of the envelope in the first row.
    last_high: bool,
    coded_noise: [[i16; MAX_NOISE]; 3],
    /// Envelope energies and noise ratios.
    pub(super) energy: [[f32; MAX_BANDS]; MAX_ENVELOPES],
    pub(super) noise: [[f32; MAX_NOISE]; 2],
    /// Inverse filtering modes, of this frame and the one before.
    pub(super) inverse: [[u8; MAX_NOISE]; 2],
    /// The high resolution bands with a sinusoid.
    pub(super) harmonics: [bool; MAX_BANDS],
    /// Set by a seek: differences in time have nothing to refer to until a frame without them.
    pub(super) unanchored: bool,
}

/// Coding direction of each envelope and noise floor: true for differences in time.
struct Directions {
    envelope: [bool; MAX_ENVELOPES],
    noise: [bool; 2],
}

impl ChannelData {
    pub(super) const fn new() -> Self {
        Self {
            grid: Grid::new(),
            amp_res: false,
            coded: [[0; MAX_BANDS]; MAX_ENVELOPES + 1],
            last_high: false,
            coded_noise: [[0; MAX_NOISE]; 3],
            energy: [[0.0; MAX_BANDS]; MAX_ENVELOPES],
            noise: [[0.0; MAX_NOISE]; 2],
            inverse: [[0; MAX_NOISE]; 2],
            harmonics: [false; MAX_BANDS],
            unanchored: false,
        }
    }

    /// `sbr_grid()`.
    fn read_grid(&mut self, br: &mut BitReader<'_>, header: &Header) -> Option<()> {
        let mut g = Grid::new();
        let class = br.read(2);
        self.amp_res = header.amp_res;
        // Differences between borders, two bits each.
        let relative = |br: &mut BitReader<'_>| 2 * br.read(2) as u8 + 2;
        let mut pointer = 0;
        match class {
            0 => {
                g.envelopes = 1 << br.read(2);
                if g.envelopes > 4 {
                    return None;
                }
                if g.envelopes == 1 {
                    self.amp_res = false;
                }
                for e in 1..=g.envelopes {
                    g.borders[e] = (e * 16 / g.envelopes) as u8;
                }
                g.high = [br.bit(); MAX_ENVELOPES];
            },
            1 => {
                let end = 16 + br.read(2) as u8;
                g.envelopes = br.read(2) as usize + 1;
                g.borders[g.envelopes] = end;
                for e in (1..g.envelopes).rev() {
                    g.borders[e] = g.borders[e + 1].checked_sub(relative(br))?;
                }
                pointer = br.read(pointer_bits(g.envelopes)) as usize;
                for e in (0..g.envelopes).rev() {
                    g.high[e] = br.bit();
                }
            },
            2 => {
                g.borders[0] = br.read(2) as u8;
                g.envelopes = br.read(2) as usize + 1;
                for e in 1..g.envelopes {
                    g.borders[e] = g.borders[e - 1] + relative(br);
                }
                g.borders[g.envelopes] = 16;
                pointer = br.read(pointer_bits(g.envelopes)) as usize;
                for high in &mut g.high[..g.envelopes] {
                    *high = br.bit();
                }
            },
            _ => {
                g.borders[0] = br.read(2) as u8;
                let end = 16 + br.read(2) as u8;
                let lead = br.read(2) as usize;
                let trail = br.read(2) as usize;
                g.envelopes = lead + trail + 1;
                if g.envelopes > MAX_ENVELOPES {
                    return None;
                }
                g.borders[g.envelopes] = end;
                for e in 1..=lead {
                    g.borders[e] = g.borders[e - 1] + relative(br);
                }
                for e in (lead + 1..g.envelopes).rev() {
                    g.borders[e] = g.borders[e + 1].checked_sub(relative(br))?;
                }
                pointer = br.read(pointer_bits(g.envelopes)) as usize;
                for high in &mut g.high[..g.envelopes] {
                    *high = br.bit();
                }
            },
        }
        let n = g.envelopes;
        if pointer > n + 1 || g.borders[..=n].windows(2).any(|b| b[0] >= b[1]) {
            return None;
        }
        // The pointer counts back from the end, or in class 2 from the start (Tables 4.174, 4.175).
        let middle = match class {
            0 => n / 2,
            2 => match pointer {
                0 => 1,
                1 => n - 1,
                p => p - 1,
            },
            _ if pointer > 1 => n + 1 - pointer,
            _ => n - 1,
        };
        g.noises = if n > 1 { 2 } else { 1 };
        if n > 1 {
            g.noise_border = g.borders[middle];
        }
        g.transient = match class {
            0 => None,
            2 => (pointer > 1).then(|| pointer - 1),
            _ => (pointer > 0).then(|| n + 1 - pointer),
        };
        self.grid = g;
        Some(())
    }

    /// `sbr_dtdf()`.
    fn read_directions(&self, br: &mut BitReader<'_>) -> Directions {
        let mut d = Directions {
            envelope: [false; MAX_ENVELOPES],
            noise: [false; 2],
        };
        for t in &mut d.envelope[..self.grid.envelopes] {
            *t = br.bit();
        }
        for t in &mut d.noise[..self.grid.noises] {
            *t = br.bit();
        }
        d
    }

    /// `sbr_invf()`.
    fn read_inverse(&mut self, br: &mut BitReader<'_>, tables: &Tables) {
        self.inverse[1] = self.inverse[0];
        for mode in &mut self.inverse[0][..tables.n_noise] {
            *mode = br.read(2) as u8;
        }
    }

    /// `sbr_envelope()`. `balance` reads the second channel of a coupled pair.
    fn read_envelope(
        &mut self,
        br: &mut BitReader<'_>,
        tables: &Tables,
        directions: &Directions,
        balance: bool,
    ) -> Option<()> {
        let odd = tables.n[1] & 1;
        let step = if balance { 2 } else { 1 };
        let mut last_high = self.last_high;
        for e in 0..self.grid.envelopes {
            let high = self.grid.high[e];
            let n = tables.n[usize::from(high)];
            let (before, after) = self.coded.split_at_mut(e + 1);
            let (last, row) = (&before[e], &mut after[0]);
            let difference = |br: &mut BitReader<'_>, time: bool| {
                step * match (self.amp_res, balance, time) {
                    (false, false, true) => h::T_ENV_15.read(br),
                    (false, false, false) => h::F_ENV_15.read(br),
                    (false, true, true) => h::T_BAL_15.read(br),
                    (false, true, false) => h::F_BAL_15.read(br),
                    (true, false, true) => h::T_ENV_30.read(br),
                    (true, false, false) => h::F_ENV_30.read(br),
                    (true, true, true) => h::T_BAL_30.read(br),
                    (true, true, false) => h::F_BAL_30.read(br),
                }
            };
            if directions.envelope[e] {
                for (j, v) in row[..n].iter_mut().enumerate() {
                    // The band of the envelope before that holds this band's first QMF band.
                    let from = match (last_high, high) {
                        (false, true) => (j + odd) / 2,
                        (true, false) if j > 0 => 2 * j - odd,
                        _ => j,
                    };
                    *v = (i32::from(last[from]) + difference(br, true)) as i16;
                }
            } else {
                let bits = 7 - u32::from(self.amp_res) - u32::from(balance);
                let mut value = step * br.read(bits) as i32;
                row[0] = value as i16;
                for v in &mut row[1..n] {
                    value += difference(br, false);
                    *v = value as i16;
                }
            }
            // 63 steps of 3 dB, or twice that of 1.5 dB.
            let most = if self.amp_res { 63 } else { 127 };
            if row[..n].iter().any(|v| !(0..=most).contains(v)) {
                return None;
            }
            last_high = high;
        }
        Some(())
    }

    /// `sbr_noise()`.
    fn read_noise(
        &mut self,
        br: &mut BitReader<'_>,
        tables: &Tables,
        directions: &Directions,
        balance: bool,
    ) -> Option<()> {
        let step = if balance { 2 } else { 1 };
        for q in 0..self.grid.noises {
            let (before, after) = self.coded_noise.split_at_mut(q + 1);
            let (last, row) = (&before[q], &mut after[0][..tables.n_noise]);
            if directions.noise[q] {
                for (v, &last) in row.iter_mut().zip(last) {
                    let d = if balance {
                        h::T_NOISE_BAL.read(br)
                    } else {
                        h::T_NOISE.read(br)
                    };
                    *v = (i32::from(last) + step * d) as i16;
                }
            } else {
                let mut value = step * br.read(5) as i32;
                row[0] = value as i16;
                for v in &mut row[1..] {
                    let d = if balance {
                        h::F_BAL_30.read(br)
                    } else {
                        h::F_ENV_30.read(br)
                    };
                    value += step * d;
                    *v = value as i16;
                }
            }
            if row.iter().any(|v| !(0..=30).contains(v)) {
                return None;
            }
        }
        Some(())
    }

    /// `sbr_sinusoidal_coding()`.
    fn read_harmonics(&mut self, br: &mut BitReader<'_>, tables: &Tables) {
        self.harmonics = [false; MAX_BANDS];
        if br.bit() {
            for s in &mut self.harmonics[..tables.n[1]] {
                *s = br.bit();
            }
        }
    }

    /// Keeps this frame's last envelope and noise floor for the next frame's differences.
    fn keep_last(&mut self) {
        self.coded[0] = self.coded[self.grid.envelopes];
        self.coded_noise[0] = self.coded_noise[self.grid.noises];
        self.last_high = self.grid.high[self.grid.envelopes - 1];
    }

    /// Energies and noise ratios of a channel coded on its own (4.6.18.3.5).
    fn dequantise(&mut self) {
        let scale = if self.amp_res { 2 } else { 1 };
        for (out, coded) in self.energy.iter_mut().zip(&self.coded[1..]).take(self.grid.envelopes) {
            for (o, &v) in out.iter_mut().zip(coded) {
                *o = exp2_half(scale * i32::from(v) + 12);
            }
        }
        for (out, coded) in self.noise.iter_mut().zip(&self.coded_noise[1..]).take(self.grid.noises) {
            for (o, &v) in out.iter_mut().zip(coded) {
                *o = exp2_half(2 * (6 - i32::from(v)));
            }
        }
    }

    fn anchored(&mut self, d: &Directions) -> bool {
        if !d.envelope[0] && !d.noise[0] {
            self.unanchored = false;
        }
        !self.unanchored
    }

    /// Forgets the signal, after a seek.
    pub(super) fn reset(&mut self) {
        *self = Self::new();
        self.unanchored = true;
    }
}

/// Energies and noise ratios of a coupled pair: the first channel holds the sum, the second the
/// balance.
fn dequantise_pair(a: &mut ChannelData, b: &mut ChannelData) {
    let (scale, centre) = if a.amp_res { (2, 12) } else { (1, 24) };
    for e in 0..a.grid.envelopes {
        for k in 0..MAX_BANDS {
            let sum = exp2_half(scale * i32::from(a.coded[e + 1][k]) + 14);
            let ratio = exp2_half(scale * (centre - i32::from(b.coded[e + 1][k])));
            let left = sum / (1.0 + ratio);
            a.energy[e][k] = left;
            b.energy[e][k] = left * ratio;
        }
    }
    for q in 0..a.grid.noises {
        for k in 0..MAX_NOISE {
            let sum = exp2_half(2 * (7 - i32::from(a.coded_noise[q + 1][k])));
            let ratio = exp2_half(2 * (12 - i32::from(b.coded_noise[q + 1][k])));
            let left = sum / (1.0 + ratio);
            a.noise[q][k] = left;
            b.noise[q][k] = left * ratio;
        }
    }
}

/// Bits of `bs_pointer` for `envelopes` envelopes: `ceil(log2(envelopes + 1))`.
fn pointer_bits(envelopes: usize) -> u32 {
    match envelopes {
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    }
}

/// What the differences of a frame say about using it.
pub(super) enum Read {
    /// The frame can be applied.
    Ready,
    /// It codes differences to a frame before a seek.
    Unanchored,
}

/// `sbr_single_channel_element()` without its extension data.
pub(super) fn read_single(
    br: &mut BitReader<'_>,
    header: &Header,
    tables: &Tables,
    a: &mut ChannelData,
) -> Option<Read> {
    if br.bit() {
        br.skip(4);
    }
    a.read_grid(br, header)?;
    let d = a.read_directions(br);
    a.read_inverse(br, tables);
    a.read_envelope(br, tables, &d, false)?;
    a.read_noise(br, tables, &d, false)?;
    a.read_harmonics(br, tables);
    a.dequantise();
    a.keep_last();
    Some(if a.anchored(&d) { Read::Ready } else { Read::Unanchored })
}

/// `sbr_channel_pair_element()` without its extension data.
pub(super) fn read_pair(
    br: &mut BitReader<'_>,
    header: &Header,
    tables: &Tables,
    a: &mut ChannelData,
    b: &mut ChannelData,
) -> Option<Read> {
    if br.bit() {
        br.skip(8);
    }
    let coupled = br.bit();
    let (da, db);
    if coupled {
        a.read_grid(br, header)?;
        b.grid = a.grid;
        b.amp_res = a.amp_res;
        da = a.read_directions(br);
        db = b.read_directions(br);
        a.read_inverse(br, tables);
        b.inverse[1] = b.inverse[0];
        b.inverse[0] = a.inverse[0];
        a.read_envelope(br, tables, &da, false)?;
        a.read_noise(br, tables, &da, false)?;
        b.read_envelope(br, tables, &db, true)?;
        b.read_noise(br, tables, &db, true)?;
    } else {
        a.read_grid(br, header)?;
        b.read_grid(br, header)?;
        da = a.read_directions(br);
        db = b.read_directions(br);
        a.read_inverse(br, tables);
        b.read_inverse(br, tables);
        a.read_envelope(br, tables, &da, false)?;
        b.read_envelope(br, tables, &db, false)?;
        a.read_noise(br, tables, &da, false)?;
        b.read_noise(br, tables, &db, false)?;
    }
    a.read_harmonics(br, tables);
    b.read_harmonics(br, tables);
    if coupled {
        dequantise_pair(a, b);
    } else {
        a.dequantise();
        b.dequantise();
    }
    a.keep_last();
    b.keep_last();
    let (a, b) = (a.anchored(&da), b.anchored(&db));
    Some(if a && b { Read::Ready } else { Read::Unanchored })
}
