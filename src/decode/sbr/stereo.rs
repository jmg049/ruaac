//! Parametric stereo: two channels from one and a few level and coherence parameters (ISO/IEC
//! 14496-3 8.6.4), the version of the HE-AAC v2 profile. That version works on 20 parameter bands
//! (finer parameters are averaged down) and skips the phase parameters.

// Every index is a hybrid band below `BANDS`, a parameter band below `PARAMETERS` or a slot of the
// frame.
#![allow(clippy::indexing_slicing)]

use super::high::REACH;
use super::huffman as h;
use super::qmf::{Bands, ROW, SLOTS};
use super::{eight, transpose};
use crate::bits::BitReader;
use crate::tables::sbr_generated as t;

/// Parameter bands.
const PARAMETERS: usize = 20;
/// Parameter bands as coded, at most.
const CODED: usize = 34;
/// Hybrid bands: ten from the lowest three QMF bands, then the other QMF bands.
const BANDS: usize = 10 + 61;
/// Hybrid bands with an allpass decorrelator.
const ALLPASS: usize = 30;
/// Allpass bands filtered together: [`ALLPASS`], made up to whole vectors.
const WIDTH: usize = 32;
/// Hybrid bands below this, from [`ALLPASS`] up, are delayed by 14 slots, the rest by one.
const LONG_DELAY: usize = 42;
/// Most parameter sets in a frame: four coded, and one that holds the last to the frame's end.
const SETS: usize = 5;
/// Taps of the hybrid filters, less one.
const TAPS: usize = 12;
/// The slots that the hybrid filters run ahead of the output.
const AHEAD: usize = 6;

/// First hybrid band of each parameter band, after the ten of [`LOW_PARAMETER`], and the end.
const PARAMETER_EDGES: [usize; 17] = [10, 11, 12, 13, 14, 15, 16, 18, 21, 25, 30, 42, 71, 71, 71, 71, 71];
/// Parameter band of each of the first ten hybrid bands.
const LOW_PARAMETER: [usize; 10] = [1, 0, 0, 1, 2, 3, 4, 5, 6, 7];

/// The parameter band of every hybrid band.
static PARAMETER: [u8; BANDS] = {
    let mut p = [0; BANDS];
    let mut k = 0;
    let mut b = 0;
    while k < BANDS {
        if k < 10 {
            p[k] = LOW_PARAMETER[k] as u8;
        } else {
            while PARAMETER_EDGES[b + 1] <= k {
                b += 1;
            }
            p[k] = (8 + b) as u8;
        }
        k += 1;
    }
    p
};

/// The allpass filters' coefficients, band by band.
struct Filter {
    phase: [[f32; WIDTH]; 2],
    link: [[[f32; WIDTH]; 3]; 2],
    gain: [[f32; WIDTH]; 3],
}

static FILTER: Filter = {
    let mut f = Filter {
        phase: [[0.0; WIDTH]; 2],
        link: [[[0.0; WIDTH]; 3]; 2],
        gain: [[0.0; WIDTH]; 3],
    };
    let gains = [0.651_439_1f32, 0.564_718_1, 0.489_541_65];
    let mut k = 0;
    while k < ALLPASS {
        f.phase[0][k] = t::PHASE_RE[k];
        f.phase[1][k] = t::PHASE_IM[k];
        // The filters fade out above the tenth band.
        let fade = if k > 10 { 1.0 - 0.05 * (k - 10) as f32 } else { 1.0 };
        let mut m = 0;
        while m < 3 {
            f.link[0][m][k] = t::LINK_PHASE_RE[3 * k + m];
            f.link[1][m][k] = t::LINK_PHASE_IM[3 * k + m];
            f.gain[m][k] = gains[m] * fade;
            m += 1;
        }
        k += 1;
    }
    f
};

/// `ps_data()`: the parameters of one frame.
struct Parameters {
    intensity: bool,
    fine: bool,
    /// Parameter bands of intensity and of coherence: 10, 20 or 34.
    n_intensity: usize,
    coherence: bool,
    n_coherence: usize,
    /// The coherence selects mixing type B.
    type_b: bool,
    extension: bool,
    sets: usize,
    /// First slot after each set.
    borders: [u8; SETS],
    /// Values of each set; the first row is the last set of the frame before.
    iid: [[i8; CODED]; SETS + 1],
    icc: [[i8; CODED]; SETS + 1],
}

/// The parametric stereo decoder of one channel element.
pub(super) struct Stereo {
    p: Parameters,
    /// A `ps_data()` header has been read.
    pub(super) started: bool,
    /// The frame's parameters have been read.
    read: bool,
    /// The mixing factors at the last frame's end, for each parameter band.
    mix: [[f32; 4]; PARAMETERS],
    /// The last slots of the lowest three QMF bands.
    past: [[[f32; TAPS - AHEAD]; 3]; 2],
    /// Decorrelator input of earlier slots: two for the allpass bands, up to 14 for the rest.
    delay: [[[f32; 14]; BANDS]; 2],
    /// What went into the allpass links' delays in the last five slots, all bands of a slot together.
    links: [[[[f32; WIDTH]; 5]; 3]; 2],
    peak: [f32; PARAMETERS],
    smooth_power: [f32; PARAMETERS],
    smooth_excess: [f32; PARAMETERS],
}

/// Work space of [`Stereo::run`]: the hybrid bands of the mono signal and the decorrelated one.
pub(super) struct Work {
    s: Bands<BANDS>,
    d: Bands<BANDS>,
}

impl Work {
    pub(super) const fn new() -> Self {
        Self {
            s: Bands::new(),
            d: Bands::new(),
        }
    }
}

#[inline(always)]
fn run_impl(stereo: &mut Stereo, left: &mut Bands<64>, right: &mut Bands<64>, work: &mut Work) {
    stereo.run(left, right, work);
}

dispatch!(
    /// Makes two channels of the mono spectrum in `left`, which holds [`REACH`] slots.
    run, run_avx2, run_impl,
    (stereo: &mut Stereo, left: &mut Bands<64>, right: &mut Bands<64>, work: &mut Work)
);

impl Stereo {
    pub(super) const fn new() -> Self {
        Self {
            p: Parameters {
                intensity: false,
                fine: false,
                n_intensity: 0,
                coherence: false,
                n_coherence: 0,
                type_b: false,
                extension: false,
                sets: 0,
                borders: [0; SETS],
                iid: [[0; CODED]; SETS + 1],
                icc: [[0; CODED]; SETS + 1],
            },
            started: false,
            read: false,
            // Both channels equal.
            mix: [[1.0, 1.0, 0.0, 0.0]; PARAMETERS],
            past: [[[0.0; TAPS - AHEAD]; 3]; 2],
            delay: [[[0.0; 14]; BANDS]; 2],
            links: [[[[0.0; WIDTH]; 5]; 3]; 2],
            peak: [0.0; PARAMETERS],
            smooth_power: [0.0; PARAMETERS],
            smooth_excess: [0.0; PARAMETERS],
        }
    }

    /// Forgets the signal, after a seek, and keeps the header.
    pub(super) fn reset(&mut self) {
        let started = self.started;
        let p = Parameters {
            sets: 0,
            iid: [[0; CODED]; SETS + 1],
            icc: [[0; CODED]; SETS + 1],
            ..self.p
        };
        *self = Self::new();
        self.started = started;
        self.p = p;
    }

    /// Reads `ps_data()`. `None` for data that breaks the syntax; the frame then keeps the last
    /// parameters.
    pub(super) fn read(&mut self, br: &mut BitReader<'_>) -> Option<()> {
        self.read = false;
        let p = &mut self.p;
        if br.bit() {
            const COUNTS: [usize; 3] = [10, 20, 34];
            p.intensity = br.bit();
            if p.intensity {
                let mode = br.read(3) as usize;
                p.n_intensity = *COUNTS.get(mode % 3).filter(|_| mode < 6)?;
                p.fine = mode > 2;
            }
            p.coherence = br.bit();
            if p.coherence {
                let mode = br.read(3) as usize;
                p.n_coherence = *COUNTS.get(mode % 3).filter(|_| mode < 6)?;
                p.type_b = mode > 2;
            }
            p.extension = br.bit();
            self.started = true;
        }
        if !self.started {
            return None;
        }
        let variable = br.bit();
        let count = br.read(2) as usize;
        p.sets = if variable { count + 1 } else { [0, 1, 2, 4][count] };
        if variable {
            let mut last = 0;
            for b in &mut p.borders[..p.sets] {
                let border = br.read(5) as u8 + 1;
                if border <= last {
                    p.sets = 0;
                    return None;
                }
                *b = border;
                last = border;
            }
        } else {
            for e in 0..p.sets {
                p.borders[e] = ((e + 1) * SLOTS / p.sets) as u8;
            }
        }
        let sets = p.sets;
        // Until everything is read, the frame has no parameters of its own.
        p.sets = 0;
        let most = if p.fine { 15 } else { 7 };
        for e in 0..sets {
            if !p.intensity {
                p.iid[e + 1] = [0; CODED];
                continue;
            }
            let tree = |br: &mut BitReader<'_>, time: bool| match (p.fine, time) {
                (false, false) => h::F_IID.read(br),
                (false, true) => h::T_IID.read(br),
                (true, false) => h::F_IID_FINE.read(br),
                (true, true) => h::T_IID_FINE.read(br),
            };
            read_set(br, &mut p.iid, e, p.n_intensity, -most..=most, tree)?;
        }
        for e in 0..sets {
            if !p.coherence {
                p.icc[e + 1] = [0; CODED];
                continue;
            }
            let tree = |br: &mut BitReader<'_>, time: bool| if time { h::T_ICC.read(br) } else { h::F_ICC.read(br) };
            read_set(br, &mut p.icc, e, p.n_coherence, 0..=7, tree)?;
        }
        if p.extension {
            // Phase parameters, which this version of the tool does not use.
            let mut bytes = br.read(4) as usize;
            if bytes == 15 {
                bytes += br.read(8) as usize;
            }
            br.skip(8 * bytes);
        }
        p.sets = sets;
        self.read = true;
        Some(())
    }

    #[inline(always)]
    fn run(&mut self, left: &mut Bands<64>, right: &mut Bands<64>, work: &mut Work) {
        self.complete();
        let Work { s, d } = work;
        self.split(left, s);
        self.decorrelate(s, d);
        self.mix(s, d);
        join(s, left);
        join(d, right);
    }

    /// Makes the last set end with the frame: a set that repeats the last one fills the gap.
    fn complete(&mut self) {
        let p = &mut self.p;
        if !self.read {
            p.sets = 0;
        }
        self.read = false;
        if p.sets == 0 || usize::from(p.borders[p.sets - 1]) < SLOTS {
            p.iid[p.sets + 1] = p.iid[p.sets];
            p.icc[p.sets + 1] = p.icc[p.sets];
            p.borders[p.sets] = SLOTS as u8;
            p.sets += 1;
        }
    }

    /// Splits the lowest three QMF bands into ten hybrid bands; the others pass.
    #[inline(always)]
    fn split(&mut self, x: &Bands<64>, s: &mut Bands<BANDS>) {
        // The three bands with the slots before the frame in front.
        let mut line = [[[0.0f32; TAPS - AHEAD + REACH]; 3]; 2];
        for (k, (re, im)) in x.re.iter().zip(&x.im).enumerate().take(3) {
            for (c, band) in [re, im].into_iter().enumerate() {
                line[c][k][..TAPS - AHEAD].copy_from_slice(&self.past[c][k]);
                line[c][k][TAPS - AHEAD..].copy_from_slice(&band[..REACH]);
                self.past[c][k].copy_from_slice(&line[c][k][SLOTS..SLOTS + TAPS - AHEAD]);
            }
        }
        for k in 0..10 {
            s.re[k] = [0.0; ROW];
            s.im[k] = [0.0; ROW];
        }
        // Eight bands from the first, of which four pairs' worth fold into two.
        for q in 0..8 {
            let to = [2, 3, 4, 5, 5, 4, 0, 1][q];
            let (re, im) = (&mut s.re[to], &mut s.im[to]);
            for j in 0..=TAPS {
                let (gr, gi) = (t::HYBRID8_RE[13 * q + j], t::HYBRID8_IM[13 * q + j]);
                let (r, i) = (&line[0][0][j..j + SLOTS], &line[1][0][j..j + SLOTS]);
                for n in 0..SLOTS {
                    re[n] += gr * r[n] - gi * i[n];
                    im[n] += gr * i[n] + gi * r[n];
                }
            }
        }
        // Two bands from each of the others.
        for (k, lower, upper) in [(1, 7, 6), (2, 8, 9)] {
            for (line, s) in line.iter().zip([&mut s.re, &mut s.im]) {
                let x = &line[k];
                for n in 0..SLOTS {
                    let even = 0.5 * x[n + 6];
                    let odd = 0.018_994_875 * (x[n + 1] + x[n + 11]) - 0.072_931_39 * (x[n + 3] + x[n + 9])
                        + 0.305_966_3 * (x[n + 5] + x[n + 7]);
                    s[lower][n] = even + odd;
                    s[upper][n] = even - odd;
                }
            }
        }
        for k in 3..64 {
            s.re[k + 7][..SLOTS].copy_from_slice(&x.re[k][..SLOTS]);
            s.im[k + 7][..SLOTS].copy_from_slice(&x.im[k][..SLOTS]);
        }
    }

    /// The decorrelated signal `d` (8.6.4.5): allpass filters or a delay, ducked at transients.
    #[inline(always)]
    fn decorrelate(&mut self, s: &Bands<BANDS>, d: &mut Bands<BANDS>) {
        let mut power = [[0.0f32; SLOTS]; PARAMETERS];
        for k in 0..BANDS {
            let row = &mut power[usize::from(PARAMETER[k])];
            for ((p, r), i) in row.iter_mut().zip(&s.re[k]).zip(&s.im[k]) {
                *p += r * r + i * i;
            }
        }
        // The gain that holds the decorrelated signal back while the power falls after a peak.
        let gain = &mut power;
        for (b, row) in gain.iter_mut().enumerate() {
            for g in row {
                let power = *g;
                self.peak[b] = (0.765_928_3 * self.peak[b]).max(power);
                self.smooth_power[b] += 0.25 * (power - self.smooth_power[b]);
                self.smooth_excess[b] += 0.25 * (self.peak[b] - power - self.smooth_excess[b]);
                let excess = 1.5 * self.smooth_excess[b];
                *g = if excess > self.smooth_power[b] {
                    self.smooth_power[b] / excess
                } else {
                    1.0
                };
            }
        }

        // The bands that are only delayed.
        for k in ALLPASS..BANDS {
            let gain = &gain[usize::from(PARAMETER[k])];
            let delay = if k < LONG_DELAY { 14 } else { 1 };
            for (c, (x, y)) in [(&s.re, &mut d.re), (&s.im, &mut d.im)].into_iter().enumerate() {
                let past = &mut self.delay[c][k];
                let (x, y) = (&x[k][..SLOTS], &mut y[k][..SLOTS]);
                y[..delay].copy_from_slice(&past[14 - delay..]);
                y[delay..].copy_from_slice(&x[..SLOTS - delay]);
                past.copy_from_slice(&x[SLOTS - 14..]);
                for (y, g) in y.iter_mut().zip(gain) {
                    *y *= g;
                }
            }
        }

        // The allpass bands, all bands of a slot at once: each slot needs the filters' output of the
        // slots before.
        let mut x = [[[0.0f32; WIDTH]; SLOTS + 2]; 2];
        for k in 0..ALLPASS {
            for (c, band) in [&s.re[k], &s.im[k]].into_iter().enumerate() {
                let past = &mut self.delay[c][k];
                x[c][0][k] = past[12];
                x[c][1][k] = past[13];
                past[12..].copy_from_slice(&band[SLOTS - 2..SLOTS]);
            }
        }
        for (c, bands) in [&s.re, &s.im].into_iter().enumerate() {
            for first in (0..WIDTH).step_by(8) {
                for n in (0..SLOTS).step_by(8) {
                    // The two bands that fill the last vector have coefficients of zero.
                    let mut rows = [[0.0f32; 8]; 8];
                    for (row, band) in rows.iter_mut().zip(&bands[first..]) {
                        *row = eight(band, n);
                    }
                    let columns = transpose(&rows);
                    for (row, column) in x[c][2 + n..].iter_mut().zip(&columns) {
                        row[first..first + 8].copy_from_slice(column);
                    }
                }
            }
        }
        let mut line = [[[[0.0f32; WIDTH]; 5 + SLOTS]; 3]; 2];
        for (line, links) in line.iter_mut().flatten().zip(self.links.iter().flatten()) {
            line[..5].copy_from_slice(links);
        }
        let [line_re, line_im] = &mut line;
        let mut y = [[[0.0f32; WIDTH]; SLOTS]; 2];
        for n in 0..SLOTS {
            let (xr, xi) = (&x[0][n], &x[1][n]);
            let (mut r, mut i) = ([0.0f32; WIDTH], [0.0f32; WIDTH]);
            for k in 0..WIDTH {
                r[k] = xr[k] * FILTER.phase[0][k] - xi[k] * FILTER.phase[1][k];
                i[k] = xr[k] * FILTER.phase[1][k] + xi[k] * FILTER.phase[0][k];
            }
            for m in 0..3 {
                let (from, to) = (n + 2 - m, n + 5);
                let (lr, li) = (line_re[m][from], line_im[m][from]);
                let (a, qr, qi) = (&FILTER.gain[m], &FILTER.link[0][m], &FILTER.link[1][m]);
                let (tr, ti) = (&mut line_re[m][to], &mut line_im[m][to]);
                for k in 0..WIDTH {
                    let yr = lr[k] * qr[k] - li[k] * qi[k] - a[k] * r[k];
                    let yi = lr[k] * qi[k] + li[k] * qr[k] - a[k] * i[k];
                    tr[k] = r[k] + a[k] * yr;
                    ti[k] = i[k] + a[k] * yi;
                    r[k] = yr;
                    i[k] = yi;
                }
            }
            (y[0][n], y[1][n]) = (r, i);
        }
        for (c, line) in [line_re, line_im].into_iter().enumerate() {
            for m in 0..3 {
                self.links[c][m].copy_from_slice(&line[m][SLOTS..]);
            }
        }
        for (bands, y) in [&mut d.re, &mut d.im].into_iter().zip(&y) {
            for first in (0..ALLPASS).step_by(8) {
                for n in (0..SLOTS).step_by(8) {
                    let mut slots = [[0.0f32; 8]; 8];
                    for (slot, y) in slots.iter_mut().zip(&y[n..]) {
                        *slot = eight(y, first);
                    }
                    let rows = transpose(&slots);
                    for (band, row) in bands[first..ALLPASS].iter_mut().zip(&rows) {
                        band[n..n + 8].copy_from_slice(row);
                    }
                }
            }
            for (band, &b) in bands.iter_mut().zip(&PARAMETER).take(ALLPASS) {
                for (v, g) in band.iter_mut().zip(&gain[usize::from(b)]) {
                    *v *= g;
                }
            }
        }
    }

    /// Mixes `s` and `d` into the left and right channels, in place, with factors that move
    /// linearly from one set to the next (8.6.4.6).
    #[inline(always)]
    fn mix(&mut self, s: &mut Bands<BANDS>, d: &mut Bands<BANDS>) {
        let p = &self.p;
        let table = if p.type_b && p.coherence { &t::MIX_B } else { &t::MIX_A };
        let mut first = 0;
        for e in 0..p.sets {
            let iid = to_20_bands(&p.iid[e + 1], if p.intensity { p.n_intensity } else { PARAMETERS });
            let icc = to_20_bands(&p.icc[e + 1], if p.coherence { p.n_coherence } else { PARAMETERS });
            let end = usize::from(p.borders[e]);
            let step = 1.0 / (end - first) as f32;
            let mut next = [[0.0f32; 4]; PARAMETERS];
            for (b, next) in next.iter_mut().enumerate() {
                // Values kept from a frame with fine steps can lie outside the coarse ones.
                let (centre, most) = if p.fine { (30, 15) } else { (7, 7) };
                let row = centre + i32::from(iid[b].clamp(-most, most));
                let at = 4 * (8 * row as usize + usize::from(icc[b].unsigned_abs()));
                next.copy_from_slice(&table[at..at + 4]);
            }
            for k in 0..BANDS {
                let b = usize::from(PARAMETER[k]);
                let h = self.mix[b];
                let mut delta = next[b];
                for (d, h) in delta.iter_mut().zip(&h) {
                    *d = (*d - h) * step;
                }
                let (sr, si) = (&mut s.re[k][first..end], &mut s.im[k][first..end]);
                let (dr, di) = (&mut d.re[k][first..end], &mut d.im[k][first..end]);
                for n in 0..end - first {
                    let at = (n + 1) as f32;
                    let (h11, h12) = (h[0] + at * delta[0], h[1] + at * delta[1]);
                    let (h21, h22) = (h[2] + at * delta[2], h[3] + at * delta[3]);
                    (sr[n], dr[n]) = (h11 * sr[n] + h21 * dr[n], h12 * sr[n] + h22 * dr[n]);
                    (si[n], di[n]) = (h11 * si[n] + h21 * di[n], h12 * si[n] + h22 * di[n]);
                }
            }
            self.mix = next;
            first = end;
        }
        let p = &mut self.p;
        p.iid[0] = p.iid[p.sets];
        p.icc[0] = p.icc[p.sets];
    }
}

/// Reads the parameters of set `e` into `rows[e + 1]`, as differences in time or frequency.
fn read_set(
    br: &mut BitReader<'_>,
    rows: &mut [[i8; CODED]; SETS + 1],
    e: usize,
    count: usize,
    range: core::ops::RangeInclusive<i32>,
    tree: impl Fn(&mut BitReader<'_>, bool) -> i32,
) -> Option<()> {
    let time = br.bit();
    let (before, after) = rows.split_at_mut(e + 1);
    let (last, row) = (&before[e], &mut after[0]);
    let mut value = 0;
    for (v, &last) in row.iter_mut().zip(last).take(count) {
        let base = if time { i32::from(last) } else { value };
        value = base + tree(br, time);
        if !range.contains(&value) {
            return None;
        }
        *v = value as i8;
    }
    Some(())
}

/// The parameters of `count` coded bands on 20 bands.
fn to_20_bands(p: &[i8; CODED], count: usize) -> [i8; PARAMETERS] {
    let v = |k: usize| i32::from(p[k]);
    match count {
        10 => core::array::from_fn(|b| p[b / 2]),
        34 => [
            (2 * v(0) + v(1)) / 3,
            (v(1) + 2 * v(2)) / 3,
            (2 * v(3) + v(4)) / 3,
            (v(4) + 2 * v(5)) / 3,
            (v(6) + v(7)) / 2,
            (v(8) + v(9)) / 2,
            v(10),
            v(11),
            (v(12) + v(13)) / 2,
            (v(14) + v(15)) / 2,
            v(16),
            v(17),
            v(18),
            v(19),
            (v(20) + v(21)) / 2,
            (v(22) + v(23)) / 2,
            (v(24) + v(25)) / 2,
            (v(26) + v(27)) / 2,
            (v(28) + v(29) + v(30) + v(31)) / 4,
            (v(32) + v(33)) / 2,
        ]
        .map(|v| v as i8),
        _ => core::array::from_fn(|b| p[b]),
    }
}

/// Adds the hybrid bands back into QMF bands.
#[inline(always)]
fn join(s: &Bands<BANDS>, x: &mut Bands<64>) {
    for (from, to) in [(&s.re, &mut x.re), (&s.im, &mut x.im)] {
        for (k, parts) in [0..6, 6..8, 8..10].into_iter().enumerate() {
            to[k] = [0.0; ROW];
            for part in &from[parts] {
                for (x, &v) in to[k][..SLOTS].iter_mut().zip(part) {
                    *x += v;
                }
            }
        }
        for (x, s) in to[3..].iter_mut().zip(&from[10..]) {
            x[..SLOTS].copy_from_slice(&s[..SLOTS]);
        }
    }
}
