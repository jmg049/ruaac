//! High band generation and adjustment for one channel (ISO/IEC 14496-3 4.6.18.6 and 4.6.18.7).

// QMF bands are below 64 and slots below `ROW`, which the band tables and the grid guarantee.
#![allow(clippy::indexing_slicing)]

use super::bands::{Header, MAX_BANDS, MAX_NOISE, Tables};
use super::math::sqrt;
use super::qmf::{ANALYSIS_HISTORY, Bands, ROW, SLOTS, Synthesis, analysis};
use super::syntax::{ChannelData, MAX_ENVELOPES};
use crate::tables::sbr_data::{NOISE_IM, NOISE_RE};

/// Slots of the frame before that the generator sees.
const OVERLAP: usize = 8;
/// Slots the output runs behind the analysis.
const DELAY: usize = 2;
/// Slots a frame's envelopes can reach past its end.
const TAIL: usize = 6;
/// Slots of a frame and its tail.
pub(super) const REACH: usize = SLOTS + TAIL;
/// Slots before the current one that gain smoothing covers.
const SMOOTH: usize = 4;
/// Smoothing filter (4.6.18.7.6), for the current slot and the four before.
const FILTER: [f32; SMOOTH + 1] = [0.333_333_33, 0.301_502_83, 0.218_169_5, 0.115_163_83, 0.031_830_5];
/// Added to energies so that their ratio is always defined.
const EPSILON: f32 = 1e-12;
/// The core's samples are held to this many times full scale, so that energies stay finite.
const LOUDEST: f32 = 16.0;

/// The signal state of one channel between frames.
pub(super) struct Channel {
    history: [f32; ANALYSIS_HISTORY],
    /// The last slots of the low band, and the bands of it that were in use.
    low_re: [[f32; OVERLAP]; 32],
    low_im: [[f32; OVERLAP]; 32],
    kx: usize,
    /// The part of the adjusted high band that reached past the frame's end.
    tail_re: [[f32; TAIL]; 64],
    tail_im: [[f32; TAIL]; 64],
    /// The slot, counted from this frame's start, where the last frame's envelopes ended.
    tail_end: usize,
    /// Chirp factor of each noise band.
    chirp: [f32; MAX_NOISE],
    /// Gains and noise levels of the last slots, oldest first.
    gains: [[f32; SMOOTH]; MAX_BANDS],
    noises: [[f32; SMOOTH]; MAX_BANDS],
    noise_index: usize,
    sine_index: usize,
    /// QMF bands with a sinusoid at the last frame's end.
    sines: u64,
    /// Whether the last frame's transient envelope starts where that frame ended.
    ends_in_transient: bool,
    /// No frame with a high band came before.
    fresh: bool,
    pub(super) synthesis: Synthesis,
}

/// Work space shared by all channels.
pub(super) struct Work {
    low: Bands<32>,
    high: Bands<64>,
}

impl Work {
    pub(super) const fn new() -> Self {
        Self {
            low: Bands::new(),
            high: Bands::new(),
        }
    }
}

/// What the frame's payload says about a channel's high band.
pub(super) struct Frame<'a> {
    pub(super) header: &'a Header,
    pub(super) tables: &'a Tables,
    pub(super) data: &'a ChannelData,
    /// The band tables changed with this frame.
    pub(super) reset: bool,
}

/// Levels of one envelope's bands.
struct Levels {
    gain: [f32; MAX_BANDS],
    noise: [f32; MAX_BANDS],
    sine: [f32; MAX_BANDS],
    /// Whether noise and smoothing apply: not in an envelope that starts with a transient.
    steady: bool,
}

#[inline(always)]
fn run_impl(
    channel: &mut Channel,
    input: &mut [f32; 1024],
    frame: Option<&Frame<'_>>,
    work: &mut Work,
    out: &mut Bands<64>,
) {
    channel.run(input, frame, work, out);
}

dispatch!(
    /// Analyses `input`, rebuilds the high band that `frame` describes (or none) and leaves the full
    /// spectrum in the first [`REACH`] slots of `out`.
    run, run_avx2, run_impl,
    (channel: &mut Channel, input: &mut [f32; 1024], frame: Option<&Frame<'_>>, work: &mut Work, out: &mut Bands<64>)
);

impl Channel {
    pub(super) const fn new() -> Self {
        Self {
            history: [0.0; ANALYSIS_HISTORY],
            low_re: [[0.0; OVERLAP]; 32],
            low_im: [[0.0; OVERLAP]; 32],
            kx: 32,
            tail_re: [[0.0; TAIL]; 64],
            tail_im: [[0.0; TAIL]; 64],
            tail_end: 0,
            chirp: [0.0; MAX_NOISE],
            gains: [[0.0; SMOOTH]; MAX_BANDS],
            noises: [[0.0; SMOOTH]; MAX_BANDS],
            noise_index: 0,
            sine_index: 0,
            sines: 0,
            ends_in_transient: false,
            fresh: true,
            synthesis: Synthesis::new(),
        }
    }

    #[inline(always)]
    fn run(&mut self, input: &mut [f32; 1024], frame: Option<&Frame<'_>>, work: &mut Work, out: &mut Bands<64>) {
        for s in input.iter_mut() {
            *s = s.clamp(-LOUDEST, LOUDEST);
        }
        let Work { low, high } = work;
        analysis(&mut self.history, input, low);
        let kx = frame.map_or(32, |f| f.tables.kx);
        for k in 0..32 {
            if k < kx && k < self.kx {
                low.re[k][..OVERLAP].copy_from_slice(&self.low_re[k]);
                low.im[k][..OVERLAP].copy_from_slice(&self.low_im[k]);
            } else if k < kx {
                low.re[k][..OVERLAP].fill(0.0);
                low.im[k][..OVERLAP].fill(0.0);
            }
        }
        if let Some(f) = frame {
            self.generate(f, low, high);
            self.adjust(f, high);
        }

        // Until `from`, the bands are those of the frame before.
        let from = self.tail_end;
        let top = frame.map_or(32, |f| f.tables.kx + f.tables.m);
        for k in 0..64 {
            let (re, im) = (&mut out.re[k], &mut out.im[k]);
            if k < kx {
                re[..REACH].copy_from_slice(&low.re[k][DELAY..]);
                im[..REACH].copy_from_slice(&low.im[k][DELAY..]);
            } else if k < top {
                re[..REACH].copy_from_slice(&high.re[k][..REACH]);
                im[..REACH].copy_from_slice(&high.im[k][..REACH]);
            } else {
                re[..REACH].fill(0.0);
                im[..REACH].fill(0.0);
            }
            if k >= self.kx {
                re[..from].copy_from_slice(&self.tail_re[k][..from]);
                im[..from].copy_from_slice(&self.tail_im[k][..from]);
            } else if k >= kx {
                // The low band of the frame before, which reached higher.
                for i in 0..from {
                    (re[i], im[i]) = if i + DELAY < OVERLAP {
                        (self.low_re[k][i + DELAY], self.low_im[k][i + DELAY])
                    } else {
                        (low.re[k][i + DELAY], low.im[k][i + DELAY])
                    };
                }
            }
        }

        for k in 0..32 {
            self.low_re[k].copy_from_slice(&low.re[k][SLOTS..]);
            self.low_im[k].copy_from_slice(&low.im[k][SLOTS..]);
        }
        for k in 0..64 {
            if k >= kx && k < top && frame.is_some() {
                self.tail_re[k].copy_from_slice(&high.re[k][SLOTS..REACH]);
                self.tail_im[k].copy_from_slice(&high.im[k][SLOTS..REACH]);
            } else {
                self.tail_re[k] = [0.0; TAIL];
                self.tail_im[k] = [0.0; TAIL];
            }
        }
        self.kx = kx;
        self.tail_end = frame.map_or(0, |f| (2 * f.data.grid.end()).saturating_sub(SLOTS).min(TAIL));
        if frame.is_none() {
            self.sines = 0;
            self.ends_in_transient = false;
            self.fresh = true;
        }
    }

    /// Copies the patches up, with inverse filtering, into the slots of the frame's envelopes.
    #[inline(always)]
    fn generate(&mut self, f: &Frame<'_>, low: &Bands<32>, high: &mut Bands<64>) {
        let t = f.tables;
        for (q, chirp) in self.chirp.iter_mut().enumerate().take(t.n_noise) {
            let (now, before) = (f.data.inverse[0][q], f.data.inverse[1][q]);
            let target = if now + before == 1 {
                0.6
            } else {
                [0.0, 0.75, 0.9, 0.98][usize::from(now & 3)]
            };
            let next = if target < *chirp {
                0.75 * target + 0.25 * *chirp
            } else {
                0.90625 * target + 0.09375 * *chirp
            };
            *chirp = if next < 0.015625 { 0.0 } else { next };
        }

        let (first, end) = (2 * usize::from(f.data.grid.borders[0]), 2 * f.data.grid.end());
        // Prediction coefficients of each source band, found when first needed.
        let mut filters: [Option<[f32; 4]>; 32] = [None; 32];
        let mut k = t.kx;
        let mut q = 0;
        for patch in t.patches() {
            for p in patch.start..patch.start + patch.count {
                while q + 1 < t.n_noise && k >= usize::from(t.noise()[q + 1]) {
                    q += 1;
                }
                let (re, im) = (&low.re[p], &low.im[p]);
                let [a0r, a0i, a1r, a1i] = match filters[p] {
                    Some(f) => f,
                    None => predictor(re, im),
                };
                filters[p] = Some([a0r, a0i, a1r, a1i]);
                let bw = self.chirp[q];
                let (a0r, a0i, a1r, a1i) = (a0r * bw, a0i * bw, a1r * bw * bw, a1i * bw * bw);
                let (yr, yi) = (&mut high.re[k], &mut high.im[k]);
                for i in first..end.min(REACH) {
                    let (r0, i0) = (re[i + 2], im[i + 2]);
                    let (r1, i1) = (re[i + 1], im[i + 1]);
                    let (r2, i2) = (re[i], im[i]);
                    yr[i] = r0 + (a0r * r1 - a0i * i1) + (a1r * r2 - a1i * i2);
                    yi[i] = i0 + (a0r * i1 + a0i * r1) + (a1r * i2 + a1i * r2);
                }
                k += 1;
            }
        }
        for k in k..t.kx + t.m {
            high.re[k] = [0.0; ROW];
            high.im[k] = [0.0; ROW];
        }
    }

    /// Scales the generated bands to the envelopes and adds noise and sinusoids.
    #[inline(always)]
    fn adjust(&mut self, f: &Frame<'_>, high: &mut Bands<64>) {
        let (t, grid) = (f.tables, &f.data.grid);
        let n = grid.envelopes;
        let after_transient = if self.ends_in_transient { Some(0) } else { None };

        let mut levels: [Levels; MAX_ENVELOPES] = [const {
            Levels {
                gain: [0.0; MAX_BANDS],
                noise: [0.0; MAX_BANDS],
                sine: [0.0; MAX_BANDS],
                steady: true,
            }
        }; MAX_ENVELOPES];
        let mut sines = self.sines;
        for (e, level) in levels.iter_mut().enumerate().take(n) {
            level.steady = grid.transient != Some(e) && after_transient != Some(e);
            // A sinusoid starts at the transient, if there is one, unless it was sounding already.
            let mut now = 0u64;
            for (band, edges) in f.data.harmonics.iter().zip(t.envelope(true).windows(2)) {
                let middle = 1u64 << ((usize::from(edges[0]) + usize::from(edges[1])) / 2);
                if *band && (grid.transient.is_none_or(|a| e >= a) || self.sines & middle != 0) {
                    now |= middle;
                }
            }
            sines = now;
            envelope_levels(f, e, now, high, level);
        }
        self.sines = sines;
        self.ends_in_transient = grid.transient == Some(n);

        if f.reset || self.fresh {
            for m in 0..t.m {
                self.gains[m] = [levels[0].gain[m]; SMOOTH];
                self.noises[m] = [levels[0].noise[m]; SMOOTH];
            }
        }
        if f.reset {
            self.noise_index = 0;
        }
        self.fresh = false;

        let first = 2 * usize::from(grid.borders[0]);
        let end = (2 * grid.end()).min(REACH);
        for m in 0..t.m {
            let k = t.kx + m;
            // Gain and noise level of each slot, after the four slots before.
            let mut gain = [0.0f32; SMOOTH + REACH];
            let mut noise = [0.0f32; SMOOTH + REACH];
            gain[first..first + SMOOTH].copy_from_slice(&self.gains[m]);
            noise[first..first + SMOOTH].copy_from_slice(&self.noises[m]);
            for (e, level) in levels.iter().enumerate().take(n) {
                let slots = 2 * usize::from(grid.borders[e])..(2 * usize::from(grid.borders[e + 1])).min(REACH);
                gain[slots.start + SMOOTH..slots.end + SMOOTH].fill(level.gain[m]);
                noise[slots.start + SMOOTH..slots.end + SMOOTH].fill(level.noise[m]);
            }
            self.gains[m].copy_from_slice(&gain[end..end + SMOOTH]);
            self.noises[m].copy_from_slice(&noise[end..end + SMOOTH]);

            let (re, im) = (&mut high.re[k], &mut high.im[k]);
            for (e, level) in levels.iter().enumerate().take(n) {
                let slots = 2 * usize::from(grid.borders[e])..(2 * usize::from(grid.borders[e + 1])).min(REACH);
                if f.header.smooth && level.steady {
                    for i in slots.clone() {
                        let mut g = 0.0;
                        for (j, w) in FILTER.iter().enumerate() {
                            g += w * gain[i + SMOOTH - j];
                        }
                        re[i] *= g;
                        im[i] *= g;
                    }
                } else {
                    let g = level.gain[m];
                    for (r, i) in re[slots.clone()].iter_mut().zip(&mut im[slots.clone()]) {
                        *r *= g;
                        *i *= g;
                    }
                }
                let sine = level.sine[m];
                if sine != 0.0 {
                    // The phase turns by a quarter each slot; odd bands turn the other way.
                    let turn = if k % 2 == 0 { sine } else { -sine };
                    for i in slots {
                        match (self.sine_index + i - first) & 3 {
                            0 => re[i] += sine,
                            1 => im[i] += turn,
                            2 => re[i] -= sine,
                            _ => im[i] -= turn,
                        }
                    }
                } else if level.steady {
                    for i in slots {
                        let q = if f.header.smooth {
                            let mut q = 0.0;
                            for (j, w) in FILTER.iter().enumerate() {
                                q += w * noise[i + SMOOTH - j];
                            }
                            q
                        } else {
                            level.noise[m]
                        };
                        let at = (self.noise_index + (i - first) * t.m + m + 1) & 511;
                        re[i] += q * NOISE_RE[at];
                        im[i] += q * NOISE_IM[at];
                    }
                }
            }
        }
        self.noise_index = (self.noise_index + (end - first) * t.m) & 511;
        self.sine_index = (self.sine_index + end - first) & 3;
    }
}

/// The gain, noise level and sinusoid level of every band in envelope `e` (4.6.18.7.2 to
/// 4.6.18.7.5). `sines` holds the QMF bands with a sinusoid.
#[inline(always)]
fn envelope_levels(f: &Frame<'_>, e: usize, sines: u64, high: &Bands<64>, out: &mut Levels) {
    let (t, data, grid) = (f.tables, f.data, &f.data.grid);
    let kx = t.kx;
    let slots = 2 * usize::from(grid.borders[e])..(2 * usize::from(grid.borders[e + 1])).min(REACH);
    let edges = t.envelope(grid.high[e]);

    // The energy there is, per QMF band or per envelope band.
    let mut current = [0.0f32; MAX_BANDS];
    let per_slot = 1.0 / slots.len().max(1) as f32;
    for (m, c) in current.iter_mut().enumerate().take(t.m) {
        *c = energy(&high.re[kx + m][slots.clone()], &high.im[kx + m][slots.clone()]) * per_slot;
    }
    if !f.header.interpol_freq {
        for band in edges.windows(2) {
            let range = usize::from(band[0]) - kx..usize::from(band[1]) - kx;
            let mean = current[range.clone()].iter().sum::<f32>() / range.len() as f32;
            current[range].fill(mean);
        }
    }

    // The energy there should be, the share of noise in it, and the bands with sinusoids.
    let floor = usize::from(grid.noises > 1 && grid.borders[e] >= grid.noise_border);
    let mut wanted = [0.0f32; MAX_BANDS];
    let mut ratio = [0.0f32; MAX_BANDS];
    let mut tonal = [false; MAX_BANDS];
    for (band, &energy) in edges.windows(2).zip(&data.energy[e]) {
        let range = usize::from(band[0]) - kx..usize::from(band[1]) - kx;
        wanted[range.clone()].fill(energy);
        let mask = (u64::MAX >> (64 - range.len())) << band[0];
        tonal[range].fill(sines & mask != 0);
    }
    for (band, &q) in t.noise().windows(2).zip(&data.noise[floor]) {
        ratio[usize::from(band[0]) - kx..usize::from(band[1]) - kx].fill(q);
    }

    let limit = [0.707_95f32, 1.0, 1.412_54, 1e10][usize::from(f.header.limiter_gains & 3)];
    for band in t.limiter().windows(2) {
        let range = usize::from(band[0]) - kx..usize::from(band[1]) - kx;
        let (mut sum_wanted, mut sum_current) = (EPSILON, EPSILON);
        for m in range.clone() {
            sum_wanted += wanted[m];
            sum_current += current[m];
        }
        let most = (limit * sqrt(sum_wanted / sum_current)).min(100_000.0);
        let mut sum = EPSILON;
        for m in range.clone() {
            let (q, share) = (ratio[m], wanted[m] / (1.0 + ratio[m]));
            let sine = if sines >> (kx + m) & 1 == 1 { sqrt(share) } else { 0.0 };
            let gain = if tonal[m] {
                sqrt(share * q / (1.0 + current[m]))
            } else if out.steady {
                sqrt(share / (1.0 + current[m]))
            } else {
                sqrt(wanted[m] / (1.0 + current[m]))
            };
            let mut noise = sqrt(share * q);
            let mut held = gain;
            if gain > most {
                noise *= most / gain;
                held = most;
            }
            sum += current[m] * held * held + sine * sine;
            if out.steady && sine == 0.0 {
                sum += noise * noise;
            }
            (out.gain[m], out.noise[m], out.sine[m]) = (held, noise, sine);
        }
        let boost = sqrt(sum_wanted / sum).min(1.584_893_2);
        for m in range {
            out.gain[m] *= boost;
            out.noise[m] *= boost;
            out.sine[m] *= boost;
        }
    }
}

/// Sum of squared magnitudes.
#[inline(always)]
fn energy(re: &[f32], im: &[f32]) -> f32 {
    correlate(re, im, re, im).0
}

/// `sum of a * conj(b)`, real and imaginary parts.
#[inline(always)]
fn correlate(ar: &[f32], ai: &[f32], br: &[f32], bi: &[f32]) -> (f32, f32) {
    let n = ar.len().min(ai.len()).min(br.len()).min(bi.len());
    let mut sr = [0.0f32; 8];
    let mut si = [0.0f32; 8];
    let whole = n / 8 * 8;
    let mut at = 0;
    while at < whole {
        let (a, b) = (&ar[at..at + 8], &ai[at..at + 8]);
        let (c, d) = (&br[at..at + 8], &bi[at..at + 8]);
        for l in 0..8 {
            sr[l] += a[l] * c[l] + b[l] * d[l];
            si[l] += b[l] * c[l] - a[l] * d[l];
        }
        at += 8;
    }
    for (l, i) in (whole..n).enumerate() {
        sr[l] += ar[i] * br[i] + ai[i] * bi[i];
        si[l] += ai[i] * br[i] - ar[i] * bi[i];
    }
    (sr.iter().sum(), si.iter().sum())
}

/// Second-order prediction of a band from its last two samples (4.6.18.6.2): the two complex
/// coefficients.
#[inline(always)]
fn predictor(re: &[f32; ROW], im: &[f32; ROW]) -> [f32; 4] {
    const N: usize = ROW - 2;
    // The sums over n of x[n] * conj(x[n - 1]) and of x[n] * conj(x[n - 2]).
    let (p01r, p01i) = correlate(&re[2..], &im[2..], &re[1..=N], &im[1..=N]);
    let (p02r, p02i) = correlate(&re[2..], &im[2..], &re[..N], &im[..N]);
    let (p01r, p01i) = (f64::from(p01r), f64::from(p01i));
    let (p02r, p02i) = (f64::from(p02r), f64::from(p02i));
    // The sums that start a sample earlier differ from these at their ends.
    let product = |a: usize, b: usize| {
        let (ar, ai, br, bi) = (f64::from(re[a]), f64::from(im[a]), f64::from(re[b]), f64::from(im[b]));
        (ar * br + ai * bi, ai * br - ar * bi)
    };
    let ((hr, hi), (tr, ti)) = (product(1, 0), product(ROW - 1, ROW - 2));
    let (p12r, p12i) = (p01r + hr - tr, p01i + hi - ti);
    let middle = f64::from(energy(&re[1..=N - 1], &im[1..=N - 1]));
    let (p11, p22) = (middle + product(N, N).0, middle + product(0, 0).0);
    let d = p22 * p11 - (p12r * p12r + p12i * p12i) / (1.0 + 1e-6);
    let (a1r, a1i) = if d == 0.0 {
        (0.0, 0.0)
    } else {
        (
            (p01r * p12r - p01i * p12i - p02r * p11) / d,
            (p01r * p12i + p01i * p12r - p02i * p11) / d,
        )
    };
    let (a0r, a0i) = if p11 == 0.0 {
        (0.0, 0.0)
    } else {
        (
            -(p01r + a1r * p12r + a1i * p12i) / p11,
            -(p01i + a1i * p12r - a1r * p12i) / p11,
        )
    };
    if a0r * a0r + a0i * a0i >= 16.0 || a1r * a1r + a1i * a1i >= 16.0 {
        return [0.0; 4];
    }
    [a0r as f32, a0i as f32, a1r as f32, a1i as f32]
}
