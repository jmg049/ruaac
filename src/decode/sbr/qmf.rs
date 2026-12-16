//! The QMF banks of SBR (ISO/IEC 14496-3 4.6.18.4): 32-band analysis, 64-band synthesis and the
//! 32-band synthesis that keeps the core's rate.
//!
//! A frame is 32 time slots. Subband samples are stored band by band, each band's slots together,
//! so the transforms run over eight slots at once and need no transposition there.

// Loops run over fixed-size arrays with bounds given by the constants of this module.
#![allow(clippy::indexing_slicing)]

use super::{eight, times, transpose};
use crate::tables::sbr_data::QMF_WINDOW;
use crate::tables::sbr_generated as t;

/// Time slots in one frame.
pub(super) const SLOTS: usize = 32;
/// Slots a subband buffer holds: one frame and eight slots of overlap.
pub(super) const ROW: usize = SLOTS + 8;
/// Slots transformed together.
const LANES: usize = 8;
/// Core samples the analysis window reaches back.
pub(super) const ANALYSIS_HISTORY: usize = 288;
/// Slots the synthesis window reaches back.
const SYNTHESIS_HISTORY: usize = 9;

type Lane = [f32; LANES];

/// Complex subband samples: `re[band][slot]`.
pub(super) struct Bands<const N: usize> {
    pub(super) re: [[f32; ROW]; N],
    pub(super) im: [[f32; ROW]; N],
}

impl<const N: usize> Bands<N> {
    pub(super) const fn new() -> Self {
        Self {
            re: [[0.0; ROW]; N],
            im: [[0.0; ROW]; N],
        }
    }
}

/// Every second window coefficient, reversed within each block of 64, for the analysis.
static ANALYSIS_WINDOW: [[f32; 64]; 5] = {
    let mut w = [[0.0; 64]; 5];
    let mut j = 0;
    while j < 5 {
        let mut m = 0;
        while m < 64 {
            w[j][m] = QMF_WINDOW[2 * (63 - m + 64 * j)];
            m += 1;
        }
        j += 1;
    }
    w
};

/// Every second window coefficient, for the 32-band synthesis.
static WINDOW32: [f32; 320] = {
    let mut w = [0.0; 320];
    let mut n = 0;
    while n < 320 {
        w[n] = QMF_WINDOW[2 * n];
        n += 1;
    }
    w
};

/// One radix-4 stage of a Stockham transform of `N` points, for a stage of `n` points with stride
/// `s = N / n`, over eight slots at once. The sign of the exponent is positive.
#[inline(always)]
fn stage4<const N: usize>(from: &[[Lane; N]; 2], to: &mut [[Lane; N]; 2], n: usize) {
    let (s, quarter, step) = (N / n, n / 4, 64 / n);
    let ([from_re, from_im], [to_re, to_im]) = (from, to);
    for p in 0..quarter {
        let (j1, j2, j3) = (p * step, 2 * p * step, 3 * p * step);
        let (r1, i1) = (t::FFT_TW_RE[j1], t::FFT_TW_IM[j1]);
        let (r2, i2) = (t::FFT_TW_RE[j2], t::FFT_TW_IM[j2]);
        let (r3, i3) = (t::FFT_TW_RE[j3], t::FFT_TW_IM[j3]);
        for q in 0..s {
            let at = q + s * p;
            let hop = s * quarter;
            let (ar, ai) = (from_re[at], from_im[at]);
            let (br, bi) = (from_re[at + hop], from_im[at + hop]);
            let (cr, ci) = (from_re[at + 2 * hop], from_im[at + 2 * hop]);
            let (dr, di) = (from_re[at + 3 * hop], from_im[at + 3 * hop]);
            let mut y = [[0.0f32; LANES]; 8];
            for l in 0..LANES {
                let (acr, aci) = (ar[l] + cr[l], ai[l] + ci[l]);
                let (amr, ami) = (ar[l] - cr[l], ai[l] - ci[l]);
                let (bdr, bdi) = (br[l] + dr[l], bi[l] + di[l]);
                // i * (b - d)
                let (jr, ji) = (di[l] - bi[l], br[l] - dr[l]);
                let (ur, ui) = (amr + jr, ami + ji);
                let (vr, vi) = (acr - bdr, aci - bdi);
                let (wr, wi) = (amr - jr, ami - ji);
                y[0][l] = acr + bdr;
                y[1][l] = aci + bdi;
                y[2][l] = r1 * ur - i1 * ui;
                y[3][l] = r1 * ui + i1 * ur;
                y[4][l] = r2 * vr - i2 * vi;
                y[5][l] = r2 * vi + i2 * vr;
                y[6][l] = r3 * wr - i3 * wi;
                y[7][l] = r3 * wi + i3 * wr;
            }
            let at = q + 4 * s * p;
            (to_re[at], to_im[at]) = (y[0], y[1]);
            (to_re[at + s], to_im[at + s]) = (y[2], y[3]);
            (to_re[at + 2 * s], to_im[at + 2 * s]) = (y[4], y[5]);
            (to_re[at + 3 * s], to_im[at + 3 * s]) = (y[6], y[7]);
        }
    }
}

/// The last stage for 32 points: radix 2, with stride 16.
#[inline(always)]
fn stage2(from: &[[Lane; 32]; 2], to: &mut [[Lane; 32]; 2]) {
    for (from, to) in from.iter().zip(to) {
        for q in 0..16 {
            let (a, b) = (from[q], from[q + 16]);
            for l in 0..LANES {
                to[q][l] = a[l] + b[l];
                to[q + 16][l] = a[l] - b[l];
            }
        }
    }
}

/// `sum over n of x[n] * exp(2*pi*i*n*k/64)` into `y`, over eight slots at once. Overwrites `x`.
#[inline(always)]
fn fft64(x: &mut [[Lane; 64]; 2], y: &mut [[Lane; 64]; 2]) {
    stage4(x, y, 64);
    stage4(y, x, 16);
    stage4(x, y, 4);
}

/// As [`fft64`], for 32 points.
#[inline(always)]
fn fft32(x: &mut [[Lane; 32]; 2], y: &mut [[Lane; 32]; 2]) {
    stage4(x, y, 32);
    stage4(y, x, 8);
    stage2(x, y);
}

/// Analyses one frame of 1024 core samples into 32 bands, written to slots 8 to 39 of `out`.
/// `history` holds the samples before `input` and is moved on.
#[inline(always)]
fn analysis_impl(history: &mut [f32; ANALYSIS_HISTORY], input: &[f32; 1024], out: &mut Bands<32>) {
    let mut line = [0.0f32; ANALYSIS_HISTORY + 1024];
    line[..ANALYSIS_HISTORY].copy_from_slice(history);
    line[ANALYSIS_HISTORY..].copy_from_slice(input);
    history.copy_from_slice(&line[1024..]);

    let mut x = [[[0.0f32; LANES]; 32]; 2];
    let mut y = x;
    for batch in 0..SLOTS / LANES {
        let mut folded = [[0.0f32; 64]; LANES];
        for (l, u) in folded.iter_mut().enumerate() {
            // The newest sample of the slot is the first of the standard's reversed buffer.
            let end = ANALYSIS_HISTORY + 32 * (batch * LANES + l + 1);
            for (b, u) in u.chunks_exact_mut(LANES).enumerate() {
                let at = LANES * b;
                let mut sum = [0.0f32; LANES];
                for (j, window) in ANALYSIS_WINDOW.iter().enumerate() {
                    let p = times(&eight(&line, end - 64 * (j + 1) + at), &eight(window, at));
                    for l in 0..LANES {
                        sum[l] += p[l];
                    }
                }
                u.copy_from_slice(&sum);
            }
        }
        let mut u = [[0.0f32; LANES]; 64];
        for (b, u) in u.chunks_exact_mut(LANES).enumerate() {
            let mut rows = [[0.0f32; LANES]; LANES];
            for (row, folded) in rows.iter_mut().zip(&folded) {
                *row = eight(folded, LANES * b);
            }
            u.copy_from_slice(&transpose(&rows));
        }
        // The 64 real values fold into 32 complex ones; `u` is reversed.
        for n in 0..32 {
            let (a, b) = (u[63 - n], u[31 - n]);
            let (pr, pi) = (t::ROT64_RE[n], t::ROT64_IM[n]);
            for l in 0..LANES {
                x[0][n][l] = a[l] * pr - b[l] * pi;
                x[1][n][l] = a[l] * pi + b[l] * pr;
            }
        }
        fft32(&mut x, &mut y);
        let first = 8 + batch * LANES;
        for k in 0..32 {
            // Even bands come straight from the transform, odd ones from its mirror image.
            let (m, sign) = if k % 2 == 0 { (k / 2, 1.0) } else { ((63 - k) / 2, -1.0) };
            let (pr, pi) = (t::ANALYSIS_POST_RE[k], t::ANALYSIS_POST_IM[k]);
            for l in 0..LANES {
                let (r, i) = (y[0][m][l], sign * y[1][m][l]);
                out.re[k][first + l] = r * pr - i * pi;
                out.im[k][first + l] = r * pi + i * pr;
            }
        }
    }
}

/// Synthesises one frame from the first 32 slots of `bands`, 64 samples a slot.
#[inline(always)]
fn synthesis_impl(state: &mut Synthesis, bands: &Bands<64>, out: &mut [f32; 2048]) {
    let mut x = [[[0.0f32; LANES]; 64]; 2];
    let mut y = x;
    for batch in 0..SLOTS / LANES {
        let first = batch * LANES;
        for m in 0..64 {
            let (k, sign) = if m < 32 { (2 * m, 1.0) } else { (127 - 2 * m, -1.0) };
            let (pr, pi) = (t::SYNTHESIS_PRE_RE[k], t::SYNTHESIS_PRE_IM[k]);
            for l in 0..LANES {
                let (r, i) = (bands.re[k][first + l], bands.im[k][first + l]);
                x[0][m][l] = r * pr - i * pi;
                x[1][m][l] = sign * (r * pi + i * pr);
            }
        }
        fft64(&mut x, &mut y);
        for n in 0..64 {
            let (pr, pi) = (t::ROT128_RE[n], t::ROT128_IM[n]);
            for l in 0..LANES {
                let (r, i) = (y[0][n][l], y[1][n][l]);
                y[0][n][l] = r * pr - i * pi;
                y[1][n][l] = -(r * pi + i * pr);
            }
        }
        for (c, part) in y.iter().enumerate() {
            for (b, block) in part.chunks_exact(LANES).enumerate() {
                let mut rows = [[0.0f32; LANES]; LANES];
                rows.copy_from_slice(block);
                let columns = transpose(&rows);
                let at = 64 * c + LANES * b;
                for (v, column) in state.v[SYNTHESIS_HISTORY + first..].iter_mut().zip(&columns) {
                    v[at..at + LANES].copy_from_slice(column);
                }
            }
        }
    }
    for (s, out) in out.chunks_exact_mut(64).enumerate() {
        for (at, out) in out.chunks_exact_mut(LANES).enumerate() {
            let at = at * LANES;
            let mut sum = [0.0f32; LANES];
            for j in 0..5 {
                let slot = SYNTHESIS_HISTORY + s - 2 * j;
                let a = times(&eight(&state.v[slot], at), &eight(&QMF_WINDOW, 128 * j + at));
                let b = times(
                    &eight(&state.v[slot - 1], 64 + at),
                    &eight(&QMF_WINDOW, 128 * j + 64 + at),
                );
                for l in 0..LANES {
                    sum[l] += a[l] + b[l];
                }
            }
            out.copy_from_slice(&sum);
        }
    }
    state.advance();
}

/// As [`synthesis_impl`], for the lower 32 bands at half the rate: every second sample, 32 a slot.
#[inline(always)]
fn synthesis32_impl(state: &mut Synthesis, bands: &Bands<64>, out: &mut [f32; 1024]) {
    let mut x = [[[0.0f32; LANES]; 32]; 2];
    let mut y = x;
    for batch in 0..SLOTS / LANES {
        let first = batch * LANES;
        for m in 0..32 {
            let (k, sign) = if m < 16 { (2 * m, 1.0) } else { (63 - 2 * m, -1.0) };
            let (pr, pi) = (t::SYNTHESIS_PRE_RE[k], t::SYNTHESIS_PRE_IM[k]);
            for l in 0..LANES {
                let (r, i) = (bands.re[k][first + l], bands.im[k][first + l]);
                x[0][m][l] = r * pr - i * pi;
                x[1][m][l] = sign * (r * pi + i * pr);
            }
        }
        fft32(&mut x, &mut y);
        for n in 0..32 {
            let (pr, pi) = (t::ROT64_RE[n], t::ROT64_IM[n]);
            for l in 0..LANES {
                let (r, i) = (y[0][n][l], y[1][n][l]);
                y[0][n][l] = r * pr - i * pi;
                y[1][n][l] = -(r * pi + i * pr);
            }
        }
        for (c, part) in y.iter().enumerate() {
            for (b, block) in part.chunks_exact(LANES).enumerate() {
                let mut rows = [[0.0f32; LANES]; LANES];
                rows.copy_from_slice(block);
                let columns = transpose(&rows);
                let at = 32 * c + LANES * b;
                for (v, column) in state.v[SYNTHESIS_HISTORY + first..].iter_mut().zip(&columns) {
                    v[at..at + LANES].copy_from_slice(column);
                }
            }
        }
    }
    for (s, out) in out.chunks_exact_mut(32).enumerate() {
        for (at, out) in out.chunks_exact_mut(LANES).enumerate() {
            let at = at * LANES;
            let mut sum = [0.0f32; LANES];
            for j in 0..5 {
                let slot = SYNTHESIS_HISTORY + s - 2 * j;
                let a = times(&eight(&state.v[slot], at), &eight(&WINDOW32, 64 * j + at));
                let b = times(&eight(&state.v[slot - 1], 32 + at), &eight(&WINDOW32, 64 * j + 32 + at));
                for l in 0..LANES {
                    sum[l] += a[l] + b[l];
                }
            }
            out.copy_from_slice(&sum);
        }
    }
    state.advance();
}

/// State of one channel's synthesis bank.
pub(super) struct Synthesis {
    /// The transformed slots: nine of history, then the frame's.
    v: [[f32; 128]; SYNTHESIS_HISTORY + SLOTS],
}

impl Synthesis {
    pub(super) const fn new() -> Self {
        Self {
            v: [[0.0; 128]; SYNTHESIS_HISTORY + SLOTS],
        }
    }

    fn advance(&mut self) {
        self.v.copy_within(SLOTS.., 0);
    }
}

dispatch!(
    /// Analyses one frame of core samples into 32 bands, in slots 8 to 39 of `out`.
    analysis, analysis_avx2, analysis_impl,
    (history: &mut [f32; ANALYSIS_HISTORY], input: &[f32; 1024], out: &mut Bands<32>)
);
dispatch!(
    /// Synthesises one frame at twice the core's rate.
    synthesis, synthesis_avx2, synthesis_impl,
    (state: &mut Synthesis, bands: &Bands<64>, out: &mut [f32; 2048])
);
dispatch!(
    /// Synthesises one frame at the core's rate from the lower 32 bands.
    synthesis32, synthesis32_avx2, synthesis32_impl,
    (state: &mut Synthesis, bands: &Bands<64>, out: &mut [f32; 1024])
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The analysis against the formula of 4.6.18.4.1, and the synthesis against 4.6.18.4.2 by the
    /// pair's near-perfect reconstruction.
    #[test]
    fn analysis_matches_the_definition() {
        let input: [f32; 1024] = core::array::from_fn(|n| ((n * n % 97) as f32 / 97.0) - 0.5);
        let mut history = [0.0; ANALYSIS_HISTORY];
        let mut bands = Bands::<32>::new();
        analysis(&mut history, &input, &mut bands);
        for slot in [0usize, 7, 12, 31] {
            let newest = 32 * (slot + 1) - 1;
            for k in [0usize, 1, 2, 17, 30, 31] {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for n in 0..64 {
                    let u: f64 = (0..5)
                        .filter_map(|j| {
                            let s = input.get(newest.checked_sub(n + 64 * j)?)?;
                            Some(f64::from(*s) * f64::from(QMF_WINDOW[2 * (n + 64 * j)]))
                        })
                        .sum();
                    let a = core::f64::consts::PI / 64.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 0.5);
                    re += 2.0 * u * a.cos();
                    im += 2.0 * u * a.sin();
                }
                let (r, i) = (bands.re[k][8 + slot], bands.im[k][8 + slot]);
                assert!((f64::from(r) / 32768.0 - re).abs() < 1e-5, "{slot} {k}");
                assert!((f64::from(i) / 32768.0 - im).abs() < 1e-5, "{slot} {k}");
            }
        }
    }

    /// A tone through both banks comes back at either rate, delayed and unchanged.
    #[test]
    #[cfg_attr(miri, ignore = "slow")]
    fn banks_reconstruct() {
        let mut history = [0.0; ANALYSIS_HISTORY];
        let mut low = Bands::<32>::new();
        let mut all = Bands::<64>::new();
        let (mut wide, mut same) = (Synthesis::new(), Synthesis::new());
        let w = 0.21f64;
        let tone = |n: f64| (w * n).sin() as f32;
        let (mut a, mut b) = ([0.0; 2048], [0.0; 1024]);
        for frame in 0..3 {
            let input: [f32; 1024] = core::array::from_fn(|n| tone((frame * 1024 + n) as f64));
            analysis(&mut history, &input, &mut low);
            for k in 0..32 {
                all.re[k][..SLOTS].copy_from_slice(&low.re[k][8..]);
                all.im[k][..SLOTS].copy_from_slice(&low.im[k][8..]);
            }
            synthesis(&mut wide, &all, &mut a);
            synthesis32(&mut same, &all, &mut b);
        }
        // The delay that fits best, in core samples.
        let fit = |out: &[f32], step: f64| {
            (28_000..30_000)
                .map(|d| {
                    let d = f64::from(d) / 100.0;
                    let err = out
                        .iter()
                        .enumerate()
                        .map(|(n, &v)| (v - tone(2048.0 + n as f64 * step - d)).abs())
                        .fold(0.0f32, f32::max);
                    (d, err)
                })
                .min_by(|x, y| x.1.total_cmp(&y.1))
                .unwrap_or_default()
        };
        let (d, err) = fit(&a, 0.5);
        assert!(err < 2e-3, "{d} {err}");
        let (d, err) = fit(&b, 1.0);
        assert!(err < 2e-3, "{d} {err}");
    }
}
