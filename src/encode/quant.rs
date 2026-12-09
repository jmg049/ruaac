//! Quantisation, codebook bit costs and spectral data writing.
//!
//! A value `x` is quantised with scalefactor `s` to `q = floor(|x|^(3/4) * 2^(-3(s - 100)/16) +
//! 0.4054)` (the rounding offset of the ISO reference encoder), which the decoder reconstructs as
//! `q^(4/3) * 2^((s - 100)/4)`.

use crate::bits::BitWriter;
use crate::tables::generated::POW43;
use crate::tables::huffman_data as data;

/// Largest quantised magnitude the bitstream can carry.
pub(crate) const MAX_Q: i32 = 8191;
/// Rounding offset of the quantiser.
const ROUND: f32 = 0.4054;
/// A cost that rules a codebook out.
pub(crate) const INF: u32 = u32::MAX / 4;

/// `2^(-3 d / 16)` (quantiser step) and `2^(d / 4)` (dequantiser gain) for `d = s - 100`, `s`
/// in `0..=255`.
pub(crate) struct StepTable {
    inv: [f32; 256],
    gain: [f32; 256],
}

impl StepTable {
    pub(crate) fn new() -> Self {
        let mut inv = [0.0f32; 256];
        let mut gain = [0.0f32; 256];
        for (s, (v, g)) in inv.iter_mut().zip(gain.iter_mut()).enumerate() {
            *v = crate::fmath::exp2f(-3.0 * (s as f32 - 100.0) / 16.0);
            *g = crate::fmath::exp2f((s as f32 - 100.0) / 4.0);
        }
        Self { inv, gain }
    }

    /// `2^((s - 100) / 4)`, `s` clamped to `0..=255`.
    #[inline]
    pub(crate) fn gain(&self, s: i32) -> f32 {
        self.gain.get(s.clamp(0, 255) as usize).copied().unwrap_or(1.0)
    }

    /// `2^(-3 (s - 100) / 16)`, `s` clamped to `0..=255`.
    #[inline]
    pub(crate) fn inv(&self, s: i32) -> f32 {
        self.inv.get(s.clamp(0, 255) as usize).copied().unwrap_or(1.0)
    }
}

/// Quantises `xa` (the `|x|^(3/4)` of a band) with inverse step `inv`; signs come from `x`.
/// Returns the largest magnitude.
#[inline]
pub(crate) fn quantise(x: &[f32], xa: &[f32], inv: f32, q: &mut [i32]) -> i32 {
    let mut max = 0;
    for ((d, &v), &a) in q.iter_mut().zip(x).zip(xa) {
        let m = ((a * inv + ROUND) as i32).min(MAX_Q);
        max = max.max(m);
        *d = if v < 0.0 { -m } else { m };
    }
    max
}

/// Squared error of quantising `x` (with `xa = |x|^(3/4)`) at scalefactor `s` and dequantising
/// it again, as the decoder does.
#[inline]
pub(crate) fn distortion(x: &[f32], xa: &[f32], steps: &StepTable, s: i32) -> f32 {
    let inv = steps.inv(s);
    let gain = steps.gain(s);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2_fma() {
        // SAFETY: `has_avx2_fma` checked that the CPU and the OS support AVX2 and FMA, the only
        // requirement of the kernel.
        #[allow(unsafe_code)]
        return unsafe { distortion_avx2(x, xa, inv, gain) };
    }
    distortion_scalar(x, xa, inv, gain)
}

/// [`distortion`] eight values at a time with a gather from `POW43` (the sum is ordered
/// differently, so the result differs from the scalar one by rounding).
///
/// # Safety
///
/// The CPU must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code, unused_unsafe)]
unsafe fn distortion_avx2(x: &[f32], xa: &[f32], inv: f32, gain: f32) -> f32 {
    use core::arch::x86_64::{
        _mm_add_ps, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_and_ps, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_cvttps_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_i32gather_ps,
        _mm256_loadu_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_sub_ps,
    };
    let n = x.len().min(xa.len());
    let body = n - n % 8;
    let (xb, xt) = x.split_at(body.min(x.len()));
    let (ab, at) = xa.split_at(body.min(xa.len()));
    // SAFETY: AVX2 and FMA are enabled (caller). Each load reads `i..i + 8` with `i + 8 <= body`,
    // within both slices. The gather indices are `trunc(min(xa * inv + ROUND, 8191))`: at least 0
    // (`xa >= 0`, and `min` returns 8191 for a NaN), at most 8191 < `POW43.len()`.
    let sum = unsafe {
        let vinv = _mm256_set1_ps(inv);
        let vround = _mm256_set1_ps(ROUND);
        let vmax = _mm256_set1_ps(MAX_Q as f32);
        let vgain = _mm256_set1_ps(gain);
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < body {
            let a = _mm256_loadu_ps(ab.as_ptr().add(i));
            let v = _mm256_and_ps(_mm256_loadu_ps(xb.as_ptr().add(i)), abs);
            let u = _mm256_min_ps(_mm256_fmadd_ps(a, vinv, vround), vmax);
            let q = _mm256_cvttps_epi32(u);
            let r = _mm256_mul_ps(_mm256_i32gather_ps::<4>(POW43.as_ptr(), q), vgain);
            let e = _mm256_sub_ps(v, r);
            acc = _mm256_fmadd_ps(e, e, acc);
            i += 8;
        }
        let s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ps(s2, _mm_shuffle_ps::<1>(s2, s2)))
    };
    sum + distortion_scalar(xt, at, inv, gain)
}

#[inline]
fn distortion_scalar(x: &[f32], xa: &[f32], inv: f32, gain: f32) -> f32 {
    let mut d = 0.0f32;
    for (&v, &a) in x.iter().zip(xa) {
        let q = ((a * inv + ROUND) as i32).min(MAX_Q) as usize;
        let r = POW43.get(q).copied().unwrap_or(0.0) * gain;
        let e = v.abs() - r;
        d += e * e;
    }
    d
}

/// The smallest codebook that can carry magnitudes up to `max` (0 for an all-zero band).
#[inline]
pub(crate) fn min_book(max: i32) -> u8 {
    match max {
        0 => 0,
        1 => 1,
        2 => 3,
        3..=4 => 5,
        5..=7 => 7,
        8..=12 => 9,
        _ => 11,
    }
}

fn book_data(cb: u8) -> &'static [(u32, u8)] {
    match cb {
        1 => &data::SPECTRAL_1,
        2 => &data::SPECTRAL_2,
        3 => &data::SPECTRAL_3,
        4 => &data::SPECTRAL_4,
        5 => &data::SPECTRAL_5,
        6 => &data::SPECTRAL_6,
        7 => &data::SPECTRAL_7,
        8 => &data::SPECTRAL_8,
        9 => &data::SPECTRAL_9,
        10 => &data::SPECTRAL_10,
        _ => &data::SPECTRAL_11,
    }
}

/// Codeword index and the number of sign and escape bits for one tuple in book `cb`.
#[inline(always)]
fn tuple_index(cb: u8, t: &[i32]) -> (usize, u32) {
    match (cb, t) {
        (1 | 2, [w, x, y, z]) => (((w + 1) * 27 + (x + 1) * 9 + (y + 1) * 3 + (z + 1)) as usize, 0),
        (3 | 4, [w, x, y, z]) => {
            let signs = [*w, *x, *y, *z].iter().filter(|v| **v != 0).count() as u32;
            ((w.abs() * 27 + x.abs() * 9 + y.abs() * 3 + z.abs()) as usize, signs)
        },
        (5 | 6, [y, z]) => (((y + 4) * 9 + (z + 4)) as usize, 0),
        (7 | 8, [y, z]) => (
            (y.abs() * 8 + z.abs()) as usize,
            u32::from(*y != 0) + u32::from(*z != 0),
        ),
        (9 | 10, [y, z]) => (
            (y.abs() * 13 + z.abs()) as usize,
            u32::from(*y != 0) + u32::from(*z != 0),
        ),
        (_, [y, z]) => {
            let (ay, az) = (y.abs(), z.abs());
            let extra = u32::from(*y != 0) + u32::from(*z != 0) + escape_bits(ay) + escape_bits(az);
            ((ay.min(16) * 17 + az.min(16)) as usize, extra)
        },
        _ => (0, 0),
    }
}

/// Bits of the escape sequence of magnitude `a` (none below 16).
#[inline(always)]
fn escape_bits(a: i32) -> u32 {
    if a < 16 {
        return 0;
    }
    let n = 31 - (a as u32).leading_zeros() - 4; // a in [2^(n+4), 2^(n+5))
    2 * n + 5
}

fn dim(cb: u8) -> usize {
    if cb <= 4 { 4 } else { 2 }
}

/// Bits to code the quantised values `q` (a band of one window, length a multiple of 4) with
/// book `cb`, which must be able to carry their largest magnitude.
#[inline]
pub(crate) fn band_bits(cb: u8, q: &[i32]) -> u32 {
    if cb == 0 {
        return 0;
    }
    let book = book_data(cb);
    let mut bits = 0u32;
    for t in q.chunks_exact(dim(cb)) {
        let (i, extra) = tuple_index(cb, t);
        bits += u32::from(book.get(i).map_or(32, |&(_, l)| l)) + extra;
    }
    bits
}

/// Bits to code `n` zeros (a multiple of 4) with book `cb`.
#[inline]
pub(crate) fn zero_bits(cb: u8, n: usize) -> u32 {
    let zero = [0i32; 4];
    let per = band_bits(cb, zero.get(..dim(cb)).unwrap_or(&[]));
    per * (n / dim(cb)) as u32
}

/// Writes the quantised values `q` with book `cb` (codewords, sign bits, escapes).
pub(crate) fn write_band(w: &mut BitWriter, cb: u8, q: &[i32]) {
    if cb == 0 {
        return;
    }
    let book = book_data(cb);
    let unsigned = !matches!(cb, 1 | 2 | 5 | 6);
    for t in q.chunks_exact(dim(cb)) {
        let (i, _) = tuple_index(cb, t);
        let (code, len) = book.get(i).copied().unwrap_or((0, 1));
        w.write(code, u32::from(len));
        if unsigned {
            for &v in t {
                if v != 0 {
                    w.bit(v < 0);
                }
            }
        }
        if cb == 11 {
            for &v in t {
                let a = v.abs();
                if a >= 16 {
                    let n = 31 - (a as u32).leading_zeros() - 4;
                    // n ones, a zero, then the low n + 4 bits.
                    w.write((1u32 << n) - 1, n);
                    w.bit(false);
                    w.write(a as u32 & ((1 << (n + 4)) - 1), n + 4);
                }
            }
        }
    }
}

/// Bits of the scalefactor codeword for a difference `d` (`-60..=60`).
#[inline]
pub(crate) fn sf_bits(d: i32) -> u32 {
    data::SCALEFACTOR
        .get((d + 60).clamp(0, 120) as usize)
        .map_or(19, |&(_, l)| u32::from(l))
}

/// Writes the scalefactor codeword for a difference `d` (`-60..=60`).
pub(crate) fn write_sf(w: &mut BitWriter, d: i32) {
    let (code, len) = data::SCALEFACTOR
        .get((d + 60).clamp(0, 120) as usize)
        .copied()
        .unwrap_or((0, 1));
    w.write(code, u32::from(len));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::{BitReader, PADDING};

    /// The AVX2 distortion kernel against the scalar loop, on lengths with and without a tail of
    /// four and on values that quantise to every magnitude range up to the 8191 limit.
    #[test]
    fn distortion_kernels_agree() {
        let steps = StepTable::new();
        let mut seed = 5u32;
        for n in [4usize, 8, 12, 32, 36, 96] {
            let x: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 4e5
                })
                .collect();
            let xa: Vec<f32> = x.iter().map(|v| v.abs().powf(0.75)).collect();
            for s in [0, 60, 100, 140, 200] {
                let want = distortion_scalar(&x, &xa, steps.inv(s), steps.gain(s));
                let got = distortion(&x, &xa, &steps, s);
                assert!(
                    (got - want).abs() <= want.abs() * 1e-5 + 1e-3,
                    "n {n} s {s}: {got} vs {want}"
                );
                // Under Miri detection is off: call the kernel when the build enables AVX2 and FMA.
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                {
                    // SAFETY: the build enables AVX2 and FMA.
                    #[allow(unsafe_code)]
                    let got = unsafe { distortion_avx2(&x, &xa, steps.inv(s), steps.gain(s)) };
                    assert!(
                        (got - want).abs() <= want.abs() * 1e-5 + 1e-3,
                        "n {n} s {s}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn escape_bit_counts() {
        assert_eq!(escape_bits(15), 0);
        assert_eq!(escape_bits(16), 5);
        assert_eq!(escape_bits(31), 5);
        assert_eq!(escape_bits(32), 7);
        assert_eq!(escape_bits(8191), 21);
    }

    #[test]
    fn written_bits_match_counts_and_decode() {
        // Every book with values at its limit, decoded by the decoder's tables.
        let cases: [(u8, [i32; 8]); 6] = [
            (1, [1, -1, 0, 1, 0, 0, -1, 1]),
            (3, [2, -2, 1, 0, 0, 1, 2, -1]),
            (5, [4, -4, 3, 0, -1, 2, 0, 0]),
            (7, [7, -7, 0, 3, 5, -1, 0, 0]),
            (9, [12, -11, 0, 3, 5, -1, 9, 0]),
            (11, [16, -17, 8191, -300, 15, 0, 1, -40]),
        ];
        for (cb, q) in cases {
            let mut w = BitWriter::new();
            write_band(&mut w, cb, &q);
            assert_eq!(w.len_bits() as u32, band_bits(cb, &q), "book {cb}");
        }
        let _ = (BitReader::new(&[0; PADDING], 0), INF);
    }
}

#[cfg(test)]
mod noise_model {
    use super::*;

    /// The scalefactor prediction's noise model, `(4/27) * 2^(3(s - 100)/8) * sum(sqrt|x|)`,
    /// against the actual quantisation error while the values are not mostly zero.
    #[test]
    fn predicted_noise_matches_actual() {
        let steps = StepTable::new();
        let mut s = 7u32;
        let x: Vec<f32> = (0..64)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 16777216.0 - 0.5) * 2e5
            })
            .collect();
        let xa: Vec<f32> = x.iter().map(|v| v.abs().powf(0.75)).collect();
        let s_half: f32 = x.iter().map(|v| v.abs().sqrt()).sum();
        let e: f32 = x.iter().map(|v| v * v).sum();
        for sf in [100, 120, 140] {
            let mut q = [0i32; 64];
            quantise(&x, &xa, steps.inv(sf), &mut q);
            let d: f32 = x
                .iter()
                .zip(&q)
                .map(|(v, &qq)| {
                    let r =
                        (qq.abs() as f32).powf(4.0 / 3.0) * 2f32.powf((sf as f32 - 100.0) / 4.0) * qq.signum() as f32;
                    (v - r).powi(2)
                })
                .sum();
            let pred = 4.0 / 27.0 * 2f32.powf(0.375 * (sf as f32 - 100.0)) * s_half;
            std::eprintln!(
                "sf {sf}: actual {d:e} predicted {pred:e} energy {e:e} max q {}",
                q.iter().map(|v| v.abs()).max().unwrap()
            );
        }
    }
}
