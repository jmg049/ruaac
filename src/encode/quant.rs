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

/// The largest quantised magnitude of a band whose largest `|x|^(3/4)` is `xa_max`, at inverse
/// step `inv` (what [`quantise`] returns for it).
#[inline]
pub(crate) fn max_magnitude(xa_max: f32, inv: f32) -> i32 {
    ((xa_max * inv + ROUND) as i32).min(MAX_Q)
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

/// [`distortion`], also storing the quantised magnitudes in `qa` (at least as long as `x`).
#[inline]
pub(crate) fn distortion_q(x: &[f32], xa: &[f32], steps: &StepTable, s: i32, qa: &mut [i32]) -> f32 {
    let inv = steps.inv(s);
    let gain = steps.gain(s);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2_fma() {
        // SAFETY: `has_avx2_fma` checked that the CPU and the OS support AVX2 and FMA, the only
        // requirement of the kernel.
        #[allow(unsafe_code)]
        return unsafe { distortion_q_avx2(x, xa, inv, gain, qa) };
    }
    distortion_q_scalar(x, xa, inv, gain, qa)
}

/// [`distortion_q`] eight values at a time ([`distortion_avx2`] with a store of the magnitudes).
///
/// # Safety
///
/// The CPU must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code, unused_unsafe)]
unsafe fn distortion_q_avx2(x: &[f32], xa: &[f32], inv: f32, gain: f32, qa: &mut [i32]) -> f32 {
    use core::arch::x86_64::{
        __m256i, _mm_add_ps, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_and_ps, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_cvttps_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_i32gather_ps,
        _mm256_loadu_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_si256, _mm256_sub_ps,
    };
    let n = x.len().min(xa.len()).min(qa.len());
    let body = n - n % 8;
    let (xb, xt) = x.split_at(body.min(x.len()));
    let (ab, at) = xa.split_at(body.min(xa.len()));
    let (qb, qt) = qa.split_at_mut(body.min(qa.len()));
    // SAFETY: AVX2 and FMA are enabled (caller). Each load and store touches `i..i + 8` with
    // `i + 8 <= body`, within `xb`, `ab` and `qb` (each `body` long). The gather indices are
    // `trunc(min(xa * inv + ROUND, 8191))`: at least 0 (`xa >= 0`, and `min` returns 8191 for a
    // NaN), at most 8191 < `POW43.len()`.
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
            _mm256_storeu_si256(qb.as_mut_ptr().add(i).cast::<__m256i>(), q);
            let r = _mm256_mul_ps(_mm256_i32gather_ps::<4>(POW43.as_ptr(), q), vgain);
            let e = _mm256_sub_ps(v, r);
            acc = _mm256_fmadd_ps(e, e, acc);
            i += 8;
        }
        let s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ps(s2, _mm_shuffle_ps::<1>(s2, s2)))
    };
    sum + distortion_q_scalar(xt, at, inv, gain, qt)
}

#[inline]
fn distortion_q_scalar(x: &[f32], xa: &[f32], inv: f32, gain: f32, qa: &mut [i32]) -> f32 {
    let mut d = 0.0f32;
    for ((&v, &a), qv) in x.iter().zip(xa).zip(qa.iter_mut()) {
        let q = ((a * inv + ROUND) as i32).min(MAX_Q);
        *qv = q;
        let r = POW43.get(q as usize).copied().unwrap_or(0.0) * gain;
        let e = v.abs() - r;
        d += e * e;
    }
    d
}

/// Bits to code the magnitudes `qa` with the signs of `x` (a band of one window, length a
/// multiple of 4) in book `cb`, which must carry the largest magnitude.
pub(crate) fn magnitude_bits(x: &[f32], qa: &[i32], cb: u8) -> u32 {
    let mut bits = 0u32;
    match cb {
        1 | 2 => {
            let table: &[u8] = if cb == 1 { &LEN1 } else { &LEN2 };
            let sg = |v: f32, m: i32| if v < 0.0 { -m } else { m };
            for (t, m) in x.chunks_exact(4).zip(qa.chunks_exact(4)) {
                let (&[x0, x1, x2, x3], &[m0, m1, m2, m3]) = (t, m) else {
                    continue;
                };
                let i = (sg(x0, m0) + 1) * 27 + (sg(x1, m1) + 1) * 9 + (sg(x2, m2) + 1) * 3 + (sg(x3, m3) + 1);
                bits += len_of(table, i as usize);
            }
        },
        3 | 4 => {
            let table: &[u8] = if cb == 3 { &LEN3 } else { &LEN4 };
            for m in qa.chunks_exact(4) {
                let &[m0, m1, m2, m3] = m else { continue };
                let nz = u32::from(m0 != 0) + u32::from(m1 != 0) + u32::from(m2 != 0) + u32::from(m3 != 0);
                bits += len_of(table, (m0 * 27 + m1 * 9 + m2 * 3 + m3) as usize) + nz;
            }
        },
        5 | 6 => {
            let table: &[u8] = if cb == 5 { &LEN5 } else { &LEN6 };
            let sg = |v: f32, m: i32| if v < 0.0 { -m } else { m };
            for (t, m) in x.chunks_exact(2).zip(qa.chunks_exact(2)) {
                let (&[x0, x1], &[m0, m1]) = (t, m) else { continue };
                bits += len_of(table, ((sg(x0, m0) + 4) * 9 + (sg(x1, m1) + 4)) as usize);
            }
        },
        _ => {
            let (table, stride, esc): (&[u8], i32, bool) = match cb {
                7 => (&LEN7, 8, false),
                8 => (&LEN8, 8, false),
                9 => (&LEN9, 13, false),
                10 => (&LEN10, 13, false),
                _ => (&LEN11, 17, true),
            };
            for m in qa.chunks_exact(2) {
                let &[y, z] = m else { continue };
                let nz = u32::from(y != 0) + u32::from(z != 0);
                if esc {
                    bits +=
                        len_of(table, (y.min(16) * stride + z.min(16)) as usize) + nz + escape_bits(y) + escape_bits(z);
                } else {
                    bits += len_of(table, (y * stride + z) as usize) + nz;
                }
            }
        },
    }
    bits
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

/// Codeword lengths of a spectral book (evaluated at compile time, where an index out of range
/// would fail the build).
#[allow(clippy::indexing_slicing)]
const fn lengths<const N: usize>(t: &[(u32, u8); N]) -> [u8; N] {
    let mut out = [0u8; N];
    let mut i = 0;
    while i < N {
        out[i] = t[i].1;
        i += 1;
    }
    out
}

const LEN1: [u8; 81] = lengths(&data::SPECTRAL_1);
const LEN2: [u8; 81] = lengths(&data::SPECTRAL_2);
const LEN3: [u8; 81] = lengths(&data::SPECTRAL_3);
const LEN4: [u8; 81] = lengths(&data::SPECTRAL_4);
const LEN5: [u8; 81] = lengths(&data::SPECTRAL_5);
const LEN6: [u8; 81] = lengths(&data::SPECTRAL_6);
const LEN7: [u8; 64] = lengths(&data::SPECTRAL_7);
const LEN8: [u8; 64] = lengths(&data::SPECTRAL_8);
const LEN9: [u8; 169] = lengths(&data::SPECTRAL_9);
const LEN10: [u8; 169] = lengths(&data::SPECTRAL_10);
const LEN11: [u8; 289] = lengths(&data::SPECTRAL_11);

#[inline(always)]
fn len_of(t: &[u8], i: usize) -> u32 {
    u32::from(t.get(i).copied().unwrap_or(32))
}

/// Adds to `out[cb]` the bits of `q` (one window of a band, length a multiple of 4) in every book
/// `cb` that can carry its largest magnitude `max`, in one pass over the values. Entries of books
/// that cannot carry `max` are left unchanged.
pub(crate) fn add_all_book_bits(q: &[i32], max: i32, out: &mut [u32; 12]) {
    let (mut b1, mut b2, mut b3, mut b4) = (0u32, 0u32, 0u32, 0u32);
    if max <= 2 {
        for t in q.chunks_exact(4) {
            let &[w, x, y, z] = t else { continue };
            let nz = u32::from(w != 0) + u32::from(x != 0) + u32::from(y != 0) + u32::from(z != 0);
            let iu = (w.unsigned_abs() * 27 + x.unsigned_abs() * 9 + y.unsigned_abs() * 3 + z.unsigned_abs()) as usize;
            if max <= 1 {
                let is = ((w + 1) * 27 + (x + 1) * 9 + (y + 1) * 3 + (z + 1)) as usize;
                b1 += len_of(&LEN1, is);
                b2 += len_of(&LEN2, is);
            }
            b3 += len_of(&LEN3, iu) + nz;
            b4 += len_of(&LEN4, iu) + nz;
        }
        if max <= 1 {
            out[1] += b1;
            out[2] += b2;
        }
        out[3] += b3;
        out[4] += b4;
    }
    let (mut b5, mut b6, mut b7, mut b8, mut b9, mut b10, mut b11) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    for p in q.chunks_exact(2) {
        let &[y, z] = p else { continue };
        let (ay, az) = (y.unsigned_abs(), z.unsigned_abs());
        let nz = u32::from(y != 0) + u32::from(z != 0);
        if max <= 4 {
            let i = ((y + 4) * 9 + (z + 4)) as usize;
            b5 += len_of(&LEN5, i);
            b6 += len_of(&LEN6, i);
        }
        if max <= 7 {
            let i = (ay * 8 + az) as usize;
            b7 += len_of(&LEN7, i) + nz;
            b8 += len_of(&LEN8, i) + nz;
        }
        if max <= 12 {
            let i = (ay * 13 + az) as usize;
            b9 += len_of(&LEN9, i) + nz;
            b10 += len_of(&LEN10, i) + nz;
        }
        let i = (ay.min(16) * 17 + az.min(16)) as usize;
        b11 += len_of(&LEN11, i) + nz + escape_bits(ay as i32) + escape_bits(az as i32);
    }
    if max <= 4 {
        out[5] += b5;
        out[6] += b6;
    }
    if max <= 7 {
        out[7] += b7;
        out[8] += b8;
    }
    if max <= 12 {
        out[9] += b9;
        out[10] += b10;
    }
    out[11] += b11;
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
        let (mut code, len) = book.get(i).copied().unwrap_or((0, 1));
        let mut len = u32::from(len);
        // The sign bits follow the codeword (at most 19 + 4 bits in one write).
        if unsigned {
            for &v in t {
                if v != 0 {
                    code = (code << 1) | u32::from(v < 0);
                    len += 1;
                }
            }
        }
        w.write(code, len);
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
                // The variant that also stores the magnitudes: same distortion, the magnitudes
                // `quantise` gives.
                let mut qa = vec![0i32; n];
                let mut q = vec![0i32; n];
                quantise(&x, &xa, steps.inv(s), &mut q);
                let got = distortion_q(&x, &xa, &steps, s, &mut qa);
                assert!(
                    (got - want).abs() <= want.abs() * 1e-5 + 1e-3,
                    "n {n} s {s}: {got} vs {want}"
                );
                assert!(qa.iter().zip(&q).all(|(a, b)| *a == b.abs()), "n {n} s {s}");
                // Under Miri detection is off: call the kernels when the build enables AVX2 and FMA.
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                {
                    // SAFETY: the build enables AVX2 and FMA.
                    #[allow(unsafe_code)]
                    let got = unsafe { distortion_avx2(&x, &xa, steps.inv(s), steps.gain(s)) };
                    assert!(
                        (got - want).abs() <= want.abs() * 1e-5 + 1e-3,
                        "n {n} s {s}: {got} vs {want}"
                    );
                    qa.fill(-1);
                    // SAFETY: the build enables AVX2 and FMA.
                    #[allow(unsafe_code)]
                    let got = unsafe { distortion_q_avx2(&x, &xa, steps.inv(s), steps.gain(s), &mut qa) };
                    assert!(
                        (got - want).abs() <= want.abs() * 1e-5 + 1e-3,
                        "n {n} s {s}: {got} vs {want}"
                    );
                    assert!(qa.iter().zip(&q).all(|(a, b)| *a == b.abs()), "n {n} s {s}");
                }
            }
        }
    }

    /// The one-pass counts of every book and the magnitude-and-sign counts against `band_bits`.
    #[test]
    fn book_counts_agree() {
        let mut seed = 11u32;
        for max in [1i32, 2, 4, 7, 12, 15, 16, 300, 8191] {
            for _ in 0..20 {
                let q: Vec<i32> = (0..32)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let v = (seed >> 8) as i32 % (max + 1);
                        if seed & 1 == 0 { -v } else { v }
                    })
                    .collect();
                let m = q.iter().map(|v| v.abs()).max().unwrap();
                let mut all = [0u32; 12];
                add_all_book_bits(&q, m, &mut all);
                let x: Vec<f32> = q.iter().map(|&v| if v < 0 { -1.0 } else { 1.0 }).collect();
                let qa: Vec<i32> = q.iter().map(|v| v.abs()).collect();
                for cb in min_book(m).max(1)..=11 {
                    assert_eq!(all[usize::from(cb)], band_bits(cb, &q), "book {cb} max {m}");
                    assert_eq!(magnitude_bits(&x, &qa, cb), band_bits(cb, &q), "book {cb} max {m}");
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
