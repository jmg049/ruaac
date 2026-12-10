//! The DCT-IV of [`crate::mdct`] written with AVX2 and FMA intrinsics, eight lanes at a time.
//!
//! Same algorithm and tables as the baseline kernel, arranged for vectors:
//! - pre-rotation: even inputs and reversed odd inputs are separated with shuffles;
//! - first FFT pass: the bit-reversed gather and the three radix-2 stages with constant twiddles run lane-parallel over
//!   eight chunks of eight points, whose inputs are contiguous for each point position; an 8x8 transpose then stores
//!   each chunk;
//! - the remaining stages run as radix-4 passes (two radix-2 stages each, half the loads and stores), with a final
//!   radix-2 stage when the stage count is odd;
//! - post-rotation and the interleaved store `u[2k] = re`, `u[M-1-2k] = im` handle a block and its mirror together, so
//!   every load and store is a full vector.
//!
//! FMA rounds once where the baseline rounds twice, so the outputs differ from the baseline kernel
//! by float rounding only (tested).
//!
//! Every index below is derived from the const sizes `M` and `H = M/2` (checked at compile time
//! to be 128 or 1024 and half of it) and the loop counters; each load or store of eight floats at
//! offset `i` of an array of length `L` has `i + 8 <= L`, stated at the access.

#![allow(unsafe_code)]
// The intrinsics are safe to call inside `#[target_feature]` functions from Rust 1.87 on; the
// `unsafe` blocks are needed on 1.85 and 1.86.
#![allow(unused_unsafe)]

use core::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_fmadd_ps, _mm256_fmsub_ps, _mm256_loadu_ps,
    _mm256_mul_ps, _mm256_permute2f128_ps, _mm256_permute4x64_pd, _mm256_permutevar8x32_ps, _mm256_set1_ps,
    _mm256_setr_epi32, _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    _mm256_xor_ps,
};

use crate::tables::generated::{TW_IM, TW_RE};

/// Loads eight floats at `s[i..i + 8]`.
///
/// # Safety
///
/// `i + 8 <= s.len()`, and the CPU supports AVX.
#[inline(always)]
unsafe fn ld(s: &[f32], i: usize) -> __m256 {
    debug_assert!(i + 8 <= s.len());
    // SAFETY: the caller guarantees `i + 8 <= s.len()`; `loadu` has no alignment requirement.
    unsafe { _mm256_loadu_ps(s.as_ptr().add(i)) }
}

/// Stores eight floats at `s[i..i + 8]`.
///
/// # Safety
///
/// `i + 8 <= s.len()`, and the CPU supports AVX.
#[inline(always)]
unsafe fn st(s: &mut [f32], i: usize, v: __m256) {
    debug_assert!(i + 8 <= s.len());
    // SAFETY: the caller guarantees `i + 8 <= s.len()`; `storeu` has no alignment requirement.
    unsafe { _mm256_storeu_ps(s.as_mut_ptr().add(i), v) }
}

/// A complex vector on split lanes.
#[derive(Clone, Copy)]
struct C {
    re: __m256,
    im: __m256,
}

#[inline(always)]
unsafe fn add(a: C, b: C) -> C {
    // SAFETY: register-only; the caller runs with AVX enabled.
    unsafe {
        C {
            re: _mm256_add_ps(a.re, b.re),
            im: _mm256_add_ps(a.im, b.im),
        }
    }
}

#[inline(always)]
unsafe fn sub(a: C, b: C) -> C {
    // SAFETY: register-only; the caller runs with AVX enabled.
    unsafe {
        C {
            re: _mm256_sub_ps(a.re, b.re),
            im: _mm256_sub_ps(a.im, b.im),
        }
    }
}

/// `a * w`.
#[inline(always)]
unsafe fn mul(a: C, w: C) -> C {
    // SAFETY: register-only; the caller runs with AVX2 and FMA enabled.
    unsafe {
        C {
            re: _mm256_fmsub_ps(a.re, w.re, _mm256_mul_ps(a.im, w.im)),
            im: _mm256_fmadd_ps(a.re, w.im, _mm256_mul_ps(a.im, w.re)),
        }
    }
}

/// `a * -i`.
#[inline(always)]
unsafe fn mul_neg_i(a: C, neg: __m256) -> C {
    // SAFETY: register-only; the caller runs with AVX enabled.
    unsafe {
        C {
            re: a.im,
            im: _mm256_xor_ps(a.re, neg),
        }
    }
}

/// Even lanes of the 16 floats `lo, hi`, in order.
#[inline(always)]
unsafe fn evens(lo: __m256, hi: __m256) -> __m256 {
    // SAFETY: register-only; the caller runs with AVX2 enabled.
    unsafe {
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
            _mm256_shuffle_ps::<0x88>(lo, hi),
        )))
    }
}

/// Odd lanes of the 16 floats `lo, hi`, in order.
#[inline(always)]
unsafe fn odds(lo: __m256, hi: __m256) -> __m256 {
    // SAFETY: register-only; the caller runs with AVX2 enabled.
    unsafe {
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
            _mm256_shuffle_ps::<0xDD>(lo, hi),
        )))
    }
}

/// The eight lanes of `v` in reverse order.
#[inline(always)]
unsafe fn reverse(v: __m256) -> __m256 {
    // SAFETY: register-only; the caller runs with AVX2 enabled.
    unsafe { _mm256_permutevar8x32_ps(v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)) }
}

/// `[a0, b0, a1, b1, a2, b2, a3, b3]` and `[a4, b4, ..., a7, b7]`.
#[inline(always)]
unsafe fn interleave(a: __m256, b: __m256) -> (__m256, __m256) {
    // SAFETY: register-only; the caller runs with AVX enabled.
    unsafe {
        let lo = _mm256_unpacklo_ps(a, b);
        let hi = _mm256_unpackhi_ps(a, b);
        (
            _mm256_permute2f128_ps::<0x20>(lo, hi),
            _mm256_permute2f128_ps::<0x31>(lo, hi),
        )
    }
}

/// Transposes the 8x8 matrix whose rows are `r`: lane `k` of row `l` of the result is lane `l` of
/// row `k` of the input.
#[inline(always)]
unsafe fn transpose(r: [__m256; 8]) -> [__m256; 8] {
    // SAFETY: register-only; the caller runs with AVX enabled.
    unsafe {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ]
    }
}

/// Post-rotation of the eight points at `k`: `(re * c - im * s, -(re * s + im * c))`.
///
/// # Safety
///
/// `k + 8` is at most the length of all four slices, and the CPU supports AVX2 and FMA.
#[inline(always)]
unsafe fn post(re: &[f32], im: &[f32], post_re: &[f32], post_im: &[f32], k: usize, neg: __m256) -> (__m256, __m256) {
    // SAFETY: the caller guarantees the bounds and the CPU features.
    unsafe {
        let v = C {
            re: ld(re, k),
            im: ld(im, k),
        };
        let w = C {
            re: ld(post_re, k),
            im: ld(post_im, k),
        };
        let r = mul(v, w);
        (r.re, _mm256_xor_ps(r.im, neg))
    }
}

/// 3-bit bit reversal.
const REV3: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];

/// DCT-IV of size `M` (`H = M/2` complex points), as `mdct::dct4_body`: `u[n] = scale * sum_k
/// x[k] cos(pi/M (n+1/2)(k+1/2))`. `re`, `im` and `u` are scratch and output as there. `chunk_rev`
/// is the bit reversal over `log2(H) - 3` bits (`H/8` entries).
///
/// # Safety
///
/// The CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::indexing_slicing)] // `tables[0..4]` and `REV3[k]` with `k < 8`, `chunk_rev[i]` with `i < H/8`.
pub(crate) unsafe fn dct4<const M: usize, const H: usize>(
    x: &[f32; M],
    re: &mut [f32; H],
    im: &mut [f32; H],
    u: &mut [f32; M],
    tables: &[&[f32]; 4],
    chunk_rev: &[u16],
    scale: f32,
) {
    const {
        assert!((M == 1024 || M == 128) && H * 2 == M);
    }
    let (rot_re, rot_im) = (&tables[0][..H], &tables[1][..H]);
    let (post_re, post_im) = (&tables[2][..H], &tables[3][..H]);
    let chunk_rev = &chunk_rev[..H / 8];
    // SAFETY: (whole body) the caller guarantees AVX2 and FMA. Each `ld`/`st` is commented with
    // its bound.
    unsafe {
        let neg = _mm256_set1_ps(-0.0);
        let sc = _mm256_set1_ps(scale);
        // Pre-rotation into `u` as scratch: `u[..H]` real parts, `u[H..]` imaginary parts.
        {
            let (tr, ti) = u.split_at_mut(H);
            for n0 in (0..H).step_by(8) {
                // `2 * n0 + 16 <= 2H = M`.
                let a = evens(ld(x, 2 * n0), ld(x, 2 * n0 + 8));
                // `M - 16 - 2 * n0 >= M - 16 - (2H - 16) = 0` and the top is `M - 2 * n0 <= M`.
                let b = reverse(odds(ld(x, M - 16 - 2 * n0), ld(x, M - 8 - 2 * n0)));
                // `n0 + 8 <= H` for the tables and both halves.
                let c = _mm256_mul_ps(ld(rot_re, n0), sc);
                let s = _mm256_mul_ps(ld(rot_im, n0), sc);
                st(tr, n0, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
                st(ti, n0, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
            }
        }
        let (tr, ti) = u.split_at(H);
        // First pass: bit-reversed gather and the first three radix-2 stages. In block `t`, lane
        // `l` holds chunk `c = chunk_rev[8t + l]`, whose point `k` is input `REV3[k] * H/8 + 8t + l`.
        let h8 = H / 8;
        for t in 0..H / 64 {
            let mut v = [C { re: neg, im: neg }; 8];
            for (k, vk) in v.iter_mut().enumerate() {
                // `REV3[k] * H/8 + 8t + 8 <= 7H/8 + H/8 = H`.
                let i = REV3[k] * h8 + 8 * t;
                *vk = C {
                    re: ld(tr, i),
                    im: ld(ti, i),
                };
            }
            // Two radix-4 butterflies on points 0..4 and 4..8 (twiddles 1 and -i).
            let mut a = v;
            for o in [0, 4] {
                let s0 = add(v[o], v[o + 1]);
                let s1 = sub(v[o], v[o + 1]);
                let s2 = add(v[o + 2], v[o + 3]);
                let s3 = sub(v[o + 2], v[o + 3]);
                a[o] = add(s0, s2);
                a[o + 2] = sub(s0, s2);
                a[o + 1] = C {
                    re: _mm256_add_ps(s1.re, s3.im),
                    im: _mm256_sub_ps(s1.im, s3.re),
                };
                a[o + 3] = C {
                    re: _mm256_sub_ps(s1.re, s3.im),
                    im: _mm256_add_ps(s1.im, s3.re),
                };
            }
            // Third stage: twiddles exp(-i pi j / 4), j = 0..4.
            let hh = _mm256_set1_ps(core::f32::consts::FRAC_1_SQRT_2);
            let b = [
                a[4],
                C {
                    re: _mm256_mul_ps(_mm256_add_ps(a[5].re, a[5].im), hh),
                    im: _mm256_mul_ps(_mm256_sub_ps(a[5].im, a[5].re), hh),
                },
                C {
                    re: a[6].im,
                    im: _mm256_xor_ps(a[6].re, neg),
                },
                C {
                    re: _mm256_mul_ps(_mm256_sub_ps(a[7].im, a[7].re), hh),
                    im: _mm256_xor_ps(_mm256_mul_ps(_mm256_add_ps(a[7].re, a[7].im), hh), neg),
                },
            ];
            let mut rr = [neg; 8];
            let mut ri = [neg; 8];
            for j in 0..4 {
                let lo = add(a[j], b[j]);
                let hi = sub(a[j], b[j]);
                rr[j] = lo.re;
                ri[j] = lo.im;
                rr[j + 4] = hi.re;
                ri[j + 4] = hi.im;
            }
            let rr = transpose(rr);
            let ri = transpose(ri);
            for l in 0..8 {
                // `chunk_rev[8t + l] < H/8`, so `8 * c + 8 <= H`.
                let c = usize::from(chunk_rev[8 * t + l]) & (h8 - 1);
                st(re, 8 * c, rr[l]);
                st(im, 8 * c, ri[l]);
            }
        }
        // Radix-4 passes: stages `h` and `2h` together.
        let mut h = 8;
        while 4 * h <= H {
            for g in (0..H).step_by(4 * h) {
                for j in (0..h).step_by(8) {
                    // Twiddles: `h - 1 + j + 8 <= 2h - 1` and `2h - 1 + j + 8 <= 3h - 1`, both
                    // at most `511 = TW_RE.len()` since `2h <= H/2 <= 256`.
                    let t1 = C {
                        re: ld(&TW_RE, h - 1 + j),
                        im: ld(&TW_IM, h - 1 + j),
                    };
                    let t2 = C {
                        re: ld(&TW_RE, 2 * h - 1 + j),
                        im: ld(&TW_IM, 2 * h - 1 + j),
                    };
                    // `g + 3h + j + 8 <= g + 4h <= H`.
                    let p = [g + j, g + j + h, g + j + 2 * h, g + j + 3 * h];
                    let a0 = C {
                        re: ld(re, p[0]),
                        im: ld(im, p[0]),
                    };
                    let a1 = C {
                        re: ld(re, p[1]),
                        im: ld(im, p[1]),
                    };
                    let a2 = C {
                        re: ld(re, p[2]),
                        im: ld(im, p[2]),
                    };
                    let a3 = C {
                        re: ld(re, p[3]),
                        im: ld(im, p[3]),
                    };
                    let b1 = mul(a1, t1);
                    let b3 = mul(a3, t1);
                    let y0 = add(a0, b1);
                    let y1 = sub(a0, b1);
                    let y2 = add(a2, b3);
                    let y3 = sub(a2, b3);
                    // The twiddle of points `j + h` at stage `2h` is `t2 * -i`.
                    let c2 = mul(y2, t2);
                    let c3 = mul_neg_i(mul(y3, t2), neg);
                    let z = [add(y0, c2), add(y1, c3), sub(y0, c2), sub(y1, c3)];
                    for (&pk, zk) in p.iter().zip(z) {
                        st(re, pk, zk.re);
                        st(im, pk, zk.im);
                    }
                }
            }
            h *= 4;
        }
        // A last radix-2 stage when the stage count is odd (H = 64: stages 8, 16, then 32).
        if h < H {
            for j in (0..h).step_by(8) {
                // `h - 1 + j + 8 <= 2h - 1 <= 511`; `j + h + 8 <= 2h = H`.
                let w = C {
                    re: ld(&TW_RE, h - 1 + j),
                    im: ld(&TW_IM, h - 1 + j),
                };
                let a = C {
                    re: ld(re, j),
                    im: ld(im, j),
                };
                let b = mul(
                    C {
                        re: ld(re, j + h),
                        im: ld(im, j + h),
                    },
                    w,
                );
                let lo = add(a, b);
                let hi = sub(a, b);
                st(re, j, lo.re);
                st(im, j, lo.im);
                st(re, j + h, hi.re);
                st(im, j + h, hi.im);
            }
        }
        // Post-rotation and the interleaved store, block `k0` with its mirror `k1 = H - 8 - k0`.
        for k0 in (0..H / 2).step_by(8) {
            let k1 = H - 8 - k0;
            let (r0, i0) = post(re, im, post_re, post_im, k0, neg);
            let (r1, i1) = post(re, im, post_re, post_im, k1, neg);
            // Both blocks: `k0 + 8 <= H/2` and `k1 + 8 = H - k0 <= H`.
            let (a, b) = interleave(r0, reverse(i1));
            // `2 * k0 + 16 <= H + 8 <= M`.
            st(u, 2 * k0, a);
            st(u, 2 * k0 + 8, b);
            let (a, b) = interleave(r1, reverse(i0));
            // `M - 16 - 2 * k0 >= M - 16 - (H - 16) > 0`, top `M - 2 * k0 <= M`.
            st(u, M - 16 - 2 * k0, a);
            st(u, M - 8 - 2 * k0, b);
        }
    }
}
