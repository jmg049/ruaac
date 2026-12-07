//! Fixed-size IMDCT for N = 2048 and N = 256 (ISO/IEC 14496-3 4.6.11.3.1).
//!
//! The IMDCT of `M = N/2` coefficients is computed from a DCT-IV of size `M`, which in turn is an
//! `M/2`-point complex FFT between two rotations (`ROT_*` and `POST_*` tables). The FFT is
//! iterative radix-2 on split real and imaginary arrays, with the bit reversal folded into the
//! first rotation and each stage's twiddles stored contiguously (`TW_RE`, `TW_IM`), so every
//! butterfly loop runs over contiguous slices and vectorises. Every buffer is a fixed-size array.

use crate::tables::generated::{
    POST_LONG_IM, POST_LONG_RE, POST_SHORT_IM, POST_SHORT_RE, ROT_LONG_IM, ROT_LONG_RE, ROT_SHORT_IM, ROT_SHORT_RE,
    TW_IM, TW_RE,
};

/// `log2` of the long FFT size (512).
const LONG_BITS: u32 = 9;
/// `log2` of the short FFT size (64).
const SHORT_BITS: u32 = 6;

// Evaluated at compile time only.
#[allow(clippy::indexing_slicing)]
const fn bit_reverse_table<const N: usize>(bits: u32) -> [u16; N] {
    let mut t = [0u16; N];
    let mut i = 0;
    while i < N {
        t[i] = ((i as u32).reverse_bits() >> (32 - bits)) as u16;
        i += 1;
    }
    t
}

static BITREV_512: [u16; 512] = bit_reverse_table::<512>(LONG_BITS);
static BITREV_64: [u16; 64] = bit_reverse_table::<64>(SHORT_BITS);
/// 3-bit reversal, the chunk order of the 64-point FFT's first pass in the AVX2 kernel.
#[cfg(target_arch = "x86_64")]
static REV_3: [u16; 8] = bit_reverse_table::<8>(3);

/// Radix-2 decimation-in-time FFT of `N` points on split arrays. The input is `src_re`/`src_im`
/// in natural order; the first three stages run as one radix-8 pass with constant twiddles that
/// reads its inputs through the bit-reversal table, and the result is left in `re`/`im`.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // chunks of 8, `bitrev[..] & (N-1) < N`, and the stage twiddle ranges `h-1..2h-1 <= 511`.
fn fft_body<const N: usize>(src_re: &[f32], src_im: &[f32], bitrev: &[u16; N], re: &mut [f32; N], im: &mut [f32; N]) {
    const H: f32 = core::f32::consts::FRAC_1_SQRT_2;
    let (src_re, src_im) = (&src_re[..N], &src_im[..N]);
    for ((r, i), idx) in re
        .chunks_exact_mut(8)
        .zip(im.chunks_exact_mut(8))
        .zip(bitrev.chunks_exact(8))
    {
        let mut xr = [0.0f32; 8];
        let mut xi = [0.0f32; 8];
        for k in 0..8 {
            let t = usize::from(idx[k]) & (N - 1);
            xr[k] = src_re[t];
            xi[k] = src_im[t];
        }
        let (r_in, i_in) = (&xr, &xi);
        // Two radix-4 butterflies on (0..4) and (4..8): twiddles 1 and -i.
        let mut ar = [0.0f32; 8];
        let mut ai = [0.0f32; 8];
        for q in 0..2 {
            let o = 4 * q;
            let r = r_in;
            let i = i_in;
            let (s0r, s0i) = (r[o] + r[o + 1], i[o] + i[o + 1]);
            let (s1r, s1i) = (r[o] - r[o + 1], i[o] - i[o + 1]);
            let (s2r, s2i) = (r[o + 2] + r[o + 3], i[o + 2] + i[o + 3]);
            let (s3r, s3i) = (r[o + 2] - r[o + 3], i[o + 2] - i[o + 3]);
            ar[o] = s0r + s2r;
            ai[o] = s0i + s2i;
            ar[o + 2] = s0r - s2r;
            ai[o + 2] = s0i - s2i;
            ar[o + 1] = s1r + s3i;
            ai[o + 1] = s1i - s3r;
            ar[o + 3] = s1r - s3i;
            ai[o + 3] = s1i + s3r;
        }
        // Third stage: twiddles exp(-i*pi*j/4) for j = 0..4.
        let (b4r, b4i) = (ar[4], ai[4]);
        let (b5r, b5i) = ((ar[5] + ai[5]) * H, (ai[5] - ar[5]) * H);
        let (b6r, b6i) = (ai[6], -ar[6]);
        let (b7r, b7i) = ((ai[7] - ar[7]) * H, -(ar[7] + ai[7]) * H);
        let b = [(b4r, b4i), (b5r, b5i), (b6r, b6i), (b7r, b7i)];
        for (j, &(br, bi)) in b.iter().enumerate() {
            r[j] = ar[j] + br;
            i[j] = ai[j] + bi;
            r[j + 4] = ar[j] - br;
            i[j + 4] = ai[j] - bi;
        }
    }
    let mut half = 8;
    while half < N {
        let twr = &TW_RE[half - 1..2 * half - 1];
        let twi = &TW_IM[half - 1..2 * half - 1];
        for (br, bi) in re.chunks_exact_mut(2 * half).zip(im.chunks_exact_mut(2 * half)) {
            let (lr, hr) = br.split_at_mut(half);
            let (li, hi) = bi.split_at_mut(half);
            for j in 0..half {
                let (wr, wi) = (twr[j], twi[j]);
                let (xr, xi) = (hr[j], hi[j]);
                let tr = xr * wr - xi * wi;
                let ti = xr * wi + xi * wr;
                let (ar, ai) = (lr[j], li[j]);
                hr[j] = ar - tr;
                hi[j] = ai - ti;
                lr[j] = ar + tr;
                li[j] = ai + ti;
            }
        }
        half *= 2;
    }
}

/// The DCT-IV compiled for AVX (no FMA, so the results are bit-identical to the baseline build).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(unsafe_code)]
unsafe fn dct4_avx<const M: usize, const H: usize>(
    x: &[f32; M],
    re: &mut [f32; H],
    im: &mut [f32; H],
    u: &mut [f32; M],
    tables: &[&[f32]; 4],
    bitrev: &[u16; H],
    scale: f32,
) {
    dct4_body::<M, H>(x, re, im, u, tables, bitrev, scale);
}

/// Runs the DCT-IV with the widest vector unit available.
#[inline(always)]
fn dct4<const M: usize, const H: usize>(
    x: &[f32; M],
    re: &mut [f32; H],
    im: &mut [f32; H],
    u: &mut [f32; M],
    tables: &[&[f32]; 4],
    bitrev: &[u16; H],
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2_fma() {
        let chunk_rev: &[u16] = if H == 512 { &BITREV_64 } else { &REV_3 };
        // SAFETY: `has_avx2_fma` checked with CPUID and XGETBV that the CPU and the OS support AVX2
        // and FMA, the only requirement of the kernel.
        #[allow(unsafe_code)]
        unsafe {
            crate::mdct_avx2::dct4::<M, H>(x, re, im, u, tables, chunk_rev, scale)
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx() {
        // SAFETY: `has_avx` checked with CPUID and XGETBV that the CPU and the OS support AVX, the
        // only requirement of `dct4_avx`'s `target_feature`.
        #[allow(unsafe_code)]
        unsafe {
            dct4_avx::<M, H>(x, re, im, u, tables, bitrev, scale)
        };
        return;
    }
    dct4_body::<M, H>(x, re, im, u, tables, bitrev, scale);
}

/// Inverse MDCT of 1024 coefficients to 2048 samples (and 128 to 256), including the standard's
/// `2/N` factor and an extra `scale` (the decoder passes `1/32768` for output in `[-1, 1]`).
pub(crate) struct Imdct {
    re_long: [f32; 512],
    im_long: [f32; 512],
    u_long: [f32; 1024],
    re_short: [f32; 64],
    im_short: [f32; 64],
    u_short: [f32; 128],
}

impl Imdct {
    pub(crate) fn new() -> Self {
        Self {
            re_long: [0.0; 512],
            im_long: [0.0; 512],
            u_long: [0.0; 1024],
            re_short: [0.0; 64],
            im_short: [0.0; 64],
            u_short: [0.0; 128],
        }
    }

    /// The DCT-IV of `spec` (1024 values), scaled like [`long`](Self::long). The 2048 IMDCT
    /// samples are this output rearranged: see [`expand`].
    pub(crate) fn long_dct4(&mut self, spec: &[f32; 1024], scale: f32) -> &[f32; 1024] {
        dct4::<1024, 512>(
            spec,
            &mut self.re_long,
            &mut self.im_long,
            &mut self.u_long,
            &[&ROT_LONG_RE, &ROT_LONG_IM, &POST_LONG_RE, &POST_LONG_IM],
            &BITREV_512,
            scale / 1024.0,
        );
        &self.u_long
    }

    /// IMDCT of `spec` (1024 values) into `out` (2048 values).
    pub(crate) fn long(&mut self, spec: &[f32; 1024], out: &mut [f32; 2048], scale: f32) {
        dct4::<1024, 512>(
            spec,
            &mut self.re_long,
            &mut self.im_long,
            &mut self.u_long,
            &[&ROT_LONG_RE, &ROT_LONG_IM, &POST_LONG_RE, &POST_LONG_IM],
            &BITREV_512,
            scale / 1024.0,
        );
        expand::<1024, 2048>(&self.u_long, out);
    }

    /// IMDCT of `spec` (128 values) into `out` (256 values).
    pub(crate) fn short(&mut self, spec: &[f32; 128], out: &mut [f32; 256], scale: f32) {
        dct4::<128, 64>(
            spec,
            &mut self.re_short,
            &mut self.im_short,
            &mut self.u_short,
            &[&ROT_SHORT_RE, &ROT_SHORT_IM, &POST_SHORT_RE, &POST_SHORT_IM],
            &BITREV_64,
            scale / 128.0,
        );
        expand::<128, 256>(&self.u_short, out);
    }

    /// Forward MDCT of 2048 windowed samples to 1024 coefficients, the transpose of
    /// [`long`](Self::long): `X[k] = scale * sum_n x[n] cos(pi/1024 (n + n0)(k + 1/2))`. With
    /// `scale = 2` it is the standard's analysis transform, which [`long`](Self::long) inverts
    /// (time-domain aliasing cancellation) for windows meeting the Princen-Bradley condition.
    #[allow(dead_code)]
    pub(crate) fn forward_long(&mut self, x: &[f32; 2048], out: &mut [f32; 1024], scale: f32) {
        let mut folded = [0.0f32; 1024];
        fold::<1024, 2048>(x, &mut folded);
        dct4::<1024, 512>(
            &folded,
            &mut self.re_long,
            &mut self.im_long,
            out,
            &[&ROT_LONG_RE, &ROT_LONG_IM, &POST_LONG_RE, &POST_LONG_IM],
            &BITREV_512,
            scale,
        );
    }

    /// Forward MDCT of 256 windowed samples to 128 coefficients (see
    /// [`forward_long`](Self::forward_long)).
    #[allow(dead_code)]
    pub(crate) fn forward_short(&mut self, x: &[f32; 256], out: &mut [f32; 128], scale: f32) {
        let mut folded = [0.0f32; 128];
        fold::<128, 256>(x, &mut folded);
        dct4::<128, 64>(
            &folded,
            &mut self.re_short,
            &mut self.im_short,
            out,
            &[&ROT_SHORT_RE, &ROT_SHORT_IM, &POST_SHORT_RE, &POST_SHORT_IM],
            &BITREV_64,
            scale,
        );
    }
}

/// The transpose of [`expand`]: folds 2M samples into the M inputs of the DCT-IV,
/// `f[i] = x[i - M/2]` (for `i >= M/2`) `- x[3M/2 - 1 - i] - x[i + 3M/2]` (for `i < M/2`).
#[inline(always)]
fn fold<const M: usize, const N: usize>(x: &[f32; N], f: &mut [f32; M]) {
    let (x_q1, rest) = x.split_at(M / 2);
    let (x_mid, x_q4) = rest.split_at(M);
    let (f_lo, f_hi) = f.split_at_mut(M / 2);
    // f[M/2 + n] gets +x[n] (n < M/2); f[i] gets -x[M/2 + j] for the middle with i = M - 1 - j;
    // f[n] gets -x[3M/2 + n] (n < M/2).
    let (mid_a, mid_b) = x_mid.split_at(M / 2);
    for ((d, &a), &m) in f_hi.iter_mut().zip(x_q1).zip(mid_a.iter().rev()) {
        *d = a - m;
    }
    for ((d, &q), &m) in f_lo.iter_mut().zip(x_q4).zip(mid_b.iter().rev()) {
        *d = -q - m;
    }
}

/// DCT-IV of size `M` (`H = M/2` complex points): `u[n] = scale * sum_k x[k] cos(pi/M (n+1/2)(k+1/2))`.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // n, k < H: 2n < M, M-1-2n < M, every table holds H values, bitrev[n] & (H-1) < H.
fn dct4_body<const M: usize, const H: usize>(
    x: &[f32; M],
    re: &mut [f32; H],
    im: &mut [f32; H],
    u: &mut [f32; M],
    tables: &[&[f32]; 4],
    bitrev: &[u16; H],
    scale: f32,
) {
    let (rot_re, rot_im) = (&tables[0][..H], &tables[1][..H]);
    let (post_re, post_im) = (&tables[2][..H], &tables[3][..H]);
    // Pre-rotation in natural order (contiguous, vectorisable) into `u` as scratch: `u[..H]`
    // real parts, `u[H..]` imaginary parts. The FFT's first pass reads them in bit-reversed order.
    {
        let (tr, ti) = u.split_at_mut(H);
        for n in 0..H {
            let a = x[2 * n];
            let b = x[M - 1 - 2 * n];
            let (c, s) = (rot_re[n] * scale, rot_im[n] * scale);
            tr[n] = a * c - b * s;
            ti[n] = a * s + b * c;
        }
        fft_body::<H>(tr, ti, bitrev, re, im);
    }
    // Post-rotation, then the interleaved store `u[2k] = even`, `u[M-1-2k] = odd`.
    for k in 0..H {
        let (c, s) = (post_re[k], post_im[k]);
        let (vr, vi) = (re[k], im[k]);
        re[k] = vr * c - vi * s;
        im[k] = -(vr * s + vi * c);
    }
    for k in 0..H {
        u[2 * k] = re[k];
        u[M - 1 - 2 * k] = im[k];
    }
}

/// Expands the DCT-IV output `u` (size M) into the 2M IMDCT samples:
/// `y[n] = u[M/2 + n]` for `n < M/2`, `-u[3M/2 - 1 - n]` for `M/2 <= n < 3M/2`, and
/// `-u[n - 3M/2]` for `n >= 3M/2`.
#[inline(always)]
fn expand<const M: usize, const N: usize>(u: &[f32; M], y: &mut [f32; N]) {
    let (q1, rest) = y.split_at_mut(M / 2);
    let (mid, q4) = rest.split_at_mut(M);
    let (u_lo, u_hi) = u.split_at(M / 2);
    for (d, s) in q1.iter_mut().zip(u_hi) {
        *d = *s;
    }
    for (d, s) in mid.iter_mut().zip(u.iter().rev()) {
        *d = -*s;
    }
    for (d, s) in q4.iter_mut().zip(u_lo) {
        *d = -*s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(spec: &[f32]) -> Vec<f64> {
        let m = spec.len();
        let n = 2 * m;
        let n0 = (m as f64 + 1.0) / 2.0;
        (0..n)
            .map(|i| {
                let mut acc = 0.0f64;
                for (k, &x) in spec.iter().enumerate() {
                    acc += x as f64 * (std::f64::consts::PI / m as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos();
                }
                acc * 2.0 / n as f64
            })
            .collect()
    }

    fn signal(m: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..m)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn forward_and_inverse_reconstruct_with_overlap_add() {
        use crate::tables::generated::{SINE_LONG, SINE_SHORT};
        let mut t = Imdct::new();
        // Long: three overlapping frames of a random signal; the middle 1024 samples reconstruct.
        let x = signal(4096, 3);
        let mut out = vec![0.0f64; 4096];
        for f in 0..3 {
            let mut block = [0.0f32; 2048];
            for n in 0..2048 {
                let w = if n < 1024 { SINE_LONG[n] } else { SINE_LONG[2047 - n] };
                block[n] = x[f * 1024 + n] * w;
            }
            let mut spec = [0.0f32; 1024];
            t.forward_long(&block, &mut spec, 2.0);
            let mut y = [0.0f32; 2048];
            t.long(&spec, &mut y, 1.0);
            for n in 0..2048 {
                let w = if n < 1024 { SINE_LONG[n] } else { SINE_LONG[2047 - n] };
                out[f * 1024 + n] += (y[n] * w) as f64;
            }
        }
        for n in 1024..3072 {
            assert!((out[n] - x[n] as f64).abs() < 1e-5, "long n = {n}");
        }
        // Short.
        let mut out = vec![0.0f64; 512];
        for f in 0..3 {
            let mut block = [0.0f32; 256];
            for n in 0..256 {
                let w = if n < 128 { SINE_SHORT[n] } else { SINE_SHORT[255 - n] };
                block[n] = x[f * 128 + n] * w;
            }
            let mut spec = [0.0f32; 128];
            t.forward_short(&block, &mut spec, 2.0);
            let mut y = [0.0f32; 256];
            t.short(&spec, &mut y, 1.0);
            for n in 0..256 {
                let w = if n < 128 { SINE_SHORT[n] } else { SINE_SHORT[255 - n] };
                out[f * 128 + n] += (y[n] * w) as f64;
            }
        }
        for n in 128..384 {
            assert!((out[n] - x[n] as f64).abs() < 1e-5, "short n = {n}");
        }
    }

    #[test]
    fn avx_and_baseline_kernels_agree_bit_for_bit() {
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::has_avx() {
            let x: [f32; 1024] = signal(1024, 7).try_into().unwrap();
            let tables: [&[f32]; 4] = [&ROT_LONG_RE, &ROT_LONG_IM, &POST_LONG_RE, &POST_LONG_IM];
            let (mut re, mut im, mut u) = ([0.0; 512], [0.0; 512], [0.0; 1024]);
            dct4_body::<1024, 512>(&x, &mut re, &mut im, &mut u, &tables, &BITREV_512, 1.0);
            let base = u;
            // SAFETY: `has_avx` returned true, the only requirement of `dct4_avx`.
            #[allow(unsafe_code)]
            unsafe {
                dct4_avx::<1024, 512>(&x, &mut re, &mut im, &mut u, &tables, &BITREV_512, 1.0)
            };
            assert_eq!(base, u);
        }
    }

    /// The AVX2 kernel against the baseline, long and short, to float rounding (FMA rounds once).
    /// Under Miri it runs when the build enables AVX2 and FMA (`-C target-feature=+avx2,+fma`).
    #[test]
    fn avx2_and_baseline_kernels_agree() {
        #[cfg(target_arch = "x86_64")]
        if cfg!(all(target_feature = "avx2", target_feature = "fma")) || crate::cpu::has_avx2_fma() {
            fn check<const M: usize, const H: usize>(tables: [&[f32]; 4], bitrev: &[u16; H], chunk_rev: &[u16]) {
                for seed in 1..4 {
                    let x: [f32; M] = signal(M, seed).try_into().unwrap();
                    let (mut re, mut im, mut u) = ([0.0; H], [0.0; H], [0.0; M]);
                    dct4_body::<M, H>(&x, &mut re, &mut im, &mut u, &tables, bitrev, 0.5);
                    let base = u;
                    // SAFETY: the CPU (or the build, under Miri) supports AVX2 and FMA.
                    #[allow(unsafe_code)]
                    unsafe {
                        crate::mdct_avx2::dct4::<M, H>(&x, &mut re, &mut im, &mut u, &tables, chunk_rev, 0.5)
                    };
                    let peak = base.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let err = base.iter().zip(&u).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(err <= peak * 2e-6, "M = {M}: error {err} for peak {peak}");
                }
            }
            check::<1024, 512>(
                [&ROT_LONG_RE, &ROT_LONG_IM, &POST_LONG_RE, &POST_LONG_IM],
                &BITREV_512,
                &BITREV_64,
            );
            check::<128, 64>(
                [&ROT_SHORT_RE, &ROT_SHORT_IM, &POST_SHORT_RE, &POST_SHORT_IM],
                &BITREV_64,
                &REV_3,
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // the O(N^2) reference is too slow under Miri
    fn long_matches_direct_formula() {
        let mut im = Imdct::new();
        for seed in 1..4 {
            let spec: [f32; 1024] = signal(1024, seed).try_into().unwrap();
            let mut out = [0.0; 2048];
            im.long(&spec, &mut out, 1.0);
            let want = direct(&spec);
            let err = out
                .iter()
                .zip(&want)
                .map(|(a, b)| (*a as f64 - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 2e-6, "max error {err}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn short_matches_direct_formula() {
        let mut im = Imdct::new();
        for seed in 1..4 {
            let spec: [f32; 128] = signal(128, seed).try_into().unwrap();
            let mut out = [0.0; 256];
            im.short(&spec, &mut out, 1.0);
            let want = direct(&spec);
            let err = out
                .iter()
                .zip(&want)
                .map(|(a, b)| (*a as f64 - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 2e-6, "max error {err}");
        }
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    /// `cargo test --release --lib timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn imdct_timing() {
        let mut im = Imdct::new();
        let spec = [0.01f32; 1024];
        let mut out = [0.0f32; 2048];
        let n = 51_682; // 10 minutes of stereo at 44.1 kHz
        let t = std::time::Instant::now();
        for _ in 0..n {
            im.long(core::hint::black_box(&spec), &mut out, 1.0);
            core::hint::black_box(&out);
        }
        std::eprintln!("long imdct x{n}: {:?}", t.elapsed());
    }

    /// The DCT-IV kernels side by side, interleaved over several rounds.
    /// `cargo test --release --lib timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    fn dct4_kernels_timing() {
        let x = [0.01f32; 1024];
        let tables: [&[f32]; 4] = [&ROT_LONG_RE, &ROT_LONG_IM, &POST_LONG_RE, &POST_LONG_IM];
        let (mut re, mut im, mut u) = ([0.0; 512], [0.0; 512], [0.0; 1024]);
        let n = 51_682;
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..7 {
            let t = std::time::Instant::now();
            for _ in 0..n {
                dct4_body::<1024, 512>(
                    core::hint::black_box(&x),
                    &mut re,
                    &mut im,
                    &mut u,
                    &tables,
                    &BITREV_512,
                    1.0,
                );
            }
            times[0].push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            for _ in 0..n {
                // SAFETY: test machine with AVX.
                unsafe {
                    dct4_avx::<1024, 512>(
                        core::hint::black_box(&x),
                        &mut re,
                        &mut im,
                        &mut u,
                        &tables,
                        &BITREV_512,
                        1.0,
                    )
                };
            }
            times[1].push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            for _ in 0..n {
                // SAFETY: test machine with AVX2 and FMA.
                unsafe {
                    crate::mdct_avx2::dct4::<1024, 512>(
                        core::hint::black_box(&x),
                        &mut re,
                        &mut im,
                        &mut u,
                        &tables,
                        &BITREV_64,
                        1.0,
                    )
                };
            }
            times[2].push(t.elapsed().as_secs_f64() * 1e3);
        }
        for (name, mut v) in ["baseline", "avx", "avx2+fma"].into_iter().zip(times) {
            v.sort_by(f64::total_cmp);
            std::eprintln!(
                "{name:10} x{n}: median {:.2} ms, min {:.2}, max {:.2}",
                v[3],
                v[0],
                v[6]
            );
        }
    }
}
