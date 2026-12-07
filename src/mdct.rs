//! Fixed-size IMDCT for N = 2048 and N = 256 (ISO/IEC 14496-3 4.6.11.3.1).
//!
//! The IMDCT of `M = N/2` coefficients is computed from a DCT-IV of size `M`, which in turn is an
//! `M/2`-point complex FFT between two rotations (`ROT_*` and `POST_*` tables). The FFT is
//! iterative radix-2 on split real and imaginary arrays, with the bit reversal folded into the
//! first rotation and each stage's twiddles stored contiguously (`TW_RE`, `TW_IM`), so every
//! butterfly loop runs over contiguous slices and vectorises. Every buffer is a fixed-size array.

use crate::tables::generated::{POST_LONG, POST_SHORT, ROT_LONG, ROT_SHORT, TW_IM, TW_RE};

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

/// In-place radix-2 decimation-in-time FFT of `N` points on split arrays (input in bit-reversed
/// order).
#[inline(always)]
#[allow(clippy::indexing_slicing)] // chunks of 4 and the stage twiddle ranges `h-1..2h-1 <= 511` are in bounds.
fn fft<const N: usize>(re: &mut [f32; N], im: &mut [f32; N]) {
    // First two stages as one radix-4 pass: twiddles 1 and -i.
    for (r, i) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (s0r, s0i) = (r[0] + r[1], i[0] + i[1]);
        let (s1r, s1i) = (r[0] - r[1], i[0] - i[1]);
        let (s2r, s2i) = (r[2] + r[3], i[2] + i[3]);
        let (s3r, s3i) = (r[2] - r[3], i[2] - i[3]);
        r[0] = s0r + s2r;
        i[0] = s0i + s2i;
        r[2] = s0r - s2r;
        i[2] = s0i - s2i;
        // s3 * (-i) = (s3i, -s3r)
        r[1] = s1r + s3i;
        i[1] = s1i - s3r;
        r[3] = s1r - s3i;
        i[3] = s1i + s3r;
    }
    let mut half = 4;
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

    /// IMDCT of `spec` (1024 values) into `out` (2048 values).
    pub(crate) fn long(&mut self, spec: &[f32; 1024], out: &mut [f32; 2048], scale: f32) {
        dct4::<1024, 512>(
            spec,
            &mut self.re_long,
            &mut self.im_long,
            &mut self.u_long,
            &ROT_LONG,
            &POST_LONG,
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
            &ROT_SHORT,
            &POST_SHORT,
            &BITREV_64,
            scale / 128.0,
        );
        expand::<128, 256>(&self.u_short, out);
    }
}

/// DCT-IV of size `M` (`H = M/2` complex points): `u[n] = scale * sum_k x[k] cos(pi/M (n+1/2)(k+1/2))`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::indexing_slicing)] // n, k < H: 2n < M, M-1-2n < M, 2n+1 < 2H = rot.len() = post.len(), bitrev[n] < H.
fn dct4<const M: usize, const H: usize>(
    x: &[f32; M],
    re: &mut [f32; H],
    im: &mut [f32; H],
    u: &mut [f32; M],
    rot: &[f32],
    post: &[f32],
    bitrev: &[u16; H],
    scale: f32,
) {
    let rot = &rot[..2 * H];
    let post = &post[..2 * H];
    for n in 0..H {
        let a = x[2 * n];
        let b = x[M - 1 - 2 * n];
        let (c, s) = (rot[2 * n] * scale, rot[2 * n + 1] * scale);
        let t = usize::from(bitrev[n]) & (H - 1);
        re[t] = a * c - b * s;
        im[t] = a * s + b * c;
    }
    fft::<H>(re, im);
    for k in 0..H {
        let (c, s) = (post[2 * k], post[2 * k + 1]);
        let (vr, vi) = (re[k], im[k]);
        u[2 * k] = vr * c - vi * s;
        u[M - 1 - 2 * k] = -(vr * s + vi * c);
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
                    acc += x as f64
                        * (std::f64::consts::PI / m as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos();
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
    #[cfg_attr(miri, ignore)] // the O(N^2) reference is too slow under Miri
    fn long_matches_direct_formula() {
        let mut im = Imdct::new();
        for seed in 1..4 {
            let spec: [f32; 1024] = signal(1024, seed).try_into().unwrap();
            let mut out = [0.0; 2048];
            im.long(&spec, &mut out, 1.0);
            let want = direct(&spec);
            let err = out.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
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
            let err = out.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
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
}
