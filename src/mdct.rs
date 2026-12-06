//! Fixed-size IMDCT for N = 2048 and N = 256 (ISO/IEC 14496-3 4.6.11.3.1).
//!
//! The IMDCT of `M = N/2` coefficients is computed from a DCT-IV of size `M`, which in turn is an
//! `M/2`-point complex FFT between two rotations (`ROT_*` tables). The FFT is iterative radix-2 with
//! the bit reversal folded into the first rotation. Every buffer is a fixed-size array, so the
//! kernels index with constants and loop bounds the compiler can see.

use crate::tables::generated::{POST_LONG, POST_SHORT, ROT_LONG, ROT_SHORT, TWIDDLE_512};

/// One complex value.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Complex {
    pub(crate) re: f32,
    pub(crate) im: f32,
}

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

/// In-place radix-2 decimation-in-time FFT of `N` points (input already in bit-reversed order).
/// `STRIDE` is `512 / N`, the step through the 512-point twiddle table.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // every index is below N: see the loop bounds.
fn fft<const N: usize, const STRIDE: usize>(z: &mut [Complex; N]) {
    // First two stages as one radix-4 pass: twiddles are 1 and -i.
    for c in z.chunks_exact_mut(4) {
        let (a, b, cc, d) = (c[0], c[1], c[2], c[3]);
        let s0 = Complex { re: a.re + b.re, im: a.im + b.im };
        let s1 = Complex { re: a.re - b.re, im: a.im - b.im };
        let s2 = Complex { re: cc.re + d.re, im: cc.im + d.im };
        let s3 = Complex { re: cc.re - d.re, im: cc.im - d.im };
        c[0] = Complex { re: s0.re + s2.re, im: s0.im + s2.im };
        c[2] = Complex { re: s0.re - s2.re, im: s0.im - s2.im };
        // s3 * (-i) = (s3.im, -s3.re)
        c[1] = Complex { re: s1.re + s3.im, im: s1.im - s3.re };
        c[3] = Complex { re: s1.re - s3.im, im: s1.im + s3.re };
    }
    let mut half = 4;
    while half < N {
        let step = (N / (2 * half)) * STRIDE;
        for block in z.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (j, (a, b)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                let t = j * step;
                let wr = TWIDDLE_512[2 * t];
                let wi = TWIDDLE_512[2 * t + 1];
                let br = b.re * wr - b.im * wi;
                let bi = b.re * wi + b.im * wr;
                *b = Complex { re: a.re - br, im: a.im - bi };
                *a = Complex { re: a.re + br, im: a.im + bi };
            }
        }
        half *= 2;
    }
}

/// Inverse MDCT of 1024 coefficients to 2048 samples, including the standard's `2/N` factor and
/// an extra `scale` (the decoder passes `1/32768` to produce output in `[-1, 1]`).
pub(crate) struct Imdct {
    z_long: [Complex; 512],
    u_long: [f32; 1024],
    z_short: [Complex; 64],
    u_short: [f32; 128],
}

impl Imdct {
    pub(crate) fn new() -> Self {
        Self {
            z_long: [Complex::default(); 512],
            u_long: [0.0; 1024],
            z_short: [Complex::default(); 64],
            u_short: [0.0; 128],
        }
    }

    /// IMDCT of `spec` (1024 values) into `out` (2048 values).
    #[allow(clippy::indexing_slicing)] // indices are below the fixed array lengths by the loop bounds.
    pub(crate) fn long(&mut self, spec: &[f32; 1024], out: &mut [f32; 2048], scale: f32) {
        dct4::<1024, 512, 1>(spec, &mut self.z_long, &mut self.u_long, &ROT_LONG, &POST_LONG, &BITREV_512, scale / 1024.0);
        expand::<1024, 2048>(&self.u_long, out);
    }

    /// IMDCT of `spec` (128 values) into `out` (256 values).
    pub(crate) fn short(&mut self, spec: &[f32; 128], out: &mut [f32; 256], scale: f32) {
        dct4::<128, 64, 8>(spec, &mut self.z_short, &mut self.u_short, &ROT_SHORT, &POST_SHORT, &BITREV_64, scale / 128.0);
        expand::<128, 256>(&self.u_short, out);
    }
}

/// DCT-IV of size `M` (`H = M/2` complex points): `u[n] = scale * sum_k x[k] cos(pi/M (n+1/2)(k+1/2))`.
#[inline(always)]
#[allow(clippy::indexing_slicing)] // n, k < H, so 2n < M, M-1-2n < M, 2n+1 < 2H = rot.len() = post.len() and bitrev[n] < H.
fn dct4<const M: usize, const H: usize, const STRIDE: usize>(
    x: &[f32; M],
    z: &mut [Complex; H],
    u: &mut [f32; M],
    rot: &[f32],
    post: &[f32],
    bitrev: &[u16; H],
    scale: f32,
) {
    let rot = &rot[..2 * H];
    let post = &post[..2 * H];
    for n in 0..H {
        let re = x[2 * n];
        let im = x[M - 1 - 2 * n];
        let (c, s) = (rot[2 * n] * scale, rot[2 * n + 1] * scale);
        z[usize::from(bitrev[n])] = Complex { re: re * c - im * s, im: re * s + im * c };
    }
    fft::<H, STRIDE>(z);
    for k in 0..H {
        let (c, s) = (post[2 * k], post[2 * k + 1]);
        let v = z[k];
        let re = v.re * c - v.im * s;
        let im = v.re * s + v.im * c;
        u[2 * k] = re;
        u[M - 1 - 2 * k] = -im;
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
