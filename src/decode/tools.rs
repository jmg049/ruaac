//! Spectral tools: mid/side stereo (4.6.8.1), intensity stereo (4.6.8.2), perceptual noise
//! substitution (4.6.13) and temporal noise shaping (4.6.9).

use super::ics::{GROUP_STRIDE, INTENSITY_HCB, INTENSITY_HCB2, Ics, IcsInfo, NOISE_HCB, pow2_quarter};

/// Calls `f(index, window_range)` for every band below `max_sfb` of every window, where `index`
/// is the band's position in the per-band arrays and `window_range` the coefficient range of that
/// band in that window.
#[inline]
fn for_each_band(info: &IcsInfo, mut f: impl FnMut(usize, core::ops::Range<usize>)) {
    let mut window = 0usize;
    for g in 0..info.num_groups {
        let glen = usize::from(info.group_len.get(g).copied().unwrap_or(0));
        for sfb in 0..info.max_sfb {
            let (start, end) = info.band(sfb);
            for w in window..window + glen {
                f(g * GROUP_STRIDE + sfb, w * 128 + start..w * 128 + end);
            }
        }
        window += glen;
    }
}

/// Mid/side mask of a channel pair element.
pub(crate) struct MsMask {
    /// 0: off, 1: per band, 2: every band.
    pub(crate) present: u8,
    pub(crate) used: [bool; super::ics::BANDS],
}

impl MsMask {
    pub(crate) fn used(&self, index: usize) -> bool {
        match self.present {
            0 => false,
            2 => true,
            _ => self.used.get(index).copied().unwrap_or(false),
        }
    }
}

/// True for bands with no noise or intensity coding (zero bands included).
fn plain(cb: u8) -> bool {
    cb < NOISE_HCB
}

/// Applies mid/side decoding to bands where it is signalled and neither channel uses noise or
/// intensity coding.
pub(crate) fn mid_side(l: &mut Ics, r: &mut Ics, ms: &MsMask) {
    if ms.present == 0 {
        return;
    }
    let info = l.info;
    for_each_band(&info, |i, range| {
        let lt = l.band_type.get(i).copied().unwrap_or(0);
        let rt = r.band_type.get(i).copied().unwrap_or(0);
        if !ms.used(i) || !plain(lt) || !plain(rt) {
            return;
        }
        if let (Some(a), Some(b)) = (l.coef.get_mut(range.clone()), r.coef.get_mut(range)) {
            for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                let (m, s) = (*x, *y);
                *x = m + s;
                *y = m - s;
            }
        }
    });
}

/// Applies intensity stereo: right-channel bands coded with an intensity codebook are the left
/// channel scaled by `0.5^(is_position / 4)`, negated for codebook 14 and inverted again where the
/// M/S mask is set (`ms_mask_present == 1`).
pub(crate) fn intensity(l: &Ics, r: &mut Ics, ms: &MsMask) {
    let info = r.info;
    for_each_band(&info, |i, range| {
        let cb = r.band_type.get(i).copied().unwrap_or(0);
        if cb != INTENSITY_HCB && cb != INTENSITY_HCB2 {
            return;
        }
        let mut scale = pow2_quarter(-r.sf.get(i).copied().unwrap_or(0));
        if cb == INTENSITY_HCB2 {
            scale = -scale;
        }
        if ms.present == 1 && ms.used(i) {
            scale = -scale;
        }
        if let (Some(src), Some(dst)) = (l.coef.get(range.clone()), r.coef.get_mut(range)) {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = *s * scale;
            }
        }
    });
}

/// The noise generator of PNS: a 32-bit linear congruential generator (Numerical Recipes
/// constants). Deterministic, so a stream always decodes to the same samples.
#[derive(Clone, Copy)]
pub(crate) struct Noise {
    pub(crate) state: u32,
}

impl Noise {
    pub(crate) const SEED: u32 = 0x1F2E_3D4C;

    #[inline]
    fn next(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.state as i32 as f32
    }

    /// Fills `dst` with noise scaled to energy `2^(nrg / 2)`.
    fn fill(&mut self, dst: &mut [f32], nrg: i32) {
        let mut energy = 0.0f32;
        for d in dst.iter_mut() {
            let v = self.next();
            *d = v;
            energy += v * v;
        }
        if energy > 0.0 {
            let scale = pow2_quarter(nrg) / sqrt(energy);
            for d in dst.iter_mut() {
                *d *= scale;
            }
        }
    }
}

/// Square root without `std` (Newton's method from a bit-level estimate; exact to f32 rounding
/// within two ulps for positive normal inputs). Used once per noise band.
fn sqrt(x: f32) -> f32 {
    let x = f64::from(x);
    let mut y = f64::from_bits((x.to_bits() >> 1) + (1023u64 << 51));
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    y as f32
}

/// Fills the noise bands of one channel. For the right channel of a pair, `left` holds the left
/// channel and the generator states saved for its noise bands: where both channels are noise and
/// the M/S mask is set, the right channel reuses the left channel's noise (correlated noise).
pub(crate) fn pns(
    ics: &mut Ics,
    noise: &mut Noise,
    saved: &mut [u32; super::ics::BANDS],
    pair: Option<(&Ics, &MsMask)>,
) {
    let info = ics.info;
    let mut window = 0usize;
    for g in 0..info.num_groups {
        let glen = usize::from(info.group_len.get(g).copied().unwrap_or(0));
        for sfb in 0..info.max_sfb {
            let i = g * GROUP_STRIDE + sfb;
            if ics.band_type.get(i).copied() != Some(NOISE_HCB) {
                continue;
            }
            let nrg = ics.sf.get(i).copied().unwrap_or(0);
            let (start, end) = info.band(sfb);
            let correlated = pair.is_some_and(|(l, ms)| ms.used(i) && l.band_type.get(i).copied() == Some(NOISE_HCB));
            let mut generator = if correlated {
                Noise {
                    state: saved.get(i).copied().unwrap_or(Noise::SEED),
                }
            } else {
                if let Some(s) = saved.get_mut(i) {
                    *s = noise.state;
                }
                *noise
            };
            for w in window..window + glen {
                if let Some(dst) = ics.coef.get_mut(w * 128 + start..w * 128 + end) {
                    generator.fill(dst, nrg);
                }
            }
            if !correlated {
                *noise = generator;
            }
        }
        window += glen;
    }
}

/// Applies the TNS filters of one channel to its spectrum.
pub(crate) fn tns(ics: &mut Ics) {
    if !ics.tns.present {
        return;
    }
    let info = ics.info;
    let windows = if info.is_short() { 8 } else { 1 };
    let num_swb = info.swb.len() - 1;
    let limit = info.tns_max_bands.min(info.max_sfb);
    for w in 0..windows {
        let n_filt = usize::from(ics.tns.n_filt.get(w).copied().unwrap_or(0));
        let Some(filters) = ics.tns.filt.get(w) else { continue };
        let mut top = num_swb;
        for f in filters.iter().take(n_filt) {
            let bottom = top.saturating_sub(usize::from(f.length));
            let order = usize::from(f.order);
            let start = info.edge(bottom.min(limit));
            let end = info.edge(top.min(limit));
            top = bottom;
            if order == 0 || end <= start {
                continue;
            }
            let lpc = lpc_from_reflection(&f.coef, order);
            if let Some(band) = ics.coef.get_mut(w * 128 + start..w * 128 + end) {
                all_pole(band, &lpc, order, f.downward);
            }
        }
    }
}

/// Converts reflection coefficients to direct-form LPC coefficients `a[1..=order]` (`a[0] = 1`
/// is implied).
pub(crate) fn lpc_from_reflection(k: &[f32; 12], order: usize) -> [f32; 12] {
    let mut a = [0.0f32; 13];
    a[0] = 1.0;
    let mut b = [0.0f32; 13];
    for m in 1..=order.min(12) {
        let km = k.get(m - 1).copied().unwrap_or(0.0);
        for i in 1..m {
            if let (Some(bi), Some(&ai), Some(&ami)) = (b.get_mut(i), a.get(i), a.get(m - i)) {
                *bi = ai + km * ami;
            }
        }
        if let Some(bm) = b.get_mut(m) {
            *bm = km;
        }
        for i in 1..=m {
            if let (Some(ai), Some(&bi)) = (a.get_mut(i), b.get(i)) {
                *ai = bi;
            }
        }
    }
    let mut out = [0.0f32; 12];
    for (o, &v) in out.iter_mut().zip(a.iter().skip(1)) {
        *o = v;
    }
    out
}

/// All-pole filter `y[n] = x[n] - sum_{i=1..order} a[i] y[n-i]`, in place, upward or downward.
/// `order <= 12`.
///
/// The terms of `y[n-2]` and older are summed first, oldest first, and `a[1] y[n-1]` is subtracted
/// last, so the dependency from one output to the next is one multiply and one subtraction rather
/// than a chain through every term.
#[inline]
fn all_pole(x: &mut [f32], a: &[f32; 12], order: usize, downward: bool) {
    if downward {
        x.reverse();
    }
    let a = a.get(..order.min(12)).unwrap_or(&[]);
    let (a1, rest) = a.split_first().unwrap_or((&0.0, &[]));
    for n in 0..x.len() {
        let (prev, cur) = x.split_at_mut(n);
        let Some(c) = cur.first_mut() else { break };
        // `prev[n - k..]` holds y[n-k..n] (k = available history, at most the order).
        let k = a.len().min(n);
        let hist = prev.get(n - k..).unwrap_or(&[]);
        let Some((&y1, older)) = hist.split_last() else {
            continue;
        };
        let mut acc = 0.0f32;
        // older[j] = y[n-k+j] pairs with a[k-j], i.e. `rest[k-2-j]`.
        for (&y, &ai) in older.iter().zip(rest.get(..k - 1).unwrap_or(&[]).iter().rev()) {
            acc += ai * y;
        }
        *c = (*c - acc) - a1 * y1;
    }
    if downward {
        x.reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqrt_is_accurate() {
        for &x in &[1.0f32, 2.0, 1e-30, 3.5e30, 12345.678, 0.25] {
            let r = sqrt(x);
            assert!((r as f64 - (x as f64).sqrt()).abs() <= (x as f64).sqrt() * 2e-7, "{x}");
        }
    }

    /// The filter against the textbook recursion in f64, both directions, every order.
    #[test]
    fn all_pole_matches_the_recursion() {
        let a = [
            0.9f32, -0.5, 0.3, -0.2, 0.1, 0.05, -0.04, 0.03, -0.02, 0.01, 0.005, -0.002,
        ];
        for order in 0..=12 {
            for downward in [false, true] {
                let input: Vec<f32> = (0..40).map(|i| ((i * 7919) % 31) as f32 - 15.0).collect();
                let mut x = input.clone();
                all_pole(&mut x, &a, order, downward);
                let mut want = vec![0.0f64; input.len()];
                let idx: Vec<usize> = if downward {
                    (0..40).rev().collect()
                } else {
                    (0..40).collect()
                };
                for (m, &n) in idx.iter().enumerate() {
                    let mut y = input[n] as f64;
                    for i in 1..=order.min(m) {
                        y -= a[i - 1] as f64 * want[idx[m - i]];
                    }
                    want[n] = y;
                }
                for (g, w) in x.iter().zip(&want) {
                    assert!((*g as f64 - w).abs() <= 1e-4 * w.abs().max(1.0), "order {order}");
                }
            }
        }
    }

    #[test]
    fn noise_has_requested_energy() {
        let mut n = Noise { state: Noise::SEED };
        let mut band = [0.0f32; 32];
        n.fill(&mut band, 8);
        let e: f32 = band.iter().map(|v| v * v).sum();
        assert!((e - 16.0).abs() < 1e-3, "{e}");
    }
}
