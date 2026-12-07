//! Temporal noise shaping analysis for long windows (ISO/IEC 14496-3 4.6.9, encoder side).
//!
//! An LPC filter over frequency is fitted to the spectrum above about 1.4 kHz (Levinson-Durbin on
//! its autocorrelation, order up to 12). When it predicts well (prediction gain above 2; the ISO
//! reference encoder uses 1.4, which scored slightly lower with ViSQOL here), its reflection coefficients are quantised
//! with 4-bit resolution and the spectrum is filtered by the inverse (FIR) filter built from the quantised
//! coefficients, so the decoder's all-pole filter restores it and shapes the quantisation noise
//! in time like the signal's envelope.

use crate::decode::tools::lpc_from_reflection;
use crate::tables::generated::TNS_COEF_RES4;

/// Highest TNS order of AAC-LC long windows.
const MAX_ORDER: usize = 12;
/// Prediction gain needed to use TNS.
const MIN_GAIN: f64 = 2.0;
/// Lowest frequency TNS covers, in Hz.
const START_HZ: u32 = 1400;

/// One TNS filter as transmitted.
#[derive(Clone, Copy, Default)]
pub(crate) struct TnsFilter {
    /// Filter length in bands (from the top band down).
    pub(crate) length: u8,
    pub(crate) order: u8,
    /// Coefficient indices, -8 to 7.
    pub(crate) coef: [i8; MAX_ORDER],
}

impl TnsFilter {
    /// Bits of `tns_data()` for a long window with this filter.
    pub(crate) fn bits(&self) -> u32 {
        2 + 1 + 6 + 5 + 1 + 1 + 4 * u32::from(self.order)
    }
}

/// Analyses `spec` (one long window) and, if TNS pays, filters it in place and returns the
/// filter. `edges` are the long band edges, `num_swb` their count, `limit` the smaller of
/// TNS_MAX_BANDS and `max_sfb`.
#[allow(clippy::indexing_slicing)] // fixed arrays of MAX_ORDER + 1 indexed by loop counters up to MAX_ORDER.
pub(crate) fn analyse(spec: &mut [f32; 1024], edges: &[u16], limit: usize, sample_rate: u32) -> Option<TnsFilter> {
    let num_swb = edges.len().checked_sub(1)?;
    let start_band = edges
        .iter()
        .position(|&e| u32::from(e) * sample_rate / 2048 >= START_HZ)?
        .min(num_swb);
    if start_band >= limit {
        return None;
    }
    let lo = usize::from(*edges.get(start_band)?);
    let hi = usize::from(*edges.get(limit)?);
    let x = spec.get(lo..hi)?;
    if x.len() < 4 * MAX_ORDER {
        return None;
    }
    // Autocorrelation.
    let mut r = [0.0f64; MAX_ORDER + 1];
    for (lag, rv) in r.iter_mut().enumerate() {
        *rv = x
            .iter()
            .zip(x.iter().skip(lag))
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
    }
    if r[0] <= 0.0 {
        return None;
    }
    // Levinson-Durbin for reflection coefficients (sign convention of the decoder: the
    // prediction is x[n] ~ -sum a_i x[n-i]).
    let mut a = [0.0f64; MAX_ORDER + 1];
    a[0] = 1.0;
    let mut err = r[0];
    let mut k = [0.0f64; MAX_ORDER];
    for m in 1..=MAX_ORDER {
        let mut acc = r[m];
        for i in 1..m {
            acc += a[i] * r[m - i];
        }
        let km = -acc / err;
        k[m - 1] = km;
        let prev = a;
        for i in 1..m {
            a[i] = prev[i] + km * prev[m - i];
        }
        a[m] = km;
        err *= 1.0 - km * km;
        if err <= 0.0 {
            return None;
        }
    }
    if r[0] / err < MIN_GAIN {
        return None;
    }
    // Quantise the reflection coefficients to the nearest 4-bit table value.
    let mut filt = TnsFilter {
        length: (num_swb - start_band) as u8,
        ..TnsFilter::default()
    };
    let mut kq = [0.0f32; MAX_ORDER];
    let mut order = 0;
    for (i, &km) in k.iter().enumerate() {
        let (idx, val) = TNS_COEF_RES4
            .iter()
            .enumerate()
            .min_by(|a, b| (f64::from(*a.1) - km).abs().total_cmp(&(f64::from(*b.1) - km).abs()))
            .map_or((8, 0.0), |(j, &v)| (j, v));
        if let (Some(c), Some(q)) = (filt.coef.get_mut(i), kq.get_mut(i)) {
            *c = idx as i8 - 8;
            *q = val;
        }
        if idx != 8 {
            order = i + 1;
        }
    }
    if order == 0 {
        return None;
    }
    filt.order = order as u8;
    // FIR filter with the coefficients the decoder will use: e[n] = x[n] + sum a_i x[n-i].
    let lpc = lpc_from_reflection(&kq, order);
    let band = spec.get_mut(lo..hi)?;
    let mut state = [0.0f32; MAX_ORDER];
    for v in band.iter_mut() {
        let x0 = *v;
        let mut e = x0;
        for (ai, s) in lpc.iter().take(order).zip(state.iter()) {
            e += ai * s;
        }
        state.copy_within(0..MAX_ORDER - 1, 1);
        if let Some(s0) = state.first_mut() {
            *s0 = x0;
        }
        *v = e;
    }
    Some(filt)
}
