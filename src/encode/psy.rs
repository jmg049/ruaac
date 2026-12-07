//! Psychoacoustic model and block switching.
//!
//! The masking threshold of each scalefactor band follows the structure of ISO/IEC 13818-7
//! Annex B (model 2) in a band-wise form: band energies are spread over neighbouring bands with a
//! two-slope spreading function on the Bark scale (falling 25 dB per Bark towards lower and 10 dB
//! per Bark towards higher frequencies), the required signal-to-mask ratio moves between
//! noise-masking-tone and tone-masking-noise levels with the band's tonality, the result is
//! limited below by the absolute threshold of hearing (placed low, see [`FULL_SCALE_SPL`]) and, for long blocks, by
//! twice the previous frame's threshold (pre-echo control). Tonality is estimated from the band's peak-to-mean energy
//! ratio rather than from model 2's unpredictability measure, which needs two past spectra.
//!
//! Transients are detected on the high-passed input in 128-sample segments aligned with the short
//! windows of the next block; an attack (a segment more than ten times as loud as the eight before
//! it, and above an absolute floor) switches that block to eight short windows.

use alloc::vec::Vec;

use crate::fmath;
use crate::tables::BandLayout;

/// Energy ratio over the preceding segments that counts as an attack.
const ATTACK_RATIO: f32 = 10.0;
/// Segment energy below which nothing counts as an attack (input in `[-1, 1]`, 128 samples of
/// first-differenced signal at about -60 dBFS).
const ATTACK_FLOOR: f32 = 128.0 * 1e-6;

/// Sound pressure level taken for a full-scale sine when placing the threshold in quiet. The
/// textbook value is about 96 dB; 156 dB in effect only floors the threshold of near-silent bands,
/// which scored better with ViSQOL on music (coding quiet detail rather than leaving holes).
const FULL_SCALE_SPL: f64 = 156.0;

/// Required signal-to-mask ratio in dB for a noise-like band and for a tonal band.
const SMR_NOISE: f32 = 6.0;
const SMR_TONE: f32 = 18.0;

/// Precomputed tables for one band layout (long or short windows).
pub(crate) struct BandModel {
    /// Spreading weights, `num_swb * num_swb`, row = maskee band.
    spread: Vec<f32>,
    /// Absolute threshold of each band, in the encoder's spectral energy units.
    ath: Vec<f32>,
    pub(crate) num_swb: usize,
}

impl BandModel {
    /// Builds the model of `edges` (band edges in coefficients of a window of `bins` lines) at
    /// `sample_rate`; `full_scale` is the MDCT energy of a full-scale sine in this transform.
    pub(crate) fn new(edges: &[u16], bins: usize, sample_rate: u32, full_scale: f64) -> Self {
        let num_swb = edges.len().saturating_sub(1);
        let hz_per_bin = f64::from(sample_rate) / 2.0 / bins as f64;
        let bark = |f: f64| 13.0 * fmath::atan(0.00076 * f) + 3.5 * fmath::atan((f / 7500.0) * (f / 7500.0));
        let centres: Vec<f64> = edges
            .windows(2)
            .map(|w| {
                let (a, b) = edge_pair(w);
                bark((a + b) * 0.5 * hz_per_bin)
            })
            .collect();
        let mut spread = Vec::with_capacity(num_swb * num_swb);
        for &zi in &centres {
            for &zj in &centres {
                // Maskee i, masker j. dz > 0: maskee above the masker.
                let dz = zi - zj;
                let db = if dz >= 0.0 { -10.0 * dz } else { 25.0 * dz };
                spread.push(fmath::pow(10.0, db / 10.0) as f32);
            }
        }
        let ath = edges
            .windows(2)
            .map(|w| {
                // Lowest point of the threshold in quiet over the band.
                let mut lowest = f64::INFINITY;
                let (a, b) = edge_pair(w);
                let steps = 4;
                for s in 0..=steps {
                    let f = ((a + (b - a) * f64::from(s) / f64::from(steps)) * hz_per_bin).max(20.0) / 1000.0;
                    let db = 3.64 * fmath::pow(f, -0.8) - 6.5 * fmath::exp(-0.6 * (f - 3.3) * (f - 3.3))
                        + 1e-3 * f * f * f * f;
                    lowest = lowest.min(db);
                }
                (full_scale * fmath::pow(10.0, (lowest - FULL_SCALE_SPL) / 10.0)) as f32
            })
            .collect();
        Self { spread, ath, num_swb }
    }
}

/// The two edges of a `windows(2)` item.
fn edge_pair(w: &[u16]) -> (f64, f64) {
    match w {
        [a, b] => (f64::from(*a), f64::from(*b)),
        _ => (0.0, 0.0),
    }
}

/// Per-band analysis of one channel: energy, masking threshold and the sum of `sqrt(|x|)` (used
/// to predict quantisation noise).
pub(crate) struct BandAnalysis {
    pub(crate) energy: [f32; 128],
    pub(crate) threshold: [f32; 128],
}

impl BandAnalysis {
    pub(crate) fn new() -> Self {
        Self {
            energy: [0.0; 128],
            threshold: [0.0; 128],
        }
    }
}

/// Computes energies and masking thresholds for the bands of one group (one long window, or the
/// windows of one short-window group). `band_energy[b]` and `band_peak[b]` are the band's energy
/// and largest squared coefficient, `band_width[b]` its number of coefficients.
pub(crate) fn thresholds(
    model: &BandModel,
    band_energy: &[f32],
    band_peak: &[f32],
    band_width: &[f32],
    max_sfb: usize,
    out: &mut [f32],
) {
    let n = model.num_swb.min(band_energy.len()).min(out.len());
    for i in 0..n.min(max_sfb) {
        let row = model
            .spread
            .get(i * model.num_swb..(i + 1) * model.num_swb)
            .unwrap_or(&[]);
        let spread_e: f32 = row.iter().zip(band_energy).map(|(w, e)| w * e).sum();
        let e = band_energy.get(i).copied().unwrap_or(0.0);
        let width = band_width.get(i).copied().unwrap_or(1.0).max(2.0);
        let peak = band_peak.get(i).copied().unwrap_or(0.0);
        // Tonality from the peak-to-mean ratio: 0 for a flat band, 1 for a single line.
        let tonality = if e > 0.0 && peak > 0.0 {
            (fmath::log2f(peak * width / e) / fmath::log2f(width)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let smr = SMR_NOISE + (SMR_TONE - SMR_NOISE) * tonality;
        let thr = spread_e * fmath::exp2f(-smr * core::f32::consts::LOG2_10 / 10.0);
        let ath = model.ath.get(i).copied().unwrap_or(0.0);
        if let Some(o) = out.get_mut(i) {
            *o = thr.max(ath);
        }
    }
}

/// Transient detector for one channel.
pub(crate) struct TransientDetector {
    /// Energies of the most recent segments, oldest first.
    history: [f32; 8],
}

impl TransientDetector {
    pub(crate) fn new() -> Self {
        Self { history: [0.0; 8] }
    }

    /// Looks for an attack in `region`, the 1152 samples (nine 128-sample segments, the last
    /// overlapping the next region) under the short windows of the next block. Returns the index
    /// of the first short window (0 to 7) that holds the attack.
    pub(crate) fn attack(&mut self, region: &[f32]) -> Option<usize> {
        let mut found = None;
        let mut prev = region.first().copied().unwrap_or(0.0);
        for (w, seg) in region.chunks_exact(128).take(8).enumerate() {
            let mut e = 0.0f32;
            for &x in seg {
                let d = x - prev;
                prev = x;
                e += d * d;
            }
            let reference = self.history.iter().sum::<f32>() / 8.0;
            if found.is_none() && e > ATTACK_FLOOR && e > ATTACK_RATIO * reference {
                found = Some(w);
            }
            self.history.rotate_left(1);
            if let Some(last) = self.history.last_mut() {
                *last = e;
            }
        }
        found
    }
}

/// Splits eight short windows into groups: the windows before the attack, the attack window, and
/// the rest. Returns the number of groups and their lengths.
pub(crate) fn short_groups(attack: Option<usize>) -> (usize, [u8; 8]) {
    let mut len = [0u8; 8];
    let mut n = 0;
    let a = attack.unwrap_or(0).min(7);
    let mut push = |l: usize| {
        if l > 0 {
            if let Some(slot) = len.get_mut(n) {
                *slot = l as u8;
            }
            n += 1;
        }
    };
    push(a);
    push(1);
    push(7 - a);
    (n, len)
}

/// Band layout lookups shared with the quantiser.
pub(crate) fn layout_edges(layout: &BandLayout, short: bool) -> &'static [u16] {
    if short { layout.short } else { layout.long }
}
