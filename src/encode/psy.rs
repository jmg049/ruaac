//! Psychoacoustic model and block switching.
//!
//! The masking threshold of each scalefactor band follows the structure of ISO/IEC 13818-7
//! Annex B (model 2) in a band-wise form: band energies are spread over neighbouring bands with a
//! two-slope spreading function on the Bark scale (falling 25 dB per Bark towards lower and 10 dB
//! per Bark towards higher frequencies), the required signal-to-mask ratio moves between
//! noise-masking-tone and tone-masking-noise levels with the band's tonality, the result is
//! limited below by the threshold in quiet (full scale at 96 dB SPL, moved down with the running
//! peak level, see [`ATH_MAX_LOWERING`]) and, for long blocks, by twice the previous frame's
//! threshold (pre-echo control). Tonality is estimated from the band's peak-to-mean energy ratio
//! rather than from model 2's unpredictability measure, which needs two past spectra.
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

/// Sound pressure level taken for a full-scale sine when placing the threshold in quiet.
const FULL_SCALE_SPL: f64 = 96.0;

/// The threshold in quiet assumes the loudest recent passage plays at full scale: it moves down
/// with the running peak level, by at most this factor (30 dB). A quiet recording is played
/// louder, so its quiet detail is more audible than its level alone suggests.
pub(crate) const ATH_MAX_LOWERING: f32 = 1e-3;
/// Per-frame decay of the running peak (about 5 dB per second at 48 kHz).
pub(crate) const PEAK_DECAY: f32 = 0.987;

/// Required signal-to-mask ratio in dB for a noise-like band and for a tonal band.
const SMR_NOISE: f32 = 6.0;
const SMR_TONE: f32 = 18.0;

/// Precomputed tables for one band layout (long or short windows).
pub(crate) struct BandModel {
    /// Spreading weights, `num_swb * num_swb`, row = maskee band.
    spread: Vec<f32>,
    /// Absolute threshold of each band, in the encoder's spectral energy units.
    pub(crate) ath: Vec<f32>,
    pub(crate) num_swb: usize,
    /// Relative noise-to-mask ratio each band is allowed: its lines per Bark, normalised to a
    /// geometric mean of one. Spending a bit lowers a band's noise in proportion to its noise
    /// over its line count, so with every Bark weighted alike the bit-optimal noise-to-mask ratio
    /// grows with the lines per Bark: narrow low bands get less noise, wide high bands more.
    pub(crate) nmr_weight: Vec<f32>,
    /// Width of each band in Bark: its weight in the rate-distortion refinement, so that every
    /// part of the spectrum counts by its critical-band width.
    pub(crate) bark_width: Vec<f32>,
    /// `1 / log2(n)` for band widths `n` (lines times windows) up to 1024.
    inv_log2: Vec<f32>,
}

impl BandModel {
    /// `1 / log2(width)`, from the table for integer widths.
    #[inline]
    fn inv_log2_width(&self, width: f32) -> f32 {
        match self.inv_log2.get(width as usize) {
            Some(&v) if v > 0.0 && (width as usize) as f32 == width => v,
            _ => 1.0 / fmath::log2f(width),
        }
    }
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
                    lowest = lowest.min(threshold_in_quiet(f));
                }
                (full_scale * fmath::pow(10.0, (lowest - FULL_SCALE_SPL) / 10.0)) as f32
            })
            .collect();
        let bark_width: Vec<f32> = edges
            .windows(2)
            .map(|w| {
                let (a, b) = edge_pair(w);
                (bark(b * hz_per_bin) - bark(a * hz_per_bin)).max(1e-3) as f32
            })
            .collect();
        let density: Vec<f64> = edges
            .windows(2)
            .map(|w| {
                let (a, b) = edge_pair(w);
                let dz = (bark(b * hz_per_bin) - bark(a * hz_per_bin)).max(1e-3);
                (b - a) / dz
            })
            .collect();
        let mean_log = density.iter().map(|&d| fmath::log10(d)).sum::<f64>() / density.len().max(1) as f64;
        let nmr_weight = density
            .iter()
            .map(|&d| fmath::pow(10.0, fmath::log10(d) - mean_log) as f32)
            .collect();
        let inv_log2 = (0..=1024u32)
            .map(|n| if n >= 2 { 1.0 / fmath::log2f(n as f32) } else { 0.0 })
            .collect();
        Self {
            inv_log2,
            spread,
            ath,
            num_swb,
            nmr_weight,
            bark_width,
        }
    }
}

/// Threshold in quiet in dB SPL at `khz`: Terhardt's approximation up to 8 kHz, then straight
/// lines through the ISO 389-7 free-field thresholds of young listeners (about 12 dB at 12.5 kHz,
/// 18 dB at 14 kHz, 40 dB at 16 kHz), and level from 16 kHz up. Terhardt's quartic term alone
/// overstates the threshold above 10 kHz by 10 to 25 dB, which would drop audible high-frequency
/// content. Above 16 kHz the measured thresholds rise by over 15 dB per kHz and differ between
/// listeners by more than that, and the playback level is only assumed; holding the 16 kHz value
/// lets the rate loop and the bandwidth limit, not the curve, decide whether the top band is coded
/// (on 15 items this raised ViSQOL by 0.05 to 0.09 from 64 to 192 kb/s with the noise-to-mask
/// ratio unchanged).
fn threshold_in_quiet(khz: f64) -> f64 {
    const HIGH: [(f64, f64); 4] = [(8.0, 4.8), (12.5, 12.3), (14.0, 18.4), (16.0, 40.2)];
    if khz < 8.0 {
        return 3.64 * fmath::pow(khz, -0.8) - 6.5 * fmath::exp(-0.6 * (khz - 3.3) * (khz - 3.3))
            + 1e-3 * khz * khz * khz * khz;
    }
    for pair in HIGH.windows(2) {
        if let [(f0, d0), (f1, d1)] = pair {
            if khz <= *f1 {
                return d0 + (d1 - d0) * (khz - f0) / (f1 - f0);
            }
        }
    }
    40.2
}

/// `sum(a[i] * b[i])` in eight partial sums, so the loop runs as vector operations.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (a.get(..n).unwrap_or(&[]), b.get(..n).unwrap_or(&[]));
    let mut acc = [0.0f32; 8];
    let (ac, at) = (a.chunks_exact(8), a.chunks_exact(8).remainder());
    let bt = b.chunks_exact(8).remainder();
    for (x, y) in ac.zip(b.chunks_exact(8)) {
        for ((s, &p), &q) in acc.iter_mut().zip(x).zip(y) {
            *s += p * q;
        }
    }
    let tail: f32 = at.iter().zip(bt).map(|(p, q)| p * q).sum();
    acc.iter().sum::<f32>() + tail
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
    /// Spectral flatness of the band (geometric over arithmetic mean of the squared
    /// coefficients): about 0.28 for noise, near 0 for a few lines.
    pub(crate) flatness: [f32; 128],
}

impl BandAnalysis {
    pub(crate) fn new() -> Self {
        Self {
            energy: [0.0; 128],
            threshold: [0.0; 128],
            flatness: [0.0; 128],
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
    ath_scale: f32,
    out: &mut [f32],
) {
    let n = model.num_swb.min(band_energy.len()).min(out.len());
    for i in 0..n.min(max_sfb) {
        let row = model
            .spread
            .get(i * model.num_swb..(i + 1) * model.num_swb)
            .unwrap_or(&[]);
        let spread_e = dot(row, band_energy);
        let e = band_energy.get(i).copied().unwrap_or(0.0);
        let width = band_width.get(i).copied().unwrap_or(1.0).max(2.0);
        let peak = band_peak.get(i).copied().unwrap_or(0.0);
        // Tonality from the peak-to-mean ratio: 0 for a flat band, 1 for a single line.
        let tonality = if e > 0.0 && peak > 0.0 {
            (fmath::log2f(peak * width / e) * model.inv_log2_width(width)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let smr = SMR_NOISE + (SMR_TONE - SMR_NOISE) * tonality;
        let thr = spread_e * fmath::exp2f(-smr * core::f32::consts::LOG2_10 / 10.0);
        let ath = model.ath.get(i).copied().unwrap_or(0.0) * ath_scale;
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
