//! Per-channel quantisation with scalefactor constraints, codebook and section choice by dynamic
//! programming, exact bit counts, and the individual channel stream syntax.

use super::ChannelFrame;
use super::psy::{BandModel, layout_edges};

/// Largest noise-to-energy ratio allowed in a coded band (-3 dB), up to offset
/// [`HOLE_RELAX_OFFSET`]; above it the cap grows with the allowance, so a frame that cannot fit
/// with every band coded lets its least audible bands go before upper bands are cut.
const HOLE_SNR: f32 = 0.5;
const HOLE_RELAX_OFFSET: i32 = 8;
/// Perceptual noise substitution: a long-window band from this frequency up, at least this flat
/// (white noise gives about 0.28), whose allowed noise is at least this fraction of its energy,
/// is sent as noise of its energy instead of coded values.
const PNS_START_HZ: usize = 4000;
const PNS_FLATNESS: f32 = 0.15;
const PNS_NOISE_RATIO: f32 = 0.25;
/// The noise energy codebook number.
const NOISE_HCB: u8 = 13;
use super::quant::{self, INF, StepTable};
use crate::bits::BitWriter;
use crate::tables::BandLayout;

/// Number of bits of `ics_info()`.
pub(super) fn ics_info_bits(f: &ChannelFrame) -> u32 {
    if f.is_short() { 15 } else { 11 }
}

/// Bits of the per-band mid/side flags (the 2-bit `ms_mask_present` is counted by the caller).
pub(super) fn ms_mask_bits(f: &ChannelFrame) -> u32 {
    if ms_mode(f) == 1 {
        (f.num_groups * f.max_sfb) as u32
    } else {
        0
    }
}

/// `ms_mask_present`: 0 none, 1 per band, 2 all bands.
fn ms_mode(f: &ChannelFrame) -> u32 {
    let mut any = false;
    let mut all = true;
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let used = f.ms.get(g * 16 + b).copied().unwrap_or(false);
            any |= used;
            all &= used;
        }
    }
    if !any {
        0
    } else if all {
        2
    } else {
        1
    }
}

/// Bits of section data, scalefactors and spectral data from the last [`quantise_channel`].
pub(super) fn channel_payload_bits(f: &ChannelFrame, _bands: &BandLayout) -> u32 {
    f.payload_bits
}

/// Quantises the channel with every band's predicted scalefactor plus `offset`, enforces the
/// scalefactor difference limit of 60 between coded bands, chooses codebooks and sections, and
/// records the exact payload size.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantise_channel(
    steps: &StepTable,
    bands: &BandLayout,
    model: &BandModel,
    sample_rate: u32,
    ath_scale: f32,
    f: &mut ChannelFrame,
    offset: i32,
    _scratch: &mut [i32],
) {
    let edges = layout_edges(bands, f.is_short());
    // Each band's scalefactor: the coarsest whose actual quantisation error stays within the
    // band's masking threshold scaled by the offset (noise power grows by 2^(3/8) per step). A
    // band whose whole energy is within that allowance is left out.
    let allow = crate::fmath::exp2f(0.375 * offset as f32);
    let hole_snr = HOLE_SNR * crate::fmath::exp2f(0.375 * (offset - HOLE_RELAX_OFFSET).max(0) as f32);
    let mut window = 0usize;
    for g in 0..f.num_groups {
        let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            let masked = f.masked.get(i).copied().unwrap_or(true);
            let energy = f.analysis.energy.get(i).copied().unwrap_or(0.0);
            let weight = model.nmr_weight.get(b).copied().unwrap_or(1.0);
            let ath = model.ath.get(b).copied().unwrap_or(0.0) * glen as f32 * ath_scale;
            // The allowed noise never exceeds half the band's energy: a band above the threshold
            // in quiet is coded, however coarsely, rather than left as a hole.
            let wanted = f.analysis.threshold.get(i).copied().unwrap_or(0.0) * allow * weight;
            let target = wanted.min(energy * hole_snr);
            let (lo_edge, _) = band(edges, b);
            let pns = !f.is_short()
                && lo_edge * sample_rate as usize / 2048 >= PNS_START_HZ
                && !f.ms.get(i).copied().unwrap_or(false)
                && f.analysis.flatness.get(i).copied().unwrap_or(0.0) >= PNS_FLATNESS
                && wanted >= energy * PNS_NOISE_RATIO
                && energy > ath * allow;
            if let Some(n) = f.noise.get_mut(i) {
                *n = pns;
            }
            if pns {
                if let (Some(v), Some(nrg)) = (f.sf.get_mut(i), f.noise_nrg.get_mut(i)) {
                    *v = -1;
                    *nrg = crate::fmath::ceilf(2.0 * crate::fmath::log2f(energy) - 0.5) as i32;
                }
                continue;
            }
            let s = if masked || energy <= ath * allow {
                -1
            } else {
                let base = f.base_sf.get(i).copied().unwrap_or(255);
                let min = f.min_sf.get(i).copied().unwrap_or(0);
                let (lo, hi) = band(edges, b);
                // Start from this band's last search, moved by the change of offset, or else from
                // the prediction.
                let start = match f.last_search.get(i).copied() {
                    Some((s, o)) if s != i32::MIN => s + (offset - o),
                    _ => base + offset,
                };
                let s = search_sf(steps, f, i, window, glen, lo, hi, start.clamp(min, 255), min, target);
                if let Some(l) = f.last_search.get_mut(i) {
                    *l = (s, offset);
                }
                s
            };
            if let Some(v) = f.sf.get_mut(i) {
                *v = s;
            }
        }
        window += glen;
    }
    // Quantise, then enforce the difference limit by raising scalefactors (coarser is always
    // representable); a band that becomes all zero leaves the chain, so repeat until stable.
    for _ in 0..4 {
        let mut changed_to_zero = false;
        quantise_all(steps, edges, f, &mut changed_to_zero);
        if !limit_differences(f) && !changed_to_zero {
            break;
        }
    }
    quantise_all(steps, edges, f, &mut false);
    // Any remaining violation (pathological input): zero the offending bands.
    let mut prev: Option<i32> = None;
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            let s = f.sf.get(i).copied().unwrap_or(-1);
            if s < 0 {
                continue;
            }
            if let Some(p) = prev {
                if (s - p).abs() > 60 {
                    zero_band(edges, f, g, b);
                    continue;
                }
            }
            prev = Some(s);
        }
    }
    choose_books(edges, f);
}

/// Distortion of band `i` (windows `window..window + glen`, coefficients `lo..hi` of each) at
/// scalefactor `s`, remembered for the rest of the frame.
#[allow(clippy::too_many_arguments)]
fn band_distortion(
    steps: &StepTable,
    f: &mut ChannelFrame,
    i: usize,
    window: usize,
    glen: usize,
    lo: usize,
    hi: usize,
    s: i32,
) -> f32 {
    if let Some(memo) = f.memo.get(i) {
        let n = usize::from(f.memo_len.get(i).copied().unwrap_or(0)).min(memo.len());
        if let Some(&(_, d)) = memo.iter().take(n).find(|m| i32::from(m.0) == s) {
            return d;
        }
    }
    let mut d = 0.0;
    for w in window..window + glen {
        let r = w * 128 + lo..w * 128 + hi;
        if let (Some(x), Some(xa)) = (f.spec.get(r.clone()), f.xa.get(r)) {
            d += quant::distortion(x, xa, steps, s);
        }
    }
    if let (Some(memo), Some(n)) = (f.memo.get_mut(i), f.memo_len.get_mut(i)) {
        let slot = usize::from(*n) % memo.len();
        if let Some(m) = memo.get_mut(slot) {
            *m = (s as i16, d);
        }
        *n = n.wrapping_add(1);
    }
    d
}

/// The largest scalefactor in `min..=255` whose distortion is at most `target`, searched from
/// `start` by doubling steps and then bisection (distortion grows with the scalefactor); `min`
/// if none qualifies.
#[allow(clippy::too_many_arguments)]
fn search_sf(
    steps: &StepTable,
    f: &mut ChannelFrame,
    i: usize,
    window: usize,
    glen: usize,
    lo: usize,
    hi: usize,
    start: i32,
    min: i32,
    target: f32,
) -> i32 {
    let dist = |s: i32, f: &mut ChannelFrame| band_distortion(steps, f, i, window, glen, lo, hi, s);
    // `good` meets the target, `bad` does not; find them around `start`.
    let (mut good, mut bad);
    if dist(start, f) <= target {
        good = start;
        let mut step = 1;
        loop {
            let t = (good + step).min(255);
            if t == good {
                return good;
            }
            if dist(t, f) <= target {
                good = t;
                step *= 2;
            } else {
                bad = t;
                break;
            }
        }
    } else {
        bad = start;
        let mut step = 1;
        loop {
            let t = (bad - step).max(min);
            if t == bad {
                return min;
            }
            if dist(t, f) <= target {
                good = t;
                break;
            }
            bad = t;
            step *= 2;
        }
    }
    while bad - good > 1 {
        let mid = good + (bad - good) / 2;
        if dist(mid, f) <= target {
            good = mid;
        } else {
            bad = mid;
        }
    }
    good
}

/// Quantises every band whose scalefactor is set; marks all-zero bands (`sf = -1`).
fn quantise_all(steps: &StepTable, edges: &[u16], f: &mut ChannelFrame, became_zero: &mut bool) {
    let mut window = 0usize;
    for g in 0..f.num_groups {
        let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            let (lo, hi) = band(edges, b);
            let s = f.sf.get(i).copied().unwrap_or(-1).max(-1);
            let mut max = 0;
            if f.q_sf.get(i) == Some(&s) {
                max = f.q_max.get(i).copied().unwrap_or(0);
            } else {
                for w in window..window + glen {
                    let r = w * 128 + lo..w * 128 + hi;
                    let (Some(x), Some(xa), Some(q)) = (f.spec.get(r.clone()), f.xa.get(r.clone()), f.q.get_mut(r))
                    else {
                        continue;
                    };
                    if s < 0 {
                        q.fill(0);
                    } else {
                        max = max.max(quant::quantise(x, xa, steps.inv(s), q));
                    }
                }
                if let (Some(qs), Some(qm)) = (f.q_sf.get_mut(i), f.q_max.get_mut(i)) {
                    *qs = s;
                    *qm = max;
                }
            }
            if s >= 0 && max == 0 {
                if let Some(v) = f.sf.get_mut(i) {
                    *v = -1;
                }
                *became_zero = true;
            }
        }
        window += glen;
    }
    // Clear the coefficients above max_sfb.
    let top = edges.get(f.max_sfb).map_or(0, |&e| usize::from(e));
    let windows = if f.is_short() { 8 } else { 1 };
    let width = if f.is_short() { 128 } else { 1024 };
    for w in 0..windows {
        if let Some(q) = f.q.get_mut(w * width + top..(w + 1) * width) {
            q.fill(0);
        }
    }
}

/// Raises scalefactors so consecutive coded bands differ by at most 60. Returns true if any
/// changed.
fn limit_differences(f: &mut ChannelFrame) -> bool {
    let coded: alloc::vec::Vec<usize> = (0..f.num_groups)
        .flat_map(|g| (0..f.max_sfb).map(move |b| g * 16 + b))
        .filter(|&i| f.sf.get(i).copied().unwrap_or(-1) >= 0)
        .collect();
    let mut changed = false;
    // Backward: a band may not be more than 60 below the next one.
    for k in (1..coded.len()).rev() {
        let (Some(&a), Some(&b)) = (coded.get(k - 1), coded.get(k)) else {
            continue;
        };
        let (sa, sb) = (f.sf.get(a).copied().unwrap_or(0), f.sf.get(b).copied().unwrap_or(0));
        if sb - sa > 60 {
            if let Some(v) = f.sf.get_mut(a) {
                *v = (sb - 60).min(255);
                changed = true;
            }
        }
    }
    // Forward: nor more than 60 below the previous one.
    for k in 1..coded.len() {
        let (Some(&a), Some(&b)) = (coded.get(k - 1), coded.get(k)) else {
            continue;
        };
        let (sa, sb) = (f.sf.get(a).copied().unwrap_or(0), f.sf.get(b).copied().unwrap_or(0));
        if sa - sb > 60 {
            if let Some(v) = f.sf.get_mut(b) {
                *v = (sa - 60).min(255);
                changed = true;
            }
        }
    }
    changed
}

fn zero_band(edges: &[u16], f: &mut ChannelFrame, g: usize, b: usize) {
    let (lo, hi) = band(edges, b);
    let start: usize = f.group_len.iter().take(g).map(|&l| usize::from(l)).sum();
    let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
    for w in start..start + glen {
        if let Some(q) = f.q.get_mut(w * 128 + lo..w * 128 + hi) {
            q.fill(0);
        }
    }
    if let Some(v) = f.sf.get_mut(g * 16 + b) {
        *v = -1;
    }
    if let Some(v) = f.q_sf.get_mut(g * 16 + b) {
        *v = -1;
    }
}

fn band(edges: &[u16], b: usize) -> (usize, usize) {
    match (edges.get(b), edges.get(b + 1)) {
        (Some(&lo), Some(&hi)) => (usize::from(lo), usize::from(hi)),
        _ => (0, 0),
    }
}

/// Codebook candidates for a band with smallest book `min`: that pair and the next one up (and
/// the escape book next to books 9 and 10), so the section search can merge a band into a
/// neighbour's section of a larger book. An all-zero band can also join a section of book 1, 3,
/// 5, 7 or 9, coding its zeros (and a scalefactor equal to the previous one) instead of opening
/// two sections around it.
fn candidate_books(min: u8) -> &'static [u8] {
    match min {
        0 => &[0, 1, 3, 5, 7, 9],
        1 => &[1, 2, 3, 4],
        3 => &[3, 4, 5, 6],
        5 => &[5, 6, 7, 8],
        7 => &[7, 8, 9, 10],
        9 => &[9, 10, 11],
        _ => &[11],
    }
}

/// Chooses each band's codebook and the sectioning by dynamic programming over the bands of each
/// group (a new section costs 4 bits plus its length field), and records the payload bits.
fn choose_books(edges: &[u16], f: &mut ChannelFrame) {
    let short = f.is_short();
    let (len_bits, esc) = if short { (3u32, 7usize) } else { (5u32, 31usize) };
    let mut total = 0u32;
    let mut window = 0usize;
    let mut prev_sf: Option<i32> = None;
    let mut prev_noise: Option<i32> = None;
    for g in 0..f.num_groups {
        let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
        let nb = f.max_sfb;
        // cost[b][cb]
        let mut cost = [[INF; 16]; 64];
        for b in 0..nb.min(64) {
            let i = g * 16 + b;
            let (lo, hi) = band(edges, b);
            let s_i = f.sf.get(i).copied().unwrap_or(-1);
            let coded = s_i >= 0;
            let max = if coded { f.q_max.get(i).copied().unwrap_or(0) } else { 0 };
            let min = quant::min_book(max);
            let Some(row) = cost.get_mut(b) else { continue };
            if coded && f.cost_sf.get(i) == Some(&s_i) {
                if let Some(cached) = f.cost_row.get(i) {
                    *row = *cached;
                }
                continue;
            }
            if f.noise.get(i).copied().unwrap_or(false) {
                if let Some(c) = row.get_mut(usize::from(NOISE_HCB)) {
                    *c = 0;
                }
                continue;
            }
            for &cb in candidate_books(min) {
                let bits = if min == 0 {
                    // Zeros, plus one bit for a scalefactor difference of zero.
                    if cb == 0 {
                        0
                    } else {
                        quant::zero_bits(cb, (hi - lo) * glen) + 1
                    }
                } else {
                    let mut bits = 0;
                    for w in window..window + glen {
                        bits += quant::band_bits(cb, f.q.get(w * 128 + lo..w * 128 + hi).unwrap_or(&[]));
                    }
                    bits
                };
                if let Some(c) = row.get_mut(usize::from(cb)) {
                    *c = bits;
                }
            }
            if coded {
                if let (Some(cs), Some(cr)) = (f.cost_sf.get_mut(i), f.cost_row.get_mut(i)) {
                    *cs = s_i;
                    *cr = *row;
                }
            }
        }
        // DP: best[b][cb] = cost of bands 0..=b with band b in a section of book cb.
        let header = 4 + len_bits;
        let mut best = [[INF; 16]; 64];
        let mut from = [[0u8; 16]; 64];
        for b in 0..nb.min(64) {
            let prev_min = if b == 0 {
                (0u32, 0u8)
            } else {
                best.get(b - 1)
                    .map(|r| {
                        r.iter()
                            .enumerate()
                            .fold((INF, 0u8), |acc, (cb, &v)| if v < acc.0 { (v, cb as u8) } else { acc })
                    })
                    .unwrap_or((INF, 0))
            };
            for cb in 0..16 {
                let c = cost.get(b).and_then(|r| r.get(cb)).copied().unwrap_or(INF);
                if c >= INF {
                    continue;
                }
                let cont = if b == 0 {
                    INF
                } else {
                    best.get(b - 1).and_then(|r| r.get(cb)).copied().unwrap_or(INF)
                };
                let new = prev_min.0.saturating_add(header);
                let (v, src) = if cont <= new {
                    (cont, cb as u8)
                } else {
                    (new, prev_min.1)
                };
                if let (Some(bv), Some(fv)) = (
                    best.get_mut(b).and_then(|r| r.get_mut(cb)),
                    from.get_mut(b).and_then(|r| r.get_mut(cb)),
                ) {
                    *bv = v.saturating_add(c);
                    *fv = src;
                }
            }
        }
        // Backtrack.
        if nb > 0 {
            let mut cb = best
                .get(nb - 1)
                .map(|r| {
                    r.iter()
                        .enumerate()
                        .fold((INF, 0u8), |acc, (c, &v)| if v < acc.0 { (v, c as u8) } else { acc })
                        .1
                })
                .unwrap_or(0);
            for b in (0..nb).rev() {
                if let Some(v) = f.book.get_mut(g * 16 + b) {
                    *v = cb;
                }
                cb = from.get(b).and_then(|r| r.get(usize::from(cb))).copied().unwrap_or(0);
            }
        }
        // A zero band coded in a section of a nonzero book carries the scalefactor of the coded
        // band before it (or after it, at the start), a difference of zero.
        let mut last = None;
        for b in 0..nb {
            let i = g * 16 + b;
            let s_i = f.sf.get(i).copied().unwrap_or(-1);
            let cb = f.book.get(i).copied().unwrap_or(0);
            if s_i >= 0 {
                last = Some(s_i);
            } else if cb != 0 && cb < 12 {
                let fill = last.or_else(|| (b + 1..nb).find_map(|k| f.sf.get(g * 16 + k).copied().filter(|&v| v >= 0)));
                if let (Some(v), Some(slot)) = (fill.or(prev_sf), f.sf.get_mut(i)) {
                    *slot = v;
                } else if let Some(bk) = f.book.get_mut(i) {
                    *bk = 0;
                }
            }
        }
        // Exact bits: sections, scalefactors, spectral data.
        let mut b = 0;
        while b < nb {
            let cb = f.book.get(g * 16 + b).copied().unwrap_or(0);
            let mut end = b + 1;
            while end < nb && f.book.get(g * 16 + end).copied() == Some(cb) {
                end += 1;
            }
            let len = end - b;
            total += 4 + len_bits * (len / esc + 1) as u32;
            b = end;
        }
        for b in 0..nb {
            let i = g * 16 + b;
            let cb = f.book.get(i).copied().unwrap_or(0);
            if cb == 0 {
                continue;
            }
            if cb == NOISE_HCB {
                // The first noise energy is sent in 9 bits relative to the global gain, the others
                // as differences; both are clamped to what the syntax carries.
                let gg = global_gain(f);
                let want = f.noise_nrg.get(i).copied().unwrap_or(0);
                let v = match prev_noise {
                    None => {
                        total += 9;
                        want.clamp(gg - 90 - 256, gg - 90 + 255)
                    },
                    Some(p) => {
                        let v = want.clamp(p - 60, p + 60);
                        total += quant::sf_bits(v - p);
                        v
                    },
                };
                if let Some(n) = f.noise_nrg.get_mut(i) {
                    *n = v;
                }
                prev_noise = Some(v);
                continue;
            }
            let s = f.sf.get(i).copied().unwrap_or(0);
            total += quant::sf_bits(s - prev_sf.unwrap_or(s));
            prev_sf = Some(s);
            total += cost.get(b).and_then(|r| r.get(usize::from(cb))).copied().unwrap_or(0);
        }
        window += glen;
    }
    f.payload_bits = total;
}

/// The global gain: the first band's scalefactor among bands with spectral data (100 if none).
fn global_gain(f: &ChannelFrame) -> i32 {
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            if (1..12).contains(&f.book.get(i).copied().unwrap_or(0)) {
                return f.sf.get(i).copied().unwrap_or(100);
            }
        }
    }
    100
}

pub(super) fn write_ics_info(w: &mut BitWriter, f: &ChannelFrame) {
    w.write(0, 1); // ics_reserved_bit
    w.write(f.seq.bits(), 2);
    w.write(0, 1); // sine window
    if f.is_short() {
        w.write(f.max_sfb as u32, 4);
        // scale_factor_grouping: bit (6 - k) set when window k + 1 joins window k's group.
        let mut bits = 0u32;
        let mut win = 0usize;
        for g in 0..f.num_groups {
            let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
            for k in 1..glen {
                let idx = win + k; // window index 1..7
                bits |= 1 << (7 - idx);
            }
            win += glen;
        }
        w.write(bits, 7);
    } else {
        w.write(f.max_sfb as u32, 6);
        w.write(0, 1); // predictor_data_present
    }
}

pub(super) fn write_ms_mask(w: &mut BitWriter, f: &ChannelFrame) {
    let mode = ms_mode(f);
    w.write(mode, 2);
    if mode == 1 {
        for g in 0..f.num_groups {
            for b in 0..f.max_sfb {
                w.bit(f.ms.get(g * 16 + b).copied().unwrap_or(false));
            }
        }
    }
}

/// Writes `individual_channel_stream()`.
pub(super) fn write_ics(w: &mut BitWriter, f: &ChannelFrame, bands: &BandLayout, with_info: bool) {
    let edges = layout_edges(bands, f.is_short());
    let gg = global_gain(f);
    w.write(gg.clamp(0, 255) as u32, 8);
    if with_info {
        write_ics_info(w, f);
    }
    // section_data
    let (len_bits, esc) = if f.is_short() { (3u32, 7usize) } else { (5u32, 31usize) };
    for g in 0..f.num_groups {
        let mut b = 0;
        while b < f.max_sfb {
            let cb = f.book.get(g * 16 + b).copied().unwrap_or(0);
            let mut end = b + 1;
            while end < f.max_sfb && f.book.get(g * 16 + end).copied() == Some(cb) {
                end += 1;
            }
            w.write(u32::from(cb), 4);
            let mut len = end - b;
            while len >= esc {
                w.write(esc as u32, len_bits);
                len -= esc;
            }
            w.write(len as u32, len_bits);
            b = end;
        }
    }
    // scale_factor_data
    let mut prev = gg;
    let mut prev_noise: Option<i32> = None;
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            let cb = f.book.get(i).copied().unwrap_or(0);
            if cb == 0 {
                continue;
            }
            if cb == NOISE_HCB {
                let v = f.noise_nrg.get(i).copied().unwrap_or(0);
                match prev_noise {
                    None => w.write((v - (gg - 90) + 256).clamp(0, 511) as u32, 9),
                    Some(p) => quant::write_sf(w, v - p),
                }
                prev_noise = Some(v);
                continue;
            }
            let s = f.sf.get(i).copied().unwrap_or(prev);
            quant::write_sf(w, s - prev);
            prev = s;
        }
    }
    w.write(0, 1); // pulse_data_present
    match &f.tns {
        Some(t) => {
            w.bit(true);
            w.write(1, 2); // n_filt
            w.write(1, 1); // coef_res: 4 bits
            w.write(u32::from(t.length), 6);
            w.write(u32::from(t.order), 5);
            if t.order > 0 {
                w.write(0, 1); // direction: upward
                w.write(0, 1); // coef_compress
                for &c in t.coef.iter().take(usize::from(t.order)) {
                    w.write((c as u32) & 0xF, 4);
                }
            }
        },
        None => w.bit(false),
    }
    w.write(0, 1); // gain_control_data_present
    // spectral_data
    let mut window = 0usize;
    for g in 0..f.num_groups {
        let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
        for b in 0..f.max_sfb {
            let cb = f.book.get(g * 16 + b).copied().unwrap_or(0);
            if cb == 0 || cb >= 12 {
                continue;
            }
            let (lo, hi) = band(edges, b);
            for win in window..window + glen {
                quant::write_band(w, cb, f.q.get(win * 128 + lo..win * 128 + hi).unwrap_or(&[]));
            }
        }
        window += glen;
    }
}
