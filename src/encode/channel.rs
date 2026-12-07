//! Per-channel quantisation with scalefactor constraints, codebook and section choice by dynamic
//! programming, exact bit counts, and the individual channel stream syntax.

use super::ChannelFrame;
use super::psy::layout_edges;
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
pub(super) fn quantise_channel(
    steps: &StepTable,
    bands: &BandLayout,
    f: &mut ChannelFrame,
    offset: i32,
    _scratch: &mut [i32],
) {
    let edges = layout_edges(bands, f.is_short());
    // Initial scalefactors.
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            let masked = f.masked.get(i).copied().unwrap_or(true);
            let s = if masked {
                -1
            } else {
                let base = f.base_sf.get(i).copied().unwrap_or(255);
                let min = f.min_sf.get(i).copied().unwrap_or(0);
                (base + offset).clamp(min, 255)
            };
            if let Some(v) = f.sf.get_mut(i) {
                *v = s;
            }
        }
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

/// Quantises every band whose scalefactor is set; marks all-zero bands (`sf = -1`).
fn quantise_all(steps: &StepTable, edges: &[u16], f: &mut ChannelFrame, became_zero: &mut bool) {
    let mut window = 0usize;
    for g in 0..f.num_groups {
        let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            let (lo, hi) = band(edges, b);
            let s = f.sf.get(i).copied().unwrap_or(-1);
            let mut max = 0;
            for w in window..window + glen {
                let r = w * 128 + lo..w * 128 + hi;
                let (Some(x), Some(xa), Some(q)) = (f.spec.get(r.clone()), f.xa.get(r.clone()), f.q.get_mut(r)) else {
                    continue;
                };
                if s < 0 {
                    q.fill(0);
                } else {
                    max = max.max(quant::quantise(x, xa, steps.inv(s), q));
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
}

fn band(edges: &[u16], b: usize) -> (usize, usize) {
    match (edges.get(b), edges.get(b + 1)) {
        (Some(&lo), Some(&hi)) => (usize::from(lo), usize::from(hi)),
        _ => (0, 0),
    }
}

/// Codebook candidates for a band with smallest book `min`: that pair (and the escape book next
/// to books 9 and 10). A larger book is rarely cheaper, and the section search may still merge a
/// band into a neighbour's section of the same book only when the costs allow it.
fn candidate_books(min: u8) -> &'static [u8] {
    match min {
        0 => &[0],
        1 => &[1, 2],
        3 => &[3, 4],
        5 => &[5, 6],
        7 => &[7, 8],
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
    for g in 0..f.num_groups {
        let glen = usize::from(f.group_len.get(g).copied().unwrap_or(0));
        let nb = f.max_sfb;
        // cost[b][cb]
        let mut cost = [[INF; 12]; 64];
        for b in 0..nb.min(64) {
            let i = g * 16 + b;
            let (lo, hi) = band(edges, b);
            let coded = f.sf.get(i).copied().unwrap_or(-1) >= 0;
            let mut max = 0;
            if coded {
                for w in window..window + glen {
                    for &v in f.q.get(w * 128 + lo..w * 128 + hi).unwrap_or(&[]) {
                        max = max.max(v.abs());
                    }
                }
            }
            let min = quant::min_book(max);
            let Some(row) = cost.get_mut(b) else { continue };
            for &cb in candidate_books(min) {
                let mut bits = 0;
                for w in window..window + glen {
                    bits += quant::band_bits(cb, f.q.get(w * 128 + lo..w * 128 + hi).unwrap_or(&[]));
                }
                if let Some(c) = row.get_mut(usize::from(cb)) {
                    *c = bits;
                }
            }
        }
        // DP: best[b][cb] = cost of bands 0..=b with band b in a section of book cb.
        let header = 4 + len_bits;
        let mut best = [[INF; 12]; 64];
        let mut from = [[0u8; 12]; 64];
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
            for cb in 0..12 {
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
            let s = f.sf.get(i).copied().unwrap_or(0);
            total += quant::sf_bits(s - prev_sf.unwrap_or(s));
            prev_sf = Some(s);
            total += cost.get(b).and_then(|r| r.get(usize::from(cb))).copied().unwrap_or(0);
        }
        window += glen;
    }
    f.payload_bits = total;
}

/// The global gain: the first coded band's scalefactor (100 if none).
fn global_gain(f: &ChannelFrame) -> i32 {
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            if f.book.get(i).copied().unwrap_or(0) != 0 {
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
    for g in 0..f.num_groups {
        for b in 0..f.max_sfb {
            let i = g * 16 + b;
            if f.book.get(i).copied().unwrap_or(0) == 0 {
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
            if cb == 0 {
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
