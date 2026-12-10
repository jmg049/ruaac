//! Coupling channel elements (ISO/IEC 14496-3 4.4.2.1 `coupling_channel_element()` and 4.6.8.3).
//!
//! A coupling channel carries one individual channel stream that is added, scaled by per-target
//! gains, to the channels of other elements. A dependently switched coupling channel shares its
//! targets' window sequence and is added to their spectra, before or after their TNS
//! (`cc_domain`), with a gain per scalefactor band. An independently switched one has its own
//! windows: it is synthesised on its own and added to the targets' output samples with one gain
//! per target.
//!
//! The first gain list applies unity gain; each further list carries a common gain or, for
//! dependent coupling, a gain per band as differences. A gain value `g` means
//! `2^(-g * 2^gain_element_scale / 8)`; with `gain_element_sign`, its lowest bit is the sign and
//! the rest the value.

use alloc::boxed::Box;

use super::ics::{BANDS, GROUP_STRIDE, Ics, ZERO_HCB};
use super::synth::ChannelState;
use crate::bits::BitReader;
use crate::error::DecodeError;
use crate::huffman::SCALEFACTOR;
use crate::tables::BandLayout;

/// Most coupled elements of one coupling channel (`num_coupled_elements` is 3 bits, plus one).
const MAX_TARGETS: usize = 8;
/// Most gain lists: one per target, two for a channel pair whose channels both take part.
const MAX_LISTS: usize = 2 * MAX_TARGETS;

/// Which channels of a target element a coupling channel feeds, and from which gain list.
#[derive(Clone, Copy, Default)]
pub(crate) struct Target {
    /// The target is a channel pair element (otherwise a single channel element).
    pub(crate) is_cpe: bool,
    /// Element instance tag of the target.
    pub(crate) tag: u8,
    /// Gain list of the first (or only) channel, or `None` if that channel is not coupled.
    pub(crate) left: Option<u8>,
    /// Gain list of the second channel of a pair, or `None`.
    pub(crate) right: Option<u8>,
}

/// One coupling channel element: its decoded stream, targets and gains, and for independent
/// switching its own filterbank state and output.
pub(crate) struct Cce {
    pub(crate) ics: Box<Ics>,
    /// Present in the current access unit.
    pub(crate) present: bool,
    /// Independently switched: coupled after the filterbank, in the time domain.
    pub(crate) independent: bool,
    /// Dependent coupling after the targets' TNS (`cc_domain` 1) rather than before it.
    pub(crate) after_tns: bool,
    pub(crate) targets: [Target; MAX_TARGETS],
    pub(crate) num_targets: usize,
    /// Gain of each list in each band (`g * GROUP_STRIDE + sfb`); for independent switching
    /// only entry 0 of each list is used.
    pub(crate) gains: Box<[[f32; BANDS]; MAX_LISTS]>,
    pub(crate) state: ChannelState,
    pub(crate) time: Box<[f32; 1024]>,
}

impl Cce {
    pub(crate) fn new(layout: &'static BandLayout) -> Self {
        Self {
            ics: Box::new(Ics::new(layout)),
            present: false,
            independent: false,
            after_tns: false,
            targets: [Target::default(); MAX_TARGETS],
            num_targets: 0,
            gains: Box::new([[0.0; BANDS]; MAX_LISTS]),
            state: ChannelState::new(),
            time: Box::new([0.0; 1024]),
        }
    }

    /// Reads `coupling_channel_element()` after its instance tag. PNS of the stream is applied
    /// by the caller (the noise generator runs in bitstream order).
    pub(crate) fn read(&mut self, br: &mut BitReader<'_>, layout: &'static BandLayout) -> Result<(), DecodeError> {
        self.independent = br.bit();
        self.num_targets = br.read(3) as usize + 1;
        let mut lists = 0u8;
        for t in self.targets.iter_mut().take(self.num_targets) {
            t.is_cpe = br.bit();
            t.tag = br.read(4) as u8;
            t.left = None;
            t.right = None;
            if t.is_cpe {
                let l = br.bit();
                let r = br.bit();
                match (l, r) {
                    (true, true) => {
                        t.left = Some(lists);
                        t.right = Some(lists + 1);
                        lists += 2;
                    },
                    (true, false) => {
                        t.left = Some(lists);
                        lists += 1;
                    },
                    (false, true) => {
                        t.right = Some(lists);
                        lists += 1;
                    },
                    // Both channels from one list.
                    (false, false) => {
                        t.left = Some(lists);
                        t.right = Some(lists);
                        lists += 1;
                    },
                }
            } else {
                t.left = Some(lists);
                lists += 1;
            }
        }
        self.after_tns = br.bit();
        let sign = br.bit();
        let scale = br.read(2);
        self.ics.read(br, layout, None)?;
        let info = self.ics.info;
        let lists = usize::from(lists).min(MAX_LISTS);
        if let Some(first) = self.gains.first_mut() {
            first.fill(1.0);
        }
        for c in 1..lists {
            let common = self.independent || br.bit();
            let Some(row) = self.gains.get_mut(c) else { continue };
            if common {
                let g = SCALEFACTOR.decode(br) as i32 - 60;
                row.fill(gain(g, sign, scale));
                continue;
            }
            let mut g = 0i32;
            for grp in 0..info.num_groups {
                for sfb in 0..info.max_sfb {
                    let i = grp * GROUP_STRIDE + sfb;
                    if self.ics.band_type.get(i).copied().unwrap_or(ZERO_HCB) == ZERO_HCB {
                        continue;
                    }
                    g += SCALEFACTOR.decode(br) as i32 - 60;
                    if let Some(v) = row.get_mut(i) {
                        *v = gain(g, sign, scale);
                    }
                }
            }
        }
        if br.overrun() {
            return Err(DecodeError::Truncated);
        }
        self.present = true;
        Ok(())
    }
}

/// The factor of gain element value `g`: `2^(-g * 2^scale / 8)`, with the lowest bit of `g` as
/// the sign when `sign` is set.
fn gain(g: i32, sign: bool, scale: u32) -> f32 {
    let (g, negative) = if sign { (g >> 1, g & 1 != 0) } else { (g, false) };
    // In eighths of an octave: -g * 2^scale, clamped far beyond any useful gain.
    let e = (-g).saturating_mul(1 << scale).clamp(-8 * 120, 8 * 120);
    const FRAC: [f32; 8] = [
        1.0,
        1.090_507_7,
        1.189_207_1,
        1.296_839_6,
        core::f32::consts::SQRT_2,
        1.542_210_8,
        1.681_792_8,
        1.834_008_1,
    ];
    let int = e >> 3;
    let frac = FRAC.get((e & 7) as usize).copied().unwrap_or(1.0);
    let v = f32::from_bits(((int + 127) as u32) << 23) * frac;
    if negative { -v } else { v }
}

/// Adds the coupling channel's spectrum, scaled by gain list `list`, to `target` (dependent
/// coupling), in the bands the coupling channel codes (gains exist only for those; its TNS may
/// have spread values into its empty bands, which are not coupled).
pub(crate) fn add_spectrum(cce: &Cce, list: usize, target: &mut Ics) {
    let Some(gains) = cce.gains.get(list) else { return };
    let info = cce.ics.info;
    let mut window = 0usize;
    for g in 0..info.num_groups {
        let glen = usize::from(info.group_len.get(g).copied().unwrap_or(0));
        for sfb in 0..info.max_sfb {
            let i = g * GROUP_STRIDE + sfb;
            if cce.ics.band_type.get(i).copied().unwrap_or(ZERO_HCB) == ZERO_HCB {
                continue;
            }
            let gain = gains.get(i).copied().unwrap_or(0.0);
            let (start, end) = info.band(sfb);
            for w in window..window + glen {
                let range = w * 128 + start..w * 128 + end;
                if let (Some(dst), Some(src)) = (target.coef.get_mut(range.clone()), cce.ics.coef.get(range)) {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += gain * s;
                    }
                }
            }
        }
        window += glen;
    }
}

/// Adds the coupling channel's output samples, scaled by the common gain of list `list`, to
/// `out` (independent coupling).
pub(crate) fn add_time(cce: &Cce, list: usize, out: &mut [f32]) {
    let gain = cce.gains.get(list).and_then(|r| r.first()).copied().unwrap_or(0.0);
    for (d, &s) in out.iter_mut().zip(cce.time.iter()) {
        *d += gain * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_values() {
        assert_eq!(gain(0, false, 0), 1.0);
        assert!((gain(8, false, 0) - 0.5).abs() < 1e-7);
        assert!((gain(-8, false, 0) - 2.0).abs() < 1e-6);
        assert!((gain(1, false, 3) - 0.5).abs() < 1e-7);
        assert!((gain(1, false, 0) - 2f32.powf(-1.0 / 8.0)).abs() < 1e-6);
        // Sign in the lowest bit: 3 is -1 at magnitude 1.
        assert!((gain(3, true, 0) + 2f32.powf(-1.0 / 8.0)).abs() < 1e-6);
        assert!((gain(2, true, 0) - 2f32.powf(-1.0 / 8.0)).abs() < 1e-6);
    }
}
