//! Filterbank synthesis: IMDCT, windowing by window sequence and shape, and overlap-add
//! (ISO/IEC 14496-3 4.6.11).

use super::ics::Ics;
use crate::mdct::Imdct;
use crate::window::{WindowSequence, WindowShape};

/// Output scale: the standard's IMDCT produces samples in 16-bit PCM range.
const OUTPUT_SCALE: f32 = 1.0 / 32768.0;

/// Overlap state of one output channel.
pub(crate) struct ChannelState {
    /// Second half of the previous frame's windowed IMDCT output.
    pub(crate) overlap: [f32; 1024],
    /// Window shape of the previous frame.
    pub(crate) prev_shape: WindowShape,
}

impl ChannelState {
    pub(crate) fn new() -> Self {
        Self { overlap: [0.0; 1024], prev_shape: WindowShape::Sine }
    }

    pub(crate) fn reset(&mut self) {
        self.overlap = [0.0; 1024];
        self.prev_shape = WindowShape::Sine;
    }
}

/// Scratch buffers of the filterbank.
pub(crate) struct Synth {
    imdct: Imdct,
    time: [f32; 2048],
    short: [f32; 256],
}

impl Synth {
    pub(crate) fn new() -> Self {
        Self { imdct: Imdct::new(), time: [0.0; 2048], short: [0.0; 256] }
    }

    /// Synthesises one frame of one channel into `out` and updates `state`.
    pub(crate) fn run(&mut self, ics: &Ics, state: &mut ChannelState, out: &mut [f32; 1024]) {
        let info = &ics.info;
        let prev = state.prev_shape;
        let cur = info.shape;
        if info.seq == WindowSequence::EightShort {
            self.eight_short(ics, prev, cur);
        } else {
            self.imdct.long(&ics.coef, &mut self.time, OUTPUT_SCALE);
            window_long(&mut self.time, info.seq, prev, cur);
        }
        let (first, second) = self.time.split_at(1024);
        for ((o, &t), &ov) in out.iter_mut().zip(first).zip(state.overlap.iter()) {
            *o = t + ov;
        }
        state.overlap.copy_from_slice(second);
        state.prev_shape = cur;
    }

    /// Eight short IMDCTs, windowed and overlapped into `time` at offsets `448 + 128 w`.
    #[allow(clippy::indexing_slicing)] // w < 8: `w * 128 + 128 <= 1024` and `448 + w * 128 + 256 <= 1600`.
    fn eight_short(&mut self, ics: &Ics, prev: WindowShape, cur: WindowShape) {
        self.time = [0.0; 2048];
        let fall = cur.short();
        for w in 0..8 {
            let spec: &[f32; 128] = match ics.coef[w * 128..w * 128 + 128].try_into() {
                Ok(s) => s,
                Err(_) => continue,
            };
            self.imdct.short(spec, &mut self.short, OUTPUT_SCALE);
            let rise = if w == 0 { prev.short() } else { cur.short() };
            let dst = &mut self.time[448 + w * 128..448 + w * 128 + 256];
            let (d_lo, d_hi) = dst.split_at_mut(128);
            let (s_lo, s_hi) = self.short.split_at(128);
            for ((d, &s), &r) in d_lo.iter_mut().zip(s_lo).zip(rise.iter()) {
                *d += s * r;
            }
            for ((d, &s), &f) in d_hi.iter_mut().zip(s_hi).zip(fall.iter().rev()) {
                *d += s * f;
            }
        }
    }
}

/// Windows a long IMDCT output in place for the given sequence.
#[allow(clippy::indexing_slicing)] // fixed ranges inside the 2048-sample array.
fn window_long(x: &mut [f32; 2048], seq: WindowSequence, prev: WindowShape, cur: WindowShape) {
    let (first, second) = x.split_at_mut(1024);
    match seq {
        WindowSequence::LongStop => {
            first[..448].fill(0.0);
            for (v, &w) in first[448..576].iter_mut().zip(prev.short().iter()) {
                *v *= w;
            }
        },
        _ => {
            for (v, &w) in first.iter_mut().zip(prev.long().iter()) {
                *v *= w;
            }
        },
    }
    match seq {
        WindowSequence::LongStart => {
            for (v, &w) in second[448..576].iter_mut().zip(cur.short().iter().rev()) {
                *v *= w;
            }
            second[576..].fill(0.0);
        },
        _ => {
            for (v, &w) in second.iter_mut().zip(cur.long().iter().rev()) {
                *v *= w;
            }
        },
    }
}
