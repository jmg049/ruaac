//! Tables shared by decoding and encoding: sampling frequencies, scalefactor bands, TNS limits,
//! Huffman codebooks and the floating-point tables of the filterbank and quantiser.

pub(crate) mod generated;
pub(crate) mod huffman_data;
#[cfg(feature = "he-aac")]
pub(crate) mod sbr_data;
#[cfg(feature = "he-aac")]
pub(crate) mod sbr_generated;

/// Sampling frequencies by sampling frequency index (ISO/IEC 14496-3 Table 1.18).
pub(crate) const SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

/// Scalefactor band layout for one sampling frequency: band edges for long and short windows.
pub(crate) struct BandLayout {
    /// Band edges of a long window, `num_swb_long + 1` values from 0 to 1024.
    pub(crate) long: &'static [u16],
    /// Band edges of a short window, `num_swb_short + 1` values from 0 to 128.
    pub(crate) short: &'static [u16],
    /// TNS_MAX_BANDS for AAC-LC long windows (Table 4.156).
    pub(crate) tns_max_long: u8,
    /// TNS_MAX_BANDS for AAC-LC short windows.
    pub(crate) tns_max_short: u8,
}

impl BandLayout {
    /// Number of long-window scalefactor bands.
    #[cfg(test)]
    pub(crate) fn num_swb_long(&self) -> usize {
        self.long.len() - 1
    }

    /// Number of short-window scalefactor bands.
    #[cfg(test)]
    pub(crate) fn num_swb_short(&self) -> usize {
        self.short.len() - 1
    }
}

// Band edges of ISO/IEC 14496-3 Tables 4.129 to 4.147 (frame length 1024).

const SWB_96_LONG: [u16; 42] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 156, 172, 188,
    212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
];
const SWB_96_SHORT: [u16; 13] = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128];
const SWB_64_LONG: [u16; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 100, 112, 124, 140, 156, 172, 192, 216,
    240, 268, 304, 344, 384, 424, 464, 504, 544, 584, 624, 664, 704, 744, 784, 824, 864, 904, 944, 984, 1024,
];
const SWB_48_LONG: [u16; 50] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160, 176, 196, 216, 240,
    264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 1024,
];
const SWB_48_SHORT: [u16; 15] = [0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128];
const SWB_32_LONG: [u16; 52] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160, 176, 196, 216, 240,
    264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960,
    992, 1024,
];
const SWB_24_LONG: [u16; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136, 148, 160, 172, 188,
    204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600, 652, 704, 768, 832, 896, 960, 1024,
];
const SWB_24_SHORT: [u16; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128];
const SWB_16_LONG: [u16; 44] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196, 212, 228, 244, 260, 280,
    300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716, 772, 832, 896, 960, 1024,
];
const SWB_16_SHORT: [u16; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128];
const SWB_8_LONG: [u16; 41] = [
    0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252, 268, 288, 308, 328, 348,
    372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820, 880, 944, 1024,
];
const SWB_8_SHORT: [u16; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 60, 72, 88, 108, 128];

/// Band layouts by sampling frequency index.
pub(crate) static BAND_LAYOUTS: [BandLayout; 13] = [
    BandLayout {
        long: &SWB_96_LONG,
        short: &SWB_96_SHORT,
        tns_max_long: 31,
        tns_max_short: 9,
    },
    BandLayout {
        long: &SWB_96_LONG,
        short: &SWB_96_SHORT,
        tns_max_long: 31,
        tns_max_short: 9,
    },
    BandLayout {
        long: &SWB_64_LONG,
        short: &SWB_96_SHORT,
        tns_max_long: 34,
        tns_max_short: 10,
    },
    BandLayout {
        long: &SWB_48_LONG,
        short: &SWB_48_SHORT,
        tns_max_long: 40,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_48_LONG,
        short: &SWB_48_SHORT,
        tns_max_long: 42,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_32_LONG,
        short: &SWB_48_SHORT,
        tns_max_long: 51,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_24_LONG,
        short: &SWB_24_SHORT,
        tns_max_long: 46,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_24_LONG,
        short: &SWB_24_SHORT,
        tns_max_long: 46,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_16_LONG,
        short: &SWB_16_SHORT,
        tns_max_long: 42,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_16_LONG,
        short: &SWB_16_SHORT,
        tns_max_long: 42,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_16_LONG,
        short: &SWB_16_SHORT,
        tns_max_long: 42,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_8_LONG,
        short: &SWB_8_SHORT,
        tns_max_long: 39,
        tns_max_short: 14,
    },
    BandLayout {
        long: &SWB_8_LONG,
        short: &SWB_8_SHORT,
        tns_max_long: 39,
        tns_max_short: 14,
    },
];

/// The sampling frequency index whose tables serve `rate` (ISO/IEC 14496-3 Table 4.82, used for
/// explicit frequencies).
pub(crate) fn sampling_index_for_rate(rate: u32) -> usize {
    match rate {
        92017.. => 0,
        75132..=92016 => 1,
        55426..=75131 => 2,
        46009..=55425 => 3,
        37566..=46008 => 4,
        27713..=37565 => 5,
        23004..=27712 => 6,
        18783..=23003 => 7,
        13856..=18782 => 8,
        11502..=13855 => 9,
        9391..=11501 => 10,
        _ => 11,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_edges_are_increasing_and_end_at_the_frame() {
        for layout in &BAND_LAYOUTS {
            assert_eq!(layout.long[0], 0);
            assert_eq!(*layout.long.last().unwrap(), 1024);
            assert_eq!(*layout.short.last().unwrap(), 128);
            assert!(layout.long.windows(2).all(|w| w[0] < w[1]));
            assert!(layout.short.windows(2).all(|w| w[0] < w[1]));
            assert!(layout.long.len() - 1 <= 51);
            assert!(layout.short.len() - 1 <= 15);
            assert!(usize::from(layout.tns_max_long) <= layout.num_swb_long());
            assert!(usize::from(layout.tns_max_short) <= layout.num_swb_short());
        }
    }

    #[test]
    fn band_counts_match_the_standard() {
        let long: Vec<usize> = BAND_LAYOUTS.iter().map(BandLayout::num_swb_long).collect();
        let short: Vec<usize> = BAND_LAYOUTS.iter().map(BandLayout::num_swb_short).collect();
        assert_eq!(long, [41, 41, 47, 49, 49, 51, 47, 47, 43, 43, 43, 40, 40]);
        assert_eq!(short, [12, 12, 12, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15]);
    }
}
