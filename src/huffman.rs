//! Huffman decoding of scalefactors and spectral data (ISO/IEC 14496-3 4.6.3).
//!
//! Each codebook becomes a two-level lookup table, built at compile time from the standard's
//! `(codeword, length)` lists in [`crate::tables::huffman_data`]. The first level is indexed by the
//! next [`FIRST_BITS`] bits; codes longer than that point to a second-level table indexed by the bits
//! that follow. Every codebook is complete (its Kraft sum is exactly one, checked by a test), so every
//! entry of every table is filled and decoding cannot fail: any bit pattern decodes to some codeword.
//!
//! Table entry layout (`u32`):
//! - leaf: `length << 16 | value`, with `length >= 1` (the total code length);
//! - link: `1 << 31 | sub_bits << 16 | offset`, where `offset` indexes the start of the second-level table in the same
//!   array and `sub_bits` is its index width.

use crate::bits::BitReader;
use crate::tables::huffman_data as data;

/// Width of the first-level index.
pub(crate) const FIRST_BITS: u32 = 9;

const LINK: u32 = 1 << 31;

/// Number of entries of the two-level table for `book` (first level plus every second level).
// Evaluated at compile time only: an out-of-range index is a build error, not a panic.
#[allow(clippy::indexing_slicing)]
const fn table_size(book: &[(u32, u8)]) -> usize {
    let sub = sub_widths(book);
    let mut size = 1usize << FIRST_BITS;
    let mut i = 0;
    while i < (1 << FIRST_BITS) {
        if sub[i] > 0 {
            size += 1 << sub[i];
        }
        i += 1;
    }
    size
}

/// For each first-level index, the second-level width needed by the codes longer than
/// [`FIRST_BITS`] that start with it (zero if none).
// Evaluated at compile time only: an out-of-range index is a build error, not a panic.
#[allow(clippy::indexing_slicing)]
const fn sub_widths(book: &[(u32, u8)]) -> [u8; 1 << FIRST_BITS] {
    let mut sub = [0u8; 1 << FIRST_BITS];
    let mut i = 0;
    while i < book.len() {
        let (code, len) = book[i];
        let len = len as u32;
        if len > FIRST_BITS {
            let prefix = (code >> (len - FIRST_BITS)) as usize;
            let need = (len - FIRST_BITS) as u8;
            if need > sub[prefix] {
                sub[prefix] = need;
            }
        }
        i += 1;
    }
    sub
}

/// Builds the two-level table of `book`; `N` must be `table_size(book)`.
// Evaluated at compile time only: an out-of-range index is a build error, not a panic.
#[allow(clippy::indexing_slicing)]
const fn build<const N: usize>(book: &[(u32, u8)]) -> [u32; N] {
    let mut table = [0u32; N];
    let sub = sub_widths(book);
    // Lay out the second-level tables after the first level, and write the links.
    let mut offsets = [0usize; 1 << FIRST_BITS];
    let mut next = 1usize << FIRST_BITS;
    let mut p = 0;
    while p < (1 << FIRST_BITS) {
        if sub[p] > 0 {
            offsets[p] = next;
            table[p] = LINK | ((sub[p] as u32) << 16) | next as u32;
            next += 1 << sub[p];
        }
        p += 1;
    }
    let mut i = 0;
    while i < book.len() {
        let (code, len) = book[i];
        let len = len as u32;
        let leaf = (len << 16) | i as u32;
        if len <= FIRST_BITS {
            let start = (code << (FIRST_BITS - len)) as usize;
            let count = 1usize << (FIRST_BITS - len);
            let mut j = 0;
            while j < count {
                table[start + j] = leaf;
                j += 1;
            }
        } else {
            let prefix = (code >> (len - FIRST_BITS)) as usize;
            let width = sub[prefix] as u32;
            let rest = len - FIRST_BITS;
            let low = code & ((1 << rest) - 1);
            let start = offsets[prefix] + ((low << (width - rest)) as usize);
            let count = 1usize << (width - rest);
            let mut j = 0;
            while j < count {
                table[start + j] = leaf;
                j += 1;
            }
        }
        i += 1;
    }
    table
}

/// A compiled codebook.
pub(crate) struct Codebook {
    table: &'static [u32],
}

impl Codebook {
    /// Decodes one codeword and returns its index in the codebook.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) fn decode(&self, br: &mut BitReader<'_>) -> u32 {
        let bits = br.peek64();
        let first = (bits >> (64 - FIRST_BITS)) as usize;
        // SAFETY: `first < 1 << FIRST_BITS`, and every table starts with a first level of
        // `1 << FIRST_BITS` entries (`table_size` counts it before any second level).
        let e = unsafe { *self.table.get_unchecked(first) };
        if e & LINK == 0 {
            br.skip((e >> 16) as usize);
            return e & 0xFFFF;
        }
        let width = (e >> 16) & 0x1F;
        let index = (e & 0xFFFF) as usize + ((bits << FIRST_BITS) >> (64 - width)) as usize;
        // SAFETY: `build` places a second-level table of `1 << width` entries at `offset` and counts
        // it in `table_size`; the added index is below `1 << width` because it has `width` bits.
        let e = unsafe { *self.table.get_unchecked(index) };
        br.skip((e >> 16) as usize);
        e & 0xFFFF
    }
}

macro_rules! codebook {
    ($table:ident, $book:ident, $src:expr) => {
        static $table: [u32; table_size(&$src)] = build::<{ table_size(&$src) }>(&$src);
        pub(crate) static $book: Codebook = Codebook { table: &$table };
    };
}

codebook!(T_SF, SCALEFACTOR, data::SCALEFACTOR);
codebook!(T1, BOOK1, data::SPECTRAL_1);
codebook!(T2, BOOK2, data::SPECTRAL_2);
codebook!(T3, BOOK3, data::SPECTRAL_3);
codebook!(T4, BOOK4, data::SPECTRAL_4);
codebook!(T5, BOOK5, data::SPECTRAL_5);
codebook!(T6, BOOK6, data::SPECTRAL_6);
codebook!(T7, BOOK7, data::SPECTRAL_7);
codebook!(T8, BOOK8, data::SPECTRAL_8);
codebook!(T9, BOOK9, data::SPECTRAL_9);
codebook!(T10, BOOK10, data::SPECTRAL_10);
codebook!(T11, BOOK11, data::SPECTRAL_11);

/// The spectral codebooks, indexed by codebook number minus one.
pub(crate) static SPECTRAL: [&Codebook; 11] = [
    &BOOK1, &BOOK2, &BOOK3, &BOOK4, &BOOK5, &BOOK6, &BOOK7, &BOOK8, &BOOK9, &BOOK10, &BOOK11,
];

#[cfg(test)]
mod tests {
    use super::*;

    fn all_books() -> Vec<(&'static [(u32, u8)], &'static Codebook)> {
        vec![
            (&data::SCALEFACTOR[..], &SCALEFACTOR),
            (&data::SPECTRAL_1[..], &BOOK1),
            (&data::SPECTRAL_2[..], &BOOK2),
            (&data::SPECTRAL_3[..], &BOOK3),
            (&data::SPECTRAL_4[..], &BOOK4),
            (&data::SPECTRAL_5[..], &BOOK5),
            (&data::SPECTRAL_6[..], &BOOK6),
            (&data::SPECTRAL_7[..], &BOOK7),
            (&data::SPECTRAL_8[..], &BOOK8),
            (&data::SPECTRAL_9[..], &BOOK9),
            (&data::SPECTRAL_10[..], &BOOK10),
            (&data::SPECTRAL_11[..], &BOOK11),
        ]
    }

    #[test]
    fn books_are_complete_prefix_codes() {
        for (book, _) in all_books() {
            let kraft: f64 = book.iter().map(|&(_, l)| 2f64.powi(-(l as i32))).sum();
            assert!((kraft - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn every_codeword_decodes_to_its_index() {
        for (book, cb) in all_books() {
            for (index, &(code, len)) in book.iter().enumerate() {
                // Codeword followed by a marker pattern, then zero padding.
                let word = ((code as u64) << (64 - len as u32)) | (0xA5u64 << (56 - len as u32));
                let mut buf = word.to_be_bytes().to_vec();
                buf.extend_from_slice(&[0; 8]);
                let mut br = BitReader::new(&buf, 8).unwrap();
                assert_eq!(cb.decode(&mut br), index as u32);
                assert_eq!(br.position(), len as usize);
            }
        }
    }

    #[test]
    fn every_table_entry_is_filled() {
        for (_, cb) in all_books() {
            assert!(cb.table.iter().all(|&e| e != 0));
        }
    }
}
