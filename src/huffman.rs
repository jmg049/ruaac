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

/// How a table's leaves describe a codeword (see [`leaf`]).
#[derive(Clone, Copy)]
enum Kind {
    /// The codeword's index in the book (scalefactors).
    Index,
    /// Spectral 4-tuple, signed values -1..=1 (books 1 and 2).
    QuadSigned,
    /// Spectral 4-tuple, magnitudes 0..=2 followed by sign bits (books 3 and 4).
    QuadUnsigned,
    /// Spectral pair, signed values -4..=4 (books 5 and 6).
    PairSigned,
    /// Spectral pair with this modulus (8, 13 or 17), magnitudes followed by sign bits (7 to 11).
    PairUnsigned(u32),
}

/// Bit offset of the packed values in a spectral leaf.
pub(crate) const VALUES_SHIFT: u32 = 10;
/// Bit offsets of the codeword index (7 bits) and of the nonzero mask (4 bits) in a 4-tuple leaf.
pub(crate) const QUAD_INDEX_SHIFT: u32 = 18;
pub(crate) const QUAD_NZ_SHIFT: u32 = 25;
/// Bit offsets of the codeword index (9 bits) and of the nonzero mask (2 bits) in a pair leaf.
pub(crate) const PAIR_INDEX_SHIFT: u32 = 20;
pub(crate) const PAIR_NZ_SHIFT: u32 = 29;

/// The leaf for codeword `index` of length `len`.
///
/// `Kind::Index`: `len << 16 | index`. Spectral kinds:
/// - bits 0..5: bits consumed, the code length plus one sign bit per nonzero magnitude of the
///   unsigned books;
/// - bits 5..10: code length;
/// - from bit [`VALUES_SHIFT`]: the values as unsigned digits, first value lowest: 2 bits each for
///   4-tuples (`digit - 1` for books 1 and 2), 4 bits for books 5 and 6 (`digit - 4`), 5 bits for
///   books 7 to 11;
/// - the codeword index, from [`QUAD_INDEX_SHIFT`] or [`PAIR_INDEX_SHIFT`];
/// - a mask of the nonzero digits (bit `k` for value `k`), from [`QUAD_NZ_SHIFT`] or
///   [`PAIR_NZ_SHIFT`]. Bit 31 stays clear: it marks links.
// Evaluated at compile time only (from `build`): an out-of-range index is a build error.
#[allow(clippy::indexing_slicing)]
const fn leaf(kind: Kind, index: u32, len: u32) -> u32 {
    match kind {
        Kind::Index => (len << 16) | index,
        Kind::QuadSigned | Kind::QuadUnsigned => {
            let d = [index / 27, (index / 9) % 3, (index / 3) % 3, index % 3];
            let mut signs = 0;
            let mut values = 0;
            let mut nz = 0;
            let mut k = 0;
            while k < 4 {
                if d[k] != 0 {
                    signs += 1;
                    nz |= 1 << k;
                }
                values |= d[k] << (2 * k);
                k += 1;
            }
            let total = if matches!(kind, Kind::QuadUnsigned) {
                len + signs
            } else {
                len
            };
            total | (len << 5) | (values << VALUES_SHIFT) | (index << QUAD_INDEX_SHIFT) | (nz << QUAD_NZ_SHIFT)
        },
        Kind::PairSigned => {
            let values = (index / 9) | ((index % 9) << 4);
            len | (len << 5) | (values << VALUES_SHIFT) | (index << PAIR_INDEX_SHIFT)
        },
        Kind::PairUnsigned(m) => {
            let (y, z) = (index / m, index % m);
            let total = len + (y != 0) as u32 + (z != 0) as u32;
            let nz = (y != 0) as u32 | (((z != 0) as u32) << 1);
            total | (len << 5) | ((y | (z << 5)) << VALUES_SHIFT) | (index << PAIR_INDEX_SHIFT) | (nz << PAIR_NZ_SHIFT)
        },
    }
}

/// Builds the two-level table of `book`; `N` must be `table_size(book)`.
// Evaluated at compile time only: an out-of-range index is a build error, not a panic.
#[allow(clippy::indexing_slicing)]
const fn build<const N: usize>(book: &[(u32, u8)], kind: Kind) -> [u32; N] {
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
        let leaf = leaf(kind, i as u32, len);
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

/// A compiled scalefactor codebook.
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

/// A compiled spectral codebook: the leaves carry the values, sign count and lengths (see
/// [`leaf`]), so one lookup describes a whole codeword.
pub(crate) struct SpectralBook {
    table: &'static [u32],
}

impl SpectralBook {
    /// The leaf of the codeword at the top of `bits` (left-aligned, at least 16 valid bits).
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) fn lookup(&self, bits: u64) -> u32 {
        let first = (bits >> (64 - FIRST_BITS)) as usize;
        // SAFETY: as in `Codebook::decode`: `first < 1 << FIRST_BITS`, the first level's size.
        let e = unsafe { *self.table.get_unchecked(first) };
        if e & LINK == 0 {
            return e;
        }
        let width = (e >> 16) & 0x1F;
        let index = (e & 0xFFFF) as usize + ((bits << FIRST_BITS) >> (64 - width)) as usize;
        // SAFETY: as in `Codebook::decode`: a second-level table of `1 << width` entries starts at
        // the link's offset, and the added index has `width` bits.
        unsafe { *self.table.get_unchecked(index) }
    }
}

macro_rules! codebook {
    ($table:ident, $book:ident, $src:expr) => {
        static $table: [u32; table_size(&$src)] = build::<{ table_size(&$src) }>(&$src, Kind::Index);
        pub(crate) static $book: Codebook = Codebook { table: &$table };
    };
}

macro_rules! spectral {
    ($table:ident, $book:ident, $src:expr, $kind:expr) => {
        static $table: [u32; table_size(&$src)] = build::<{ table_size(&$src) }>(&$src, $kind);
        pub(crate) static $book: SpectralBook = SpectralBook { table: &$table };
    };
}

codebook!(T_SF, SCALEFACTOR, data::SCALEFACTOR);
spectral!(T1, BOOK1, data::SPECTRAL_1, Kind::QuadSigned);
spectral!(T2, BOOK2, data::SPECTRAL_2, Kind::QuadSigned);
spectral!(T3, BOOK3, data::SPECTRAL_3, Kind::QuadUnsigned);
spectral!(T4, BOOK4, data::SPECTRAL_4, Kind::QuadUnsigned);
spectral!(T5, BOOK5, data::SPECTRAL_5, Kind::PairSigned);
spectral!(T6, BOOK6, data::SPECTRAL_6, Kind::PairSigned);
spectral!(T7, BOOK7, data::SPECTRAL_7, Kind::PairUnsigned(8));
spectral!(T8, BOOK8, data::SPECTRAL_8, Kind::PairUnsigned(8));
spectral!(T9, BOOK9, data::SPECTRAL_9, Kind::PairUnsigned(13));
spectral!(T10, BOOK10, data::SPECTRAL_10, Kind::PairUnsigned(13));
spectral!(T11, BOOK11, data::SPECTRAL_11, Kind::PairUnsigned(17));

/// The spectral codebooks, indexed by codebook number minus one.
pub(crate) static SPECTRAL: [&SpectralBook; 11] = [
    &BOOK1, &BOOK2, &BOOK3, &BOOK4, &BOOK5, &BOOK6, &BOOK7, &BOOK8, &BOOK9, &BOOK10, &BOOK11,
];

#[cfg(test)]
mod tests {
    use super::*;

    type Book = (&'static [(u32, u8)], &'static SpectralBook, Kind);

    fn spectral_books() -> Vec<Book> {
        vec![
            (&data::SPECTRAL_1[..], &BOOK1, Kind::QuadSigned),
            (&data::SPECTRAL_2[..], &BOOK2, Kind::QuadSigned),
            (&data::SPECTRAL_3[..], &BOOK3, Kind::QuadUnsigned),
            (&data::SPECTRAL_4[..], &BOOK4, Kind::QuadUnsigned),
            (&data::SPECTRAL_5[..], &BOOK5, Kind::PairSigned),
            (&data::SPECTRAL_6[..], &BOOK6, Kind::PairSigned),
            (&data::SPECTRAL_7[..], &BOOK7, Kind::PairUnsigned(8)),
            (&data::SPECTRAL_8[..], &BOOK8, Kind::PairUnsigned(8)),
            (&data::SPECTRAL_9[..], &BOOK9, Kind::PairUnsigned(13)),
            (&data::SPECTRAL_10[..], &BOOK10, Kind::PairUnsigned(13)),
            (&data::SPECTRAL_11[..], &BOOK11, Kind::PairUnsigned(17)),
        ]
    }

    #[test]
    fn books_are_complete_prefix_codes() {
        let mut books: Vec<&[(u32, u8)]> = vec![&data::SCALEFACTOR[..]];
        books.extend(spectral_books().into_iter().map(|(b, _, _)| b));
        for book in books {
            let kraft: f64 = book.iter().map(|&(_, l)| 2f64.powi(-(l as i32))).sum();
            assert!((kraft - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn every_scalefactor_codeword_decodes_to_its_index() {
        for (index, &(code, len)) in data::SCALEFACTOR.iter().enumerate() {
            // Codeword followed by a marker pattern, then zero padding.
            let word = ((code as u64) << (64 - len as u32)) | (0xA5u64 << (56 - len as u32));
            let mut buf = word.to_be_bytes().to_vec();
            buf.extend_from_slice(&[0; 8]);
            let mut br = BitReader::new(&buf, 8).unwrap();
            assert_eq!(SCALEFACTOR.decode(&mut br), index as u32);
            assert_eq!(br.position(), len as usize);
        }
    }

    #[test]
    fn every_spectral_codeword_gives_its_leaf() {
        for (book, cb, kind) in spectral_books() {
            for (index, &(code, len)) in book.iter().enumerate() {
                let word = ((code as u64) << (64 - len as u32)) | (0xA5u64 << (56 - len as u32));
                let e = cb.lookup(word);
                assert_eq!(e, leaf(kind, index as u32, len as u32));
                assert_eq!((e >> 5) & 31, len as u32);
                let v = e >> VALUES_SHIFT;
                let (values, signs): (Vec<u32>, bool) = match kind {
                    Kind::QuadSigned | Kind::QuadUnsigned => (
                        (0..4).map(|k| (v >> (2 * k)) & 3).collect(),
                        matches!(kind, Kind::QuadUnsigned),
                    ),
                    Kind::PairSigned => (vec![v & 15, (v >> 4) & 15], false),
                    Kind::PairUnsigned(_) => (vec![v & 31, (v >> 5) & 31], true),
                    Kind::Index => (vec![], false),
                };
                let rebuilt = match kind {
                    Kind::QuadSigned | Kind::QuadUnsigned => values[0] * 27 + values[1] * 9 + values[2] * 3 + values[3],
                    Kind::PairSigned => values[0] * 9 + values[1],
                    Kind::PairUnsigned(m) => values[0] * m + values[1],
                    Kind::Index => u32::MAX,
                };
                assert_eq!(rebuilt, index as u32);
                let (field, nz_field) = match kind {
                    Kind::QuadSigned | Kind::QuadUnsigned => ((e >> QUAD_INDEX_SHIFT) & 127, (e >> QUAD_NZ_SHIFT) & 15),
                    _ => ((e >> PAIR_INDEX_SHIFT) & 511, (e >> PAIR_NZ_SHIFT) & 3),
                };
                assert_eq!(field, index as u32);
                assert_eq!(e >> 31, 0);
                if signs {
                    let want: u32 = values.iter().enumerate().map(|(k, &x)| u32::from(x != 0) << k).sum();
                    assert_eq!(nz_field, want);
                }
                let nz = values.iter().filter(|&&x| x != 0).count() as u32;
                assert_eq!(e & 31, len as u32 + if signs { nz } else { 0 });
            }
        }
    }

    #[test]
    fn every_table_entry_is_filled() {
        assert!(SCALEFACTOR.table.iter().all(|&e| e != 0));
        for (_, cb, _) in spectral_books() {
            assert!(cb.table.iter().all(|&e| e != 0));
        }
    }
}
