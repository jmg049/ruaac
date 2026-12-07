//! Spectral data (ISO/IEC 14496-3 4.6.3): Huffman codewords to quantised values, or straight to
//! dequantised coefficients `sign(q) * |q|^(4/3) * gain`.
//!
//! Every Huffman leaf describes its whole codeword (see [`crate::huffman`]): code length, bits
//! consumed with the sign bits, the values, the codeword index and the mask of nonzero values. The
//! dequantising decoder [`decode_band_f32`] turns a codeword of books 1 to 10 into its 4 or 2
//! output values with one table row of `|q|^(4/3)` (signs folded in for the signed books) and, for
//! the unsigned books, one row of sign masks chosen by the nonzero mask and the sign bits; the
//! values then cost a multiply and an XOR each, which the compiler does as one vector operation.

use crate::bits::BitReader;
use crate::error::DecodeError;
use crate::huffman::{PAIR_INDEX_SHIFT, PAIR_NZ_SHIFT, QUAD_INDEX_SHIFT, QUAD_NZ_SHIFT, SPECTRAL, VALUES_SHIFT};
use crate::tables::generated::POW43;

/// Dequantises one value: `sign(q) * |q|^(4/3) * gain`. `|q| <= 8191` holds for every value
/// passed in: codebooks 1 to 10 give at most 12, escapes are capped at 8191 in [`read_escape`],
/// and pulses are checked where they are added.
#[inline(always)]
#[allow(unsafe_code)]
pub(crate) fn dequantise(q: i32, gain: f32) -> f32 {
    let a = q.unsigned_abs() as usize;
    debug_assert!(a < POW43.len());
    // SAFETY: `a <= 8191 < POW43.len()` by the bound stated above, which every producer of `q`
    // enforces at parse time.
    let mag = unsafe { *POW43.get_unchecked(a) } * gain;
    // The sign of `q` copied onto the magnitude without a branch (signs are unpredictable).
    f32::from_bits(mag.to_bits() ^ (q as u32 & 0x8000_0000))
}

/// Writes the four values of 4-tuple leaf `e` (books 1 to 4). For the unsigned books 3 and 4,
/// `bits` starts with the codeword and its sign bits follow it, one per nonzero magnitude.
#[inline(always)]
fn quad<T>(t: &mut [T], e: u32, bits: u64, unsigned: bool, out: &impl Fn(i32) -> T) {
    let mut s = bits << ((e >> 5) & 31);
    for (k, d) in t.iter_mut().enumerate() {
        let x = ((e >> (VALUES_SHIFT + 2 * k as u32)) & 3) as i32;
        *d = out(if unsigned {
            let nz = u32::from(x != 0);
            let neg = -(((s >> 63) as i32) & nz as i32);
            s <<= nz;
            (x ^ neg) - neg
        } else {
            x - 1
        });
    }
}

/// The two magnitudes of an unsigned pair leaf (books 7 to 11) with the signs that follow the
/// codeword in `bits`.
#[inline(always)]
fn pair_unsigned(e: u32, bits: u64) -> (i32, i32) {
    let y = ((e >> VALUES_SHIFT) & 31) as i32;
    let z = ((e >> (VALUES_SHIFT + 5)) & 31) as i32;
    let mut s = bits << ((e >> 5) & 31);
    let ny = u32::from(y != 0);
    let negy = -(((s >> 63) as i32) & ny as i32);
    s <<= ny;
    let negz = -(((s >> 63) as i32) & i32::from(z != 0));
    ((y ^ negy) - negy, (z ^ negz) - negz)
}

/// The next bits of the stream in a register, MSB first, refilled from a load issued before the
/// codewords that use the current bits are decoded, so the load is off the dependency chain.
///
/// Every bit of `cache` is either the stream's bit at that position or zero; the first `count` are
/// the stream's, and they end at bit position `end`.
struct BitCache {
    cache: u64,
    count: u32,
    end: usize,
}

impl BitCache {
    #[inline(always)]
    fn new(br: &BitReader<'_>, pos: usize) -> Self {
        Self {
            cache: br.word_at(pos),
            count: 57,
            end: pos + 57,
        }
    }

    /// Bit position of the first cached bit.
    #[inline(always)]
    fn pos(&self) -> usize {
        self.end - self.count as usize
    }

    /// The word that [`merge`](Self::merge) appends; load it before consuming.
    #[inline(always)]
    fn next(&self, br: &BitReader<'_>) -> u64 {
        br.word_at(self.end)
    }

    /// Drops `n` bits, `1 <= n <= count`.
    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.cache <<= n;
        self.count -= n;
    }

    /// Appends `w`, the word loaded by [`next`](Self::next) (at least 57 valid bits) before the
    /// last consumption. `count < 64` because every codeword consumes at least one bit; afterwards
    /// `count >= 57`.
    #[inline(always)]
    fn merge(&mut self, w: u64) {
        self.cache |= w >> self.count;
        let add = core::cmp::min(64 - self.count, 57);
        self.count += add;
        self.end += add as usize;
    }
}

/// Decodes the quantised values of one band of one window with spectral codebook `cb` (1..=11).
/// `dst.len()` is a multiple of 4 (every band width is), so the 4- and 2-tuples tile it.
///
/// Every leaf describes its whole codeword (length, sign bits, values), so a codeword costs one
/// table lookup and its sign bits come from the same cached word. Books 1 to 10 decode two
/// codewords (at most 20 bits each with their signs) per refill of the [`BitCache`]; book 11
/// decodes one at a time because of its escapes.
#[inline]
pub(crate) fn decode_band<T: Copy>(
    br: &mut BitReader<'_>,
    cb: u8,
    dst: &mut [T],
    out: impl Fn(i32) -> T,
) -> Result<(), DecodeError> {
    let Some(book) = SPECTRAL.get(usize::from(cb) - 1) else {
        return Ok(());
    };
    let mut c = BitCache::new(br, br.pos());
    match cb {
        1..=4 => {
            let unsigned = cb > 2;
            let mut eights = dst.chunks_exact_mut(8);
            for t in &mut eights {
                let next = c.next(br);
                let w1 = c.cache;
                let e1 = book.lookup(w1);
                c.consume(e1 & 31);
                let w2 = c.cache;
                let e2 = book.lookup(w2);
                c.consume(e2 & 31);
                c.merge(next);
                let (a, b) = t.split_at_mut(4);
                quad(a, e1, w1, unsigned, &out);
                quad(b, e2, w2, unsigned, &out);
            }
            for t in eights.into_remainder().chunks_exact_mut(4) {
                let next = c.next(br);
                let w = c.cache;
                let e = book.lookup(w);
                c.consume(e & 31);
                c.merge(next);
                quad(t, e, w, unsigned, &out);
            }
        },
        5..=10 => {
            let signed = cb < 7;
            let pair = |t: &mut [T], e: u32, w: u64| {
                let (y, z) = if signed {
                    (
                        ((e >> VALUES_SHIFT) & 15) as i32 - 4,
                        ((e >> (VALUES_SHIFT + 4)) & 15) as i32 - 4,
                    )
                } else {
                    pair_unsigned(e, w)
                };
                if let [a, b] = t {
                    *a = out(y);
                    *b = out(z);
                }
            };
            for t in dst.chunks_exact_mut(4) {
                let next = c.next(br);
                let w1 = c.cache;
                let e1 = book.lookup(w1);
                c.consume(e1 & 31);
                let w2 = c.cache;
                let e2 = book.lookup(w2);
                c.consume(e2 & 31);
                c.merge(next);
                let (a, b) = t.split_at_mut(2);
                pair(a, e1, w1);
                pair(b, e2, w2);
            }
        },
        _ => {
            for t in dst.chunks_exact_mut(2) {
                let next = c.next(br);
                let w = c.cache;
                let e = book.lookup(w);
                c.consume(e & 31);
                c.merge(next);
                let (mut y, mut z) = pair_unsigned(e, w);
                if y.abs() == 16 || z.abs() == 16 {
                    br.set_pos(c.pos());
                    if y.abs() == 16 {
                        y = y.signum() * read_escape(br)?;
                    }
                    if z.abs() == 16 {
                        z = z.signum() * read_escape(br)?;
                    }
                    c = BitCache::new(br, br.pos());
                }
                if let [a, b] = t {
                    *a = out(y);
                    *b = out(z);
                }
            }
        },
    }
    br.set_pos(c.pos());
    Ok(())
}

/// Reads an escape sequence (4.6.3.3): `N` one bits, a zero, then an `N + 4`-bit word. The value
/// is `2^(N+4) + word`; `N <= 8` keeps it at most 8191, as the standard requires.
#[inline]
fn read_escape(br: &mut BitReader<'_>) -> Result<i32, DecodeError> {
    let ones = (br.peek(9) << 23).leading_ones();
    if ones > 8 {
        return Err(DecodeError::Malformed("escape sequence longer than 13 bits"));
    }
    br.skip(ones as usize + 1);
    let n = ones + 4;
    Ok((1 << n) + br.read(n) as i32)
}

/// `|q|^(4/3)` for `|q| <= 16`: the first entries of `POW43` (tested equal).
const POW43_SMALL: [f32; 17] = [
    0.0,
    1.0,
    2.519_842_1,
    4.326_749,
    6.349_604,
    8.549_88,
    10.902_723,
    13.390_518,
    16.0,
    18.720_755,
    21.544_348,
    24.463_781,
    27.473_143,
    30.567_35,
    33.741_993,
    36.993_18,
    40.317_474,
];

/// `sign(v) * |v|^(4/3)` for `|v| <= 16`.
// Evaluated at compile time only: an out-of-range index is a build error.
#[allow(clippy::indexing_slicing)]
const fn pow43_signed(v: i32) -> f32 {
    if v < 0 {
        -POW43_SMALL[(-v) as usize]
    } else {
        POW43_SMALL[v as usize]
    }
}

/// Dequantised rows of the 4-tuple books by codeword index: books 1 and 2 with their signs
/// (`signed`), books 3 and 4 as magnitudes. Rows from 81 on are unused padding to 128, so a 7-bit
/// index needs no bounds check.
// Evaluated at compile time only.
#[allow(clippy::indexing_slicing)]
const fn quad_rows(signed: bool) -> [[f32; 4]; 128] {
    let mut t = [[0.0f32; 4]; 128];
    let mut i = 0;
    while i < 81 {
        let d = [i / 27, (i / 9) % 3, (i / 3) % 3, i % 3];
        let mut k = 0;
        while k < 4 {
            t[i][k] = pow43_signed(d[k] as i32 - if signed { 1 } else { 0 });
            k += 1;
        }
        i += 1;
    }
    t
}

/// Dequantised rows of the pair books by codeword index: `y = i / m`, `z = i % m`, minus `bias`
/// (books 5 and 6 carry their signs). `N` is a power of two above the codebook size.
// Evaluated at compile time only.
#[allow(clippy::indexing_slicing)]
const fn pair_rows<const N: usize>(m: usize, size: usize, bias: i32) -> [[f32; 2]; N] {
    let mut t = [[0.0f32; 2]; N];
    let mut i = 0;
    while i < size {
        t[i] = [pow43_signed((i / m) as i32 - bias), pow43_signed((i % m) as i32 - bias)];
        i += 1;
    }
    t
}

/// Sign masks for `L` values: row `nz << L | bits`, where bit `k` of `nz` marks value `k` nonzero
/// and `bits` holds the next `L` stream bits, first bit highest. The `j`-th nonzero value takes
/// the `j`-th sign bit; zero values take none (and get no sign).
// Evaluated at compile time only.
#[allow(clippy::indexing_slicing)]
const fn sign_rows<const L: usize, const N: usize>() -> [[u32; L]; N] {
    let mut t = [[0u32; L]; N];
    let mut row = 0;
    while row < N {
        let nz = row >> L;
        let bits = row & ((1 << L) - 1);
        let mut used = 0;
        let mut k = 0;
        while k < L {
            if nz & (1 << k) != 0 {
                t[row][k] = (((bits >> (L - 1 - used)) & 1) as u32) << 31;
                used += 1;
            }
            k += 1;
        }
        row += 1;
    }
    t
}

static QUAD_SIGNED: [[f32; 4]; 128] = quad_rows(true);
static QUAD_MAG: [[f32; 4]; 128] = quad_rows(false);
static PAIR_SIGNED: [[f32; 2]; 128] = pair_rows::<128>(9, 81, 4);
static PAIR_MAG_8: [[f32; 2]; 64] = pair_rows::<64>(8, 64, 0);
static PAIR_MAG_13: [[f32; 2]; 256] = pair_rows::<256>(13, 169, 0);
static SIGN4: [[u32; 4]; 256] = sign_rows::<4, 256>();
static SIGN2: [[u32; 2]; 16] = sign_rows::<2, 16>();

/// `d[k] = row[k] * gain` with sign mask `sign[k]` applied.
#[inline(always)]
fn put<const L: usize>(d: &mut [f32], row: &[f32; L], sign: &[u32; L], gain: f32) {
    for ((d, &m), &s) in d.iter_mut().zip(row).zip(sign) {
        *d = f32::from_bits((m * gain).to_bits() ^ s);
    }
}

/// The 4-value row and sign masks of 4-tuple leaf `e` read from `w` (codeword at the top).
#[inline(always)]
#[allow(clippy::indexing_slicing)] // 7-bit index into 128 rows, 8-bit row into 256.
fn quad_row(e: u32, w: u64, unsigned: bool) -> (&'static [f32; 4], &'static [u32; 4]) {
    let index = ((e >> QUAD_INDEX_SHIFT) & 127) as usize;
    if unsigned {
        let bits = ((w << ((e >> 5) & 31)) >> 60) as usize;
        let row = ((((e >> QUAD_NZ_SHIFT) & 15) as usize) << 4) | bits;
        (&QUAD_MAG[index], &SIGN4[row & 255])
    } else {
        (&QUAD_SIGNED[index], &[0; 4])
    }
}

/// Decodes one band of one window with spectral codebook `cb` (1..=11) and writes the dequantised
/// values times `gain` into `dst` (a multiple of 4 long, like every band).
#[inline]
#[allow(clippy::indexing_slicing)] // table rows by masked indices: each mask is below the table length.
pub(crate) fn decode_band_f32(br: &mut BitReader<'_>, cb: u8, dst: &mut [f32], gain: f32) -> Result<(), DecodeError> {
    let (book, pairs): (_, &'static [[f32; 2]]) = match cb {
        1..=4 => (SPECTRAL[usize::from(cb) - 1], &PAIR_SIGNED),
        5 | 6 => (SPECTRAL[usize::from(cb) - 1], &PAIR_SIGNED),
        7 | 8 => (SPECTRAL[usize::from(cb) - 1], &PAIR_MAG_8),
        9 | 10 => (SPECTRAL[usize::from(cb) - 1], &PAIR_MAG_13),
        _ => return decode_band(br, cb, dst, |v| dequantise(v, gain)),
    };
    let mut c = BitCache::new(br, br.pos());
    if cb <= 4 {
        let unsigned = cb > 2;
        let mut eights = dst.chunks_exact_mut(8);
        for t in &mut eights {
            let next = c.next(br);
            let w1 = c.cache;
            let e1 = book.lookup(w1);
            c.consume(e1 & 31);
            let w2 = c.cache;
            let e2 = book.lookup(w2);
            c.consume(e2 & 31);
            c.merge(next);
            let (a, b) = t.split_at_mut(4);
            let (r, s) = quad_row(e1, w1, unsigned);
            put(a, r, s, gain);
            let (r, s) = quad_row(e2, w2, unsigned);
            put(b, r, s, gain);
        }
        for t in eights.into_remainder().chunks_exact_mut(4) {
            let next = c.next(br);
            let w = c.cache;
            let e = book.lookup(w);
            c.consume(e & 31);
            c.merge(next);
            let (r, s) = quad_row(e, w, unsigned);
            put(t, r, s, gain);
        }
    } else {
        let unsigned = cb > 6;
        let mask = pairs.len() - 1;
        for t in dst.chunks_exact_mut(4) {
            let next = c.next(br);
            let w1 = c.cache;
            let e1 = book.lookup(w1);
            c.consume(e1 & 31);
            let w2 = c.cache;
            let e2 = book.lookup(w2);
            c.consume(e2 & 31);
            c.merge(next);
            let (a, b) = t.split_at_mut(2);
            for (d, e, w) in [(a, e1, w1), (b, e2, w2)] {
                let row = &pairs[((e >> PAIR_INDEX_SHIFT) as usize) & mask];
                let sign = if unsigned {
                    let bits = ((w << ((e >> 5) & 31)) >> 62) as usize;
                    &SIGN2[(((((e >> PAIR_NZ_SHIFT) & 3) as usize) << 2) | bits) & 15]
                } else {
                    &[0; 2]
                };
                put(d, row, sign, gain);
            }
        }
    }
    br.set_pos(c.pos());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dequantising decoder against the integer decoder plus `dequantise`, on random streams
    /// for every book (bands of 4 to 96 values).
    #[test]
    fn dequantising_decoder_matches_integer_decoder() {
        let mut seed = 1u32;
        let mut buf = vec![0u8; 4096 + 8];
        for cb in 1..=11u8 {
            for round in 0..50 {
                for b in buf.iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *b = (seed >> 24) as u8;
                }
                let width = 4 * (1 + round % 24);
                let gain = 0.37f32 * (round + 1) as f32;
                let mut want = vec![0.0f32; width];
                let mut got = vec![0.0f32; width];
                let mut br = BitReader::new(&buf, 4096).unwrap();
                let r1 = decode_band(&mut br, cb, &mut want, |v| dequantise(v, gain));
                let p1 = br.pos();
                let mut br = BitReader::new(&buf, 4096).unwrap();
                let r2 = decode_band_f32(&mut br, cb, &mut got, gain);
                assert_eq!(r1.is_ok(), r2.is_ok(), "cb {cb}");
                if r1.is_ok() {
                    assert_eq!(p1, br.pos(), "cb {cb} round {round}");
                    assert_eq!(want, got, "cb {cb} round {round}");
                }
            }
        }
    }

    #[test]
    fn small_powers_match_the_table() {
        assert_eq!(POW43_SMALL[..], POW43[..17]);
    }

    #[test]
    fn sign_rows_take_bits_in_order_for_nonzero_values() {
        // Values 0 and 2 nonzero, sign bits 1 then 0: value 0 negative, value 2 positive.
        let row = SIGN4[(0b0101 << 4) | 0b1000];
        assert_eq!(row, [1 << 31, 0, 0, 0]);
        let row = SIGN4[(0b0101 << 4) | 0b0100];
        assert_eq!(row, [0, 0, 1 << 31, 0]);
        let row = SIGN2[(0b10 << 2) | 0b10];
        assert_eq!(row, [0, 1 << 31]);
    }

    #[test]
    fn escape_values() {
        // N = 0: 0 then 4 bits 1010 -> 16 + 10 = 26
        let buf = [0b0101_0000u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 2).unwrap();
        assert_eq!(read_escape(&mut br).unwrap(), 26);
        // N = 8: eight ones, zero, 12 bits all ones -> 4096 + 4095
        let buf = [0xFFu8, 0x7F, 0xF8, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 3).unwrap();
        assert_eq!(read_escape(&mut br).unwrap(), 8191);
        // N = 9 is too long.
        let buf = [0xFFu8, 0xBF, 0xF8, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 3).unwrap();
        assert!(read_escape(&mut br).is_err());
    }
}
