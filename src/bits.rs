//! Bit reader over an access unit.
//!
//! The reader works on a buffer with at least [`PADDING`] bytes after the end of the data, so every
//! read is one unaligned 64-bit load with no bounds check against the data length. Reads past the end
//! of the data return the padding (or, once the position runs past the padding too, the last eight
//! bytes again): they never touch memory outside the buffer. The caller checks
//! [`BitReader::overrun`] at element boundaries and at the end of the access unit, which is where the
//! syntax decides whether the data was long enough.

/// Bytes of padding the buffer must hold after the data.
pub(crate) const PADDING: usize = 8;

/// MSB-first bit reader with a 64-bit window.
pub(crate) struct BitReader<'a> {
    buf: &'a [u8],
    /// Position in bits from the start of `buf`.
    pos: usize,
    /// Length of the data in bits.
    end: usize,
    /// Largest byte index from which an 8-byte load stays inside `buf`.
    max_byte: usize,
}

impl<'a> BitReader<'a> {
    /// A reader over the first `len` bytes of `buf`. Returns `None` unless `buf` holds `len` bytes
    /// plus [`PADDING`].
    pub(crate) fn new(buf: &'a [u8], len: usize) -> Option<Self> {
        let max_byte = buf.len().checked_sub(PADDING)?;
        if len > max_byte {
            return None;
        }
        Some(Self {
            buf,
            pos: 0,
            end: len * 8,
            max_byte,
        })
    }

    /// The next 64 bits, MSB first. Bits past the data are the padding.
    #[inline(always)]
    pub(crate) fn peek64(&self) -> u64 {
        self.word_at(self.pos)
    }

    /// The 64 bits from bit position `pos`, MSB first; at least 57 of them are valid. Any `pos` is
    /// allowed: positions past the data read the padding or the last eight bytes.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) fn word_at(&self, pos: usize) -> u64 {
        let byte = core::cmp::min(pos >> 3, self.max_byte);
        // SAFETY: `byte <= max_byte = buf.len() - PADDING` (checked in `new`), so the eight bytes
        // `byte..byte + 8` lie inside `buf`. `read_unaligned` has no alignment requirement.
        let word = unsafe { core::ptr::read_unaligned(self.buf.as_ptr().add(byte).cast::<[u8; 8]>()) };
        u64::from_be_bytes(word) << (pos & 7)
    }

    /// Position in bits.
    #[inline(always)]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Moves to bit position `pos` (any value; see [`BitReader::word_at`]).
    #[inline(always)]
    pub(crate) fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// The next `n` bits (`1 <= n <= 32`) without consuming them.
    #[inline(always)]
    pub(crate) fn peek(&self, n: u32) -> u32 {
        debug_assert!((1..=32).contains(&n));
        (self.peek64() >> (64 - n)) as u32
    }

    /// Reads `n` bits, `1 <= n <= 32`.
    #[inline(always)]
    pub(crate) fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.pos += n as usize;
        v
    }

    /// Reads one bit.
    #[inline(always)]
    pub(crate) fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    /// Skips `n` bits.
    #[inline(always)]
    pub(crate) fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    /// Skips to the next byte boundary (relative to the start of the buffer).
    pub(crate) fn byte_align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }

    /// Position in bits.
    #[cfg(test)]
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Bits left before the end of the data (zero once past it).
    pub(crate) fn remaining(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    /// True once the reader has consumed more bits than the data holds.
    #[inline(always)]
    pub(crate) fn overrun(&self) -> bool {
        self.pos > self.end
    }
}

/// MSB-first bit writer into a growable buffer.
#[derive(Default)]
pub(crate) struct BitWriter {
    buf: alloc::vec::Vec<u8>,
    /// Bits not yet flushed, left-aligned in the low `fill` bits of `acc`.
    acc: u64,
    fill: u32,
}

impl BitWriter {
    /// An empty writer.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// An empty writer with room for `bytes` bytes.
    #[cfg(any(feature = "std", feature = "libm"))]
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: alloc::vec::Vec::with_capacity(bytes),
            ..Self::default()
        }
    }

    /// Writes the low `n` bits of `value`, `0 <= n <= 32`.
    #[inline]
    pub(crate) fn write(&mut self, value: u32, n: u32) {
        if n == 0 {
            return;
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        // `fill < 32` on entry, so `fill + n <= 63` bits fit the accumulator.
        self.acc = (self.acc << n) | u64::from(value & mask);
        self.fill += n;
        if self.fill >= 32 {
            self.fill -= 32;
            self.buf
                .extend_from_slice(&((self.acc >> self.fill) as u32).to_be_bytes());
        }
    }

    /// Writes one bit.
    #[inline]
    pub(crate) fn bit(&mut self, b: bool) {
        self.write(u32::from(b), 1);
    }

    /// Number of bits written.
    pub(crate) fn len_bits(&self) -> usize {
        self.buf.len() * 8 + self.fill as usize
    }

    /// Pads with zero bits to a byte boundary and returns the bytes.
    pub(crate) fn finish(mut self) -> alloc::vec::Vec<u8> {
        if self.fill % 8 != 0 {
            let pad = 8 - self.fill % 8;
            self.acc <<= pad;
            self.fill += pad;
        }
        while self.fill >= 8 {
            self.fill -= 8;
            self.buf.push((self.acc >> self.fill) as u8);
        }
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_msb_first_and_pads_with_zeros() {
        let buf = [0b1010_1100u8, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut br = BitReader::new(&buf, 2).unwrap();
        assert_eq!(br.read(1), 1);
        assert_eq!(br.read(3), 0b010);
        assert_eq!(br.read(8), 0b1100_1111);
        assert_eq!(br.read(4), 0b1111);
        assert!(!br.overrun());
        assert_eq!(br.read(8), 0);
        assert!(br.overrun());
    }

    #[test]
    fn reads_far_past_the_end_stay_in_bounds() {
        let buf = [0xFFu8; 9];
        let mut br = BitReader::new(&buf, 1).unwrap();
        for _ in 0..1000 {
            br.read(32);
        }
        assert!(br.overrun());
    }

    #[test]
    fn writer_round_trips_through_reader() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write(0xABCD, 16);
        w.bit(true);
        w.write(0xFFFF_FFFF, 32);
        assert_eq!(w.len_bits(), 52);
        let mut bytes = w.finish();
        let len = bytes.len();
        bytes.extend_from_slice(&[0; PADDING]);
        let mut br = BitReader::new(&bytes, len).unwrap();
        assert_eq!(br.read(3), 0b101);
        assert_eq!(br.read(16), 0xABCD);
        assert!(br.bit());
        assert_eq!(br.read(32), 0xFFFF_FFFF);
    }

    #[test]
    fn rejects_buffer_without_padding() {
        let buf = [0u8; 9];
        assert!(BitReader::new(&buf, 2).is_none());
        assert!(BitReader::new(&buf, 1).is_some());
    }
}
