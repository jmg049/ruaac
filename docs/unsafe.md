# Unsafe code

`ruaac` denies `unsafe` crate-wide (`unsafe_code = "deny"`); each site below opts in with
`#[allow(unsafe_code)]` and carries a `// SAFETY:` proof. Clippy's `undocumented_unsafe_blocks`
is denied as well. This file lists every site; a new site is added here.

Every site removes a bounds check from a per-coefficient or per-bit hot loop where the index is
proven in range once, at the validation boundary or by construction. The unit tests that exercise
them run under Miri (`cargo +nightly miri test --lib`, also in CI).

| # | Location | What | Why it is sound |
|---|----------|------|-----------------|
| 1 | `src/bits.rs`, `BitReader::peek64` | Unaligned 8-byte load at `min(pos / 8, max_byte)` | `BitReader::new` requires `buf.len() >= len + PADDING` (8) and sets `max_byte = buf.len() - 8`; the load index is clamped to `max_byte`, so `byte..byte + 8` is inside `buf` whatever the bit position. |
| 2 | `src/huffman.rs`, `Codebook::decode`, first level | `table.get_unchecked(first)` | `first` is the top `FIRST_BITS` bits of a `u64`, so `first < 2^FIRST_BITS`; every table starts with a first level of `2^FIRST_BITS` entries (`table_size` counts it). |
| 3 | `src/huffman.rs`, `Codebook::decode`, second level | `table.get_unchecked(offset + sub)` | A link entry is written only by `build`, which places a second-level table of `2^width` entries at `offset` and counts it in `table_size`; `sub` has `width` bits. Tables are built at compile time from complete codebooks (tested). |
| 4 | `src/decode/ics.rs`, `dequantise_band` | `POW43.get_unchecked(abs(q))` | `POW43` has 8192 entries. Codebooks 1 to 10 yield magnitudes of at most 12; codebook 11 escapes are rejected unless the prefix is at most 8 ones (`read_escape`), so their magnitude is at most 8191; pulses are added before dequantisation and the result is rejected above 8191 (`Ics::read_spectral`). Every value of the band buffer is written by `decode_band` before it is read. |
