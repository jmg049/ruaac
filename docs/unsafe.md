# Unsafe code

`ruaac` denies `unsafe` crate-wide (`unsafe_code = "deny"`); each site below opts in with
`#[allow(unsafe_code)]` and carries a `// SAFETY:` proof. Clippy's `undocumented_unsafe_blocks`
is denied as well. This file lists every site; a new site is added here.

Every site removes a bounds check from a per-coefficient or per-bit hot loop where the index is
proven in range once, at the validation boundary or by construction. The unit tests that exercise
them run under Miri (`cargo +nightly miri test --lib`, also in CI).

| # | Location | What | Why it is sound |
|---|----------|------|-----------------|
| 1 | `src/bits.rs`, `BitReader::word_at` | Unaligned 8-byte load at `min(pos / 8, max_byte)` | `BitReader::new` requires `buf.len() >= len + PADDING` (8) and sets `max_byte = buf.len() - 8`; the load index is clamped to `max_byte`, so `byte..byte + 8` is inside `buf` whatever the bit position (any `usize`). |
| 2 | `src/huffman.rs`, `Codebook::decode` and `SpectralBook::lookup`, first level | `table.get_unchecked(first)` | `first` is the top `FIRST_BITS` bits of a `u64`, so `first < 2^FIRST_BITS`; every table starts with a first level of `2^FIRST_BITS` entries (`table_size` counts it). |
| 3 | `src/huffman.rs`, `Codebook::decode` and `SpectralBook::lookup`, second level | `table.get_unchecked(offset + sub)` | A link entry is written only by `build`, which places a second-level table of `2^width` entries at `offset` and counts it in `table_size`; `sub` has `width` bits. Tables are built at compile time from complete codebooks (tested). |
| 4 | `src/decode/ics.rs`, `dequantise` | `POW43.get_unchecked(abs(q))` | `POW43` has 8192 entries. Codebooks 1 to 10 yield magnitudes of at most 12; codebook 11 escapes are rejected unless the prefix is at most 8 ones (`read_escape`), so their magnitude is at most 8191; pulses are added before dequantisation and the result is rejected above 8191 (`Ics::read_spectral`). |
| 5 | `src/mdct.rs`, `dct4` calling `dct4_avx` | Call of a `#[target_feature(enable = "avx")]` function | Reached only when `cpu::has_avx` reports AVX support by CPU and OS (CPUID leaf 1 AVX and OSXSAVE bits, XCR0 XMM and YMM state bits). The function body is the same safe code as the baseline path; no FMA is enabled, so results are bit-identical (tested). |
| 6 | `src/cpu.rs`, `detect` | `__cpuid(0)`, `__cpuid(1)`, `__cpuid_count(7, 0)` | Leaves 0 and 1 exist on every x86-64 CPU; leaf 7 is read only when leaf 0 reports it. The calls are safe from Rust 1.87; the blocks are needed on 1.85 and 1.86. |
| 7 | `src/cpu.rs`, `xgetbv0` | `xgetbv` with ECX = 0 (inline assembly) | Executed only after CPUID reported OSXSAVE, which means the OS enabled XGETBV. Reads no memory, writes only EAX and EDX. Under Miri, detection is skipped and the baseline kernels run. |
| 8 | `src/mdct.rs`, `dct4` calling `mdct_avx2::dct4` | Call of a `#[target_feature(enable = "avx2,fma")]` function | Reached only when `cpu::has_avx2_fma` reports AVX2 and FMA (CPUID leaf 7 EBX bit 5, leaf 1 ECX bit 12) with the OS saving YMM state. |
| 9 | `src/mdct_avx2.rs`, `ld`, `st` and the kernel body | Unaligned 8-float vector loads and stores; register-only intrinsics | Every `ld(s, i)`/`st(s, i)` has `i + 8 <= s.len()`, derived from the const sizes (`M` is 1024 or 128, `H = M/2`, checked at compile time) and the loop bounds; each access carries its bound in a comment and a `debug_assert`. The other intrinsics touch registers only. The kernel agrees with the baseline to float rounding (test `avx2_and_baseline_kernels_agree`, also run under Miri with `-C target-feature=+avx2,+fma`). |
| 10 | `src/decode/synth.rs`, `only_long_dispatch` calling `only_long_avx2` | Call of a `#[target_feature(enable = "avx2")]` function | Reached only when `cpu::has_avx2_fma` reports AVX2 (and FMA) with YMM state saved by the OS. The body is the same safe code as the baseline path, without FMA, so the results are identical. |
| 11 | `src/encode/quant.rs`, `distortion` calling `distortion_avx2`, and its body | Call of a `#[target_feature(enable = "avx2,fma")]` function; unaligned 8-float loads; a gather from `POW43` | Reached only when `cpu::has_avx2_fma` is true. Loads read `i..i + 8` with `i + 8 <= n - n % 8`, inside both slices. Gather indices are `trunc(min(xa * inv + 0.4054, 8191))`, between 0 and 8191 (`min` returns 8191 for a NaN), and `POW43` has 8192 entries. Encoder decisions only; test `distortion_kernels_agree`. |
