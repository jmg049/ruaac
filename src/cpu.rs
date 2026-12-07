//! Run-time CPU feature detection without `std`, for the kernels compiled with
//! `#[target_feature]`.

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicU8, Ordering};

/// Detected level: 0 not yet detected, 1 baseline, 2 AVX, 3 AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
static LEVEL: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline]
fn level() -> u8 {
    // Miri runs the baseline kernels (it cannot execute CPUID or XGETBV).
    if cfg!(miri) {
        return 1;
    }
    match LEVEL.load(Ordering::Relaxed) {
        0 => {
            let l = detect();
            LEVEL.store(l, Ordering::Relaxed);
            l
        },
        l => l,
    }
}

/// True if the CPU supports AVX and the OS saves the YMM registers.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx() -> bool {
    level() >= 2
}

/// True if the CPU supports AVX2 and FMA and the OS saves the YMM registers.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    level() >= 3
}

#[cfg(target_arch = "x86_64")]
// `__cpuid` and `__cpuid_count` are safe functions from Rust 1.87 on; the `unsafe` blocks are
// needed on 1.85 and 1.86.
#[allow(unsafe_code, unused_unsafe)]
fn detect() -> u8 {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    // SAFETY: CPUID is available on every x86-64 CPU; leaf 0 always exists.
    let max_leaf = unsafe { __cpuid(0) }.eax;
    // SAFETY: as above; leaf 1 always exists.
    let leaf1 = unsafe { __cpuid(1) };
    let osxsave = leaf1.ecx & (1 << 27) != 0;
    let avx = leaf1.ecx & (1 << 28) != 0;
    let fma = leaf1.ecx & (1 << 12) != 0;
    if !(osxsave && avx) {
        return 1;
    }
    // SAFETY: OSXSAVE is set, so XGETBV is enabled; register 0 is XCR0.
    let xcr0 = unsafe { xgetbv0() };
    // XMM (bit 1) and YMM (bit 2) state saved by the OS.
    if xcr0 & 0b110 != 0b110 {
        return 1;
    }
    // SAFETY: leaf 7 exists when the highest basic leaf (from leaf 0) is at least 7.
    let avx2 = max_leaf >= 7 && unsafe { __cpuid_count(7, 0) }.ebx & (1 << 5) != 0;
    if avx2 && fma { 3 } else { 2 }
}

/// Reads XCR0.
///
/// # Safety
///
/// The CPU must report OSXSAVE (CPUID.1:ECX bit 27).
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn xgetbv0() -> u64 {
    let (eax, edx): (u32, u32);
    // SAFETY: the caller guarantees XGETBV is enabled; ECX = 0 selects XCR0. The instruction
    // reads no memory and only writes EAX and EDX.
    unsafe {
        core::arch::asm!("xgetbv", in("ecx") 0u32, out("eax") eax, out("edx") edx, options(nomem, nostack, preserves_flags));
    }
    (u64::from(edx) << 32) | u64::from(eax)
}
