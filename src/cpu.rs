//! Run-time CPU feature detection without `std`, for the kernels compiled with
//! `#[target_feature]`.

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicU8, Ordering};

/// 0: not yet detected, 1: no AVX, 2: AVX.
#[cfg(target_arch = "x86_64")]
static AVX: AtomicU8 = AtomicU8::new(0);

/// True if the CPU supports AVX and the OS saves the YMM registers.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx() -> bool {
    // Miri runs the baseline kernels (it cannot execute CPUID or XGETBV).
    if cfg!(miri) {
        return false;
    }
    match AVX.load(Ordering::Relaxed) {
        0 => {
            let yes = detect_avx();
            AVX.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        },
        v => v == 2,
    }
}

#[cfg(target_arch = "x86_64")]
// `__cpuid` is a safe function from Rust 1.87 on; the `unsafe` block is needed on 1.85 and 1.86.
#[allow(unsafe_code, unused_unsafe)]
fn detect_avx() -> bool {
    use core::arch::x86_64::__cpuid;
    // SAFETY: CPUID is available on every x86-64 CPU; leaf 1 always exists.
    let leaf1 = unsafe { __cpuid(1) };
    let osxsave = leaf1.ecx & (1 << 27) != 0;
    let avx = leaf1.ecx & (1 << 28) != 0;
    if !(osxsave && avx) {
        return false;
    }
    // SAFETY: OSXSAVE is set, so XGETBV is enabled; register 0 is XCR0.
    let xcr0 = unsafe { xgetbv0() };
    // XMM (bit 1) and YMM (bit 2) state saved by the OS.
    xcr0 & 0b110 == 0b110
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
