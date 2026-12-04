//! Software prefetch hint for the JSON writer's walk (EXP-064-L3).

/// Asks the CPU to bring the cache line holding `p` into L1 for a read. A hint only: it never
/// faults, whatever `p` is, and Rust sees no memory access. A no-op on other architectures.
#[inline(always)]
pub(crate) fn read(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // Safety: `prfm` does not access memory architecturally and cannot fault.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) p,
            options(nostack, nomem, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    // Safety: `prefetcht0` does not access memory architecturally and cannot fault.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast::<i8>());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}
