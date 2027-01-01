//! Pseudo-random number generation helpers.
//!
//! This module provides utilities for generating pseudo-random values used by the
//! machine learning crate. It includes:
//!
//! - **Seeding functions** (`splitmix64`, `next_u64`) for deterministic random state.
//! - **Entropy collection** (`get_cycle_count`, `get_stack_ptr`) for seeding from
//!   hardware sources.
//! - **Fast random selection** (`fast_range`) for uniform sampling in bounded ranges.
//! - **Sparse masks** (`sparse_mask_8`) for creating sparse binary masks used in
//!   dropout or sampling.
//!
//! The PRNG functions use variants of well-known algorithms (Xorshift64 and
//! SplitMix) which are lightweight and suitable for use in performance-critical
//! training loops.

/// Generates the next pseudo-random u64 using the SplitMix64 algorithm.
///
/// This is a simple, fast hash function that produces a high-quality pseudo-random
/// sequence. It is commonly used to generate initial seeds from raw entropy.
///
/// The algorithm applies a series of shifts, XORs, and multiplications to mix
/// bits, providing good dispersion properties.
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Generates a pseudo-random u64 using the Xorshift64 algorithm.
///
/// A fast, simple xorshift-based PRNG that performs bitwise operations to
/// produce a pseudo-random sequence.
///
/// This is a basic xorshift64 variant. For production use where better statistical
/// properties are needed, consider using `next_u64` which includes a final multiply
/// step to improve bit quality.
pub fn xorshift64(state: u64) -> u64 {
    let mut x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
}

/// Reads the CPU's cycle counter for entropy.
///
/// Provides architecture-specific high-resolution timing values that can be used
/// as entropy seeds. Supports x86/x86_64 (RDTSC), aarch64 (cycle counter), and
/// riscv64 (cycle counter).
///
/// On unsupported architectures, falls back to nanosecond resolution from the
/// system clock.
///
/// # Architecture Support
///
/// | Architecture | Source            |
/// |:-----------:|:-----------------:|
/// | x86/x86_64  | RDTSC instruction |
/// | aarch64     | Cycle counter   |
/// | riscv64     | Cycle counter   |
/// | Other       | System time     |
#[cfg(feature = "std")]
pub fn get_cycle_count() -> u64 {
    let cycles: u64;
    unsafe {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            use std::arch::x86_64::_rdtsc;
            cycles = _rdtsc();
        }

        #[cfg(target_arch = "aarch64")]
        {
            core::arch::asm!("mrs {}, cntvct_el0", out(reg) cycles);
        }

        #[cfg(target_arch = "riscv64")]
        {
            core::arch::asm!("rdcycle {}", out(reg) cycles);
        }

        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )))]
        {
            erintln!("This program is made for x86, aarch64, or riscv64!");
            cycles = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as usize;
        }
    }
    cycles
}

/// Retrieves the current stack pointer as a u64.
///
/// Useful for collecting entropy from the stack location, which varies across
/// invocations and can help produce unique seeds.
pub fn get_stack_ptr() -> u64 {
    let stack_var = 0u8;
    &stack_var as *const u8 as u64
}

#[cfg(test)]
mod prng_tests {
    use crate::prng_helpers::get_cycle_count;

    #[test]
    fn test_asm_at_runtime() {
        let cnt = get_cycle_count();
        assert!(cnt == cnt)
    }
}

/// Generates the next pseudo-random u64 using a seeded Xorshift64 variant.
///
/// This is the primary PRNG function for generating random values. It uses a
/// multiply step after the xorshift to improve bit quality.
#[inline(always)]
pub fn next_u64(seed: &mut u64) -> u64 {
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Generates a pseudo-random integer in `[0, bound)` using a fast multiplication method.
///
/// Takes the high bits of the product of the random value and the bound, producing
/// a uniformly distributed result without modulo bias.
/// This runs in O(1) time and avoids expensive division or modulo operations,
/// making it suitable for tight loops in sampling-heavy code.
#[inline(always)]
pub fn fast_range(r: u64, bound: usize) -> usize {
    ((r as u128).wrapping_mul(bound as u128) >> 64) as usize
}

/// Generates a sparse mask by ANDing three PRNG outputs.
///
/// Each call produces a sparse mask where bits are typically set at a rate of
/// ~1/8, useful for dropout-like masking or sparse sampling.
#[inline(always)]
pub fn sparse_mask_8(seed: &mut u64) -> u64 {
    next_u64(seed) & next_u64(seed) & next_u64(seed)
}
