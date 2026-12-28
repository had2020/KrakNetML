pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub fn xorshift64(state: u64) -> u64 {
    let mut x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
}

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
            println!("This program is made for x86, aarch64, and riscv64!");
            cycles = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as usize;
        }
    }
    cycles
}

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

#[inline(always)]
pub fn next_u64(seed: &mut u64) -> u64 {
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline(always)]
pub fn fast_range(r: u64, bound: usize) -> usize {
    ((r as u128).wrapping_mul(bound as u128) >> 64) as usize
}

#[inline(always)]
pub fn sparse_mask_8(seed: &mut u64) -> u64 {
    next_u64(seed) & next_u64(seed) & next_u64(seed)
}
