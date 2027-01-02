//! # Bitwise Cross-Talk Operators
//!
//! Branchless inter-layer communication primitives for `krak-net-ml`.
//! These functions mix, diffuse, gate, or suppress activations from a read-only `lower`
//! buffer into an in-place `upper` buffer of packed `u64` bit-vectors.
//!
//! ## Design & Microarchitectural Guarantees
//!
//! - **Compile-Time Bounds Elimination:** Const-generic assertions enforce
//!   `BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0` and `BUF_LEN0 >= BUF_LEN1`.
//!   Index wrap-around uses `i & (BUF_LEN1 - 1)` rather than modulo (`%`),
//!   emitting a single `and` instruction with no runtime bounds checks.
//! - **Branchless Execution:** Toroidal boundary wraps use `wrapping_sub` / `wrapping_add`
//!   masked by `BUF_LEN1 - 1`, and parity broadcasts use arithmetic right shifts
//!   (`>> 63`) to keep the branch predictor out of hot loops.
//! - **Cache & Prefetcher Friendly:** Linear sequential scans over contiguous `[u64; N]`
//!   arrays maximize L1/L2 cache residency and allow hardware prefetchers to stream data
//!   ahead of execution. (Align buffers to 64 bytes when possible.)
//! - **Instruction-Level Parallelism (ILP):** Most operators depend only on `lower`
//!   (read-only) per iteration, allowing out-of-order execution and auto-vectorization
//!   (AVX2/NEON). Exceptions with intentional word-to-word dependencies are noted below.
//!
//! ## Operator Categories
//!
//! | Category | Functions | Computational Role | Dependency Profile |
//! | :--- | :--- | :--- | :--- |
//! | **Linear Local** | [`residual_xor`], [`ca_rule90`], [`ca_rule150`] | GF(2) residual & fractal diffusion | High ILP, auto-vectorizable |
//! | **Non-Linear Local** | [`ca_rule30`], [`ca_rule110`], [`lateral_inhibition`] | Chaos, gliders, winner-take-all suppression | High ILP, breaks GF(2) linearity |
//! | **Global Serial** | [`prefix_xor`], [`carry_chain_ripple`] | Cumulative parity & arithmetic avalanche | Serial word-to-word carry chain |
//! | **Non-Linear Avalanche** | [`arx_mix`] | Full 64-bit word mixing via Add-Rotate-XOR | High ILP |
//! | **Stabilizer / Gating** | [`majority_gate`], [`gated_xor`] | Consensus noise filtering & conditional flip | High ILP |
//! | **Permutation / Coupling** | [`ring_crosstalk`], [`half_word_cross`], [`strided_xor`] | Toroidal mixing & spatial symmetry breaking | High ILP (check stride cache locality) |
//!
//! ## Usage
//!
//! All operators share the same in-place signature pattern (with `strided_xor` taking
//! an additional odd `STRIDE` const generic to guarantee a full cycle over `BUF_LEN1`):
//!
//! ```ignore
//! // Example: chaining a non-linear CA rule with a consensus gate
//! ca_rule30(&mut upper, &lower);
//! majority_gate(&mut upper, &lower);
//! ```
//!
//! > **Note on `strided_xor`:** Large odd strides break strict sequential prefetching
//! > when `BUF_LEN1` exceeds L1 cache size. Prefer small odd strides (`3`, `5`, `7`)
//! > or keep buffers L1-resident for maximum throughput.

pub fn residual_xor<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        upper[i] ^= lower[i & (BUF_LEN1 - 1)];
    }
}

/// Each bit position becomes the XOR of itself and all preceding bits.
/// Within a single u64, we use a logarithmic parallel-prefix network (Hillis-Steele)
/// to avoid a 64-cycle serial dependency chain. Across words, we propagate the
/// MSB parity mask of the previous word.
pub fn prefix_xor<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    let mut carry_mask: u64 = 0;

    for i in 0..BUF_LEN0 {
        let mut x = upper[i] ^ lower[i & (BUF_LEN1 - 1)];

        x ^= x << 1;
        x ^= x << 2;
        x ^= x << 4;
        x ^= x << 8;
        x ^= x << 16;
        x ^= x << 32;

        let word_out = x ^ carry_mask;
        upper[i] = word_out;

        carry_mask = ((word_out as i64) >> 63) as u64;
    }
}

/// AKA Non-Linear Mixing
/// Uses the CPU's native ALU carry flag (ADC chain) to propagate carries across
/// the entire buffer. Unlike pure XOR (linear over GF(2)), addition introduces
/// non-linear bit interactions for free in hardware.
pub fn carry_chain_ripple<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    let mut carry: u64 = 0;

    for i in 0..BUF_LEN0 {
        let l = lower[i & (BUF_LEN1 - 1)];
        let (s1, c1) = upper[i].overflowing_add(l);
        let (s2, c2) = s1.overflowing_add(carry);
        upper[i] = s2;
        carry = (c1 | c2) as u64;
    }
}

/// AKA Mexican Hat / Winner-Take-All Suppression
/// A firing bit in `lower` suppresses its immediate left and right neighbors in `upper`.
/// Uses wrapping word-boundary shifts so there are no branches inside the loop.
pub fn lateral_inhibition<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let curr = lower[i & (BUF_LEN1 - 1)];
        let prev = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        let next = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        let left_neighbor = (curr << 1) | (prev >> 63);
        let right_neighbor = (curr >> 1) | (next << 63);
        let suppress = left_neighbor | right_neighbor;

        upper[i] = (upper[i] & !suppress) | curr;
    }
}

/// Each word in `upper` mixes with its immediate toroidal neighbors in `lower`
/// using bit-rotations and XOR.
pub fn ring_crosstalk<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let curr = lower[i & (BUF_LEN1 - 1)];
        let prev = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        let next = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        let mixed = curr ^ prev.rotate_left(1) ^ next.rotate_right(1);
        upper[i] ^= mixed;
    }
}

/// Evaluates 64 cells in parallel per word using bitwise boolean algebra.
/// Reads `left`, `center`, `right` across word boundaries cleanly.

/// Rule 30: Chaotic / pseudo-random mixing.
/// Formula: left ^ (center | right)
pub fn ca_rule30<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let c = lower[i & (BUF_LEN1 - 1)];
        let prev = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        let next = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        let l = (c << 1) | (prev >> 63);
        let r = (c >> 1) | (next << 63);

        upper[i] ^= l ^ (c | r);
    }
}

/// Rule 90: Linear / Sierpinski fractal diffusion.
/// Formula: left ^ right
pub fn ca_rule90<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let c = lower[i & (BUF_LEN1 - 1)];
        let prev = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        let next = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        let l = (c << 1) | (prev >> 63);
        let r = (c >> 1) | (next << 63);

        upper[i] ^= l ^ r;
    }
}

/// Rule 110: Turing-complete complex dynamics (localized structures/gliders).
/// Formula: (c | r) ^ (l & c & r)
pub fn ca_rule110<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let c = lower[i & (BUF_LEN1 - 1)];
        let prev = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        let next = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        let l = (c << 1) | (prev >> 63);
        let r = (c >> 1) | (next << 63);

        upper[i] ^= (c | r) ^ (l & c & r);
    }
}

/// Rule 150: Maximum-diffusion linear XOR of all three neighbors.
/// Formula: left ^ center ^ right
pub fn ca_rule150<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let c = lower[i & (BUF_LEN1 - 1)];
        let prev = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        let next = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        let l = (c << 1) | (prev >> 63);
        let r = (c >> 1) | (next << 63);

        upper[i] ^= l ^ c ^ r;
    }
}

/// AKA Feistel / ARX Mixing Long-Range Avalanche
/// Best used for breaking correlations between far-apart neurons in a single pass.
pub fn arx_mix<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let l = lower[i & (BUF_LEN1 - 1)];
        let u = upper[i];
        let mixed = u.wrapping_add(l).rotate_left(13) ^ l.rotate_right(7);
        upper[i] = mixed;
    }
}

/// AKA Majority-Vote Gating (Noise Filtering / Consensus)
/// Best used for suppressing noisy activations and stabilizing spiking layers.
pub fn majority_gate<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let a = upper[i];
        let b = lower[i & (BUF_LEN1 - 1)];
        let c = lower[i.wrapping_add(1) & (BUF_LEN1 - 1)];

        upper[i] = (a & b) | ((a | b) & c);
    }
}

/// AKA Bit-Swap / Perfect Riffle (Spatial Permutation)
/// Best used for giving distant bit indices direct access to each other before the next linear layer.
pub fn half_word_cross<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let l = lower[i & (BUF_LEN1 - 1)].rotate_left(32);
        upper[i] ^= l;
    }
}

/// AKA Strided / Dilated Crosstalk (Power-of-Two Skip Connections)
/// Helps when reading lower with a constant stride or bit-reversed index breaks local clustering
/// and it mimics dilated convolutions in binary space. Because BUF_LEN1 is a power of two,
/// multiplying i by an odd constant STRIDE visits every word in lower exactly once (bijection).
pub fn strided_xor<const BUF_LEN0: usize, const BUF_LEN1: usize, const STRIDE: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };
    const { assert!(STRIDE % 2 == 1) };

    for i in 0..BUF_LEN0 {
        upper[i] ^= lower[i.wrapping_mul(STRIDE) & (BUF_LEN1 - 1)];
    }
}

/// AKA Masked / Stochastic-Style Gating (Conditional Residual)
/// Best used for emulating binary attention/gating without floating-point softmax or multiplication.
pub fn gated_xor<const BUF_LEN0: usize, const BUF_LEN1: usize>(
    upper: &mut [u64; BUF_LEN0],
    lower: &[u64; BUF_LEN1],
) {
    const { assert!(BUF_LEN1.is_power_of_two() && BUF_LEN1 > 0) };
    const { assert!(BUF_LEN0 >= BUF_LEN1) };

    for i in 0..BUF_LEN0 {
        let l = lower[i & (BUF_LEN1 - 1)];
        let gate = lower[i.wrapping_sub(1) & (BUF_LEN1 - 1)];
        upper[i] ^= l & gate;
    }
}
