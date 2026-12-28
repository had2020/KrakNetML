//! # Advanced Tessellation Mutations for `TrinarizedSpikingLayer`
//!
//! Zero-allocation, L1-cache-friendly mutation and rollback primitives for training
//! ternary (`-1`, `0`, `+1`) spiking neural layers without floating-point math,
//! heap allocations, or full-layer cloning.
//!
//! ## Core Design
//!
//! Instead of copying weights before testing a candidate change, every mutation
//! returns a 32-byte [`ChunkXorDelta`] undo token containing the exact `pos_xor`
//! and `neg_xor` bitmasks applied to a single 64-synapse `(u64, u64)` chunk.
//!
//! Because XOR is its own inverse ($A \oplus B \oplus B = A$), applying and
//! reverting a mutation use the exact same operation:
//! [`TrinarizedSpikingLayer::xor_toggle_delta`].
//!
//! ## Memory & Microarchitectural Characteristics
//!
//! - **L1d residency:** `ChunkXorDelta` is 32 bytes (half a 64-byte cache line)
//!   and fits in four general-purpose registers during inner evaluation loops.
//! - **Row-major streaming:** [`TrinarizedSpikingLayer::annealed_tessellation_pass`]
//!   iterates `neuron` outer and `chunk` inner to match the hardware stream
//!   prefetcher.
//! - **Branchless hot paths:** Invalid `(1, 1)` ternary encodings, single-synapse
//!   transitions (via a 16-bit register LUT), threshold nudges, and integer hinge
//!   loss all avoid data-dependent branches to prevent TAGE predictor stalls.
//! - **$O(1)$ delta evaluation:** [`TrinarizedSpikingLayer::delta_accumulator`]
//!   computes the exact pre-threshold accumulator change using 4 independent
//!   `POPCNT` operations instead of re-running a full forward pass.
//!
//! ## Ternary Encoding Reminder
//!
//! Each synapse at bit position `i` across `(pos, neg)` encodes:
//!
//! | `pos` | `neg` | Weight | Meaning              |
//! |-------|-------|--------|----------------------|
//! | `0`   | `0`   | `0`    | Disconnected         |
//! | `1`   | `0`   | `+1`   | Excitatory           |
//! | `0`   | `1`   | `-1`   | Inhibitory           |
//! | `1`   | `1`   | `0`    | Invalid (repaired)   |
//!
//! ## Usage
//!
//! ### 1. Full Tessellation Optimization Pass
//!
//! ```rust,ignore
//! use krak_net_ml::advanced_mutations::SweepSchedule;
//! use krak_net_ml::ternary_ml::TrinarizedSpikingLayer;
//!
//! let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABE;
//! let mut cached_accs = [0i32; OUT_NEURONS]; // Pre-populated from forward pass
//!
//! let sched = SweepSchedule {
//!     probes_per_chunk: 8,
//!     temperature: 2048,       // Set to 0 for pure greedy hill climbing
//!     threshold_stride: 1,
//!     threshold_rate_u8: 32,   // ~12.5% threshold nudges (32 / 256)
//!     rewire_rate_u8: 64,      // ~25% sparsity-preserving swaps (64 / 256)
//! };
//!
//! let accepted = layer.annealed_tessellation_pass(
//!     &inputs,
//!     &targets,
//!     &mut cached_accs,
//!     sched,
//!     &mut rng,
//! );
//! ```
//!
//! ### 2. Manual Mutate → Evaluate → Rollback
//!
//! ```rust,ignore
//! let delta = layer.mutate_window(neuron, chunk, 0, 16, &mut rng);
//! let d_acc = layer.delta_accumulator(inputs[chunk], delta);
//! let new_acc = current_acc + d_acc;
//!
//! if should_accept(current_acc, new_acc) {
//!     current_acc = new_acc;
//! } else {
//!     // Revert exact pre-mutation bits (including any (1, 1) repair)
//!     layer.xor_toggle_delta(delta);
//! }
//! ```
//!
//! ### 3. Pinpoint & Sparsity-Preserving Mutations
//!
//! - Use [`TrinarizedSpikingLayer::mutate_synapse`] to deterministically move a
//!   single synapse to one of the other two valid ternary states via LUT.
//! - Use [`TrinarizedSpikingLayer::rewire_synapse`] to relocate a live `+1`/`-1`
//!   weight into an empty `0` slot within the same chunk using `trailing_zeros`
//!   (`tzcnt`), keeping neuron fan-in density constant.
//! - Use [`TrinarizedSpikingLayer::mutate_active_chunk`] with a bitmask of firing
//!   inputs (single sample or OR'd across a mini-batch) to avoid wasting cycles on
//!   silent synapses.

use crate::prng_helpers::splitmix64;
use crate::ternary_ml::TrinarizedSpikingLayer;

/// Register-sized reversible undo token for a single 64-synapse chunk.
/// Size: 32 bytes (half a cache line / 4 GPRs). Applying via XOR twice restores exact state.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ChunkXorDelta {
    pub neuron: usize,
    pub chunk: usize,
    pub pos_xor: u64,
    pub neg_xor: u64,
}

impl ChunkXorDelta {
    pub const fn identity() -> Self {
        Self {
            neuron: 0,
            chunk: 0,
            pos_xor: 0,
            neg_xor: 0,
        }
    }
}

/// Hyperparameters for an integer-only tessellation optimization pass.
#[derive(Clone, Copy, Debug)]
pub struct SweepSchedule {
    /// Mutation attempts per active (neuron, chunk) pair.
    pub probes_per_chunk: usize,
    /// Integer Metropolis temperature (0 = pure greedy hill climbing).
    pub temperature: u64,
    /// Magnitude of threshold adjustments.
    pub threshold_stride: i32,
    /// Out of 256: chance to adjust firing threshold instead of weights.
    pub threshold_rate_u8: u8,
    /// Out of 256: chance (within weight mutations) to run a sparsity-preserving swap.
    pub rewire_rate_u8: u8,
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Applies or reverts a `ChunkXorDelta` in-place via XOR self-inversion.
    /// Compiles to 2 load/xor/store pairs with zero branches.
    #[inline(always)]
    pub fn xor_toggle_delta(&mut self, delta: ChunkXorDelta) {
        debug_assert!(delta.neuron < OUT_NEURONS);
        debug_assert!(delta.chunk < IN_CHUNKS);
        let cell = &mut self.weights[delta.neuron][delta.chunk];
        cell.0 ^= delta.pos_xor;
        cell.1 ^= delta.neg_xor;
    }

    /// Flips a contiguous synapse window `[start_bit, end_bit)` inside `(neuron, chunk)`.
    /// Repairs invalid `(1, 1)` pairs branchlessly and returns the exact undo token.
    #[inline]
    pub fn mutate_window(
        &mut self,
        neuron: usize,
        chunk: usize,
        start_bit: usize,
        end_bit: usize,
        rng: &mut u64,
    ) -> ChunkXorDelta {
        debug_assert!(neuron < OUT_NEURONS);
        debug_assert!(chunk < IN_CHUNKS);
        debug_assert!(start_bit <= end_bit && end_bit <= 64);

        let width = end_bit - start_bit;
        let window_mask: u64 = if width == 64 {
            u64::MAX
        } else {
            ((1u64 << width).wrapping_sub(1)) << start_bit
        };

        self.mutate_active_chunk(neuron, chunk, window_mask, rng)
    }

    /// Mutates only synapses where `active_mask` has a `1` bit.
    /// Breaks PRNG serial dependency by pulling two words and repairing `(1, 1)` states
    /// with pure bitwise logic.
    #[inline]
    pub fn mutate_active_chunk(
        &mut self,
        neuron: usize,
        chunk: usize,
        active_mask: u64,
        rng: &mut u64,
    ) -> ChunkXorDelta {
        let r_pos = splitmix64(rng) & active_mask;
        let r_neg = splitmix64(rng) & active_mask;

        let (old_p, old_n) = self.weights[neuron][chunk];
        let cand_p = old_p ^ r_pos;
        let cand_n = old_n ^ r_neg;

        // Branchless repair of invalid (1, 1) encoding.
        let invalid = cand_p & cand_n;
        let drop_pos = invalid & r_pos.rotate_left(17);
        let drop_neg = invalid & !drop_pos;

        let new_p = cand_p & !drop_pos;
        let new_n = cand_n & !drop_neg;

        let delta = ChunkXorDelta {
            neuron,
            chunk,
            pos_xor: old_p ^ new_p,
            neg_xor: old_n ^ new_n,
        };

        self.weights[neuron][chunk] = (new_p, new_n);
        delta
    }

    /// Mutates a single synapse `bit_idx` to one of the two other valid ternary states
    /// using a register-resident 16-bit LUT (zero branches).
    #[inline]
    pub fn mutate_synapse(
        &mut self,
        neuron: usize,
        chunk: usize,
        bit_idx: usize,
        rng: &mut u64,
    ) -> ChunkXorDelta {
        debug_assert!(neuron < OUT_NEURONS);
        debug_assert!(chunk < IN_CHUNKS);
        debug_assert!(bit_idx < 64);

        let bit = 1u64 << bit_idx;
        let dir = (splitmix64(rng) & 1) as u32;
        let (old_p, old_n) = self.weights[neuron][chunk];

        let state = ((((old_p & bit) != 0) as u32) << 1) | (((old_n & bit) != 0) as u32);
        let shift = ((state << 1) | dir) << 1;

        // [state][dir] -> (new_pos << 1) | new_neg
        // s0(00): 01/10 | s1(10): 00/01 | s2(01): 00/10 | s3(11): 01/10
        const TRANSITION_LUT: u16 = 0b10_01__10_00__01_00__10_01;
        let next = (TRANSITION_LUT >> shift) & 0b11;

        let new_p = (old_p & !bit) | ((((next >> 1) & 1) as u64) << bit_idx);
        let new_n = (old_n & !bit) | (((next & 1) as u64) << bit_idx);

        let delta = ChunkXorDelta {
            neuron,
            chunk,
            pos_xor: old_p ^ new_p,
            neg_xor: old_n ^ new_n,
        };

        self.weights[neuron][chunk] = (new_p, new_n);
        delta
    }

    /// Sparsity-preserving rewiring: moves one active weight (`+1` or `-1`) into a
    /// disconnected (`0`) slot inside the same 64-weight chunk.
    /// Uses `trailing_zeros` (`tzcnt`) to avoid scanning loops.
    #[inline]
    pub fn rewire_synapse(&mut self, neuron: usize, chunk: usize, rng: &mut u64) -> ChunkXorDelta {
        let (old_p, old_n) = self.weights[neuron][chunk];
        let live = old_p | old_n;
        let dead = !live;

        // Early exit if chunk is completely empty or completely full.
        if live == 0 || dead == 0 {
            return ChunkXorDelta::identity();
        }

        let r = splitmix64(rng);
        let rot_src = (r & 63) as u32;
        let rot_dst = ((r >> 6) & 63) as u32;

        // Rotate masks before tzcnt to pseudo-randomly pick a live and dead bit.
        let src_bit_idx = (live.rotate_right(rot_src).trailing_zeros() + rot_src) & 63;
        let dst_bit_idx = (dead.rotate_right(rot_dst).trailing_zeros() + rot_dst) & 63;

        let src_mask = 1u64 << src_bit_idx;
        let dst_mask = 1u64 << dst_bit_idx;

        let is_pos = (old_p & src_mask) != 0;
        let is_neg = (old_n & src_mask) != 0;

        let new_p = (old_p & !src_mask) | ((is_pos as u64) * dst_mask);
        let new_n = (old_n & !src_mask) | ((is_neg as u64) * dst_mask);

        let delta = ChunkXorDelta {
            neuron,
            chunk,
            pos_xor: old_p ^ new_p,
            neg_xor: old_n ^ new_n,
        };

        self.weights[neuron][chunk] = (new_p, new_n);
        delta
    }

    /// Branchless threshold nudge by ±stride; returns previous threshold.
    #[inline(always)]
    pub fn nudge_threshold(&mut self, neuron: usize, stride: i32, rng: &mut u64) -> i32 {
        let prev = self.thresholds[neuron];
        let sign = ((splitmix64(rng) & 1) as i32) * 2 - 1;
        self.thresholds[neuron] = prev.saturating_add(sign * stride);
        prev
    }

    /// Exact $O(1)$ pre-threshold accumulator change for `delta.neuron` against `in_word`.
    /// 4 independent POPCNTs maximize Out-of-Order ILP.
    #[inline(always)]
    pub fn delta_accumulator(&self, in_word: u64, delta: ChunkXorDelta) -> i32 {
        let (new_p, new_n) = self.weights[delta.neuron][delta.chunk];
        let old_p = new_p ^ delta.pos_xor;
        let old_n = new_n ^ delta.neg_xor;

        let add_p = ((new_p & delta.pos_xor) & in_word).count_ones() as i32;
        let rem_p = ((old_p & delta.pos_xor) & in_word).count_ones() as i32;
        let add_n = ((new_n & delta.neg_xor) & in_word).count_ones() as i32;
        let rem_n = ((old_n & delta.neg_xor) & in_word).count_ones() as i32;

        (add_p - rem_p) - (add_n - rem_n)
    }

    /// Integer-only Metropolis acceptance test.
    #[inline(always)]
    pub fn metropolis_accept(
        old_loss: i32,
        new_loss: i32,
        temperature: u64,
        rng: &mut u64,
    ) -> bool {
        if new_loss <= old_loss {
            return true;
        }
        if temperature == 0 {
            return false;
        }
        let worse = (new_loss - old_loss) as u64;
        let r = splitmix64(rng);
        worse.saturating_mul(1024) < (r % temperature.saturating_add(1))
    }

    /// Full L1-friendly tessellation pass over one input sample.
    /// Returns the number of accepted mutations.
    pub fn annealed_tessellation_pass(
        &mut self,
        inputs: &[u64; IN_CHUNKS],
        targets: &[u8; OUT_NEURONS],
        cached_accs: &mut [i32; OUT_NEURONS],
        sched: SweepSchedule,
        rng: &mut u64,
    ) -> usize {
        let mut accepted = 0usize;

        for neuron in 0..OUT_NEURONS {
            let target_bit = (targets[neuron] != 0) as i32;
            let mut acc = cached_accs[neuron];

            for chunk in 0..IN_CHUNKS {
                let in_word = inputs[chunk];
                if in_word == 0 {
                    continue;
                }

                for _ in 0..sched.probes_per_chunk {
                    let cur_thresh = self.thresholds[neuron];
                    let old_loss = branchless_hinge_loss(acc, cur_thresh, target_bit);
                    let roll = splitmix64(rng);
                    let mode = (roll & 0xFF) as u8;

                    if mode < sched.threshold_rate_u8 {
                        let prev_thresh = self.nudge_threshold(neuron, sched.threshold_stride, rng);
                        let new_loss =
                            branchless_hinge_loss(acc, self.thresholds[neuron], target_bit);

                        if Self::metropolis_accept(old_loss, new_loss, sched.temperature, rng) {
                            accepted += 1;
                        } else {
                            self.thresholds[neuron] = prev_thresh;
                        }
                    } else {
                        let sub_mode = ((roll >> 8) & 0xFF) as u8;
                        let delta = if sub_mode < sched.rewire_rate_u8 {
                            self.rewire_synapse(neuron, chunk, rng)
                        } else {
                            self.mutate_active_chunk(neuron, chunk, in_word, rng)
                        };

                        if delta.pos_xor == 0 && delta.neg_xor == 0 {
                            continue;
                        }

                        let new_acc = acc + self.delta_accumulator(in_word, delta);
                        let new_loss = branchless_hinge_loss(new_acc, cur_thresh, target_bit);

                        if Self::metropolis_accept(old_loss, new_loss, sched.temperature, rng) {
                            acc = new_acc;
                            accepted += 1;
                        } else {
                            self.xor_toggle_delta(delta);
                        }
                    }
                }
            }

            cached_accs[neuron] = acc;
        }

        accepted
    }
}

/// Branchless integer hinge loss for a spiking neuron.
/// - `target_bit == 1`: `max(0, threshold - acc)`
/// - `target_bit == 0`: `max(0, acc - threshold + 1)`
#[inline(always)]
fn branchless_hinge_loss(acc: i32, threshold: i32, target_bit: i32) -> i32 {
    let fire_loss = threshold - acc;
    let silence_loss = acc - threshold + 1;
    // Mask is -1 (all 1s) when target_bit == 1, 0 when target_bit == 0.
    let mask = -target_bit;
    let raw = (fire_loss & mask) | (silence_loss & !mask);
    raw & !(raw >> 31) // Branchless max(0, raw)
}
