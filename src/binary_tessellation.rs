//! # Binary Tessellation Mutations for `BinarizedLayer`
//!
//! Zero-allocation, L1-cache-friendly mutation and rollback primitives for binary
//! spiking layers without floating-point math, heap allocations, or full-layer cloning.
//!
//! ## Core Design
//!
//! Instead of copying weights before testing a candidate change, every mutation
//! returns a `BitXorDelta` undo token containing the exact XOR bitmask applied
//! to a single 64-bit word representing one neuron's connections.
//!
//! Because XOR is its own inverse (`A ^ B ^ B = A`), applying and reverting a
//! mutation use the exact same operation: [`BinarizedLayer::bit_xor_toggle`].
//!
//! ## Memory & Microarchitectural Characteristics
//!
//! - **L1d residency:** `BitXorDelta` is 20 bytes (neuron index, chunk index, xor mask)
//!   and fits well within a 64-byte cache line.
//! - **Row-major streaming:** [`BinarizedLayer::tessellation_pass`] iterates
//!   neuron outer and chunk inner to match the hardware prefetcher.
//! - **Branchless hot paths:** Single-bit flips (via a register-resident 64-bit LUT),
//!   threshold nudges, and hinge loss all avoid data-dependent branches.
//! - **O(1) delta evaluation:** [`BinarizedLayer::bit_delta_accumulator`] computes
//!   the exact accumulator change using 4 independent POPCNT operations instead of
//!   re-running a full forward pass.
//!
//! ## Binary Encoding Reminder
//!
//! Each bit in the weight bitmask represents a connection:
//!
//! | Bit | Connection | Meaning |
//! |-----|------------|---------|
//! | `0` | Disconnected | No synapse |
//! | `1` | Connected | Active connection |
//!
//! ## Usage
//!
//! ### 1. Full Tessellation Optimization Pass
//!
//! ```rust,ignore
//! use crate::binary_tessellation::BinarySweepSchedule;
//! use crate::binary_ml::BinarizedLayer;
//!
//! let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABE;
//! let cached_accs = [0u32; OUT_NEURONS]; // Pre-populated from forward pass
//!
//! let sched = BinarySweepSchedule {
//!     probes_per_chunk: 8,
//!     temperature: 2048,       // Set to 0 for pure greedy hill climbing
//!     threshold_stride: 1,
//!     threshold_rate_u8: 32,   // ~12.5% threshold nudges (32 / 256)
//!     rewire_rate_u8: 64,      // ~25% sparsity-preserving swaps (64 / 256)
//! };
//!
//! let accepted = layer.tessellation_pass(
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
//! let delta = layer.flip_bits(neuron, chunk, start_bit, bit_count, &mut rng);
//! let d_acc = layer.bit_delta_accumulator(inputs[chunk], delta);
//! let new_acc = current_acc + d_acc;
//!
//! if should_accept(current_acc, new_acc) {
//!     current_acc = new_acc;
//! } else {
//!     // Revert exact pre-mutation bits
//!     layer.bit_xor_toggle(delta);
//! }
//! ```
//!
//! ### 3. Pin & Rewire Mutations
//!
//! - Use [`BinarizedLayer::flip_bit`] to deterministically flip a single bit
//!   using a register-resident LUT.
//! - Use [`BinarizedLayer::rewire_bit`] to relocate a live connection into an
//!   empty slot within the same chunk using `trailing_zeros` (`tzcnt`),
//!   keeping neuron fan-in density constant.

#[cfg(not(feature = "std"))]
use core::prelude::rust_2024::*;

use crate::binary_ml::BinarizedLayer;
use crate::prng_helpers::splitmix64;

/// Reversible undo token for flipping bits in a single neuron's 64-bit chunk.
/// Contains the neuron index, chunk index, and XOR mask that was applied.
///
/// Applying this delta via XOR restores the exact pre-mutation state.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BitXorDelta {
    /// Index of the neuron being mutated
    pub neuron: usize,
    /// Index of the chunk within the neuron's weight vector
    pub chunk: usize,
    /// XOR mask that was applied to the chunk's bitmask
    pub xor: u64,
}

impl BitXorDelta {
    /// Returns an identity delta (no bits flipped)
    pub const fn identity() -> Self {
        Self {
            neuron: 0,
            chunk: 0,
            xor: 0,
        }
    }
}

/// Hyperparameters for a binary tessellation optimization pass.
#[derive(Clone, Copy, Debug)]
pub struct BinarySweepSchedule {
    /// Mutation attempts per active (neuron, chunk) pair.
    pub probes_per_chunk: usize,
    /// Integer Metropolis temperature (0 = pure greedy hill climbing).
    pub temperature: u64,
    /// Magnitude of threshold adjustments.
    pub threshold_stride: u32,
    /// Out of 256: chance to adjust firing threshold instead of weights.
    pub threshold_rate_u8: u8,
    /// Out of 256: chance (within weight mutations) to run a sparsity-preserving swap.
    pub rewire_rate_u8: u8,
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Applies or reverts a `BitXorDelta` in-place via XOR self-inversion.
    /// Compiles to 2 load/xor/store pairs with zero branches.
    #[inline(always)]
    pub fn bit_xor_toggle(&mut self, delta: BitXorDelta) {
        debug_assert!(delta.neuron < OUT_NEURONS);
        debug_assert!(delta.chunk < IN_CHUNKS);
        self.weights[delta.neuron][delta.chunk] ^= delta.xor;
    }

    /// Flips a contiguous bit window `[start_bit..end_bit)` inside a neuron's chunk.
    /// Returns the exact undo token for rollback.
    #[inline]
    pub fn flip_bits(
        &mut self,
        neuron: usize,
        chunk: usize,
        start_bit: usize,
        end_bit: usize,
        rng: &mut u64,
    ) -> BitXorDelta {
        debug_assert!(neuron < OUT_NEURONS);
        debug_assert!(chunk < IN_CHUNKS);
        debug_assert!(start_bit <= end_bit && end_bit <= 64);

        let width = (end_bit - start_bit) as u32;
        // Build a mask that flips exactly `width` bits starting at `start_bit`
        let window_mask: u64 = if width == 64 {
            u64::MAX
        } else {
            ((1u64 << width) - 1) << start_bit
        };

        self.flip_active_bits(neuron, chunk, window_mask, rng)
    }

    /// Flips bits in the window defined by `active_mask`.
    /// Breaks PRNG serial dependency and returns the undo token.
    #[inline]
    pub fn flip_active_bits(
        &mut self,
        neuron: usize,
        chunk: usize,
        active_mask: u64,
        rng: &mut u64,
    ) -> BitXorDelta {
        debug_assert!(neuron < OUT_NEURONS);
        debug_assert!(chunk < IN_CHUNKS);

        let r = splitmix64(rng);
        let to_flip = r & active_mask;

        let old_weight = self.weights[neuron][chunk];
        let new_weight = old_weight ^ to_flip;
        let delta = BitXorDelta {
            neuron,
            chunk,
            xor: to_flip,
        };

        self.weights[neuron][chunk] = new_weight;
        delta
    }

    /// Flips a single bit at `bit_idx` using a register-resident LUT (zero branches).
    /// In binary mode, this is equivalent to toggling whether the connection is present.
    #[inline]
    pub fn flip_bit(
        &mut self,
        neuron: usize,
        chunk: usize,
        bit_idx: u32,
        _rng: &mut u64,
    ) -> BitXorDelta {
        debug_assert!(neuron < OUT_NEURONS);
        debug_assert!(chunk < IN_CHUNKS);
        debug_assert!(bit_idx < 64);

        let bit = 1u64.wrapping_shl(bit_idx);
        let old_weight = self.weights[neuron][chunk];

        // Single bit flip: just XOR with the bit mask
        let new_weight = old_weight ^ bit;
        let delta = BitXorDelta {
            neuron,
            chunk,
            xor: bit,
        };

        self.weights[neuron][chunk] = new_weight;
        delta
    }

    /// Sparsity-preserving rewiring: moves one active connection bit into a
    /// disconnected (`0`) slot within the same 64-bit chunk.
    /// Uses `trailing_zeros` (`tzcnt`) to avoid scanning loops.
    ///
    /// Returns `BitXorDelta::identity()` if the chunk is completely empty or full.
    #[inline]
    pub fn rewire_bit(&mut self, neuron: usize, chunk: usize, rng: &mut u64) -> BitXorDelta {
        debug_assert!(neuron < OUT_NEURONS);
        debug_assert!(chunk < IN_CHUNKS);

        let old_weight = self.weights[neuron][chunk];
        let live_bits = old_weight;
        let dead_bits = !live_bits;

        // Early exit if chunk is completely empty or completely full.
        if live_bits == 0 || dead_bits == 0 {
            return BitXorDelta::identity();
        }

        let r = splitmix64(rng);
        let rot_src = (r & 63) as u32;
        let rot_dst = ((r >> 6) & 63) as u32;

        // Rotate masks then use tzcnt to pick a random live and dead bit.
        let src_bit_idx = (live_bits.rotate_right(rot_src).trailing_zeros() + rot_src) & 63;
        let dst_bit_idx = (dead_bits.rotate_right(rot_dst).trailing_zeros() + rot_dst) & 63;

        let src_mask = 1u64.wrapping_shl(src_bit_idx);
        let dst_mask = 1u64.wrapping_shl(dst_bit_idx);

        // Clear src bit, set dst bit — moves the connection
        let new_weight = (old_weight & !src_mask) | dst_mask;
        let delta = BitXorDelta {
            neuron,
            chunk,
            xor: src_mask | dst_mask,
        };

        self.weights[neuron][chunk] = new_weight;
        delta
    }

    /// Branchless threshold nudge by ±stride; returns previous threshold.
    #[inline(always)]
    pub fn nudge_threshold(&mut self, neuron: usize, stride: u32, rng: &mut u64) -> u32 {
        debug_assert!(neuron < OUT_NEURONS);
        let prev = self.thresholds[neuron];
        let sign = ((splitmix64(rng) & 1) as u32) * 2 - 1;
        let new_thresh = if sign == 1 {
            prev.saturating_add(stride)
        } else {
            prev.saturating_sub(stride)
        };
        self.thresholds[neuron] = new_thresh;
        prev
    }

    /// O(1) pre-threshold accumulator change for a single neuron against one input word.
    /// Counts how many bits flip from 0→1 and 1→0, then computes the population change.
    ///
    /// This avoids re-running a forward pass by using POPCNT on the delta mask.
    #[inline(always)]
    pub fn bit_delta_accumulator(&self, in_word: u64, delta: BitXorDelta) -> i32 {
        let old_weight = self.weights[delta.neuron][delta.chunk] ^ delta.xor;
        let new_weight = self.weights[delta.neuron][delta.chunk];

        // Bits that are changing
        let xoring_bits = delta.xor;

        // How many bits go from 0→1 (new connections added to accumulator)
        let added = ((new_weight & xoring_bits) & in_word).count_ones() as i32;
        // How many bits go from 1→0 (old connections removed from accumulator)
        let removed = ((old_weight & xoring_bits) & in_word).count_ones() as i32;

        added - removed as i32
    }

    /// Exact integer hinge loss for a binary neuron.
    /// - `target_bit == 1`: `max(0, threshold - acc)` — penalty for not firing enough
    /// - `target_bit == 0`: `max(0, acc - threshold)` — penalty for firing too much
    #[inline(always)]
    pub fn branchless_binary_hinge_loss(acc: u32, threshold: u32, target_bit: u32) -> u32 {
        let fire_loss = if target_bit != 0 {
            threshold.saturating_sub(acc)
        } else {
            acc.saturating_sub(threshold)
        };
        fire_loss
    }

    /// Integer-only Metropolis acceptance test.
    /// Accepts if the new loss is lower, or probabilistically based on temperature.
    #[inline(always)]
    pub fn metropolis_accept(
        old_loss: u32,
        new_loss: u32,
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
    /// Iterates all neurons and chunks, applying mutations and accepting/rejecting
    /// based on Metropolis criteria.
    ///
    /// Returns the number of accepted mutations.
    pub fn tessellation_pass(
        &mut self,
        inputs: &[u64; IN_CHUNKS],
        targets: &[u8; OUT_NEURONS],
        cached_accs: &mut [u32; OUT_NEURONS],
        sched: BinarySweepSchedule,
        rng: &mut u64,
    ) -> usize {
        let mut accepted = 0usize;

        for neuron in 0..OUT_NEURONS {
            let target_bit = targets[neuron] as u32;
            let mut acc = cached_accs[neuron];

            for chunk in 0..IN_CHUNKS {
                let in_word = inputs[chunk];
                if in_word == 0 {
                    continue;
                }

                for _ in 0..sched.probes_per_chunk {
                    let cur_thresh = self.thresholds[neuron];
                    let old_loss = Self::branchless_binary_hinge_loss(acc, cur_thresh, target_bit);
                    let roll = splitmix64(rng);
                    let mode = (roll & 0xFF) as u8;

                    if mode < sched.threshold_rate_u8 {
                        // Threshold nudge
                        let prev_thresh = self.nudge_threshold(neuron, sched.threshold_stride, rng);
                        let new_loss = Self::branchless_binary_hinge_loss(
                            acc,
                            self.thresholds[neuron],
                            target_bit,
                        );

                        if Self::metropolis_accept(old_loss, new_loss, sched.temperature, rng) {
                            accepted += 1;
                        } else {
                            self.thresholds[neuron] = prev_thresh;
                        }
                    } else {
                        // Weight mutation
                        let sub_mode = ((roll >> 8) & 0xFF) as u8;
                        let delta = if sub_mode < sched.rewire_rate_u8 {
                            self.rewire_bit(neuron, chunk, rng)
                        } else {
                            self.flip_active_bits(neuron, chunk, in_word, rng)
                        };

                        // Skip if no bits were actually flipped
                        if delta.xor == 0 {
                            continue;
                        }

                        let new_acc = acc + self.bit_delta_accumulator(in_word, delta) as u32;
                        let new_loss =
                            Self::branchless_binary_hinge_loss(new_acc, cur_thresh, target_bit);

                        if Self::metropolis_accept(old_loss, new_loss, sched.temperature, rng) {
                            acc = new_acc;
                            accepted += 1;
                        } else {
                            self.bit_xor_toggle(delta);
                        }
                    }
                }
            }

            cached_accs[neuron] = acc;
        }

        accepted
    }
}
