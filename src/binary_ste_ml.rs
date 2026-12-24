//! Binary Straight-Through Estimator (STE) neural network layer.
//!
//! This module implements a binary weight layer with STE-based backpropagation,
//! supporting evolutionary mutation and duplication for neuro-evolution.
//!
//! # Architecture
//!
//! The binary STE layer uses two parallel representations:
//! - **Forward weights** (`FWD`): Binary weights stored as `u64` bitmasks, each representing
//!   64 individual synapses. Used for forward pass computation.
//! - **Shadow weights** (`SHADOW`): Fixed-point signed `i32` weights (64 bits per weight),
//!   used for gradient approximation during backpropagation via STE.
//!
//! The forward pass uses XNOR-popcount: for each neuron, the input pattern is compared
//! against each weight vector using XNOR (equivalent to `!(x ^ w)`) and counted via
//! `count_ones()`. The neuron fires when the count meets or exceeds its threshold.
//!
//! Backward pass via STE:
//! - Shadow thresholds are adjusted by the error signal scaled by learning rate.
//! - Shadow weights are updated using the input direction to propagate error.
//! - Thresholds are clamped to `[CLAMP_MIN, CLAMP_MAX]` during updates.
//! - Binary weights are quantized from shadow weights via sign bit extraction.

use crate::prng_helpers::*;
use std::alloc::{Layout, alloc, handle_alloc_error};
use std::mem::MaybeUninit;
use std::ptr;

// ============================================================================
// CONSTANTS
// ============================================================================

/// Fixed-point shift width for 16-bit fractional precision.
/// The value `1 << FP_SHIFT` represents one unit in fixed-point arithmetic.
/// This maps to approximately `1.0` when scaling floating-point values.
pub const FP_SHIFT: u32 = 16;

/// One unit in fixed-point representation (binary `0b1` followed by 16 zeros).
pub const FP_ONE: i32 = 1 << FP_SHIFT;

/// Maximum clamp value for weight updates (`CLAMP_MAX = FP_ONE + FP_ONE/2`).
pub const CLAMP_MAX: i32 = FP_ONE + (FP_ONE >> 1);

/// Minimum clamp value for weight updates (`CLAMP_MIN = -CLAMP_MAX`).
pub const CLAMP_MIN: i32 = -CLAMP_MAX;

// ============================================================================
// FORWARD LAYER STRUCTURES
// ============================================================================

/// Binary forward layer with aligned weights and thresholds.
///
/// Uses `#[repr(C, align(64))]` for cache-line residency. The `weights` field
/// stores binary weights where each row represents a neuron's connections to
/// `IN_CHUNKS` input chunks (64-bit words). Each neuron has a corresponding
/// threshold stored in `thresholds`.
#[repr(C, align(64))]
pub struct ForwardSTELayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Binary weights: `[OUT_NEURONS][IN_CHUNKS]` of `u64` bitmasks.
    /// Each `weights[n][c]` is a bitmask representing neuron `n`'s connections to
    /// input chunk `c`.
    pub weights: [[u64; IN_CHUNKS]; OUT_NEURONS],
    /// Thresholds for each neuron: `[OUT_NEURONS]` of `u32`.
    /// A neuron fires when the XNOR-popcount of its input matches its threshold.
    pub thresholds: [u32; OUT_NEURONS],
}

/// Training state for shadow weights and thresholds.
///
/// Shadow weights use fixed-point `i32` values to approximate the gradient of
/// the binary step function during backpropagation via the Straight-Through Estimator.
/// Shadow thresholds track the effective threshold during training.
#[repr(C, align(64))]
pub struct TrainSTEState<const IN_CHUNKS: usize, const OUT_NEURONS: usize> {
    /// Shadow weights: `[OUT_NEURONS][IN_CHUNKS][64]` of `i32`.
    /// Each neuron has a shadow weight per chunk, with 64 fixed-point values per bit.
    /// Used for gradient approximation during STE backward pass.
    pub shadow_weights: [[[i32; 64]; IN_CHUNKS]; OUT_NEURONS],
    /// Shadow thresholds: `[OUT_NEURONS]` of `i32`.
    /// Fixed-point shadow thresholds adjusted during backpropagation.
    pub shadow_thresholds: [i32; OUT_NEURONS],
}

/// Binary Straight-Through Estimator (STE) layer.
///
/// Combines forward layer weights and training shadow state for
/// neuro-evolutionary training and binary weight optimization.
///
/// # Initialization
///
/// `new()` initializes weights using `splitmix64` PRNG and creates shadow weights
/// from the binary weight bits. Thresholds are set to `IN_CHUNKS * 32` as a reasonable
/// initial value.
pub struct BinarizedSTELayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Forward weights and thresholds.
    pub fwd: ForwardSTELayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    /// Training shadow state for STE backward pass.
    pub train: Box<TrainSTEState<IN_CHUNKS, OUT_NEURONS>>,
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    BinarizedSTELayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Creates a new binary STE layer with random initial weights.
    ///
    /// # Arguments
    /// - `seed`: mutable reference to a `u64` PRNG seed for weight initialization.
    ///
    /// # Panics
    /// Asserts that `OUT_NEURONS == OUT_CHUNKS * 64` (i.e., each output chunk contains
    /// exactly 64 neurons).
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut weights = [[0u64; IN_CHUNKS]; OUT_NEURONS];
        let mut shadow_weights = vec![[[0i32; 64]; IN_CHUNKS]; OUT_NEURONS];

        for n in 0..OUT_NEURONS {
            for c in 0..IN_CHUNKS {
                let mask = splitmix64(seed);
                weights[n][c] = mask;
                for b in 0..64 {
                    let bit = ((mask >> b) & 1) as i32;
                    shadow_weights[n][c][b] = ((bit << 1) - 1) * FP_ONE;
                }
            }
        }

        let init_thresh_int = (IN_CHUNKS * 32) as u32;
        let init_thresh_fp = (init_thresh_int as i32) << FP_SHIFT;

        let boxed_shadows: Box<[[[i32; 64]; IN_CHUNKS]; OUT_NEURONS]> =
            shadow_weights.into_boxed_slice().try_into().unwrap();

        Self {
            fwd: ForwardSTELayer {
                weights,
                thresholds: [init_thresh_int; OUT_NEURONS],
            },
            train: Box::new(TrainSTEState {
                shadow_weights: *boxed_shadows,
                shadow_thresholds: [init_thresh_fp; OUT_NEURONS],
            }),
        }
    }

    /// Forward pass through the layer.
    ///
    /// Computes the XNOR-popcount between input patterns and weight vectors for each neuron.
    /// A neuron fires (outputs `1`) when the XNOR-popcount meets or exceeds its threshold.
    ///
    /// # Arguments
    /// - `inputs`: input chunk array of size `[IN_CHUNKS]`.
    /// - `outputs`: mutable output chunk array of size `[OUT_CHUNKS]`.
    #[inline(always)]
    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out_c in 0..OUT_CHUNKS {
            let mut packed_out = 0u64;
            let base_n = out_c * 64;

            for bit in 0..64 {
                let n = base_n + bit;
                let w = &self.fwd.weights[n];

                let mut acc0 = 0u32;
                let mut acc1 = 0u32;
                let mut acc2 = 0u32;
                let mut acc3 = 0u32;

                let mut c = 0;
                while c + 4 <= IN_CHUNKS {
                    acc0 += (!(inputs[c] ^ w[c])).count_ones();
                    acc1 += (!(inputs[c + 1] ^ w[c + 1])).count_ones();
                    acc2 += (!(inputs[c + 2] ^ w[c + 2])).count_ones();
                    acc3 += (!(inputs[c + 3] ^ w[c + 3])).count_ones();
                    c += 4;
                }
                while c < IN_CHUNKS {
                    acc0 += (!(inputs[c] ^ w[c])).count_ones();
                    c += 1;
                }

                let popcnt = (acc0 + acc1) + (acc2 + acc3);
                let fired = (popcnt >= self.fwd.thresholds[n]) as u64;
                packed_out |= fired << bit;
            }
            outputs[out_c] = packed_out;
        }
    }

    /// Backward pass using Straight-Through Estimator (STE).
    ///
    /// Updates shadow weights and thresholds using the error signal from the next layer.
    /// The shadow threshold is adapted based on the output error, and shadow weights
    /// are updated via the input direction multiplied by the learning rate.
    ///
    /// # Arguments
    /// - `inputs`: input chunk array of size `[IN_CHUNKS]`.
    /// - `output_errors`: error signal per neuron of size `[OUT_NEURONS]`, fixed-point.
    /// - `prev_layer_errors`: optional mutable reference to `[i32]` for propagating errors
    ///   to the previous layer's shadow weights.
    /// - `learning_rate_fp`: learning rate in fixed-point representation.
    pub fn backward_ste(
        &mut self,
        inputs: &[u64; IN_CHUNKS],
        output_errors: &[i32; OUT_NEURONS],
        mut prev_layer_errors: Option<&mut [i32]>,
        learning_rate_fp: i32,
    ) {
        if let Some(ref mut errs) = prev_layer_errors {
            errs.fill(0);
        }

        let max_thresh_fp = ((IN_CHUNKS * 64) as i32) << FP_SHIFT;

        for n in 0..OUT_NEURONS {
            let error_fp = output_errors[n];
            if error_fp == 0 {
                continue;
            }

            let delta = ((error_fp as i64 * learning_rate_fp as i64) >> FP_SHIFT) as i32;

            let new_t = self.train.shadow_thresholds[n]
                .saturating_sub(delta)
                .clamp(0, max_thresh_fp);
            self.train.shadow_thresholds[n] = new_t;
            self.fwd.thresholds[n] = (new_t >> FP_SHIFT) as u32;

            for c in 0..IN_CHUNKS {
                let in_chunk = inputs[c];
                let fwd_mask = self.fwd.weights[n][c];
                let shadows = &mut self.train.shadow_weights[n][c];
                let mut new_mask = 0u64;

                for b in 0..64 {
                    if let Some(ref mut prev_errs) = prev_layer_errors {
                        let w_dir = (((fwd_mask >> b) & 1) as i32 * 2) - 1;
                        let target_idx = c * 64 + b;
                        prev_errs[target_idx] =
                            prev_errs[target_idx].saturating_add(error_fp.saturating_mul(w_dir));
                    }

                    let in_dir = (((in_chunk >> b) & 1) as i32 * 2) - 1;
                    let updated = shadows[b]
                        .saturating_add(delta.saturating_mul(in_dir))
                        .clamp(CLAMP_MIN, CLAMP_MAX);
                    shadows[b] = updated;

                    let bit_val = ((updated >> 31) + 1) as u64;
                    new_mask |= bit_val << b;
                }
                self.fwd.weights[n][c] = new_mask;
            }
        }
    }

    /// Mutates layer weights and thresholds using evolutionary mutation.
    ///
    /// Uses `xorshift64` PRNG to generate mutation masks that are XORed with weights,
    /// and optionally adjusts thresholds based on the PRNG direction.
    ///
    /// # Arguments
    /// - `prng`: initial PRNG state value.
    /// - `mutation_rate`: controls the mutation probability via `leading_zeros`.
    ///   Larger values result in fewer mutations.
    #[inline(always)]
    pub fn mutate(&mut self, prng: u64, mutation_rate: u64) {
        if mutation_rate == 0 {
            return;
        }

        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let max_thresh = (IN_CHUNKS * 64) as i32;
        let thresh_prob_mask = (1u64 << and_passes) - 1;

        for n in 0..OUT_NEURONS {
            let w = &mut self.fwd.weights[n];
            let mut c = 0;

            while c + 4 <= IN_CHUNKS {
                let mut m0 = !0u64;
                let mut m1 = !0u64;
                let mut m2 = !0u64;
                let mut m3 = !0u64;

                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    s1 = xorshift64(s1);
                    s2 = xorshift64(s2);
                    s3 = xorshift64(s3);
                    m0 &= s0;
                    m1 &= s1;
                    m2 &= s2;
                    m3 &= s3;
                }

                w[c] ^= m0;
                w[c + 1] ^= m1;
                w[c + 2] ^= m2;
                w[c + 3] ^= m3;
                c += 4;
            }

            // remainder chunks
            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                w[c] ^= m0;
                c += 1;
            }

            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;

            let new_t = (self.fwd.thresholds[n] as i32 + delta).clamp(0, max_thresh);
            self.fwd.thresholds[n] = new_t as u32;
        }
    }

    /// Creates a duplicate of this layer by copying both forward weights and training state.
    ///
    /// Allocates shadow state on the heap using `std::alloc::alloc` and copies the
    /// forward weights via `ptr::copy_nonoverlapping`. Suitable for neuro-evolutionary
    /// population management where layer duplication is needed.
    #[inline]
    pub fn duplicate(&self) -> Self {
        let layout = Layout::new::<TrainSTEState<IN_CHUNKS, OUT_NEURONS>>();
        let raw_train = unsafe { alloc(layout) as *mut TrainSTEState<IN_CHUNKS, OUT_NEURONS> };
        if raw_train.is_null() {
            handle_alloc_error(layout);
        }

        let mut fwd_uninit =
            MaybeUninit::<ForwardSTELayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>>::uninit();

        unsafe {
            ptr::copy_nonoverlapping(&self.fwd as *const _, fwd_uninit.as_mut_ptr(), 1);

            ptr::copy_nonoverlapping(&*self.train as *const _, raw_train, 1);

            Self {
                fwd: fwd_uninit.assume_init(),
                train: Box::from_raw(raw_train),
            }
        }
    }
}
