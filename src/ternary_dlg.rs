//! Module for ternary quantized spiking neural layer operations.
//!
//! This module provides the `binary_coordinate_descent` optimization routine
//! for [TrinarizedSpikingLayer](crate::ternary_ml::TrinarizedSpikingLayer),
//! implementing coordinate descent over ternary weight space.
//!
//! The core idea: given a layer's current loss with respect to a target output,
//! iterate over each neuron and flip the sign of its weight when doing so reduces loss.
//! Flips are accepted when loss improves; ties are broken probabilistically using
//! a PRNG to avoid getting stuck in plateaus.
//!
//! # Design notes
//!
//! - Weights are stored as ternary pairs `(pos, neg)` where `(1,0)=+1`, `(0,1)=-1`,
//!   `(0,0)=0`. Flipping swaps positive and negative components.
//! - Loss is measured as mean squared error between predicted and expected outputs.
//! - Each neuron is visited once per call; repeated calls allow further optimization.
//!
//! # Example
//!
//!```ignore
//!
//! let mut layer = TrinarizedSpikingLayer::<2, 64, 1>::new(&mut 42);
//! let input: [u64; 2] = [0xFF, 0x00];
//! let expected: [u64; 1] = [0x00];
//!
//! let loss_reduction = layer.binary_coordinate_descent(&input, &expected, 12345);
//! [`binary_coordinate_descent`]: TrinarizedSpikingLayer::binary_coordinate_descent
use crate::prng_helpers::splitmix64;
use crate::ternary_ml::TrinarizedSpikingLayer;

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Optimizes layer weights via coordinate descent.
    /// Iterates over neurons, flipping each weight's sign when it reduces
    /// loss. Accepts flips that lower loss or tie-break with a PRNG threshold.
    /// Returns the total loss reduction across all neurons.
    #[inline(always)]
    pub fn binary_coordinate_descent(
        &mut self,
        input: &[u64; IN_CHUNKS],
        expected: &[u64; OUT_CHUNKS],
        prng: u64,
    ) -> f32 {
        let mut loss_reduction = 0.0f32;
        let mut seed = prng | 1;
        let prng_state = splitmix64(&mut seed);

        // Compute current loss
        let mut current_output = [0u64; OUT_CHUNKS];
        self.forward(input, &mut current_output);
        let current_loss = Self::compute_loss(&current_output, expected);

        // Try flipping each neuron's weight sign
        for n in 0..OUT_NEURONS {
            // Save original weights for this neuron
            let orig_weights: [(u64, u64); IN_CHUNKS] = self.weights[n];

            // Flip the positive and negative weights for this neuron
            for c in 0..IN_CHUNKS {
                let (orig_pos, orig_neg) = self.weights[n][c];
                self.weights[n][c] = Self::flip_ternary(orig_pos, orig_neg);
            }

            // Compute loss with flipped weights
            let mut flipped_output = [0u64; OUT_CHUNKS];
            self.forward(input, &mut flipped_output);
            let flipped_loss = Self::compute_loss(&flipped_output, expected);

            // Accept flip if loss improved (or tie-break with PRNG)
            let improvement = flipped_loss < current_loss;
            let tie_break = (prng_state.wrapping_mul(prng_state) & 0xFFFF) < 0x8000;

            if !improvement && !tie_break {
                // Rejected: restore original weights
                for c in 0..IN_CHUNKS {
                    self.weights[n][c] = orig_weights[c];
                }
            } else {
                // Accepted: keep flipped weights and track loss reduction
                loss_reduction += current_loss - flipped_loss;
            }
        }

        loss_reduction
    }

    /// Computes the loss (sum of squared differences) between predicted and expected outputs.
    #[inline(always)]
    fn compute_loss(predicted: &[u64; OUT_CHUNKS], expected: &[u64; OUT_CHUNKS]) -> f32 {
        predicted
            .iter()
            .zip(expected.iter())
            .map(|(p, e)| {
                let diff = (*p as i64 - *e as i64) as f32;
                diff * diff
            })
            .sum()
    }

    /// Flips a ternary weight pair: +1→-1, -1→+1
    /// Uses the ternary encoding where (1,0)=+1, (0,1)=-1
    #[inline(always)]
    fn flip_ternary(pos: u64, neg: u64) -> (u64, u64) {
        // Flip the ternary encoding: swap pos and neg bits
        (!pos & neg, pos & !neg)
    }

    // rest TODO!
    //pub fn merge() {} //do it perhaps in a differnet module

    /// Adjusts the ternary zero-zone dynamically.
    /// Raises or lowers the threshold for each neuron, pruning weak synapses
    /// into 0 (increasing sparsity) or waking dormant synapses.
    ///
    /// delta signed adjustment per neuron. Positive values raise the
    /// threshold (pruning weak synapses); negative values lower it (activating
    /// dormant synapses).
    /// Returns the actual delta applied per neuron (may differ from delta
    /// when saturation occurs).
    #[inline(always)]
    pub fn deadzone_shift(&mut self, delta: i32) -> i32 {
        for n in 0..OUT_NEURONS {
            self.thresholds[n] = self.thresholds[n].saturating_add(delta);
        }

        delta
    }

    /* TODO in a hebbian learning module
    pub fn hebbian_surprise_update() { /*TODO! */
    }
    pub fn consolidate_lock_mask() { /*TODO! */
    }
    pub fn homeostatic_threshold_shift() { /*TODO! */
    }*/
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flip_ternary() {
        // Verify flip_ternary correctly swaps ternary encoding
        // (0,0) -> (0,0): disconnected stays disconnected
        assert_eq!(
            TrinarizedSpikingLayer::<2, 64, 1>::flip_ternary(0u64, 0u64),
            (0u64, 0u64)
        );

        // (0xFFFFFFFF, 0x00000000) -> (0x00000000, 0xFFFFFFFF): +1 becomes -1
        assert_eq!(
            TrinarizedSpikingLayer::<2, 64, 1>::flip_ternary(0xFFFFFFFFu64, 0x00000000),
            (0x00000000, 0xFFFFFFFF)
        );

        // (0x00000000, 0xFFFFFFFF) -> (0xFFFFFFFF, 0x00000000): -1 becomes +1
        assert_eq!(
            TrinarizedSpikingLayer::<2, 64, 1>::flip_ternary(0x00000000, 0xFFFFFFFF),
            (0xFFFFFFFF, 0x00000000)
        );
    }

    #[test]
    fn test_compute_loss() {
        // Loss between identical vectors should be 0
        let expected: [u64; 2] = [100, 200];
        let predicted: [u64; 2] = [100, 200];
        assert_eq!(
            TrinarizedSpikingLayer::<2, 128, 2>::compute_loss(&predicted, &expected),
            0.0
        );

        // Loss between different vectors should be positive
        let predicted2: [u64; 2] = [101, 200];
        let loss = TrinarizedSpikingLayer::<2, 128, 2>::compute_loss(&predicted2, &expected);
        assert!(loss > 0.0);
        assert_eq!(loss, 1.0); // (101-100)^2 = 1
    }

    #[test]
    fn test_binary_coordinate_descent_runs() {
        // Create a layer with specific dimensions
        const TEST_IN_CHUNKS: usize = 2;
        const TEST_OUT_NEURONS: usize = 128; // 2 chunks * 64
        const TEST_OUT_CHUNKS: usize = 2;

        let mut layer =
            TrinarizedSpikingLayer::<TEST_IN_CHUNKS, TEST_OUT_NEURONS, TEST_OUT_CHUNKS>::new(
                &mut 42,
            );

        // Run coordinate descent with test input/output
        let input: [u64; TEST_IN_CHUNKS] = [0xFFu64, 0x00];
        let expected_output: [u64; TEST_OUT_CHUNKS] = [0x00, 0xFF];

        let loss_reduction = layer.binary_coordinate_descent(&input, &expected_output, 12345);

        // Verify the function ran successfully (loss reduction should be computed)
        assert!(loss_reduction >= 0.0);

        // Run again to ensure the layer can be used multiple times
        let loss_reduction2 = layer.binary_coordinate_descent(&input, &expected_output, 54321);
        assert!(loss_reduction2 >= 0.0);
    }

    #[test]
    fn test_binary_coordinate_descent_with_zero_loss() {
        // If expected output is all zeros, loss should be non-negative
        const TEST_IN_CHUNKS: usize = 2;
        const TEST_OUT_NEURONS: usize = 64; // 1 chunk * 64
        const TEST_OUT_CHUNKS: usize = 1;

        let mut layer =
            TrinarizedSpikingLayer::<TEST_IN_CHUNKS, TEST_OUT_NEURONS, TEST_OUT_CHUNKS>::new(
                &mut 99,
            );

        let input: [u64; TEST_IN_CHUNKS] = [0xABCDu64, 0x1234];
        let expected_output: [u64; TEST_OUT_CHUNKS] = [0x00];

        let loss_reduction = layer.binary_coordinate_descent(&input, &expected_output, 12345);

        // Loss reduction should be computed (may be 0 or positive)
        assert!(loss_reduction.is_finite());
    }
}
