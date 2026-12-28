//! # Arbitrary-Depth Bitwise Network Merging & Tessellation Healing
//!
//! Zero-allocation merging for any-sized [`TrinarizedSpikingLayer`] network.
//! Uses static dispatch and stack-resident buffers via [`impl_ternary_net_merge!`].
//!
//! # Usage
//!
//! ```rust,ignore
//! use krak_net_ml::advanced_mutations::SweepSchedule;
//! use krak_net_ml::impl_ternary_net_merge;
//! use krak_net_ml::ternary_merging::{MergeHealConfig, MergeStrategy};
//! use krak_net_ml::ternary_ml::TrinarizedSpikingLayer;
//!
//! #[repr(C, align(64))]
//! struct NueralNet {
//!     // in: [2 chunks 128 bits] -> out: [4 chunks 256 neurons]
//!     l0: TrinarizedSpikingLayer<2, 256, 4>,
//!     // in: [4 chunks 256 bits] -> out: [2 chunks 128 neurons]
//!     l1: TrinarizedSpikingLayer<4, 128, 2>,
//!     // in: [2 chunks 128 bits] -> out: [1 chunk   64 neurons]
//!     l2: TrinarizedSpikingLayer<2, 64, 1>,
//! }
//!
//! impl NueralNet {
//!     fn zeroed() -> Self {
//!         Self {
//!             l0: TrinarizedSpikingLayer { weights: [[(0, 0); 2]; 256], thresholds: [0; 256] },
//!             l1: TrinarizedSpikingLayer { weights: [[(0, 0); 4]; 128], thresholds: [0; 128] },
//!             l2: TrinarizedSpikingLayer { weights: [[(0, 0); 2]; 64],  thresholds: [0; 64]  },
//!         }
//!     }
//! }
//!
//! // Works for 0, 1, 2, or N hidden layers of any width:
//! impl_ternary_net_merge!(
//!     NueralNet,
//!     in_chunks: 2,
//!     out_neurons: 64,
//!     hidden: [
//!         (l0, 4),
//!         (l1, 2),
//!     ],
//!     output: l2
//! );
//!
//! let parent_a = NueralNet::zeroed();
//! let parent_b = NueralNet::zeroed();
//! let mut child = NueralNet::zeroed();
//!
//! let inputs = [0xAAAA_AAAA_AAAA_AAAAu64; 2];
//! let out_targets = [1u8; 64];
//! let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
//!
//! let cfg = MergeHealConfig {
//!     conflict_probes: 4,
//!     polish_schedule: SweepSchedule {
//!         probes_per_chunk: 2,
//!         temperature: 1024,
//!         threshold_stride: 1,
//!         threshold_rate_u8: 32,
//!         rewire_rate_u8: 64,
//!     },
//! };
//!
//! // Merge two trained networks in-place:
//! let _accepted = child.merge_and_heal(
//!     &parent_a,
//!     &parent_b,
//!     MergeStrategy::BitwiseStochastic,
//!     &inputs,
//!     &out_targets,
//!     cfg,
//!     &mut rng,
//! );
//! ```

use crate::prng_helpers::splitmix64;
use crate::ternary_ml::TrinarizedSpikingLayer;
use crate::ternary_tessellation::{ChunkXorDelta, SweepSchedule};

/// Controls how conflicting weights between Parent A and Parent B are resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeStrategy {
    /// Agreement bits are locked; disagreements are resolved 50/50 via PRNG bitmask.
    BitwiseStochastic,
    /// Opposite weights (+1 vs -1) cancel to 0; one-sided active weights are gated by PRNG.
    ConsensusSparse,
    /// Copies whole neuron rows (weights + threshold) from either parent.
    NeuronCrossover,
}

/// Hyperparameters for healing a merged layer on calibration samples.
#[derive(Clone, Copy, Debug)]
pub struct MergeHealConfig {
    /// Mutation probes per contested (neuron, chunk) pair during conflict healing.
    pub conflict_probes: usize,
    /// Annealing schedule for the optional full-layer tessellation polish pass.
    pub polish_schedule: SweepSchedule,
}

/// Computes pre-threshold accumulators for a single layer (row-major, L1-prefetcher friendly).
#[inline]
pub fn compute_layer_accs<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
>(
    layer: &TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    inputs: &[u64; IN_CHUNKS],
    out_accs: &mut [i32; OUT_NEURONS],
) {
    for neuron in 0..OUT_NEURONS {
        let mut acc = 0i32;
        let row = &layer.weights[neuron];
        for chunk in 0..IN_CHUNKS {
            let x = inputs[chunk];
            let (p, n) = row[chunk];
            acc += (p & x).count_ones() as i32;
            acc -= (n & x).count_ones() as i32;
        }
        out_accs[neuron] = acc;
    }
}

/// Packs neuron firing decisions (`acc >= threshold`) into `OUT_CHUNKS` 64-bit words.
#[inline]
pub fn pack_spikes<const OUT_NEURONS: usize, const OUT_CHUNKS: usize>(
    accs: &[i32; OUT_NEURONS],
    thresholds: &[i32; OUT_NEURONS],
    out_spikes: &mut [u64; OUT_CHUNKS],
) {
    *out_spikes = [0u64; OUT_CHUNKS];
    for neuron in 0..OUT_NEURONS {
        let fired = (accs[neuron] >= thresholds[neuron]) as u64;
        out_spikes[neuron >> 6] |= fired << (neuron & 63);
    }
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Merges `parent_a` and `parent_b` into `self` and writes contested bitmasks
    /// into `conflict_masks`.
    pub fn merge_from(
        &mut self,
        parent_a: &Self,
        parent_b: &Self,
        strategy: MergeStrategy,
        conflict_masks: &mut [[u64; IN_CHUNKS]; OUT_NEURONS],
        rng: &mut u64,
    ) {
        match strategy {
            MergeStrategy::NeuronCrossover => {
                for neuron in 0..OUT_NEURONS {
                    if (splitmix64(rng) & 1) != 0 {
                        self.weights[neuron] = parent_b.weights[neuron];
                        self.thresholds[neuron] = parent_b.thresholds[neuron];
                    } else {
                        self.weights[neuron] = parent_a.weights[neuron];
                        self.thresholds[neuron] = parent_a.thresholds[neuron];
                    }
                    for chunk in 0..IN_CHUNKS {
                        let (pa, na) = parent_a.weights[neuron][chunk];
                        let (pb, nb) = parent_b.weights[neuron][chunk];
                        conflict_masks[neuron][chunk] = (pa ^ pb) | (na ^ nb);
                    }
                }
            }
            MergeStrategy::BitwiseStochastic => {
                for neuron in 0..OUT_NEURONS {
                    let ta = parent_a.thresholds[neuron];
                    let tb = parent_b.thresholds[neuron];
                    self.thresholds[neuron] = (ta & tb) + ((ta ^ tb) >> 1);

                    for chunk in 0..IN_CHUNKS {
                        let (pa, na) = parent_a.weights[neuron][chunk];
                        let (pb, nb) = parent_b.weights[neuron][chunk];
                        conflict_masks[neuron][chunk] = (pa ^ pb) | (na ^ nb);

                        let sel_a = splitmix64(rng);
                        let p = (pa & sel_a) | (pb & !sel_a);
                        let n = (na & sel_a) | (nb & !sel_a);
                        self.weights[neuron][chunk] = (p, n);
                    }
                }
            }
            MergeStrategy::ConsensusSparse => {
                for neuron in 0..OUT_NEURONS {
                    let ta = parent_a.thresholds[neuron];
                    let tb = parent_b.thresholds[neuron];
                    self.thresholds[neuron] = (ta & tb) + ((ta ^ tb) >> 1);

                    for chunk in 0..IN_CHUNKS {
                        let (pa, na) = parent_a.weights[neuron][chunk];
                        let (pb, nb) = parent_b.weights[neuron][chunk];
                        conflict_masks[neuron][chunk] = (pa ^ pb) | (na ^ nb);

                        let cancel = (pa & nb) | (na & pb);
                        let gate = splitmix64(rng);
                        let p = (pa & pb) | ((pa ^ pb) & !cancel & gate);
                        let n = (na & nb) | ((na ^ nb) & !cancel & gate);
                        self.weights[neuron][chunk] = (p, n);
                    }
                }
            }
        }
    }

    /// Heals only synapses that are BOTH active in `inputs` AND contested in `conflict_masks`.
    pub fn heal_merged_conflicts(
        &mut self,
        inputs: &[u64; IN_CHUNKS],
        targets: &[u8; OUT_NEURONS],
        conflict_masks: &[[u64; IN_CHUNKS]; OUT_NEURONS],
        cached_accs: &mut [i32; OUT_NEURONS],
        cfg: MergeHealConfig,
        rng: &mut u64,
    ) -> usize {
        let mut accepted = 0usize;
        let sched = cfg.polish_schedule;

        for neuron in 0..OUT_NEURONS {
            let target_bit = (targets[neuron] != 0) as i32;
            let mut acc = cached_accs[neuron];

            for chunk in 0..IN_CHUNKS {
                let contested_active = inputs[chunk] & conflict_masks[neuron][chunk];
                if contested_active == 0 {
                    continue;
                }

                for _ in 0..cfg.conflict_probes {
                    let cur_thresh = self.thresholds[neuron];
                    let old_loss = merge_hinge_loss(acc, cur_thresh, target_bit);

                    let delta: ChunkXorDelta =
                        self.mutate_active_chunk(neuron, chunk, contested_active, rng);
                    if delta.pos_xor == 0 && delta.neg_xor == 0 {
                        continue;
                    }

                    let new_acc = acc + self.delta_accumulator(inputs[chunk], delta);
                    let new_loss = merge_hinge_loss(new_acc, cur_thresh, target_bit);

                    if Self::metropolis_accept(old_loss, new_loss, sched.temperature, rng) {
                        acc = new_acc;
                        accepted += 1;
                    } else {
                        self.xor_toggle_delta(delta);
                    }
                }
            }

            let cur_loss = merge_hinge_loss(acc, self.thresholds[neuron], target_bit);
            if cur_loss > 0 {
                let prev_t = self.nudge_threshold(neuron, sched.threshold_stride, rng);
                let new_loss = merge_hinge_loss(acc, self.thresholds[neuron], target_bit);
                if Self::metropolis_accept(cur_loss, new_loss, sched.temperature, rng) {
                    accepted += 1;
                } else {
                    self.thresholds[neuron] = prev_t;
                }
            }

            cached_accs[neuron] = acc;
        }

        if sched.probes_per_chunk > 0 {
            accepted += self.annealed_tessellation_pass(inputs, targets, cached_accs, sched, rng);
        }

        accepted
    }

    /// Merges a hidden layer, distills hidden targets from `parent_a`, heals conflicts,
    /// and packs the resulting spikes into `out_spikes` for the next layer.
    #[inline]
    pub fn merge_and_heal_hidden(
        &mut self,
        parent_a: &Self,
        parent_b: &Self,
        inputs: &[u64; IN_CHUNKS],
        out_spikes: &mut [u64; OUT_CHUNKS],
        strategy: MergeStrategy,
        cfg: MergeHealConfig,
        rng: &mut u64,
    ) -> usize {
        let mut conflicts = [[0u64; IN_CHUNKS]; OUT_NEURONS];
        self.merge_from(parent_a, parent_b, strategy, &mut conflicts, rng);

        let mut teacher_accs = [0i32; OUT_NEURONS];
        compute_layer_accs(parent_a, inputs, &mut teacher_accs);

        let mut targets = [0u8; OUT_NEURONS];
        for n in 0..OUT_NEURONS {
            targets[n] = (teacher_accs[n] >= parent_a.thresholds[n]) as u8;
        }

        let mut child_accs = [0i32; OUT_NEURONS];
        compute_layer_accs(self, inputs, &mut child_accs);

        let accepted =
            self.heal_merged_conflicts(inputs, &targets, &conflicts, &mut child_accs, cfg, rng);

        pack_spikes(&child_accs, &self.thresholds, out_spikes);
        accepted
    }

    /// Merges the final output layer and heals conflicts directly against `out_targets`.
    #[inline]
    pub fn merge_and_heal_output(
        &mut self,
        parent_a: &Self,
        parent_b: &Self,
        inputs: &[u64; IN_CHUNKS],
        out_targets: &[u8; OUT_NEURONS],
        strategy: MergeStrategy,
        cfg: MergeHealConfig,
        rng: &mut u64,
    ) -> usize {
        let mut conflicts = [[0u64; IN_CHUNKS]; OUT_NEURONS];
        self.merge_from(parent_a, parent_b, strategy, &mut conflicts, rng);

        let mut child_accs = [0i32; OUT_NEURONS];
        compute_layer_accs(self, inputs, &mut child_accs);

        self.heal_merged_conflicts(inputs, out_targets, &conflicts, &mut child_accs, cfg, rng)
    }
}

/// Branchless integer hinge loss.
#[inline(always)]
fn merge_hinge_loss(acc: i32, threshold: i32, target_bit: i32) -> i32 {
    let fire_loss = threshold - acc;
    let silence_loss = acc - threshold + 1;
    let mask = -target_bit;
    let raw = (fire_loss & mask) | (silence_loss & !mask);
    raw & !(raw >> 31)
}

/// Implements `merge_and_heal` on any `#[repr(C, align(64))]` network struct
/// with arbitrary layer count and dimensions—zero heap allocation, full monomorphization.
#[macro_export]
macro_rules! impl_ternary_net_merge {
    (
        $net_ty:ty,
        in_chunks: $in_c:expr,
        out_neurons: $out_n:expr,
        hidden: [ $( ($h_field:ident, $h_out_c:expr) ),* $(,)? ],
        output: $out_field:ident
    ) => {
        impl $net_ty {
            pub fn merge_and_heal(
                &mut self,
                net_a: &Self,
                net_b: &Self,
                strategy: $crate::net_merge::MergeStrategy,
                inputs: &[u64; $in_c],
                out_targets: &[u8; $out_n],
                cfg: $crate::net_merge::MergeHealConfig,
                rng: &mut u64,
            ) -> usize {
                let mut total_accepted = 0usize;
                let cur_inputs = inputs;

                $(
                    let mut next_spikes = [0u64; $h_out_c];
                    total_accepted += self.$h_field.merge_and_heal_hidden(
                        &net_a.$h_field,
                        &net_b.$h_field,
                        cur_inputs,
                        &mut next_spikes,
                        strategy,
                        cfg,
                        rng,
                    );
                    let cur_inputs = &next_spikes;
                )*

                total_accepted += self.$out_field.merge_and_heal_output(
                    &net_a.$out_field,
                    &net_b.$out_field,
                    cur_inputs,
                    out_targets,
                    strategy,
                    cfg,
                    rng,
                );

                total_accepted
            }
        }
    };
}
