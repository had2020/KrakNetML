//! Advanced neural debugger and machine learning logger for KrakNetML.
//!
//! Provides diagnostic tools for analyzing ternary spiking neural layers:
//! - **Spiking neuron activity tracing** - capture and analyze forward pass dynamics
//! - **Heatmap visualization** - ternary weight/spike pattern analysis
//! - **Layer statistics** - sparsity, threshold distribution, weight polarity
//! - **Charge accumulation analysis** - per-neuron charge profiles during forward passes
//!
//! The logger operates by instrumenting the forward pass of `TrinarizedSpikingLayer`
//! and recording internal states: ternary weight polarity, per-neuron charge accumulation,
//! threshold crossing events, and output spike patterns.
//!
//! # Usage
//!
//! ```rust,ignore
//! use crate::logging::{TracingLayer, SpikePattern, NeuralStats};
//! use crate::ternary_ml::TrinarizedSpikingLayer;
//!
//! // Create a layer and tracing wrapper
//! let mut layer: TrinarizedSpikingLayer<64, 64, 1> = ...;
//! let mut tracer = TracingLayer::wrap(&layer);
//!
//! // Run forward pass and capture spike patterns
//! let mut outputs = [0u64; 1];
//! let inputs = [0xdeadbeef; 64];
//! tracer.trace_forward(&inputs, &mut outputs);
//!
//! // Analyze results
//! let stats = tracer.analyze(&inputs, &outputs);
//! println!("Sparsity: {:.1}%", stats.sparsity_pct);
//! println!("Average charge: {}", stats.avg_charge);
//! ```

use crate::ternary_ml::TrinarizedSpikingLayer;
use std::collections::BTreeMap;

// =============================================================================
// Core Diagnostic Types
// =============================================================================

/// Represents the ternary state of a single synapse (pair of pos/neg bitfields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum TernaryState {
    /// Disconnected (both pos and neg are zero).
    Disconnected,
    /// Excitatory (positive connection).
    Excitatory,
    /// Inhibitory (negative connection).
    Inhibitory,
    /// Invalid (both bits set - treated as zero).
    Invalid,
}

/// Statistical summary of a layer's weight distribution.
#[derive(Debug, Clone)]
pub struct LayerStats {
    /// Total number of neurons in the layer.
    pub neuron_count: usize,
    /// Total number of input chunks (synapses per neuron).
    pub synapses_per_neuron: usize,
    /// Total synapses = neurons × synapses_per_neuron.
    pub total_synapses: usize,
    /// Count of excitatory synapses (+1 effective weight).
    pub excitatory_count: usize,
    /// Count of inhibitory synapses (-1 effective weight).
    pub inhibitory_count: usize,
    /// Count of disconnected synapses (0 effective weight).
    pub disconnected_count: usize,
    /// Count of invalid synapses (both bits set).
    pub invalid_count: usize,
    /// Fraction of synapses that are excitatory (0.0 - 1.0).
    pub sparsity_pct: f64,
    /// Average threshold across neurons.
    pub avg_threshold: i32,
    /// Minimum threshold across neurons.
    pub min_threshold: i32,
    /// Maximum threshold across neurons.
    pub max_threshold: i32,
}

/// Captures a complete forward pass diagnostic snapshot.
#[derive(Debug, Clone)]
pub struct SpikePattern {
    /// Input vector used for this forward pass.
    pub inputs: Vec<u64>,
    /// Output spike vector (packed into u64 chunks).
    pub outputs: Vec<u64>,
    /// Per-neuron charge accumulation profile (before threshold comparison).
    pub charge_profile: Vec<i32>,
    /// Binary spike pattern: whether each neuron fired (threshold exceeded).
    pub spike_pattern: Vec<bool>,
    /// Number of neurons that fired.
    pub firing_count: usize,
    /// Percentage of neurons that fired.
    pub firing_rate: f64,
}

/// Diagnostic trace data from a single forward pass.
#[derive(Debug, Default)]
pub struct NeuralStats {
    /// Count of forward passes recorded.
    pub pass_count: usize,
    /// Average charge across all neurons in the last pass.
    pub avg_charge: f64,
    /// Average sparsity across all neurons (fraction of synapses that are non-zero).
    pub avg_sparsity: f64,
    /// Average firing rate across all passes.
    pub avg_firing_rate: f64,
    /// Per-pass firing rate history.
    pub firing_history: Vec<f64>,
}

// =============================================================================
// Ternary State Analysis
// =============================================================================

/// Analyzes a single synapse's effective weight from its ternary (pos, neg) encoding.
#[inline]
pub fn analyze_synapse(w_pos: u64, w_neg: u64) -> TernaryState {
    let has_pos = w_pos != 0;
    let has_neg = w_neg != 0;

    if !has_pos && !has_neg {
        TernaryState::Disconnected
    } else if has_pos && !has_neg {
        TernaryState::Excitatory
    } else if !has_pos && has_neg {
        TernaryState::Inhibitory
    } else {
        // Both non-zero: check for invalid pattern
        // If both are set, the effective weight is 0 (both +1 and -1 cancel)
        TernaryState::Invalid
    }
}

/// Count excitatory (+1) and inhibitory (-1) synapses within a chunk.
/// Returns `(excitatory_count, inhibitory_count, invalid_count)`.
#[inline]
pub fn count_ternary_states(chunk_weights: &[(u64, u64)]) -> (usize, usize, usize) {
    let (excitatory, inhibitory, invalid) =
        chunk_weights
            .iter()
            .fold((0usize, 0usize, 0usize), |(e, i, v), &(p, n)| {
                let state = analyze_synapse(p, n);
                match state {
                    TernaryState::Excitatory => (e + 1, i, v),
                    TernaryState::Inhibitory => (e, i + 1, v),
                    TernaryState::Invalid => (e, i, v + 1),
                    TernaryState::Disconnected => (e, i, v),
                }
            });
    (excitatory, inhibitory, invalid)
}

// =============================================================================
// Layer Analysis
// =============================================================================

/// Computes comprehensive statistics for a TrinarizedSpikingLayer.
pub fn analyze_layer<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>(
    layer: &TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
) -> LayerStats {
    let mut total_ex = 0usize;
    let mut total_inh = 0usize;
    let mut total_disconnected = 0usize;
    let mut total_invalid = 0usize;

    let mut threshold_sum = 0i32;
    let mut min_thresh = i32::MAX;
    let mut max_thresh = i32::MIN;

    for neuron_idx in 0..OUT_NEURONS {
        let neuron_weights = &layer.weights[neuron_idx];
        let (ex, inh, inv) = count_ternary_states(neuron_weights);
        total_ex += ex;
        total_inh += inh;
        total_invalid += inv;

        // Count disconnected as part of the remainder
        total_disconnected += neuron_weights.len() - ex - inh - inv;

        let thresh = layer.thresholds[neuron_idx];
        threshold_sum += thresh;
        if thresh < min_thresh {
            min_thresh = thresh;
        }
        if thresh > max_thresh {
            max_thresh = thresh;
        }
    }

    let total = IN_CHUNKS * OUT_NEURONS;
    LayerStats {
        neuron_count: OUT_NEURONS,
        synapses_per_neuron: IN_CHUNKS,
        total_synapses: total,
        excitatory_count: total_ex,
        inhibitory_count: total_inh,
        disconnected_count: total_disconnected,
        invalid_count: total_invalid,
        sparsity_pct: ((total_ex + total_inh) as f64 / total as f64) * 100.0,
        avg_threshold: if OUT_NEURONS > 0 {
            threshold_sum / (OUT_NEURONS as i32)
        } else {
            0
        },
        min_threshold: if OUT_NEURONS > 0 { min_thresh } else { 0 },
        max_threshold: if OUT_NEURONS > 0 { max_thresh } else { 0 },
    }
}

// =============================================================================
// Forward Pass Tracer
// =============================================================================

/// Captures the charge accumulation profile for every neuron during forward pass.
/// This mirrors the forward pass computation and records internal state.
pub struct TracingLayer<
    'a,
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    layer: &'a TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
}

impl<'a, const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TracingLayer<'a, IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Wrap an existing layer for tracing.
    #[allow(dead_code)]
    pub fn wrap(layer: &'a TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>) -> Self {
        Self { layer }
    }

    /// Trace a forward pass, recording charge accumulation per neuron.
    ///
    /// Returns `(outputs, charge_profile, spike_pattern)` where:
    /// - `charge_profile[i]` = accumulated charge for neuron i before threshold check
    /// - `spike_pattern[i]` = whether neuron i fired (threshold exceeded)
    /// - `firing_count` = number of neurons that fired
    ///
    /// This is a mirror of the layer's forward pass with extra recording.
    pub fn trace_forward(&self, inputs: &[u64; IN_CHUNKS]) -> (Vec<u64>, Vec<i32>, Vec<bool>) {
        let mut outputs = vec![0u64; OUT_CHUNKS];
        let mut charge_profile = vec![0i32; OUT_NEURONS];
        let mut spike_pattern = vec![false; OUT_NEURONS];

        // Mirror forward pass: process each output chunk
        for out_chunk in 0..OUT_CHUNKS {
            let mut out_packed = 0_u64;
            let base_n = out_chunk * 64;

            for neuron_bit in 0..64 {
                let n_idx = base_n + neuron_bit;
                let neuron_weights = &self.layer.weights[n_idx];

                let mut c_out_acc = 0_i32;

                for c in 0..IN_CHUNKS {
                    let input = inputs[c];
                    let w_pos = neuron_weights[c].0;
                    let w_neg = neuron_weights[c].1;
                    let pos_c = (input & w_pos).count_ones() as i32;
                    let neg_c = (input & w_neg).count_ones() as i32;
                    let charge = pos_c.saturating_sub(neg_c);
                    c_out_acc += charge;
                }

                // Record charge before threshold comparison
                charge_profile[n_idx] = c_out_acc;

                let fired = (c_out_acc >= self.layer.thresholds[neuron_bit]) as u64;
                spike_pattern[n_idx] = fired != 0;
                out_packed |= fired << neuron_bit;
            }
            outputs[out_chunk] = out_packed;
        }

        let firing_count = spike_pattern.iter().filter(|&&b| b).count();

        // Store for analysis
        let _ = firing_count;

        (outputs, charge_profile, spike_pattern)
    }

    /// Compute diagnostic statistics from a traced forward pass.
    pub fn analyze(&self, inputs: &[u64; IN_CHUNKS], _outputs: &[u64; OUT_CHUNKS]) -> NeuralStats {
        let (_outputs2, charge_profile, spike_pattern) = self.trace_forward(inputs);

        let total_neurons = OUT_NEURONS;
        let firing_count = spike_pattern.iter().filter(|&&b| b).count();
        let firing_rate = firing_count as f64 / total_neurons as f64;

        let avg_charge = if total_neurons > 0 {
            charge_profile.iter().map(|&c| c as f64).sum::<f64>() / total_neurons as f64
        } else {
            0.0
        };

        // Compute sparsity: fraction of synapses with non-zero effective weight
        let mut total_sparsity = 0f64;
        let total_synapses_per_neuron = IN_CHUNKS;

        for neuron_idx in 0..OUT_NEURONS {
            let neuron_weights = &self.layer.weights[neuron_idx];
            let mut non_zero = 0usize;
            for &(w_pos, w_neg) in neuron_weights {
                if w_pos != 0 || w_neg != 0 {
                    non_zero += 1;
                }
            }
            let neuron_sparsity = non_zero as f64 / total_synapses_per_neuron as f64;
            total_sparsity += neuron_sparsity;
        }
        let avg_sparsity = total_sparsity / OUT_NEURONS as f64;

        NeuralStats {
            pass_count: 1,
            avg_charge,
            avg_sparsity,
            avg_firing_rate: firing_rate,
            firing_history: vec![firing_rate],
        }
    }

    /// Analyze charge distribution across neurons.
    ///
    /// Returns a map of charge values to neuron indices that produced them,
    /// useful for identifying clusters of behavior.
    pub fn charge_distribution(&self) -> BTreeMap<i32, Vec<usize>> {
        let mut charges: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for n_idx in 0..OUT_NEURONS {
            // Compute charge for neuron n_idx
            let mut c_out_acc = 0_i32;
            for c in 0..IN_CHUNKS {
                let w = &self.layer.weights[n_idx][c];
                let pos_c = (w.0).count_ones() as i32;
                let neg_c = (w.1).count_ones() as i32;
                c_out_acc += pos_c.saturating_sub(neg_c);
            }
            charges.entry(c_out_acc).or_default().push(n_idx);
        }
        charges
    }

    /// Identify neurons with extreme charge values (potential outliers).
    ///
    /// Returns neurons with absolute charge exceeding `threshold`.
    pub fn find_high_charge_neurons(&self, threshold: i32) -> Vec<usize> {
        let mut results = Vec::new();
        for n_idx in 0..OUT_NEURONS {
            let mut c_out_acc = 0_i32;
            for c in 0..IN_CHUNKS {
                let input = self.layer.weights[n_idx][c].0;
                let neg = self.layer.weights[n_idx][c].1;
                let pos_c = (input & self.layer.weights[n_idx][c].0).count_ones() as i32;
                let neg_c = (neg & self.layer.weights[n_idx][c].1).count_ones() as i32;
                c_out_acc += pos_c.saturating_sub(neg_c);
            }
            if c_out_acc.abs() >= threshold {
                results.push(n_idx);
            }
        }
        results
    }

    /// Analyze weight sparsity per neuron.
    ///
    /// Returns a vector where each entry is the fraction of non-zero
    /// synapses for that neuron's connections.
    pub fn neuron_sparsity(&self) -> Vec<f64> {
        (0..OUT_NEURONS)
            .map(|n_idx| {
                let neuron_weights = &self.layer.weights[n_idx];
                let non_zero = neuron_weights
                    .iter()
                    .filter(|&&(wp, wn)| wp != 0u64 || wn != 0u64)
                    .count();
                non_zero as f64 / IN_CHUNKS as f64
            })
            .collect()
    }
}

// =============================================================================
// Heatmap Data Structure
// =============================================================================

/// A simple heatmap structure representing ternary weight patterns.
/// Each cell contains the ternary state and its intensity.
#[allow(dead_code)]
pub struct Heatmap {
    /// Width (number of input chunks per neuron).
    pub width: usize,
    /// Height (number of neurons).
    pub height: usize,
    /// Cell data: (excitatory_count, inhibitory_count, disconnected_count) per cell.
    pub cells: Vec<[usize; 3]>,
}

impl Heatmap {
    /// Generate heatmap data from a layer's weights.
    pub fn from_layer<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>(
        layer: &TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    ) -> Self {
        let height = OUT_NEURONS;
        let width = IN_CHUNKS;
        let mut cells = vec![0usize; width * height]
            .into_iter()
            .map(|_c| [0usize, 0usize, 0usize])
            .collect::<Vec<_>>();

        for n_idx in 0..OUT_NEURONS {
            for c in 0..IN_CHUNKS {
                let neuron_weights = &layer.weights[n_idx];
                let (w_pos, w_neg) = neuron_weights[c];

                let state = analyze_synapse(w_pos, w_neg);
                let cell_idx = n_idx * width + c;

                match state {
                    TernaryState::Excitatory => cells[cell_idx][0] += 1,
                    TernaryState::Inhibitory => cells[cell_idx][1] += 1,
                    TernaryState::Disconnected => cells[cell_idx][2] += 1,
                    TernaryState::Invalid => {} // already counted in others if both set
                }
            }
        }

        Self {
            width,
            height,
            cells: cells.to_vec(),
        }
    }

    /// Convert heatmap to a simplified text representation.
    /// Each cell shows: `E` for excitatory, `I` for inhibitory, `D` for disconnected.
    #[allow(dead_code)]
    pub fn to_text(&self) -> String {
        let mut output = String::new();
        for n_idx in 0..self.height {
            for c_idx in 0..self.width {
                let cell_idx = n_idx * self.width + c_idx;
                let cell = &self.cells[cell_idx];
                let ch = if cell[0] > 0 {
                    'E' // Excitatory
                } else if cell[1] > 0 {
                    'I' // Inhibitory
                } else if cell[2] > 0 {
                    'D' // Disconnected
                } else {
                    '·' // Zero/invalid
                };
                output.push(ch);
            }
            output.push('\n');
        }
        output
    }
}

// =============================================================================
// Integration Tests / Example Usage
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analyze_synapse() {
        assert_eq!(analyze_synapse(0x0, 0x0), TernaryState::Disconnected);
        assert_eq!(analyze_synapse(0xFF, 0x0), TernaryState::Excitatory);
        assert_eq!(analyze_synapse(0x0, 0xFF), TernaryState::Inhibitory);
        assert_eq!(analyze_synapse(0xFF, 0xFF), TernaryState::Invalid);
    }

    #[test]
    fn test_count_ternary_states() {
        let weights: [(u64, u64); 4] = [(0xFF, 0x0), (0x0, 0xFF), (0xFF, 0xFF), (0x0, 0x0)];
        let (ex, inh, inv) = count_ternary_states(&weights);
        assert_eq!(ex, 1);
        assert_eq!(inh, 1);
        assert_eq!(inv, 1);
    }

    #[test]
    fn test_layer_stats() {
        use crate::ternary_ml::TrinarizedSpikingLayer;

        let mut seed = 42;
        let layer = TrinarizedSpikingLayer::<64, 64, 1>::new(&mut seed);

        let stats = analyze_layer(&layer);
        assert!(stats.sparsity_pct >= 0.0);
        assert!(stats.sparsity_pct <= 100.0);
        assert_eq!(stats.total_synapses, 64 * 64); // IN_CHUNKS * OUT_NEURONS
    }
}
