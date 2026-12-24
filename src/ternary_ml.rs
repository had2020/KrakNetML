//! # Ternary Machine Mutationary Learning Layers
//!
//! This module implements hardware-efficient, ternary-weighted spiking neural
//! network (SNN) layers designed for mutationary learning and evolutionary
//! optimization. All weights are encoded in 2 bits per synapse, enabling
//! compact storage and efficient bitwise operations.
//!
//! ## Ternary Weight Encoding
//!
//! Each synapse weight is stored as a pair of 64-bit values `(w_pos, w_neg)`
//! where each bit represents a ternary weight:
//!
//! | w_pos | w_neg | Effective Weight | Description            |
//! |-------|-------|------------------|------------------------|
//! |   0   |   0   |        0         | Disconnected/ignored   |
//! |   1   |   0   |        +1        | Excitatory connection  |
//! |   0   |   1   |       -1         | Inhibitory connection  |
//! |   1   |   1   |        0         | Invalid (treat as 0)   |
//!
//! ## Generic Parameters
//!
//! All layer types use three generic parameters:
//!
//! - `IN_CHUNKS`: Number of input chunks (typically 1-4 for single-token
//!   processing, or more for sequence/attention contexts)
//! - `OUT_NEURONS`: Number of neurons in the output layer (multiple of 64)
//! - `OUT_CHUNKS`: Number of output chunks, where `OUT_CHUNKS = OUT_NEURONS / 64`
//!
//! ## Layer Types
//!
//! - `TrinarizedSpikingLayer`: Basic spiking neuron layer without leak dynamics
//! - `TrinarizedLeakySpikingLayer`: Leaky spiking neuron layer with stateful
//!   membrane potential decay (non-mutatable state for evolution)
//! - `TrinarizedAttentionLayer`: Self-attention mechanism for sequence processing
//! - `TrinarizedScratchpadLayer`: Memory-based working memory with read/write gates
//!
//! ## Mutation Support
//!
//! All layers support mutation via the `mutate_*` functions, which use
//! pseudo-random bit-flipping based on a `prng` seed and `mutation_rate` parameter.
//! The mutation rate controls the probability of bit mutations, with higher
//! rates creating more sparse, bitwise mutation patterns.
use crate::prng_helpers::*;

/// Attention and Scrachpads are added by user!
///
/// `TrinarizedLeakySpikingLayer` implements a leaky spiking neuron layer with
/// membrane potential decay. This layer maintains internal state (`leak`) that
/// persists across forward passes and decays by 25% each step (right shift by 2).
///
/// ### Stateful Behavior
///
/// Unlike the non-leaky `TrinarizedSpikingLayer`, this layer maintains
/// a `leak` field that stores the membrane potential for each input channel.
/// This potential accumulates charges from excitatory/inhibitory inputs and
/// decays over time, enabling temporal integration of spike patterns.
///
/// ### Non-Mutable State
///
/// The `leak` field is marked as non-mutatable for evolution, meaning it
/// persists across mutation cycles and only updates during forward passes.
/// This allows the layer to learn temporal dynamics while keeping weights
/// static for evolutionary optimization.
///
/// ### Fields
///
/// - `weights`: Ternary-weighted connections, where `weights[i][j].0` stores
///   the positive (excitatory) bitfield and `.1` stores the negative (inhibitory)
///   bitfield for input channel `j` to output neuron `i`.
/// - `thresholds`: Firing thresholds for each of the 64 neurons (one per bit
///   position), stored as 32-bit signed integers. When the accumulated charge
///   exceeds the threshold, the neuron fires.
/// - `leak`: Internal membrane potential state, stored as 16-bit signed integers.
///   Each input channel maintains its own leak value, which decays by 25% each
///   forward pass (`leak = leak - (leak >> 2)`).
#[repr(C, align(64))]
pub struct TrinarizedLeakySpikingLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Ternary-weighted connections.
    ///
    /// For each output neuron `i` and input channel `j`, the tuple stores
    /// two bitfields where each bit represents a ternary weight.
    ///
    /// - `weights[i][j].0`: Positive (excitatory) bitfield
    /// - `weights[i][j].1`: Negative (inhibitory) bitfield
    pub weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Firing thresholds for each of the 64 neurons.
    ///
    /// Each neuron has one threshold (one per bit position), stored as a
    /// 32-bit signed integer. When the accumulated charge exceeds this
    /// threshold, the neuron fires and resets its membrane potential.
    pub thresholds: [i32; OUT_NEURONS],

    /// Internal membrane potential state for each input channel.
    ///
    /// This field maintains the leaky integrate-and-fire dynamics of the layer.
    /// Each input channel has its own 16-bit signed potential that decays by
    /// 25% each forward pass (`leak = leak - (leak >> 2)`).
    ///
    /// The `leak` field is non-mutatable for evolution, meaning it persists
    /// across mutation cycles and only updates during forward passes. This
    /// allows the layer to learn temporal dynamics while keeping weights
    /// static for evolutionary optimization.
    leak: [[i16; IN_CHUNKS]; OUT_NEURONS], // non-mutatable for evolution!
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedLeakySpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Perform a forward pass through the leaky spiking layer.
    ///
    /// Computes spike outputs based on accumulated membrane potentials and
    /// firing thresholds, with leaky decay of membrane potential between
    /// spikes.
    ///
    /// ### Parameters
    ///
    /// - `inputs`: Input spike patterns, where each `u64` represents one
    ///   input channel with 64 bits of spike data.
    /// - `outputs`: Output buffer for the spike patterns, where each
    ///   `u64` represents one output neuron's spike pattern.
    ///
    /// ### Behavior
    ///
    /// For each output bit position (0-63):
    ///
    /// 1. Accumulate charge from all inputs using ternary weights
    /// 2. Apply leaky decay to the membrane potential
    /// 3. Compare accumulated charge against threshold
    /// 4. If threshold is exceeded, the neuron fires and resets
    /// 5. Update the leak state for the next forward pass
    ///
    /// The leaky decay is applied as `leak = leak - (leak >> 2)`, which
    /// reduces the membrane potential by 25% each forward pass.
    ///
    /// ### Return
    ///
    /// This method does not return a value. Results are written directly
    /// into the `outputs` buffer.
    pub fn forward(&mut self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out_chunk in 0..OUT_CHUNKS {
            let mut out_spikes = 0_u64;
            let base_n = out_chunk * 64; // 1st in chunk

            for nueron_bit in 0..64 {
                let n_idx = base_n + nueron_bit;
                let weights = &self.weights[n_idx];
                let leaks = &self.leak[n_idx];
                let mut c_out_acc = 0_i32;

                for c in 0..IN_CHUNKS {
                    let input = inputs[c];
                    let w_pos = weights[c].0;
                    let w_neg = weights[c].1;
                    let leak = leaks[c];
                    let pos_c = (input & w_pos).count_ones() as i32;
                    let neg_c = (input & w_neg).count_ones() as i32;
                    let charge = pos_c.saturating_sub(neg_c);
                    let leaked = leak - (leak >> 2);
                    c_out_acc += (leaked as i32) + charge;
                }

                let threshold = self.thresholds[nueron_bit];
                let diff = c_out_acc.clone().wrapping_sub(threshold);
                let fired = (!(diff) as u16 >> 15) as u64;
                let reset_mask = -((fired) as i16) as i32;

                for c in 0..IN_CHUNKS {
                    self.leak[n_idx][c] = (c_out_acc - (threshold & reset_mask)) as i16;
                }

                out_spikes |= fired << nueron_bit;
            }
            outputs[out_chunk] = out_spikes;
        }
    }
}

/// Ternary Weight Encoding (2 Bits per Weight)
///
/// For any single synapse at bit position i, the `(w_pos, w_neg)` pair
/// encodes a ternary weight with the following meaning:
///
/// | w_pos | w_neg | Effective Weight | Description            |
/// |-------|-------|------------------|------------------------|
/// |   0   |   0   |        0         | Disconnected/ignored   |
/// |   1   |   0   |        +1        | Excitatory connection  |
/// |   0   |   1   |       -1         | Inhibitory connection  |
/// |   1   |   1   |        0         | Invalid (treat as 0)   |
///
/// This encoding allows representing sparse, ternary-weighted neural
/// networks using compact 64-bit bitfields, where each bit of the bitfield
/// directly represents a ternary weight.
///
/// ### Effective Weight Calculation
///
/// For a single input bit, the effective weight is computed as:
///
/// ```text
/// effective_weight = (input_bit & w_pos).count_ones() as i32
///                  - (input_bit & w_neg).count_ones() as i32
/// ```
///
/// ### Layout Note
///
/// `OUT_NEURONS` is 64 times `OUT_CHUNKS` because generics can't have
/// compile-time division. This means if you want `OUT_CHUNKS = 4` neurons,
/// you need `OUT_NEURONS = 256`.

/// Basic spiking neuron layer without leak dynamics.
///
/// `TrinarizedSpikingLayer` implements a simple spiking neuron layer that
/// fires when the accumulated charge from inputs exceeds a threshold.
/// Unlike the leaky variant, this layer does not maintain internal state
/// between forward passes, making it suitable for stateless, feedforward
/// inference or as a building block for more complex layers.
///
/// ### Fields
///
/// - `weights`: Ternary-weighted connections, same format as
///   `TrinarizedLeakySpikingLayer`.
/// - `thresholds`: Firing thresholds for each of the 64 neurons.
#[repr(C, align(64))]
pub struct TrinarizedSpikingLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS], // [i][j].0=pos, [i][j].1=neg
    pub thresholds: [i32; OUT_NEURONS],
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Perform a forward pass through the spiking layer.
    ///
    /// Computes spike outputs based on accumulated ternary charges from
    /// input channels, comparing against firing thresholds.
    ///
    /// ### Parameters
    ///
    /// - `inputs`: Input spike patterns, where each `u64` represents one
    ///   input channel with 64 bits of spike data.
    /// - `outputs`: Output buffer for the spike patterns, where each
    ///   `u64` represents one output neuron's spike pattern.
    ///
    /// ### Behavior
    ///
    /// For each output bit position (0-63):
    ///
    /// 1. Accumulate ternary charge from all inputs using weights
    /// 2. Compare accumulated charge against threshold
    /// 3. If threshold is exceeded, the neuron fires
    /// 4. No state is updated (non-leaky, stateless behavior)
    ///
    /// Unlike `TrinarizedLeakySpikingLayer`, this layer does not maintain
    /// internal state between forward passes, making it suitable for
    /// stateless, feedforward inference.
    ///
    /// ### Return
    ///
    /// This method does not return a value. Results are written directly
    /// into the `outputs` buffer.
    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out_chunk in 0..OUT_CHUNKS {
            let mut out_packed = 0_u64;
            let base_n = out_chunk * 64; // 1st in chunk

            for nueron_bit in 0..64 {
                let n_idx = base_n + nueron_bit;
                let weights = &self.weights[n_idx];
                let mut c_out_acc = 0_i32;

                for c in 0..IN_CHUNKS {
                    let input = inputs[c];
                    let w_pos = weights[c].0;
                    let w_neg = weights[c].1;
                    let pos_c = (input & w_pos).count_ones() as i32;
                    let neg_c = (input & w_neg).count_ones() as i32;
                    let charge = pos_c.saturating_sub(neg_c);
                    c_out_acc += charge;
                }

                let fired = (c_out_acc >= self.thresholds[nueron_bit]) as u64;
                out_packed |= fired << nueron_bit;
            }
            outputs[out_chunk] = out_packed;
        }
    }
}

/// Self-attention mechanism for sequence processing.
///
/// `TrinarizedAttentionLayer` implements a ternary-weighted self-attention
/// mechanism suitable for processing sequences of tokens. Each token in the
/// sequence is projected into ternary Q/K/V representations, and attention
/// scores are computed between query and key tokens.
///
/// ### Architecture
///
/// The layer uses three sets of ternary weights:
///
/// - `q_weights`: Query projections for each token
/// - `k_weights`: Key projections for each token
/// - `v_weights`: Value projections for each token
///
/// ### Attention Computation
///
/// For each query token `i` and key token `j`:
///
/// 1. Compute attention score using `dot_chunks` between projected Q and K
/// 2. Apply `attn_thresh` to create a binary mask (1 if score >= threshold)
/// 3. Accumulate ternary values from masked V tokens
///
/// ### Thresholds
///
/// - `proj_thresh`: Shared threshold for Q/K/V projections (non-mutable)
/// - `attn_thresh`: Attention threshold for computing Q·K scores (non-mutable)
///
/// ### Fields
///
/// - `q_weights`: Query projection weights
/// - `k_weights`: Key projection weights
/// - `v_weights`: Value projection weights
/// - `proj_thresh`: Projection threshold (shared across Q/K/V)
/// - `attn_thresh`: Attention threshold for Q·K dot products
#[repr(C, align(64))]
pub struct TrinarizedAttentionLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Query projection weights.
    ///
    /// Ternary-weighted connections for projecting tokens into query
    /// representations. Same format as other weight fields.
    pub q_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Key projection weights.
    ///
    /// Ternary-weighted connections for projecting tokens into key
    /// representations. Same format as other weight fields.
    pub k_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Value projection weights.
    ///
    /// Ternary-weighted connections for projecting tokens into value
    /// representations. Same format as other weight fields.
    pub v_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Projection threshold for Q/K/V ternary encoding.
    ///
    /// Shared threshold used when projecting tokens into ternary Q/K/V
    /// representations. When a dot product exceeds this threshold, the
    /// corresponding bit is set in the positive weight field.
    ///
    /// This field is non-mutatable for evolution, meaning it persists
    /// across mutation cycles.
    proj_thresh: i32,

    /// Attention threshold for computing Q·K dot products.
    ///
    /// Threshold used when computing attention scores between query and
    /// key tokens. When the dot product exceeds this threshold, the token
    /// contributes to the attention output.
    ///
    /// This field is non-mutatable for evolution, meaning it persists
    /// across mutation cycles.
    attn_thresh: i32,
}

/// Compute dot product between two ternary-weighted vectors.
///
/// Computes the signed dot product between two vectors of ternary weights,
/// where each vector is represented as a pair of bitfields `(pos, neg)`.
///
/// ### Formula
///
/// The dot product is computed as:
///
/// ```text
/// dot = Σ[(a[i].pos & b[i].pos).count_ones() + (a[i].neg & b[i].neg).count_ones()
///        - (a[i].pos & b[i].neg).count_ones() - (a[i].neg & b[i].pos).count_ones()]
/// ```
///
/// This can be interpreted as:
/// - `same`: Bits that are set in the same polarity (pos-pos or neg-neg)
/// - `diff`: Bits that have different polarities (pos-neg or neg-pos)
/// - Result: `same - diff`
///
/// ### Parameters
///
/// - `a`: First vector of ternary weights (pair of bitfields)
/// - `b`: Second vector of ternary weights (pair of bitfields)
///
/// ### Return
///
/// Returns the signed dot product as a 32-bit integer, where positive
/// values indicate more positive (excitatory) matches and negative values
/// indicate more negative (inhibitory) matches.
#[inline(always)]
fn dot_chunks<const N: usize>(a: &[(u64, u64); N], b: &[(u64, u64); N]) -> i32 {
    let mut same = 0i32;
    let mut diff = 0i32;
    for c in 0..N {
        same += (a[c].0 & b[c].0).count_ones() as i32;
        same += (a[c].1 & b[c].1).count_ones() as i32;
        diff += (a[c].0 & b[c].1).count_ones() as i32;
        diff += (a[c].1 & b[c].0).count_ones() as i32;
    }
    same - diff
}

/// Project a single token vector into ternary bitfields.
///
/// Projects a single token (represented as a pair of bitfields) into
/// `OUT_CHUNKS` packed ternary bitfields using the given ternary weights.
///
/// ### Parameters
///
/// - `weights`: Ternary projection weights of shape `[OUT_NEURONS][IN_CHUNKS]`
/// - `x`: Input token as a pair of bitfields `(x_pos, x_neg)`
/// - `thresh`: Threshold for ternary encoding
/// - `out`: Output buffer of shape `[OUT_CHUNKS]`, each containing a
///   ternary weight pair
///
/// ### Behavior
///
/// For each output neuron `n` (0 to OUT_NEURONS-1):
///
/// 1. Compute dot product between weights and input token using `dot_chunks`
/// 2. If dot product > `thresh`, set positive bit: `out[chunk].0 |= 1 << bit`
/// 3. If dot product < -`thresh`, set negative bit: `out[chunk].1 |= 1 << bit`
///
/// The output is split across `OUT_CHUNKS` bitfields, with each chunk
/// containing 64 bits (neurons 0-63 in chunk 0, 64-127 in chunk 1, etc.).
///
/// ### Return
///
/// This method does not return a value. Results are written directly
/// into the `out` buffer.
#[inline(always)]
fn project_token<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>(
    weights: &[[(u64, u64); IN_CHUNKS]; OUT_NEURONS],
    x: &[(u64, u64); IN_CHUNKS],
    thresh: i32,
    out: &mut [(u64, u64); OUT_CHUNKS],
) {
    for chunk in out.iter_mut() {
        *chunk = (0, 0);
    }

    for n in 0..OUT_NEURONS {
        let score = dot_chunks(&weights[n], x);
        let pos_bit = (score > thresh) as u64;
        let neg_bit = (score < -thresh) as u64;

        let chunk_idx = n >> 6;
        let bit_idx = n & 63;
        out[chunk_idx].0 |= pos_bit << bit_idx;
        out[chunk_idx].1 |= neg_bit << bit_idx;
    }
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedAttentionLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Perform a forward pass through the attention layer.
    ///
    /// Processes a sequence of tokens, projecting each into ternary Q/K/V
    /// representations, computing attention scores, and accumulating weighted
    /// values based on attention masks.
    ///
    /// ### Parameters
    ///
    /// - `seq`: Input sequence of tokens, where each token is a pair of
    ///   bitfields representing a ternary vector of shape `[SEQ_LEN][IN_CHUNKS]`
    /// - `out`: Output buffer of shape `[SEQ_LEN][OUT_CHUNKS]`, where each
    ///   output chunk contains a ternary weight pair
    ///
    /// ### Behavior
    ///
    /// The forward pass performs:
    ///
    /// 1. **Projection Phase**: For each token in the sequence:
    ///    - Project the token into ternary Q, K, and V representations
    ///    - Use `proj_thresh` for ternary encoding
    ///
    /// 2. **Attention Phase**: For each query token `i` and key token `j`:
    ///    - Compute attention score using `dot_chunks(&q[i], &k[j])`
    ///    - Apply `attn_thresh` to create a binary mask
    ///    - Accumulate ternary values from masked V tokens
    ///
    /// 3. **Output Encoding**: Convert accumulated values back to ternary
    ///    format, splitting across `OUT_CHUNKS` bitfields.
    ///
    /// ### Return
    ///
    /// This method does not return a value. Results are written directly
    /// into the `out` buffer.
    pub fn forward<const SEQ_LEN: usize>(
        &self,
        seq: &[[(u64, u64); IN_CHUNKS]; SEQ_LEN],
        out: &mut [[(u64, u64); OUT_CHUNKS]; SEQ_LEN],
    ) {
        let mut q = [[(0u64, 0u64); OUT_CHUNKS]; SEQ_LEN];
        let mut k = [[(0u64, 0u64); OUT_CHUNKS]; SEQ_LEN];
        let mut v = [[(0u64, 0u64); OUT_CHUNKS]; SEQ_LEN];

        for t in 0..SEQ_LEN {
            project_token(&self.q_weights, &seq[t], self.proj_thresh, &mut q[t]);
            project_token(&self.k_weights, &seq[t], self.proj_thresh, &mut k[t]);
            project_token(&self.v_weights, &seq[t], self.proj_thresh, &mut v[t]);
        }

        for i in 0..SEQ_LEN {
            let mut acc = [0i32; OUT_NEURONS];

            for j in 0..SEQ_LEN {
                let score = dot_chunks(&q[i], &k[j]);

                let mask = (score >= self.attn_thresh) as i32;
                let neg_mask = -mask;

                if neg_mask != 0 {
                    for n in 0..OUT_NEURONS {
                        let c = n >> 6;
                        let b = n & 63;
                        let vp = ((v[j][c].0 >> b) & 1) as i32;
                        let vn = ((v[j][c].1 >> b) & 1) as i32;
                        acc[n] += vp - vn;
                    }
                }
            }

            for c in 0..OUT_CHUNKS {
                out[i][c] = (0, 0);
            }
            for n in 0..OUT_NEURONS {
                let c = n >> 6;
                let b = n & 63;
                let pos = (acc[n] > 0) as u64;
                let neg = (acc[n] < 0) as u64;
                out[i][c].0 |= pos << b;
                out[i][c].1 |= neg << b;
            }
        }
    }
}

/// Memory-based working memory layer with read/write gates.
///
/// `TrinarizedScratchpadLayer` implements a ternary-weighted working
/// memory layer that supports both reading from and writing to memory
/// slots. Each memory slot can be in one of three states: empty, written,
/// or read.
///
/// ### Architecture
///
/// The layer maintains:
///
/// - **Memory slots**: `mem_pos` and `mem_neg` store the ternary content
///   of each memory slot, representing what's currently stored.
/// - **Write gates**: `w_gate_pos` and `w_gate_neg` control whether
///   a new input can overwrite the memory slot.
/// - **Read thresholds**: `read_thresh` controls whether a memory slot
///   can be read (returned in the output).
/// - **Gate thresholds**: `gate_thresh` controls write gate activation.
///
/// ### Stateful Behavior
///
/// Unlike the spiking layers, this layer maintains persistent state
/// between forward passes. Memory slots can be reset using the `reset`
/// method when starting a new sequence.
///
/// ### Mutation Support
///
/// The `mutate` method allows evolutionary optimization of the weights
/// and thresholds, using pseudo-random bit-flipping based on a `prng`
/// seed and `mutation_rate` parameter.
///
/// ### Fields
///
/// - `mem_pos`: Memory slot positive bitfields (ternary content)
/// - `mem_neg`: Memory slot negative bitfields (ternary content)
/// - `w_gate_pos`: Write gate positive bitfields
/// - `w_gate_neg`: Write gate negative bitfields
/// - `gate_thresh`: Gate thresholds controlling write activation
/// - `read_thresh`: Thresholds controlling read activation
#[repr(C, align(64))]
pub struct TrinarizedScratchpadLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Memory slot positive bitfields (ternary content).
    ///
    /// For each output neuron `s` and chunk `c`, `mem_pos[s][c]` stores
    /// the positive (excitatory) bitfield representing what is currently
    /// stored in that memory slot.
    pub mem_pos: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Memory slot negative bitfields (ternary content).
    ///
    /// For each output neuron `s` and chunk `c`, `mem_neg[s][c]` stores
    /// the negative (inhibitory) bitfield representing what is currently
    /// stored in that memory slot.
    pub mem_neg: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Write gate positive bitfields.
    ///
    /// Ternary weights controlling whether a new input can overwrite
    /// the memory slot. Same format as `mem_pos`.
    pub w_gate_pos: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Write gate negative bitfields.
    ///
    /// Ternary weights controlling whether a new input can overwrite
    /// the memory slot. Same format as `mem_neg`.
    pub w_gate_neg: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Gate thresholds controlling write activation.
    ///
    /// For each neuron `s`, `gate_thresh[s]` is the threshold that
    /// must be exceeded by the gate score (computed via `slot_dot`)
    /// for the write gate to activate and allow overwriting the memory.
    pub gate_thresh: [i32; OUT_NEURONS],

    /// Thresholds controlling read activation.
    ///
    /// For each neuron `s`, `read_thresh[s]` is the threshold that
    /// must be exceeded by the read score (computed via `slot_dot`)
    /// for the memory slot to be read and returned in the output.
    pub read_thresh: [i32; OUT_NEURONS],
}

/// Compute dot product between input and slot bitfields.
///
/// Computes the signed dot product between an input vector and a
/// memory slot, used for determining read/write activation.
///
/// ### Parameters
///
/// - `in_pos`: Input positive bitfields
/// - `in_neg`: Input negative bitfields
/// - `slot_pos`: Slot positive bitfields (memory content)
/// - `slot_neg`: Slot negative bitfields (memory content)
///
/// ### Formula
///
/// The dot product is computed as:
///
/// ```text
/// dot = Σ[(slot_pos[c] & in_pos[c]).count_ones() + (slot_neg[c] & in_neg[c]).count_ones()
///        - (slot_pos[c] & in_neg[c]).count_ones() - (slot_neg[c] & in_pos[c]).count_ones()]
/// ```
///
/// This returns:
/// - Positive values when the input matches the slot content
/// - Negative values when the input has different polarity from the slot
/// - Zero when there's no match
///
/// ### Return
///
/// Returns the signed dot product as a 32-bit integer.
#[inline(always)]
#[allow(dead_code)]
fn slot_dot<const OUT_CHUNKS: usize>(
    in_pos: &[u64; OUT_CHUNKS],
    in_neg: &[u64; OUT_CHUNKS],
    slot_pos: &[u64; OUT_CHUNKS],
    slot_neg: &[u64; OUT_CHUNKS],
) -> i32 {
    let mut same = 0i32;
    let mut diff = 0i32;
    for c in 0..OUT_CHUNKS {
        same += (slot_pos[c] & in_pos[c]).count_ones() as i32;
        same += (slot_neg[c] & in_neg[c]).count_ones() as i32;
        diff += (slot_pos[c] & in_neg[c]).count_ones() as i32;
        diff += (slot_neg[c] & in_pos[c]).count_ones() as i32;
    }
    same - diff
}

/// Check if a value meets or exceeds a threshold.
///
/// Returns a bitfield mask where all bits are set to 1 if `val >= threshold`,
/// otherwise all bits are set to 0.
///
/// ### Parameters
///
/// - `val`: The value to check
/// - `threshold`: The threshold to compare against
///
/// ### Return
///
/// Returns `1` (all bits set) if `val >= threshold`, otherwise returns `0`.
#[inline(always)]
fn ge_mask(val: i32, threshold: i32) -> u64 {
    (val >= threshold) as u64
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedScratchpadLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Perform a forward pass through the scratchpad layer.
    ///
    /// Reads from memory slots based on input similarity, and updates
    /// memory based on write gates activated by the input.
    ///
    /// ### Parameters
    ///
    /// - `in_pos`: Input positive bitfields
    /// - `in_neg`: Input negative bitfields
    /// - `out_pos`: Output positive bitfields buffer
    /// - `out_neg`: Output negative bitfields buffer
    ///
    /// ### Behavior
    ///
    /// The forward pass performs two operations:
    ///
    /// 1. **Read Phase**: For each memory slot `s`:
    ///    - Compute read score using `slot_dot(in, mem_pos[s], mem_neg[s])`
    ///    - If `read_score >= read_thresh[s]`, the slot can be read
    ///    - Accumulate readable content into the output
    ///
    /// 2. **Write Phase**: For each memory slot `s`:
    ///    - Compute write gate score using `slot_dot(in, w_gate_pos[s], w_gate_neg[s])`
    ///    - If `gate_score >= gate_thresh[s]`, the write gate activates
    ///    - Update memory: `mem = (mem & !w_mask) | (in & w_mask)`
    ///    - Handle conflicts by removing overlapping bits
    ///
    /// 3. **Conflict Resolution**: Remove bits that appear in both positive
    ///    and negative outputs (i.e., `out_pos & out_neg`), ensuring
    ///    clean ternary output.
    ///
    /// ### Return
    ///
    /// This method does not return a value. Results are written directly
    /// into the `out_pos` and `out_neg` buffers.
    pub fn forward(
        &mut self,
        in_pos: &[u64; OUT_CHUNKS],
        in_neg: &[u64; OUT_CHUNKS],
        out_pos: &mut [u64; OUT_CHUNKS],
        out_neg: &mut [u64; OUT_CHUNKS],
    ) {
        let mut acc_pos = [0u64; OUT_CHUNKS];
        let mut acc_neg = [0u64; OUT_CHUNKS];

        for s in 0..OUT_NEURONS {
            let r_score = slot_dot(in_pos, in_neg, &self.mem_pos[s], &self.mem_neg[s]);
            let r_mask = ge_mask(r_score, self.read_thresh[s]);

            for c in 0..OUT_CHUNKS {
                acc_pos[c] |= self.mem_pos[s][c] & r_mask;
                acc_neg[c] |= self.mem_neg[s][c] & r_mask;
            }
        }

        for c in 0..OUT_CHUNKS {
            let conflict = acc_pos[c] & acc_neg[c];
            out_pos[c] = acc_pos[c] & !conflict;
            out_neg[c] = acc_neg[c] & !conflict;
        }

        for s in 0..OUT_NEURONS {
            let w_score = slot_dot(in_pos, in_neg, &self.w_gate_pos[s], &self.w_gate_neg[s]);
            let w_mask = ge_mask(w_score, self.gate_thresh[s]);

            for c in 0..OUT_CHUNKS {
                let np = (self.mem_pos[s][c] & !w_mask) | (in_pos[c] & w_mask);
                let nn = (self.mem_neg[s][c] & !w_mask) | (in_neg[c] & w_mask);
                let conflict = np & nn;
                self.mem_pos[s][c] = np & !conflict;
                self.mem_neg[s][c] = nn & !conflict;
            }
        }
    }

    /// Reset the memory slots to zero.
    ///
    /// Clears all memory slot content (both positive and negative bitfields)
    /// to zero. This should be called when starting a new sequence to
    /// ensure the scratchpad begins in a clean state.
    ///
    /// ### Return
    ///
    /// This method does not return a value.
    pub fn reset(&mut self) {
        for s in 0..OUT_NEURONS {
            for c in 0..OUT_CHUNKS {
                self.mem_pos[s][c] = 0;
                self.mem_neg[s][c] = 0;
            }
        }
    }

    /// Mutate the layer weights and thresholds for evolutionary optimization.
    ///
    /// Applies pseudo-random bit-flip mutations to the layer's weights and
    /// thresholds based on a `prng` seed and `mutation_rate` parameter.
    ///
    /// ### Parameters
    ///
    /// - `prng`: Pseudo-random number generator seed for mutation
    /// - `mutation_rate`: Controls mutation probability. The effective
    ///   number of AND passes is computed as `(mutation_rate.leading_zeros() + 2).min(10)`
    ///
    /// ### Behavior
    ///
    /// Mutations are applied to:
    ///
    /// 1. **Write gate weights** (`w_gate_pos`, `w_gate_neg`): Each bit has a
    ///    probability of flipping based on the mutation rate.
    ///
    /// 2. **Memory content** (`mem_pos`, `mem_neg`): Each bit has a probability
    ///    of flipping based on the mutation rate.
    ///
    /// 3. **Gate thresholds** (`gate_thresh`): Modified with small random
    ///    adjustments (positive or negative) based on the mutation rate.
    ///
    /// 4. **Read thresholds** (`read_thresh`): Modified with small random
    ///    adjustments (positive or negative) based on the mutation rate.
    ///
    /// ### Mutation Mechanism
    ///
    /// The mutation rate is converted into an `and_passes` value that controls
    /// how many AND operations are performed on the random bits before flipping.
    /// Higher mutation rates create more sparse, bitwise mutation patterns.
    ///
    /// For weight bits, the mutation is a simple XOR with a randomly generated
    /// mask. For thresholds, the mutation adds a small random adjustment (positive
    /// or negative) clamped to a valid range.
    ///
    /// ### Return
    ///
    /// This method does not return a value.
    #[inline(always)]
    pub fn mutate(&mut self, prng: u64, mutation_rate: u64) {
        if mutation_rate == 0 {
            return;
        }

        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);
        let max_thresh = (OUT_CHUNKS * 64) as i32;

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let thresh_prob_mask = (1u64 << and_passes) - 1;

        // Mutate w_gate_pos (gate weights)
        for s in 0..OUT_NEURONS {
            let w = &mut self.w_gate_pos[s];
            let mut c = 0;

            while c + 4 <= OUT_CHUNKS {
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

            while c < OUT_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                w[c] ^= m0;
                c += 1;
            }

            // Mutate gate threshold for this neuron
            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;
            let new_t = (self.gate_thresh[s] as i32 + delta).clamp(-max_thresh, max_thresh);
            self.gate_thresh[s] = new_t;
        }

        // Mutate mem_pos
        for s in 0..OUT_NEURONS {
            let mem = &mut self.mem_pos[s];
            let mut c = 0;

            while c + 4 <= OUT_CHUNKS {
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

                mem[c] ^= m0;
                mem[c + 1] ^= m1;
                mem[c + 2] ^= m2;
                mem[c + 3] ^= m3;
                c += 4;
            }

            while c < OUT_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                mem[c] ^= m0;
                c += 1;
            }
        }

        // Mutate mem_neg
        for s in 0..OUT_NEURONS {
            let mem = &mut self.mem_neg[s];
            let mut c = 0;

            while c + 4 <= OUT_CHUNKS {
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

                mem[c] ^= m0;
                mem[c + 1] ^= m1;
                mem[c + 2] ^= m2;
                mem[c + 3] ^= m3;
                c += 4;
            }

            while c < OUT_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                mem[c] ^= m0;
                c += 1;
            }
        }

        // Mutate read thresholds
        {
            let thresh_prob_mask = (1u64 << and_passes) - 1;
            for s in 0..OUT_NEURONS {
                s0 = xorshift64(s0);
                let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
                let dir = (((s0 >> 63) as i32) << 1) - 1;
                let delta = dir * do_mut;
                let new_t = (self.read_thresh[s] as i32 + delta).clamp(-max_thresh, max_thresh);
                self.read_thresh[s] = new_t;
            }
        }
    }
}

// ================================================================
// TrinarizedSpikingLayer mutation
// ================================================================

/// Mutation functions for evolutionary optimization.
///
/// All mutation functions use a similar pattern:
///
/// 1. Convert `mutation_rate` into an `and_passes` value that controls
///    the sparsity of mutations
/// 2. Initialize multiple random state variables (`s0`, `s1`, `s2`, `s3`)
/// 3. For each weight bit, generate a random mask by AND-ing multiple
///    random bits together
/// 4. XOR the weight bit with the mask (flip the bit if mask is 1)
/// 5. For thresholds, add a small random adjustment (positive or negative)
///
/// The `and_passes` value is computed as:
///
/// ```text
/// and_passes = (mutation_rate.leading_zeros() + 2).min(10)
/// ```
///
/// This creates a logarithmic relationship between mutation rate and
/// the probability of mutation, allowing fine-grained control over
/// mutation density.

/// Mutate a `TrinarizedSpikingLayer` for evolutionary optimization.
///
/// Applies pseudo-random bit-flip mutations to the layer's weights and
/// thresholds based on a `prng` seed and `mutation_rate` parameter.
///
/// ### Parameters
///
/// - `layer`: Mutable reference to the spiking layer to mutate
/// - `prng`: Pseudo-random number generator seed for mutation
/// - `mutation_rate`: Controls mutation probability
///
/// ### Behavior
///
/// Mutations are applied to:
///
/// 1. **Weights** (`weights`): Each bit in both `w_pos` and `w_neg` has a
///    probability of flipping based on the mutation rate.
///
/// 2. **Thresholds** (`thresholds`): Modified with small random adjustments
///    (positive or negative) based on the mutation rate, clamped to a
///    valid range determined by `IN_CHUNKS * 64`.
///
/// ### Mutation Mechanism
///
/// The mutation rate is converted into an `and_passes` value that controls
/// how many AND operations are performed on the random bits before flipping.
/// Higher mutation rates create more sparse, bitwise mutation patterns.
///
/// For weight bits, the mutation is a simple XOR with a randomly generated
/// mask. For thresholds, the mutation adds a small random adjustment (positive
/// or negative) clamped to a valid range.
///
/// ### Return
///
/// This function does not return a value.
#[inline(always)]
pub fn mutate_trinarized_spiking<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
>(
    layer: &mut TrinarizedSpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    prng: u64,
    mutation_rate: u64,
) {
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
        let w = &mut layer.weights[n];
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

            w[c].0 ^= m0;
            w[c].1 ^= m0;
            w[c + 1].0 ^= m1;
            w[c + 1].1 ^= m1;
            w[c + 2].0 ^= m2;
            w[c + 2].1 ^= m2;
            w[c + 3].0 ^= m3;
            w[c + 3].1 ^= m3;
            c += 4;
        }

        while c < IN_CHUNKS {
            let mut m0 = !0u64;
            for _ in 0..and_passes {
                s0 = xorshift64(s0);
                m0 &= s0;
            }
            w[c].0 ^= m0;
            w[c].1 ^= m0;
            c += 1;
        }

        s0 = xorshift64(s0);
        let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
        let dir = (((s0 >> 63) as i32) << 1) - 1;
        let delta = dir * do_mut;

        let new_t = (layer.thresholds[n] as i32 + delta).clamp(-max_thresh, max_thresh);
        layer.thresholds[n] = new_t;
    }
}

/// Mutation functions for evolutionary optimization.
///
/// All mutation functions use a similar pattern:
///
/// 1. Convert `mutation_rate` into an `and_passes` value that controls
///    the sparsity of mutations
/// 2. Initialize multiple random state variables (`s0`, `s1`, `s2`, `s3`)
/// 3. For each weight bit, generate a random mask by AND-ing multiple
///    random bits together
/// 4. XOR the weight bit with the mask (flip the bit if mask is 1)
/// 5. For thresholds, add a small random adjustment (positive or negative)
///
/// The `and_passes` value is computed as:
///
/// ```text
/// and_passes = (mutation_rate.leading_zeros() + 2).min(10)
/// ```
///
/// This creates a logarithmic relationship between mutation rate and
/// the probability of mutation, allowing fine-grained control over
/// mutation density.

// ================================================================
// TrinarizedAttentionLayer mutation
// ================================================================

/// Mutate a `TrinarizedAttentionLayer` for evolutionary optimization.
///
/// Applies pseudo-random bit-flip mutations to the layer's Q/K/V weights,
/// projection thresholds, and attention thresholds based on a `prng` seed
/// and `mutation_rate` parameter.
///
/// ### Parameters
///
/// - `layer`: Mutable reference to the attention layer to mutate
/// - `prng`: Pseudo-random number generator seed for mutation
/// - `mutation_rate`: Controls mutation probability
///
/// ### Behavior
///
/// Mutations are applied to:
///
/// 1. **Q, K, V weights**: Each bit in both `w_pos` and `w_neg` for Q, K, and
///    V weights has a probability of flipping based on the mutation rate.
///
/// 2. **Projection threshold** (`proj_thresh`): Modified with a small random
///    adjustment (positive or negative) based on the mutation rate.
///    This is the same threshold used for all Q/K/V projections.
///
/// 3. **Attention threshold** (`attn_thresh`): Modified with a small random
///    adjustment (positive or negative) based on the mutation rate.
///    This threshold is used for computing Q·K dot products.
///
/// ### Mutation Mechanism
///
/// The mutation rate is converted into an `and_passes` value that controls
/// how many AND operations are performed on the random bits before flipping.
/// Higher mutation rates create more sparse, bitwise mutation patterns.
///
/// For weight bits, the mutation is a simple XOR with a randomly generated
/// mask. For thresholds, the mutation adds a small random adjustment (positive
/// or negative) clamped to a valid range determined by `IN_CHUNKS * 64`.
///
/// ### Return
///
/// This function does not return a value.
#[inline(always)]
pub fn mutate_trinarized_attention<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
>(
    layer: &mut TrinarizedAttentionLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    prng: u64,
    mutation_rate: u64,
) {
    if mutation_rate == 0 {
        return;
    }

    let and_passes = (mutation_rate.leading_zeros() + 2).min(10);
    let max_thresh = (IN_CHUNKS * 64) as i32;

    let mut seed = prng | 1;
    let mut s0 = splitmix64(&mut seed) | 1;
    let mut s1 = splitmix64(&mut seed) | 1;
    let mut s2 = splitmix64(&mut seed) | 1;
    let mut s3 = splitmix64(&mut seed) | 1;

    // Mutate Q weights and thresholds
    {
        let thresh_prob_mask = (1u64 << and_passes) - 1;
        let weights = &mut layer.q_weights;
        let thresholds = &mut layer.proj_thresh;

        for n in 0..OUT_NEURONS {
            let w = &mut weights[n];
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

                w[c].0 ^= m0;
                w[c].1 ^= m0;
                w[c + 1].0 ^= m1;
                w[c + 1].1 ^= m1;
                w[c + 2].0 ^= m2;
                w[c + 2].1 ^= m2;
                w[c + 3].0 ^= m3;
                w[c + 3].1 ^= m3;
                c += 4;
            }

            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                w[c].0 ^= m0;
                w[c].1 ^= m0;
                c += 1;
            }

            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;
            let new_t = (*thresholds as i32 + delta).clamp(-max_thresh, max_thresh);
            *thresholds = new_t;
        }
    }

    // Mutate K weights and thresholds
    {
        let thresh_prob_mask = (1u64 << and_passes) - 1;
        let weights = &mut layer.k_weights;
        let thresholds = &mut layer.proj_thresh;

        for n in 0..OUT_NEURONS {
            let w = &mut weights[n];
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

                w[c].0 ^= m0;
                w[c].1 ^= m0;
                w[c + 1].0 ^= m1;
                w[c + 1].1 ^= m1;
                w[c + 2].0 ^= m2;
                w[c + 2].1 ^= m2;
                w[c + 3].0 ^= m3;
                w[c + 3].1 ^= m3;
                c += 4;
            }

            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                w[c].0 ^= m0;
                w[c].1 ^= m0;
                c += 1;
            }

            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;
            let new_t = (*thresholds as i32 + delta).clamp(-max_thresh, max_thresh);
            *thresholds = new_t;
        }
    }

    // Mutate V weights (only once, shared threshold)
    {
        let thresh_prob_mask = (1u64 << and_passes) - 1;
        let weights = &mut layer.v_weights;
        let thresholds = &mut layer.proj_thresh;

        for n in 0..OUT_NEURONS {
            let w = &mut weights[n];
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

                w[c].0 ^= m0;
                w[c].1 ^= m0;
                w[c + 1].0 ^= m1;
                w[c + 1].1 ^= m1;
                w[c + 2].0 ^= m2;
                w[c + 2].1 ^= m2;
                w[c + 3].0 ^= m3;
                w[c + 3].1 ^= m3;
                c += 4;
            }

            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                w[c].0 ^= m0;
                w[c].1 ^= m0;
                c += 1;
            }

            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;
            let new_t = (*thresholds as i32 + delta).clamp(-max_thresh, max_thresh);
            *thresholds = new_t;
        }
    }

    // Mutate attention thresholds
    {
        let thresh_prob_mask = (1u64 << and_passes) - 1;
        let thresholds = &mut layer.attn_thresh;
        for _ in 0..1 {
            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;
            let new_t = (*thresholds as i32 + delta).clamp(-max_thresh, max_thresh);
            *thresholds = new_t;
        }
    }
}

/// Mutate a `TrinarizedScratchpadLayer` for evolutionary optimization.
///
/// Applies pseudo-random bit-flip mutations to the layer's write gate
/// weights, memory content, gate thresholds, and read thresholds based on
/// a `prng` seed and `mutation_rate` parameter.
///
/// ### Parameters
///
/// - `layer`: Mutable reference to the scratchpad layer to mutate
/// - `prng`: Pseudo-random number generator seed for mutation
/// - `mutation_rate`: Controls mutation probability
///
/// ### Behavior
///
/// Mutations are applied to:
///
/// 1. **Write gate weights** (`w_gate_pos`, `w_gate_neg`): Each bit in both
///    weight bitfields has a probability of flipping based on the mutation
///    rate.
///
/// 2. **Memory content** (`mem_pos`, `mem_neg`): Each bit in both memory
///    bitfields has a probability of flipping based on the mutation rate.
///
/// 3. **Gate thresholds** (`gate_thresh`): Modified with a small random
///    adjustment (positive or negative) based on the mutation rate.
///
/// 4. **Read thresholds** (`read_thresh`): Modified with a small random
///    adjustment (positive or negative) based on the mutation rate.
///
/// ### Mutation Mechanism
///
/// The mutation rate is converted into an `and_passes` value that controls
/// how many AND operations are performed on the random bits before flipping.
/// Higher mutation rates create more sparse, bitwise mutation patterns.
///
/// For weight bits, the mutation is a simple XOR with a randomly generated
/// mask. For thresholds, the mutation adds a small random adjustment (positive
/// or negative) clamped to a valid range determined by `OUT_CHUNKS * 64`.
///
/// ### Return
///
/// This function does not return a value.
#[inline(always)]
pub fn mutate_trinarized_scratchpad<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
>(
    layer: &mut TrinarizedScratchpadLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    prng: u64,
    mutation_rate: u64,
) {
    if mutation_rate == 0 {
        return;
    }

    let and_passes = (mutation_rate.leading_zeros() + 2).min(10);
    let max_thresh = (OUT_CHUNKS * 64) as i32;

    let mut seed = prng | 1;
    let mut s0 = splitmix64(&mut seed) | 1;
    let mut s1 = splitmix64(&mut seed) | 1;
    let mut s2 = splitmix64(&mut seed) | 1;
    let mut s3 = splitmix64(&mut seed) | 1;

    let thresh_prob_mask = (1u64 << and_passes) - 1;

    // Mutate w_gate_pos and w_gate_neg weights
    for s in 0..OUT_NEURONS {
        let w_pos = &mut layer.w_gate_pos[s];
        let _w_neg = &mut layer.w_gate_neg[s];
        let mut c = 0;

        while c + 4 <= OUT_CHUNKS {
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

            w_pos[c] ^= m0;
            w_pos[c + 1] ^= m1;
            w_pos[c + 2] ^= m2;
            w_pos[c + 3] ^= m3;
            c += 4;
        }

        while c < OUT_CHUNKS {
            let mut m0 = !0u64;
            for _ in 0..and_passes {
                s0 = xorshift64(s0);
                m0 &= s0;
            }
            w_pos[c] ^= m0;
            c += 1;
        }

        // Mutate gate threshold for this neuron
        s0 = xorshift64(s0);
        let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
        let dir = (((s0 >> 63) as i32) << 1) - 1;
        let delta = dir * do_mut;
        let new_t = (layer.gate_thresh[s] as i32 + delta).clamp(-max_thresh, max_thresh);
        layer.gate_thresh[s] = new_t;
    }

    // Mutate mem_pos
    for s in 0..OUT_NEURONS {
        let mem = &mut layer.mem_pos[s];
        let mut c = 0;

        while c + 4 <= OUT_CHUNKS {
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

            mem[c] ^= m0;
            mem[c + 1] ^= m1;
            mem[c + 2] ^= m2;
            mem[c + 3] ^= m3;
            c += 4;
        }

        while c < OUT_CHUNKS {
            let mut m0 = !0u64;
            for _ in 0..and_passes {
                s0 = xorshift64(s0);
                m0 &= s0;
            }
            mem[c] ^= m0;
            c += 1;
        }
    }

    // Mutate mem_neg
    for s in 0..OUT_NEURONS {
        let mem = &mut layer.mem_neg[s];
        let mut c = 0;

        while c + 4 <= OUT_CHUNKS {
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

            mem[c] ^= m0;
            mem[c + 1] ^= m1;
            mem[c + 2] ^= m2;
            mem[c + 3] ^= m3;
            c += 4;
        }

        while c < OUT_CHUNKS {
            let mut m0 = !0u64;
            for _ in 0..and_passes {
                s0 = xorshift64(s0);
                m0 &= s0;
            }
            mem[c] ^= m0;
            c += 1;
        }
    }

    // Mutate read thresholds
    {
        let thresh_prob_mask = (1u64 << and_passes) - 1;
        for s in 0..OUT_NEURONS {
            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;
            let new_t = (layer.read_thresh[s] as i32 + delta).clamp(-max_thresh, max_thresh);
            layer.read_thresh[s] = new_t;
        }
    }
}
