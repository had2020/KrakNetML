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

/// `TrinarizedLeakySpikingLayer` implements a leaky spiking neuron layer with
/// membrane potential decay. This layer maintains internal state (`leak`) that
/// persists across forward passes and decays by 25% each step (right shift by 2).
#[repr(C, align(64))]
pub struct TrinarizedLeakySpikingLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Ternary-weighted connections.
    pub weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Firing thresholds for each of the 64 neurons.
    pub thresholds: [i32; OUT_NEURONS],

    /// Internal membrane potential state for each input channel.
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
#[repr(C, align(64))]
pub struct TrinarizedAttentionLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Query projection weights.
    pub q_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Key projection weights.
    pub k_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Value projection weights.
    pub v_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],

    /// Projection threshold for Q/K/V ternary encoding.
    proj_thresh: i32,

    /// Attention threshold for computing Q·K dot products.
    attn_thresh: i32,
}

/// Computes the signed dot product between two vectors of ternary weights,
/// where each vector is represented as a pair of bitfields `(pos, neg)`.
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
#[repr(C, align(64))]
pub struct TrinarizedScratchpadLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Memory slot positive bitfields (ternary content).
    pub mem_pos: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Memory slot negative bitfields (ternary content).
    pub mem_neg: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Write gate positive bitfields.
    pub w_gate_pos: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Write gate negative bitfields.
    pub w_gate_neg: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    /// Gate thresholds controlling write activation.
    pub gate_thresh: [i32; OUT_NEURONS],

    /// Thresholds controlling read activation.
    pub read_thresh: [i32; OUT_NEURONS],
}

/// Compute dot product between input and slot bitfields.
///
/// Computes the signed dot product between an input vector and a
/// memory slot, used for determining read/write activation.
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

/// Mutate a `TrinarizedAttentionLayer` for evolutionary optimization.
///
/// Applies pseudo-random bit-flip mutations to the layer's Q/K/V weights,
/// projection thresholds, and attention thresholds based on a `prng` seed
/// and `mutation_rate` parameter.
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
