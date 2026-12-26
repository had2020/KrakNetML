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

#[inline(always)]
fn mutate_ternary_chunk(p: u64, n: u64, m: u64, d: u64) -> (u64, u64) {
    let z = !(p | n);

    let mut_p = (z & !d) | (n & d);
    let mut_n = (p & !d) | (z & d);

    let new_p = (p & !m) | (mut_p & m);
    let new_n = (n & !m) | (mut_n & m);

    (new_p, new_n)
}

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
    /// Creates a new leaky spiking layer with random initial weights.
    ///
    /// Uses a PRNG seed to initialize ternary weights (positive/negative bitmasks) for
    /// each neuron's connections and sets thresholds to a reasonable initial value.
    #[inline(always)]
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut result = Self {
            weights: [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS],
            thresholds: [0; OUT_NEURONS],
            leak: [[0i16; IN_CHUNKS]; OUT_NEURONS],
        };

        let mut s0 = splitmix64(seed) | 1;
        let mut s1 = splitmix64(seed) | 1;
        let mut s2 = splitmix64(seed) | 1;
        let mut s3 = splitmix64(seed) | 1;

        for n in 0..OUT_NEURONS {
            let weights = &mut result.weights[n];
            let threshold = &mut result.thresholds[n];

            for c in 0..IN_CHUNKS {
                s0 = xorshift64(s0);
                s1 = xorshift64(s1);
                s2 = xorshift64(s2);
                s3 = xorshift64(s3);

                weights[c] = (s0, s1);
            }

            let init_threshold = (IN_CHUNKS * 32) as i32;
            *threshold = init_threshold;
        }

        result
    }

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

    /// Mutates layer weights and thresholds using evolutionary mutation.
    ///
    /// Uses PRNG-generated XOR masks applied to both positive and negative
    /// components of each ternary weight tuple, plus signed threshold perturbation.
    #[inline(always)]
    pub fn mutate(&mut self, prng: u64, mutation_rate: u64) {
        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let thresh_prob_mask = (1u64 << and_passes) - 1;

        for n in 0..OUT_NEURONS {
            let w = &mut self.weights[n];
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

                // Advance PRNG once more for uncorrelated direction bits
                s0 = xorshift64(s0);
                s1 = xorshift64(s1);
                s2 = xorshift64(s2);
                s3 = xorshift64(s3);

                w[c] = mutate_ternary_chunk(w[c].0, w[c].1, m0, s0);
                w[c + 1] = mutate_ternary_chunk(w[c + 1].0, w[c + 1].1, m1, s1);
                w[c + 2] = mutate_ternary_chunk(w[c + 2].0, w[c + 2].1, m2, s2);
                w[c + 3] = mutate_ternary_chunk(w[c + 3].0, w[c + 3].1, m3, s3);

                c += 4;
            }

            // Remainder chunks
            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                s0 = xorshift64(s0);
                w[c] = mutate_ternary_chunk(w[c].0, w[c].1, m0, s0);
                c += 1;
            }

            // Branchless threshold mutation (avoiding 3-cycle `imul`)
            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let mask = -do_mut; // 0x0000_0000 or 0xFFFF_FFFF
            let dir = (((s0 >> 63) as i32) << 1) - 1; // -1 or +1
            let delta = dir & mask;

            self.thresholds[n] = self.thresholds[n].saturating_add(delta);
        }
    }
}

/// `TrinarizedSpikingLayer`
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
    /// Creates a new trinarized spiking layer with random initial weights.
    ///
    /// Uses a PRNG seed to initialize ternary weights (positive/negative bitmasks) for
    /// each neuron's connections and sets thresholds to a reasonable initial value.
    #[inline(always)]
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut result = Self {
            weights: [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS],
            thresholds: [0; OUT_NEURONS],
        };

        let mut s0 = splitmix64(seed) | 1;
        let mut s1 = splitmix64(seed) | 1;
        let mut s2 = splitmix64(seed) | 1;
        let mut s3 = splitmix64(seed) | 1;

        for n in 0..OUT_NEURONS {
            let weights = &mut result.weights[n];
            let threshold = &mut result.thresholds[n];

            for c in 0..IN_CHUNKS {
                s0 = xorshift64(s0);
                s1 = xorshift64(s1);
                s2 = xorshift64(s2);
                s3 = xorshift64(s3);

                weights[c] = (s0, s1);
            }

            let init_threshold = (IN_CHUNKS * 32) as i32;
            *threshold = init_threshold;
        }

        result
    }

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

    /// Mutates layer weights and thresholds using evolutionary mutation.
    ///
    /// Uses PRNG-generated XOR masks applied to both positive and negative
    /// components of each ternary weight tuple, plus signed threshold perturbation.
    #[inline(always)]
    pub fn mutate(&mut self, prng: u64, mutation_rate: u64) {
        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let thresh_prob_mask = (1u64 << and_passes) - 1;

        for n in 0..OUT_NEURONS {
            let w = &mut self.weights[n];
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

                s0 = xorshift64(s0);
                s1 = xorshift64(s1);
                s2 = xorshift64(s2);
                s3 = xorshift64(s3);

                w[c] = mutate_ternary_chunk(w[c].0, w[c].1, m0, s0);
                w[c + 1] = mutate_ternary_chunk(w[c + 1].0, w[c + 1].1, m1, s1);
                w[c + 2] = mutate_ternary_chunk(w[c + 2].0, w[c + 2].1, m2, s2);
                w[c + 3] = mutate_ternary_chunk(w[c + 3].0, w[c + 3].1, m3, s3);

                c += 4;
            }

            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                s0 = xorshift64(s0);
                w[c] = mutate_ternary_chunk(w[c].0, w[c].1, m0, s0);
                c += 1;
            }

            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let mask = -do_mut;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir & mask;

            self.thresholds[n] = self.thresholds[n].saturating_add(delta);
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

/// Computes the dot product between ternary weights `(pos, neg)` and a
/// binary input bitfield `x` (where bit 1 = +1, bit 0 = 0).
#[inline(always)]
fn dot_ternary_u64<const N: usize>(w: &[(u64, u64); N], x: &[u64; N]) -> i32 {
    let mut pos = 0u32;
    let mut neg = 0u32;

    for c in 0..N {
        let xc = x[c];
        pos += (w[c].0 & xc).count_ones();
        neg += (w[c].1 & xc).count_ones();
    }

    (pos as i32) - (neg as i32)
}

/// Ternary-ternary dot product for internal Q · K attention scores.
#[inline(always)]
fn dot_chunks<const N: usize>(a: &[(u64, u64); N], b: &[(u64, u64); N]) -> i32 {
    let mut same = 0u32;
    let mut diff = 0u32;
    for c in 0..N {
        same += (a[c].0 & b[c].0).count_ones();
        same += (a[c].1 & b[c].1).count_ones();
        diff += (a[c].0 & b[c].1).count_ones();
        diff += (a[c].1 & b[c].0).count_ones();
    }
    (same as i32) - (diff as i32)
}

/// Projects a single binary token `[u64; IN_CHUNKS]` into ternary bitfields.
#[inline(always)]
fn project_token_u64<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>(
    weights: &[[(u64, u64); IN_CHUNKS]; OUT_NEURONS],
    x: &[u64; IN_CHUNKS],
    thresh: i32,
    out: &mut [(u64, u64); OUT_CHUNKS],
) {
    for chunk in out.iter_mut() {
        *chunk = (0, 0);
    }

    for n in 0..OUT_NEURONS {
        let score = dot_ternary_u64(&weights[n], x);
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
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut q_weights = [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS];
        let mut k_weights = [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS];
        let mut v_weights = [[(0u64, 0u64); IN_CHUNKS]; OUT_NEURONS];

        let mut s0 = splitmix64(seed) | 1;
        let mut s1 = splitmix64(seed) | 1;
        let mut s2 = splitmix64(seed) | 1;
        let mut s3 = splitmix64(seed) | 1;

        for n in 0..OUT_NEURONS {
            let q = &mut q_weights[n];
            let k = &mut k_weights[n];
            let v = &mut v_weights[n];

            for c in 0..IN_CHUNKS {
                let v0 = xorshift64(s0);
                let v1 = xorshift64(s1);
                s0 = xorshift64(s0);
                s1 = xorshift64(s1);
                s2 = xorshift64(s2);
                s3 = xorshift64(s3);
                q[c] = (s0, s1);
                k[c] = (s2, s3);
                v[c] = (v0, v1);
            }
        }

        let init_thresh = (IN_CHUNKS * 32) as i32;

        Self {
            q_weights,
            k_weights,
            v_weights,
            proj_thresh: init_thresh,
            attn_thresh: init_thresh,
        }
    }

    /// Perform a forward pass through the attention layer.
    ///
    /// Processes a sequence of tokens, projecting each into ternary Q/K/V
    /// representations, computing attention scores, and accumulating weighted
    /// values based on attention masks.
    pub fn forward_seq_len<const SEQ_LEN: usize>(
        &self,
        seq: &[[u64; IN_CHUNKS]; SEQ_LEN],
        out: &mut [[u64; OUT_CHUNKS]; SEQ_LEN],
    ) {
        let mut q = [[(0u64, 0u64); OUT_CHUNKS]; SEQ_LEN];
        let mut k = [[(0u64, 0u64); OUT_CHUNKS]; SEQ_LEN];
        let mut v = [[(0u64, 0u64); OUT_CHUNKS]; SEQ_LEN];

        for t in 0..SEQ_LEN {
            project_token_u64(&self.q_weights, &seq[t], self.proj_thresh, &mut q[t]);
            project_token_u64(&self.k_weights, &seq[t], self.proj_thresh, &mut k[t]);
            project_token_u64(&self.v_weights, &seq[t], self.proj_thresh, &mut v[t]);
        }

        for i in 0..SEQ_LEN {
            let mut acc = [0i32; OUT_NEURONS];

            for j in 0..SEQ_LEN {
                let score = dot_chunks(&q[i], &k[j]);

                if score >= self.attn_thresh {
                    for c in 0..OUT_CHUNKS {
                        let vp_word = v[j][c].0;
                        let vn_word = v[j][c].1;
                        let base = c << 6;
                        for b in 0..64 {
                            let vp = ((vp_word >> b) & 1) as i32;
                            let vn = ((vn_word >> b) & 1) as i32;
                            acc[base + b] += vp - vn;
                        }
                    }
                }
            }

            for c in 0..OUT_CHUNKS {
                let mut word = 0u64;
                let base = c << 6;
                for b in 0..64 {
                    word |= ((acc[base + b] > 0) as u64) << b;
                }
                out[i][c] = word;
            }
        }
    }

    /// Perform a single-token attention forward pass against a context sequence.
    ///
    /// - `inputs`: current query token (`&[u64; IN_CHUNKS]`).
    /// - `seq`: context tokens to attend over (`&[[u64; IN_CHUNKS]]`).
    /// - `outputs`: packed binary output (`&mut [u64; OUT_CHUNKS]`).
    pub fn forward(
        &self,
        inputs: &[u64; IN_CHUNKS],
        seq: &[[u64; IN_CHUNKS]],
        outputs: &mut [u64; OUT_CHUNKS],
    ) {
        let mut q = [(0u64, 0u64); OUT_CHUNKS];
        let mut k = [(0u64, 0u64); OUT_CHUNKS];
        let mut v = [(0u64, 0u64); OUT_CHUNKS];

        project_token_u64(&self.q_weights, inputs, self.proj_thresh, &mut q);

        let mut acc = [0i32; OUT_NEURONS];

        for tok in seq {
            project_token_u64(&self.k_weights, tok, self.proj_thresh, &mut k);

            let score = dot_chunks(&q, &k);

            if score >= self.attn_thresh {
                project_token_u64(&self.v_weights, tok, self.proj_thresh, &mut v);

                for c in 0..OUT_CHUNKS {
                    let vp_word = v[c].0;
                    let vn_word = v[c].1;
                    let base = c << 6;
                    for b in 0..64 {
                        let vp = ((vp_word >> b) & 1) as i32;
                        let vn = ((vn_word >> b) & 1) as i32;
                        acc[base + b] += vp - vn;
                    }
                }
            }
        }

        for c in 0..OUT_CHUNKS {
            let mut word = 0u64;
            let base = c << 6;
            for b in 0..64 {
                word |= ((acc[base + b] > 0) as u64) << b;
            }
            outputs[c] = word;
        }
    }

    #[inline(always)]
    pub fn mutate(&mut self, prng: u64, mutation_rate: u64) {
        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let thresh_prob_mask = (1u64 << and_passes) - 1;

        for matrix in [
            &mut self.q_weights,
            &mut self.k_weights,
            &mut self.v_weights,
        ] {
            for n in 0..OUT_NEURONS {
                let w = &mut matrix[n];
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

                    s0 = xorshift64(s0);
                    s1 = xorshift64(s1);
                    s2 = xorshift64(s2);
                    s3 = xorshift64(s3);

                    w[c] = mutate_ternary_chunk(w[c].0, w[c].1, m0, s0);
                    w[c + 1] = mutate_ternary_chunk(w[c + 1].0, w[c + 1].1, m1, s1);
                    w[c + 2] = mutate_ternary_chunk(w[c + 2].0, w[c + 2].1, m2, s2);
                    w[c + 3] = mutate_ternary_chunk(w[c + 3].0, w[c + 3].1, m3, s3);

                    c += 4;
                }

                while c < IN_CHUNKS {
                    let mut m0 = !0u64;
                    for _ in 0..and_passes {
                        s0 = xorshift64(s0);
                        m0 &= s0;
                    }
                    s0 = xorshift64(s0);
                    w[c] = mutate_ternary_chunk(w[c].0, w[c].1, m0, s0);
                    c += 1;
                }
            }
        }

        s0 = xorshift64(s0);
        s1 = xorshift64(s1);

        let do_proj = ((s0 & thresh_prob_mask) == 0) as i32;
        let dir_proj = (((s0 >> 63) as i32) << 1) - 1;
        self.proj_thresh = self.proj_thresh.saturating_add(dir_proj & -do_proj);

        let do_attn = ((s1 & thresh_prob_mask) == 0) as i32;
        let dir_attn = (((s1 >> 63) as i32) << 1) - 1;
        self.attn_thresh = self.attn_thresh.saturating_add(dir_attn & -do_attn);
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

/// Computes the signed dot product between a binary input `x` (bit 1 = +1, bit 0 = 0)
/// and a ternary memory/gate slot `(slot_pos, slot_neg)`.
#[inline(always)]
fn slot_dot_u64<const OUT_CHUNKS: usize>(
    x: &[u64; OUT_CHUNKS],
    slot_pos: &[u64; OUT_CHUNKS],
    slot_neg: &[u64; OUT_CHUNKS],
) -> i32 {
    let mut pos = 0u32;
    let mut neg = 0u32;
    for c in 0..OUT_CHUNKS {
        let xc = x[c];
        pos += (slot_pos[c] & xc).count_ones();
        neg += (slot_neg[c] & xc).count_ones();
    }
    (pos as i32) - (neg as i32)
}

/// Returns `!0u64` (all 64 bits set) if `val >= threshold`, otherwise `0u64`.
#[inline(always)]
fn ge_mask(val: i32, threshold: i32) -> u64 {
    ((val >= threshold) as u64).wrapping_neg()
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedScratchpadLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Initialize a new scratchpad layer with random weights and thresholds.
    ///
    /// Sets up random initial weights for memory slots and write gates,
    /// and initializes thresholds to allow small amounts of read/write activation.
    ///
    /// # Arguments
    /// * `seed` - Random seed for the pseudo-random number generator.
    #[inline(always)]
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut s0 = splitmix64(seed) | 1;
        let mut s1 = splitmix64(seed) | 1;
        let mut s2 = splitmix64(seed) | 1;
        let mut s3 = splitmix64(seed) | 1;

        let mut result = Self {
            mem_pos: [[0u64; OUT_CHUNKS]; OUT_NEURONS],
            mem_neg: [[0u64; OUT_CHUNKS]; OUT_NEURONS],
            w_gate_pos: [[0u64; OUT_CHUNKS]; OUT_NEURONS],
            w_gate_neg: [[0u64; OUT_CHUNKS]; OUT_NEURONS],
            gate_thresh: [0; OUT_NEURONS],
            read_thresh: [0; OUT_NEURONS],
        };

        for n in 0..OUT_NEURONS {
            let mem_pos = &mut result.mem_pos[n];
            let mem_neg = &mut result.mem_neg[n];
            let w_gate_pos = &mut result.w_gate_pos[n];
            let w_gate_neg = &mut result.w_gate_neg[n];

            for c in 0..OUT_CHUNKS {
                s0 = xorshift64(s0);
                s1 = xorshift64(s1);
                s2 = xorshift64(s2);
                s3 = xorshift64(s3);
                mem_pos[c] = s0;
                mem_neg[c] = s1;
                w_gate_pos[c] = s2;
                w_gate_neg[c] = s3;
            }

            let init_threshold = (OUT_CHUNKS * 32) as i32;
            result.gate_thresh[n] = init_threshold;
            result.read_thresh[n] = init_threshold;
        }

        result
    }

    /// Perform a forward pass through the scratchpad layer.
    ///
    /// Reads from memory slots based on input similarity, and updates
    /// memory based on write gates activated by the input.
    pub fn forward(
        &mut self,
        x: &[u64; OUT_CHUNKS],
        out_pos: &mut [u64; OUT_CHUNKS],
        out_neg: &mut [u64; OUT_CHUNKS],
    ) {
        let mut acc_pos = [0u64; OUT_CHUNKS];
        let mut acc_neg = [0u64; OUT_CHUNKS];

        for s in 0..OUT_NEURONS {
            let r_score = slot_dot_u64(x, &self.mem_pos[s], &self.mem_neg[s]);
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
            let w_score = slot_dot_u64(x, &self.w_gate_pos[s], &self.w_gate_neg[s]);
            let w_mask = ge_mask(w_score, self.gate_thresh[s]);

            for c in 0..OUT_CHUNKS {
                self.mem_pos[s][c] = (self.mem_pos[s][c] & !w_mask) | (x[c] & w_mask);
                self.mem_neg[s][c] &= !w_mask;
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
        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);
        let max_thresh = (OUT_CHUNKS * 64) as i32;

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let thresh_prob_mask = (1u64 << and_passes) - 1;

        // Sweep (mem_pos, mem_neg) then (w_gate_pos, w_gate_neg)
        for (pos_mat, neg_mat) in [
            (&mut self.mem_pos, &mut self.mem_neg),
            (&mut self.w_gate_pos, &mut self.w_gate_neg),
        ] {
            for s in 0..OUT_NEURONS {
                let p = &mut pos_mat[s];
                let n = &mut neg_mat[s];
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

                    // Uncorrelated direction bits
                    s0 = xorshift64(s0);
                    s1 = xorshift64(s1);
                    s2 = xorshift64(s2);
                    s3 = xorshift64(s3);

                    (p[c], n[c]) = mutate_ternary_chunk(p[c], n[c], m0, s0);
                    (p[c + 1], n[c + 1]) = mutate_ternary_chunk(p[c + 1], n[c + 1], m1, s1);
                    (p[c + 2], n[c + 2]) = mutate_ternary_chunk(p[c + 2], n[c + 2], m2, s2);
                    (p[c + 3], n[c + 3]) = mutate_ternary_chunk(p[c + 3], n[c + 3], m3, s3);

                    c += 4;
                }

                // Remainder chunks
                while c < OUT_CHUNKS {
                    let mut m0 = !0u64;
                    for _ in 0..and_passes {
                        s0 = xorshift64(s0);
                        m0 &= s0;
                    }
                    s0 = xorshift64(s0);
                    (p[c], n[c]) = mutate_ternary_chunk(p[c], n[c], m0, s0);
                    c += 1;
                }
            }
        }

        // Mutate gate_thresh and read_thresh in parallel (2 independent ILP chains)
        for s in 0..OUT_NEURONS {
            s0 = xorshift64(s0);
            s1 = xorshift64(s1);

            let do_gate = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir_gate = (((s0 >> 63) as i32) << 1) - 1;
            self.gate_thresh[s] = self.gate_thresh[s]
                .saturating_add(dir_gate & -do_gate)
                .clamp(-max_thresh, max_thresh);

            let do_read = ((s1 & thresh_prob_mask) == 0) as i32;
            let dir_read = (((s1 >> 63) as i32) << 1) - 1;
            self.read_thresh[s] = self.read_thresh[s]
                .saturating_add(dir_read & -do_read)
                .clamp(-max_thresh, max_thresh);
        }
    }
}
