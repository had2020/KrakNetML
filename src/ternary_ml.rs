// TODO! helpers maybe even in another module
// that theormically incode demcal up to 64 into u64, and also somehow trinary

/// Attention and Scrachpads are added by user!
#[repr(C, align(64))]
pub struct TrinarizedLeakySpikingLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS], // [i][j].0=pos, [i][j].1=neg
    pub thresholds: [i32; OUT_NEURONS],
    leak: [[i16; IN_CHUNKS]; OUT_NEURONS], // non-mutatable for evolution!
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedLeakySpikingLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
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

///Trinary Weight Encoding (2 Bits per Weight)
///for any single synapse at bit position i:
///w_pos, bitw_neg bit, Effective Weight
///Meaning
///0 0 0 Disconnected / ignored (sparse)
///1 0 +1 Excitatory connection
///0 1 -1 Inhibitory connection
///1 1 Invalid (Or treat as 0 if bc pos - neg, since 1 - 1 = 0)
///
/// OUT_NEURONS is just 64 times your OUT_CHUNKS
/// bc generics can't have compile time operations.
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

#[repr(C, align(64))]
pub struct TrinarizedAttentionLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub q_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],
    pub k_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],
    pub v_weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS],
    proj_thresh: i32, // non-mutatable for evolution!
    attn_thresh: i32, // non-mutatable for evolution!
}

#[inline(always)]
fn dot_chunks<const N: usize>(a: &[(u64, u64); N], b: &[(u64, u64); N]) -> i32 {
    let mut same = 0i32;
    let mut diff = 0i32;
    for i in 0..N {
        let (ap, an) = a[i];
        let (bp, bn) = b[i];
        same += (ap & bp).count_ones() as i32;
        same += (an & bn).count_ones() as i32;
        diff += (ap & bn).count_ones() as i32;
        diff += (an & bp).count_ones() as i32;
    }
    same - diff
}

/// projects single token vector x into OUT_CHUNKS packed ternary bitfields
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

#[repr(C, align(64))]
pub struct TrinarizedScratchpadLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub mem_pos: [[u64; OUT_CHUNKS]; OUT_NEURONS],
    pub mem_neg: [[u64; OUT_CHUNKS]; OUT_NEURONS],

    pub w_gate_pos: [[u64; OUT_CHUNKS]; OUT_NEURONS],
    pub w_gate_neg: [[u64; OUT_CHUNKS]; OUT_NEURONS],
    pub gate_thresh: [i32; OUT_NEURONS],
    pub read_thresh: [i32; OUT_NEURONS],
}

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

#[inline(always)]
fn ge_mask(val: i32, threshold: i32) -> u64 {
    (val >= threshold) as u64
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedScratchpadLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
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

    /// reset the memory slots to zero when new sequences required
    pub fn reset(&mut self) {
        for s in 0..OUT_NEURONS {
            for c in 0..OUT_CHUNKS {
                self.mem_pos[s][c] = 0;
                self.mem_neg[s][c] = 0;
            }
        }
    }
}
