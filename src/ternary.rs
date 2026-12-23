// TODO! helpers maybe even in another module
// that theormically iecode demcal up to 64 into u64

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
///
/// S.S.A.H. stands for (Scratchpad, Spiking, Attention, Hebbian)
#[repr(C, align(64))]
pub struct TrinarizedSSAHLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub weights: [[(u64, u64); IN_CHUNKS]; OUT_NEURONS], // [i][j].0=pos, [i][j].1=neg
    pub thresholds: [i32; OUT_NEURONS],
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    TrinarizedSSAHLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn forward(&mut self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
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
