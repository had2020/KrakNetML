/*
Trinary Encoding (2 Bits per Weight)
for any single synapse at bit position i:

w_pos bitw_neg bit
Effective Weight
Meaning
0 0 0 Disconnected / ignored (sparse)
1 0 +1 Excitatory connection
0 1 -1 Inhibitory connection
1 1 Invalid (Or treat as 0 if bc pos - neg, since 1 - 1 = 0)
*/
#[repr(C, align(64))]
pub struct TrinarizedLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub pos_weights: [[u64; IN_CHUNKS]; OUT_NEURONS],
    pub neg_weights: [[u64; IN_CHUNKS]; OUT_NEURONS],
    pub thresholds: [u64; OUT_NEURONS],
}
