use crate::prng_helpers::*;

/// Binary forward layer with aligned weights and thresholds.
///
/// Stores binary weights where each row represents a neuron's connections to
/// `IN_CHUNKS` input chunks (64-bit words). Each neuron has a corresponding
/// threshold stored in `thresholds`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BinarizedLayer<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
{
    /// Each `weights[n][c]` is a bitmask representing neuron `n`'s connections to input chunk `c`.
    pub weights: [[u64; IN_CHUNKS]; OUT_NEURONS],
    /// A neuron fires when the XNOR-popcount of its input matches its threshold.
    pub thresholds: [u32; OUT_NEURONS],
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Creates a new binary layer with random initial weights.
    /// `seed`: mutable reference to a `u64` PRNG seed for weight initialization.
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut weights = [[0u64; IN_CHUNKS]; OUT_NEURONS];
        for i in 0..weights.len() {
            for j in 0..weights[i].len() {
                weights[i][j] = splitmix64(seed);
            }
        }

        let init_thresh_int = (IN_CHUNKS * 32) as u32;

        Self {
            weights,
            thresholds: [init_thresh_int; OUT_NEURONS],
        }
    }

    /// Computes the XNOR-popcount between input patterns and weight vectors for each neuron.
    /// A neuron fires (outputs `1`) when the XNOR-popcount meets or exceeds its threshold.
    ///
    /// `inputs`: input chunk array of size `[IN_CHUNKS]`.
    /// `outputs`: mutable output chunk array of size `[OUT_CHUNKS]`.
    #[inline(always)]
    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out_c in 0..OUT_CHUNKS {
            let mut packed_out = 0u64;
            let base_n = out_c * 64;

            for bit in 0..64 {
                let n = base_n + bit;
                let w = &self.weights[n];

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
                let fired = (popcnt >= self.thresholds[n]) as u64;
                packed_out |= fired << bit;
            }
            outputs[out_c] = packed_out;
        }
    }

    /// Mutates layer weights and thresholds using evolutionary mutation.
    /// Uses `xorshift64` PRNG to generate mutation masks that are XORed with weights,
    ///`mutation_rate`: controls the mutation probability via `leading_zeros`.
    /// Larger values result in fewer mutations.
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

            let new_t = (self.thresholds[n] as i32 + delta).clamp(0, max_thresh);
            self.thresholds[n] = new_t as u32;
        }
    }
}
