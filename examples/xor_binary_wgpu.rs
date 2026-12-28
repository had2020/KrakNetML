// Run Example with: cargo run --release --features wgpu --example xor_binary_wgpu

use krak_net_ml::binary_ml::BinarizedLayer;
use krak_net_ml::binary_ml_wgpu_acceleration::WgpuSearchEngine;
use krak_net_ml::fs_net_helpers::*;
use krak_net_ml::prng_helpers::*;

const SAMPLE_COUNT: usize = 4;
const MAX_OUT_CHUNKS: usize = 4; // l0 outputs 4 chunks (256 bits)
const BATCH_SIZE: usize = 65_536; // mutated candidates tested per generation
const MAX_GENERATIONS: usize = 10_000;
const LOG_INTERVAL: usize = 10;
const MUTATION_RATE: u64 = 1;

#[repr(C, align(64))]
struct NueralNet {
    // in: [2 chunks 128 bits] -> out: [4 chunks 256 neurons]
    l0: BinarizedLayer<2, 256, 4>,
    // in: [4 chunks 256 bits] -> out: [2 chunks 128 neurons]
    l1: BinarizedLayer<4, 128, 2>,
    // in: [2 chunks 128 bits] -> out: [1 chunk   64 neurons]
    l2: BinarizedLayer<2, 64, 1>,
}

impl NueralNet {
    fn new(mut seed: u64) -> Self {
        Self {
            l0: BinarizedLayer::new(&mut seed),
            l1: BinarizedLayer::new(&mut seed),
            l2: BinarizedLayer::new(&mut seed),
        }
    }

    fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        save_to_file(path, self)
    }

    #[inline(always)]
    fn full_forward(&self, inputs: [u64; 2]) -> u64 {
        let mut hidden0: [u64; 4] = [0; 4];
        let mut hidden1: [u64; 2] = [0; 2];
        let mut output: [u64; 1] = [0; 1];
        self.l0.forward(&inputs, &mut hidden0);
        self.l1.forward(&hidden0, &mut hidden1);
        self.l2.forward(&hidden1, &mut output);
        output[0]
    }

    #[allow(dead_code)]
    #[inline(always)]
    fn full_mutate(&mut self, prng: u64, mutation_rate: u64) {
        self.l0.mutate(prng, mutation_rate);
        self.l1.mutate(prng, mutation_rate);
        self.l2.mutate(prng, mutation_rate);
    }
}

/// Matches the deterministic seed derivation inside the WGSL kernel.
#[inline(always)]
fn candidate_seed(base_seed: u64, net_idx: usize) -> u64 {
    let mut s = base_seed.wrapping_add(net_idx as u64);
    splitmix64(&mut s)
}

#[inline(always)]
fn read_chunk(soa: &[u32], num_nets: usize, net_idx: usize, out_c: usize) -> u64 {
    let base_w = out_c * 2;
    let lo = soa[base_w * num_nets + net_idx] as u64;
    let hi = soa[(base_w + 1) * num_nets + net_idx] as u64;
    lo | (hi << 32)
}

#[inline(always)]
fn pick_min(errs: &[u32]) -> (usize, u32) {
    let mut best_idx = 0usize;
    let mut best_err = u32::MAX;
    for (i, &e) in errs.iter().enumerate() {
        if e < best_err {
            best_err = e;
            best_idx = i;
        }
    }
    (best_idx, best_err)
}

fn eval_full_err(
    net: &NueralNet,
    in0: &[[u64; 2]; SAMPLE_COUNT],
    targets: &[u64; SAMPLE_COUNT],
) -> u32 {
    let mut err = 0u32;
    for s in 0..SAMPLE_COUNT {
        err += (net.full_forward(in0[s]) ^ targets[s]).count_ones();
    }
    err
}

fn main() {
    let mut prng = xorshift64(get_cycle_count());
    let mut net = NueralNet::new(xorshift64(prng));

    // .0 arg0, .1 arg1, .2 expected
    let xor_dataset: [(u64, u64, u64); SAMPLE_COUNT] = [
        (0b1110, 0b1111, 0b0001),
        (0b1010, 0b0101, 0b1111),
        (0b1100, 0b1010, 0b0110),
        (0b1001, 0b1001, 0b0000),
    ];

    let mut in0 = [[0u64; 2]; SAMPLE_COUNT];
    let mut targets = [0u64; SAMPLE_COUNT];
    for (s, &(a, b, target)) in xor_dataset.iter().enumerate() {
        in0[s] = [a, b];
        targets[s] = target;
    }

    // One persistent pipeline + VRAM arena per layer shape.
    let eng_l0 = WgpuSearchEngine::<2, 256, 4>::new(BATCH_SIZE);
    let eng_l1 = WgpuSearchEngine::<4, 128, 2>::new(BATCH_SIZE);
    let eng_l2 = WgpuSearchEngine::<2, 64, 1>::new(BATCH_SIZE);

    let batch_size = BATCH_SIZE
        .min(eng_l0.max_nets())
        .min(eng_l1.max_nets())
        .min(eng_l2.max_nets());

    // Pre-allocated host SoA buffers (sized for the widest output: l0 = 4 chunks = 8 u32 planes).
    let mut soa_arena: [Vec<u32>; SAMPLE_COUNT] =
        std::array::from_fn(|_| vec![0u32; batch_size * MAX_OUT_CHUNKS * 2]);
    let mut errs = vec![0u32; batch_size];

    // Cached forward activations for the current champion across all 4 samples.
    let mut h0 = [[0u64; 4]; SAMPLE_COUNT];
    let mut h1 = [[0u64; 2]; SAMPLE_COUNT];
    for s in 0..SAMPLE_COUNT {
        net.l0.forward(&in0[s], &mut h0[s]);
        net.l1.forward(&h0[s], &mut h1[s]);
    }

    let mut best_err = eval_full_err(&net, &in0, &targets);
    let mut last_gen: usize = 0;

    println!("Initial err: {best_err} | batch_size: {batch_size} candidates/gen");

    for generation in 0..MAX_GENERATIONS {
        last_gen = generation;
        if best_err == 0 {
            println!("Solved at generation {generation}");
            let _ = net.save("xor_champion.bin");
            break;
        }

        prng = xorshift64(prng);
        let base_seed = prng;
        errs.fill(0);

        let layer_name = match generation % 3 {
            0 => {
                // Mutate l0 on GPU; push mutated hidden0 through frozen l1 -> l2 on CPU.
                for s in 0..SAMPLE_COUNT {
                    eng_l0.run_search_into(
                        &net.l0,
                        &in0[s],
                        base_seed,
                        MUTATION_RATE,
                        batch_size,
                        &mut soa_arena[s],
                    );
                }
                for s in 0..SAMPLE_COUNT {
                    let soa = &soa_arena[s];
                    let target = targets[s];
                    let mut h1_tmp = [0u64; 2];
                    let mut out_tmp = [0u64; 1];
                    for i in 0..batch_size {
                        let h0_cand = [
                            read_chunk(soa, batch_size, i, 0),
                            read_chunk(soa, batch_size, i, 1),
                            read_chunk(soa, batch_size, i, 2),
                            read_chunk(soa, batch_size, i, 3),
                        ];
                        net.l1.forward(&h0_cand, &mut h1_tmp);
                        net.l2.forward(&h1_tmp, &mut out_tmp);
                        errs[i] += (out_tmp[0] ^ target).count_ones();
                    }
                }
                "l0"
            }
            1 => {
                // Mutate l1 on GPU; push mutated hidden1 through frozen l2 on CPU.
                for s in 0..SAMPLE_COUNT {
                    eng_l1.run_search_into(
                        &net.l1,
                        &h0[s],
                        base_seed,
                        MUTATION_RATE,
                        batch_size,
                        &mut soa_arena[s],
                    );
                }
                for s in 0..SAMPLE_COUNT {
                    let soa = &soa_arena[s];
                    let target = targets[s];
                    let mut out_tmp = [0u64; 1];
                    for i in 0..batch_size {
                        let h1_cand = [
                            read_chunk(soa, batch_size, i, 0),
                            read_chunk(soa, batch_size, i, 1),
                        ];
                        net.l2.forward(&h1_cand, &mut out_tmp);
                        errs[i] += (out_tmp[0] ^ target).count_ones();
                    }
                }
                "l1"
            }
            _ => {
                // Mutate l2 on GPU; output is final layer so score directly from SoA planes.
                for s in 0..SAMPLE_COUNT {
                    eng_l2.run_search_into(
                        &net.l2,
                        &h1[s],
                        base_seed,
                        MUTATION_RATE,
                        batch_size,
                        &mut soa_arena[s],
                    );
                }
                for s in 0..SAMPLE_COUNT {
                    let lo = &soa_arena[s][0..batch_size];
                    let hi = &soa_arena[s][batch_size..batch_size * 2];
                    let target = targets[s];
                    for i in 0..batch_size {
                        let out = (lo[i] as u64) | ((hi[i] as u64) << 32);
                        errs[i] += (out ^ target).count_ones();
                    }
                }
                "l2"
            }
        };

        let (cand_best_idx, cand_best_err) = pick_min(&errs);

        // Accept ties to drift across neutral plateaus without allowing error regressions.
        if cand_best_err <= best_err {
            let win_seed = candidate_seed(base_seed, cand_best_idx);
            match generation % 3 {
                0 => {
                    net.l0.mutate(win_seed, MUTATION_RATE);
                    for s in 0..SAMPLE_COUNT {
                        net.l0.forward(&in0[s], &mut h0[s]);
                        net.l1.forward(&h0[s], &mut h1[s]);
                    }
                }
                1 => {
                    net.l1.mutate(win_seed, MUTATION_RATE);
                    for s in 0..SAMPLE_COUNT {
                        net.l1.forward(&h0[s], &mut h1[s]);
                    }
                }
                _ => {
                    net.l2.mutate(win_seed, MUTATION_RATE);
                }
            }
            best_err = cand_best_err;

            // In debug builds, immediately catch any PRNG constant mismatch vs. WGSL.
            debug_assert_eq!(
                eval_full_err(&net, &in0, &targets),
                best_err,
                "GPU/CPU mismatch! Verify splitmix64/xorshift64 constants in binary_ml_wgpu_acceleration.rs"
            );
        }

        if generation % LOG_INTERVAL == 0 || best_err == 0 {
            let total_evals = (generation + 1) * batch_size;
            println!(
                "[generation {:>5} | {:>10} evals] layer={} cand_err={:<3} best_err={:<3} (idx {})",
                generation, total_evals, layer_name, cand_best_err, best_err, cand_best_idx
            );
        }

        if best_err == 0 {
            println!("Solved at generation {generation} (layer {layer_name}, idx {cand_best_idx})");
            let _ = net.save("xor_champion.bin");
            break;
        }
    }

    println!("\nTraining Complete (stopped at generation {last_gen})");
    println!("Total bit error: {best_err}");
    println!("Final dataset evaluation:");

    for &(a, b, target) in &xor_dataset {
        let out = net.full_forward([a, b]);
        let err = (out ^ target).count_ones();
        println!(
            "  {:04b} ^ {:04b} -> out: {:04b} | expected: {:04b} | err: {}",
            a, b, out, target, err
        );
    }
}
