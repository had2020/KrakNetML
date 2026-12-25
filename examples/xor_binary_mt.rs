use krak_net_ml::binary_ste_ml::BinarizedSTELayer;
use krak_net_ml::fs_net_helpers::*;
use krak_net_ml::prng_helpers::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread;

#[repr(C, align(64))]
struct NueralNet {
    // in: [2 chunks 128 bits] -> out: [4 chunks 256 neurons]
    l0: BinarizedSTELayer<2, 256, 4>,
    // in: [4 chunks 256 bits] -> out: [2 chunks 128 neurons]
    l1: BinarizedSTELayer<4, 128, 2>,
    // in: [2 chunks 128 bits] -> out: [1 chunk   64 neurons]
    l2: BinarizedSTELayer<2, 64, 1>,
}

impl NueralNet {
    fn new(mut seed: u64) -> Self {
        Self {
            l0: BinarizedSTELayer::new(&mut seed),
            l1: BinarizedSTELayer::new(&mut seed),
            l2: BinarizedSTELayer::new(&mut seed),
        }
    }

    fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        save_to_file(path, self)
    }

    /*
    // You might you these other wrapper functions in another project.
    fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    fn send_tcp(&self, addr: &str) -> std::io::Result<()> {
        send_over_tcp(addr, self)
    }

    fn recv_tcp(bind_addr: &str) -> std::io::Result<Box<Self>> {
        recv_over_tcp(bind_addr)
    }*/

    #[inline(always)]
    fn full_forward(&mut self, inputs: [u64; 2]) -> u64 {
        let mut hidden0: [u64; 4] = [0; 4];
        let mut hidden1: [u64; 2] = [0; 2];
        let mut output: [u64; 1] = [0; 1];
        self.l0.forward(&inputs, &mut hidden0);
        self.l1.forward(&hidden0, &mut hidden1);
        self.l2.forward(&hidden1, &mut output);
        output[0]
    }

    #[inline(always)]
    fn full_mutate(&mut self, prng: u64, mutation_rate: u64) {
        self.l0.mutate(prng, mutation_rate);
        self.l1.mutate(prng, mutation_rate);
        self.l2.mutate(prng, mutation_rate);
    }

    #[inline(always)]
    fn copy_from(&mut self, src: &NueralNet) {
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const NueralNet, self as *mut NueralNet, 1);
        }
    }
}

fn main() {
    let base_seed = xorshift64(get_cycle_count());

    const OUTPUT_MASK: u64 = 0b1111;

    let xor_dataset: [(u64, u64, u64); 4] = [
        (0b1110, 0b1111, 0b0001),
        (0b1010, 0b0101, 0b1111),
        (0b1100, 0b1010, 0b0110),
        (0b1001, 0b1001, 0b0000),
    ];

    const EPOCHS_PER_THREAD: usize = 4_194_304;
    const LOG_INTERVAL: usize = 50_000;
    const MUTATION_RATE: u64 = 1;

    let num_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    println!(
        "Launching {num_threads} isolated worker islands ({EPOCHS_PER_THREAD} epochs/thread)..."
    );

    let solved = Arc::new(AtomicBool::new(false));
    let global_best_err = Arc::new(AtomicU32::new(u32::MAX));

    let mut handles = Vec::with_capacity(num_threads);

    for tid in 0..num_threads {
        let solved = Arc::clone(&solved);
        let global_best_err = Arc::clone(&global_best_err);

        let mut prng = xorshift64(base_seed ^ ((tid as u64).wrapping_add(1).wrapping_mul(0b1001_1110_0011_0111_0111_1001_1011_1001_0111_1111_0100_1010_0111_1100_0001_0101)));

        let handle = thread::spawn(move || {
            let mut champion = NueralNet::new(xorshift64(prng));
            let mut challenger = NueralNet::new(xorshift64(prng.wrapping_add(1)));
            challenger.copy_from(&champion);

            let mut best_err: u32 = u32::MAX;
            let mut last_epoch: usize = 0;

            for epoch in 0..EPOCHS_PER_THREAD {
                last_epoch = epoch;

                let mut champ_err: u32 = 0;
                let mut chall_err: u32 = 0;

                for &(a, b, target) in &xor_dataset {
                    let inputs = [a, b];

                    let c_out = champion.full_forward(inputs);
                    let k_out = challenger.full_forward(inputs);

                    champ_err += ((c_out ^ target) & OUTPUT_MASK).count_ones();
                    chall_err += ((k_out ^ target) & OUTPUT_MASK).count_ones();
                }

                if chall_err <= champ_err {
                    champion.copy_from(&challenger);
                    champ_err = chall_err;
                }

                if champ_err < best_err {
                    best_err = champ_err;
                    global_best_err.fetch_min(best_err, Ordering::Relaxed);
                }

                if epoch % LOG_INTERVAL == 0 {
                    if solved.load(Ordering::Relaxed) {
                        break;
                    }
                    println!(
                        "[T{tid:>2} | epoch {:>7}] local_best={:<2} global_best={:<2}",
                        epoch,
                        best_err,
                        global_best_err.load(Ordering::Relaxed)
                    );
                }

                if champ_err == 0 {
                    solved.store(true, Ordering::Relaxed);
                    let filename = format!("xor_champion_t{tid}.bin");
                    let _ = champion.save(&filename);
                    println!(">>> [T{tid:>2}] SOLVED at epoch {epoch}! Saved to {filename}");
                    break;
                }

                challenger.copy_from(&champion);
                prng = xorshift64(prng);
                challenger.full_mutate(prng, MUTATION_RATE);
            }

            (tid, best_err, last_epoch, champion)
        });

        handles.push(handle);
    }

    let mut best_overall: Option<(usize, u32, usize, NueralNet)> = None;

    for handle in handles {
        let res = handle.join().expect("worker thread panicked");
        match &best_overall {
            None => best_overall = Some(res),
            Some((_, err, _, _)) if res.1 < *err => best_overall = Some(res),
            _ => {}
        }
    }

    if let Some((tid, err, stopped_epoch, mut best_net)) = best_overall {
        println!("\nMulti-Threaded Training Complete");
        println!(
            "Winning thread: T{tid} | Stopped at epoch: {stopped_epoch} | Best bit error: {err}"
        );
        println!("Final dataset evaluation (masked to 4 bits):");

        for &(a, b, target) in &xor_dataset {
            let out = best_net.full_forward([a, b]) & OUTPUT_MASK;
            let case_err = (out ^ target).count_ones();
            println!(
                "  {:04b} ^ {:04b} -> out: {:04b} | expected: {:04b} | err: {}",
                a, b, out, target, case_err
            );
        }
    }
}
