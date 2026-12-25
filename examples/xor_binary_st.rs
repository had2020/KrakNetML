use krak_net_ml::binary_ste_ml::BinarizedSTELayer;
use krak_net_ml::fs_net_helpers::*;
use krak_net_ml::prng_helpers::*;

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
}

fn main() {
    let mut prng = xorshift64(get_cycle_count());

    let mut champions_arena: [NueralNet; 4] = [
        NueralNet::new(xorshift64(prng)),
        NueralNet::new(xorshift64(prng.wrapping_add(1))),
        NueralNet::new(xorshift64(prng.wrapping_add(2))),
        NueralNet::new(xorshift64(prng.wrapping_add(3))),
    ];
    let mut champion_ptr: usize = 0;

    // .0 arg0, .1 arg1, .2 expected
    let xor_dataset: [(u64, u64, u64); 4] = [
        (0b1110, 0b1111, 0b0001),
        (0b1010, 0b0101, 0b1111),
        (0b1100, 0b1010, 0b0110),
        (0b1001, 0b1001, 0b0000),
    ];

    const EPOCHS: usize = 16_777_216;
    const LOG_INTERVAL: usize = 10_000;
    const MUTATION_RATE: u64 = 1;

    let mut best_ptr: usize = 0;
    let mut best_err: u32 = u32::MAX;
    let mut last_epoch: usize = 0;

    for epoch in 0..EPOCHS {
        last_epoch = epoch;

        let net0_ptr = (champion_ptr + 1) & 0b11;
        let net1_ptr = (champion_ptr + 2) & 0b11;
        champion_ptr = net1_ptr;

        let mut net0_err: u32 = 0;
        let mut net1_err: u32 = 0;

        for &(a, b, target) in &xor_dataset {
            let inputs = [a, b];

            let net0_out = champions_arena[net0_ptr].full_forward(inputs);
            let net1_out = champions_arena[net1_ptr].full_forward(inputs);

            net0_err += (net0_out ^ target).count_ones();
            net1_err += (net1_out ^ target).count_ones();
        }

        let net0_won = net0_err <= net1_err;
        let winner_ptr = if net0_won { net0_ptr } else { net1_ptr };
        let loser_ptr = if net0_won { net1_ptr } else { net0_ptr };
        let winner_err = if net0_won { net0_err } else { net1_err };

        if winner_err < best_err {
            best_err = winner_err;
            best_ptr = winner_ptr;
        }

        if epoch % LOG_INTERVAL == 0 {
            println!(
                "[epoch {:>8}] net0_err={:<3} net1_err={:<3} best_err={:<3} (slot {})",
                epoch, net0_err, net1_err, best_err, best_ptr
            );
        }

        unsafe {
            let src = &champions_arena[winner_ptr] as *const NueralNet;
            let dst = &mut champions_arena[loser_ptr] as *mut NueralNet;
            std::ptr::copy_nonoverlapping(src, dst, 1);
        }

        prng = xorshift64(prng);
        champions_arena[loser_ptr].full_mutate(prng, MUTATION_RATE);

        if (net0_err == 0) | (net1_err == 0) {
            best_ptr = winner_ptr;
            best_err = 0;
            println!("Solved at epoch {epoch} (winner slot {winner_ptr})");
            let _ = champions_arena[winner_ptr].save("xor_champion.bin");
            break;
        }
    }

    println!("\nTraining Complete (stopped at epoch {last_epoch})");
    println!("Best slot: {best_ptr} | Total bit error: {best_err}");
    println!("Final dataset evaluation:");

    for &(a, b, target) in &xor_dataset {
        let out = champions_arena[best_ptr].full_forward([a, b]);
        let err = (out ^ target).count_ones();
        println!(
            "  {:04b} ^ {:04b} -> out: {:04b} | expected: {:04b} | err: {}",
            a, b, out, target, err
        );
    }
}
