use krak_net_ml::binary_ste_ml::BinarizedSTELayer;
use krak_net_ml::fs_net_helpers::*;
use krak_net_ml::prng_helpers::*;

#[repr(C, align(64))]
struct NueralNet {
    l0: BinarizedSTELayer<2, 256, 4>,
    l1: BinarizedSTELayer<4, 128, 2>,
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

    fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    fn send_tcp(&self, addr: &str) -> std::io::Result<()> {
        send_over_tcp(addr, self)
    }

    fn recv_tcp(bind_addr: &str) -> std::io::Result<Box<Self>> {
        recv_over_tcp(bind_addr)
    }

    fn full_forward(&mut self, inputs: [u64; 2]) -> u64 {
        let mut hidden0: [u64; 4] = [0; 4];
        let mut hidden1: [u64; 2] = [0; 2];
        let mut output: [u64; 1] = [0; 1];
        self.l0.forward(&inputs, &mut hidden0);
        self.l1.forward(&hidden0, &mut hidden1);
        self.l2.forward(&hidden1, &mut output);
        return output[0];
    }

    fn full_mutate(&mut self, prng: u64, mutation_rate: u64) {
        self.l0.mutate(prng, mutation_rate);
        self.l1.mutate(prng, mutation_rate);
        self.l2.mutate(prng, mutation_rate);
    }
}

fn main() {
    let start_seed = xorshift64(get_cycle_count());
    let mut champions_arena: [NueralNet; 4] = [
        NueralNet::new(start_seed),
        NueralNet::new(start_seed),
        NueralNet::new(start_seed),
        NueralNet::new(start_seed),
    ];
    let mut champion_ptr: usize = 0;

    // .0 arg0 .1 arg1 = .2 result
    let xor_dataset: [(u64, u64, u64); 4] = [
        (0b1110, 0b1111, 0b0001),
        (0b1010, 0b0101, 0b1111),
        (0b1100, 0b1010, 0b0110),
        (0b1001, 0b1001, 0b0000),
    ];

    const EPOCHS: usize = 16777216;
    for epoch in 0..EPOCHS {
        champion_ptr += 1;
        champion_ptr &= 0b11;
        let net0_ptr = champion_ptr;
        let mut net0_fittness = 0;
        champion_ptr += 1;
        champion_ptr &= 0b11;
        let net1_ptr = champion_ptr;
        let mut net1_fittness = 0;

        for set in 0..xor_dataset.len() {
            let net0_out = champions_arena[champion_ptr]
                .full_forward([xor_dataset[set].0, xor_dataset[set].1]);
        }
    }
}
