/*
MISC VM Layer** — Branchless 8-opcode virtual machine (`NOP`, `XOR`, `AND`, `OR`, `SHL`, `SHR`, `NOT`, `ADD_WRAP`) over a `[u64; 4]` register bank, driven by 8-bit sliced activations.
MEMSISTOR Layer
SharedMISC Opcode Layer One set of mutating instructions shared across the whole layer
1D Elementary Cellular Automata (ECA) Layer** — Bit-parallel circular ring update on `u64` / `[u64; 8]` using an evolvable `u8` rule byte for nonlinear neighborhood mixing.
Kanerva SDM / Hamming Lookup Layer** — Cache-aligned `[u64; 4]` key-value pairs with Hamming distance threshold matching for direct read/write memorization.
Bloom Filter / Bitset Memory Layer** — Fixed-size bit array (e.g., 512 bytes) with hash-masked read/write modes for tracking seen states/patterns.
Shift-Register Delay Line Layer** — `[u64; N]` ring buffer with an evolvable bitmask selecting past time steps to XOR into the current activation.
Butterfly / Benes Permutation Layer** — Delta-swap bit routing across `u64` or `[u64; 8]` for $O(\log N)$ signal mixing without dense weights.
LUT4 Gate Layer** — 4-bit nibble inputs indexed into evolvable `u16` Boolean truth tables (1-to-1 mappable to FPGA LUT4s).
*/

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct SoftMISCVmLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Left public mostly for unique inputs or other types of mutations.
    pub registers: [[[u16; 4]; IN_CHUNKS]; OUT_NEURONS],
}

/// Branchless 8-opcode execution kernel over a 4-register bank.
/// Opcodes (3 bits): 0:NOP, 1:XOR, 2:AND, 3:OR, 4:SHL, 5:SHR, 6:NOT, 7:ADD_WRAP
#[inline(always)]
fn exec_misc_op_u16(regs: &mut [u16; 4], inst: u8) {
    let op = (inst & 0b111) as usize;
    let dst = ((inst >> 4) & 0b11) as usize;
    let src = ((inst >> 6) & 0b11) as usize;

    let a = regs[dst];
    let b = regs[src];
    let shift = (b & 0x0F) as u32;

    let candidates: [u16; 8] = [
        a,                     // 0: NOP
        a ^ b,                 // 1: XOR
        a & b,                 // 2: AND
        a | b,                 // 3: OR
        a.wrapping_shl(shift), // 4: SHL
        a.wrapping_shr(shift), // 5: SHR
        !a,                    // 6: NOT
        a.wrapping_add(b),     // 7: ADD_WRAP
    ];

    regs[dst] = candidates[op];
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    SoftMISCVmLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn new() -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            );
        }
        Self {
            registers: [[[0; 4]; IN_CHUNKS]; OUT_NEURONS],
        }
    }

    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out_chunk in 0..OUT_CHUNKS {
            let mut acc_word = 0u64;
            let base_neuron = out_chunk * 64;

            for bit in 0..64 {
                let n = base_neuron + bit;
                let mut parity_acc = 0u16;

                for i in 0..IN_CHUNKS {
                    let mut regs = self.registers[n][i];
                    let word = inputs[i];

                    exec_misc_op_u16(&mut regs, (word & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 8) & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 16) & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 24) & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 32) & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 40) & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 48) & 0xFF) as u8);
                    exec_misc_op_u16(&mut regs, ((word >> 56) & 0xFF) as u8);

                    parity_acc ^= regs[0] ^ regs[1] ^ regs[2] ^ regs[3];
                }

                let fired = ((parity_acc.count_ones() & 1) as u64) << bit;
                acc_word |= fired;
            }
            outputs[out_chunk] = acc_word;
        }
    }
}

/// SharedMISC Opcode Layer: One evolvable instruction word shared across the entire layer.
/// Operates on `[u64; 4]` register banks per output chunk for 64-way bit-parallelism.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct HardMISCVmLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    /// Packs two 8-bit instructions (or 4x 4-bit opcodes) shared across the layer.
    pub instructions: u16,
    /// Per-neuron weight/state masks.
    pub registers: [[u64; IN_CHUNKS]; OUT_NEURONS],
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    HardMISCVmLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            );
        }
        let mut regs = [[0u64; IN_CHUNKS]; OUT_NEURONS];
        let mut next = || {
            *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let instructions = (next() & 0xFFFF) as u16;
        for n in 0..OUT_NEURONS {
            for i in 0..IN_CHUNKS {
                regs[n][i] = next();
            }
        }
        Self {
            instructions,
            registers: regs,
        }
    }

    #[inline(always)]
    fn exec_shared_op(op: usize, a: u64, b: u64) -> u64 {
        let candidates: [u64; 9] = [
            a ^ b,                          // 0: XOR
            !(a ^ b),                       // 1: XNOR
            !(a & b),                       // 2: NAND
            (a ^ b).count_ones() as u64,    // 3: POPCNT
            (a ^ b).leading_zeros() as u64, // 4: CLZ
            a & b,                          // 5: AND
            !a,                             // 6: NOT
            a | b,                          // 7: OR
            a.wrapping_add(b),              // 8: ADD
        ];
        candidates[op % 9]
    }

    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        let op0 = (self.instructions & 0x0F) as usize;
        let op1 = ((self.instructions >> 8) & 0x0F) as usize;

        for out_chunk in 0..OUT_CHUNKS {
            let mut out_word = 0u64;
            let base = out_chunk * 64;

            for bit in 0..64 {
                let n = base + bit;
                let mut acc = 0u64;
                for i in 0..IN_CHUNKS {
                    let t = Self::exec_shared_op(op0, inputs[i], self.registers[n][i]);
                    acc = Self::exec_shared_op(op1, acc, t);
                }
                // Fire if more than half the bits are set
                let fired = ((acc.count_ones() >= 32) as u64) << bit;
                out_word |= fired;
            }
            outputs[out_chunk] = out_word;
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct MemristorLayer<const CHUNKS: usize> {
    /// Conductance state per bit (64 states per u64 chunk = 1 exact cache line).
    pub conductance: [[i8; 64]; CHUNKS],
    /// Firing threshold per chunk.
    pub threshold: [i8; CHUNKS],
    /// Drift step size (evolvable).
    pub step: i8,
}

impl<const CHUNKS: usize> MemristorLayer<CHUNKS> {
    pub fn new(step: i8) -> Self {
        Self {
            conductance: [[0; 64]; CHUNKS],
            threshold: [0; CHUNKS],
            step,
        }
    }

    pub fn forward(&mut self, inputs: &[u64; CHUNKS], outputs: &mut [u64; CHUNKS]) {
        let pos = self.step;
        let neg = self.step.wrapping_neg();

        for c in 0..CHUNKS {
            let in_word = inputs[c];
            let thresh = self.threshold[c];
            let states = &mut self.conductance[c];
            let mut out_word = 0u64;

            for bit in 0..64 {
                let b = ((in_word >> bit) & 1) as i8;
                // Branchless delta: if b == 1 => +step, if b == 0 => -step
                let delta = if b != 0 { pos } else { neg };
                let next = states[bit].saturating_add(delta);
                states[bit] = next;

                out_word |= ((next >= thresh) as u64) << bit;
            }
            outputs[c] = out_word;
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Eca1DLayer<const CHUNKS: usize> {
    /// Evolvable Wolfram rule byte (e.g., Rule 30, Rule 110).
    pub rule: u8,
}

impl<const CHUNKS: usize> Eca1DLayer<CHUNKS> {
    pub fn new(rule: u8) -> Self {
        Self { rule }
    }

    #[inline(always)]
    fn eval_word(left: u64, center: u64, right: u64, rule: u8) -> u64 {
        let nl = !left;
        let nc = !center;
        let nr = !right;

        let m0 = 0u64.wrapping_sub(((rule >> 0) & 1) as u64);
        let m1 = 0u64.wrapping_sub(((rule >> 1) & 1) as u64);
        let m2 = 0u64.wrapping_sub(((rule >> 2) & 1) as u64);
        let m3 = 0u64.wrapping_sub(((rule >> 3) & 1) as u64);
        let m4 = 0u64.wrapping_sub(((rule >> 4) & 1) as u64);
        let m5 = 0u64.wrapping_sub(((rule >> 5) & 1) as u64);
        let m6 = 0u64.wrapping_sub(((rule >> 6) & 1) as u64);
        let m7 = 0u64.wrapping_sub(((rule >> 7) & 1) as u64);

        (m0 & nl & nc & nr)
            | (m1 & nl & nc & right)
            | (m2 & nl & center & nr)
            | (m3 & nl & center & right)
            | (m4 & left & nc & nr)
            | (m5 & left & nc & right)
            | (m6 & left & center & nr)
            | (m7 & left & center & right)
    }

    pub fn forward(&self, inputs: &[u64; CHUNKS], outputs: &mut [u64; CHUNKS]) {
        for c in 0..CHUNKS {
            let prev = inputs[(c + CHUNKS - 1) % CHUNKS];
            let curr = inputs[c];
            let next = inputs[(c + 1) % CHUNKS];

            let left = (curr << 1) | (prev >> 63);
            let right = (curr >> 1) | (next << 63);

            outputs[c] = Self::eval_word(left, curr, right, self.rule);
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct SdmSlot {
    pub key: [u64; 4],
    pub val: [u64; 4],
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct KanervaSdmLayer<const SLOTS: usize> {
    pub slots: [SdmSlot; SLOTS],
    /// Maximum Hamming distance (out of 256 bits) to activate a slot.
    pub radius: u32,
}

impl<const SLOTS: usize> KanervaSdmLayer<SLOTS> {
    pub fn new(radius: u32) -> Self {
        Self {
            slots: [SdmSlot {
                key: [0; 4],
                val: [0; 4],
            }; SLOTS],
            radius,
        }
    }

    #[inline(always)]
    fn hamming_256(a: &[u64; 4], b: &[u64; 4]) -> u32 {
        (a[0] ^ b[0]).count_ones()
            + (a[1] ^ b[1]).count_ones()
            + (a[2] ^ b[2]).count_ones()
            + (a[3] ^ b[3]).count_ones()
    }

    /// Branchless read: XOR-accumulates all values within Hamming radius.
    pub fn read(&self, query: &[u64; 4], output: &mut [u64; 4]) {
        let mut acc = [0u64; 4];
        for s in 0..SLOTS {
            let dist = Self::hamming_256(query, &self.slots[s].key);
            let mask = 0u64.wrapping_sub((dist <= self.radius) as u64);

            acc[0] ^= self.slots[s].val[0] & mask;
            acc[1] ^= self.slots[s].val[1] & mask;
            acc[2] ^= self.slots[s].val[2] & mask;
            acc[3] ^= self.slots[s].val[3] & mask;
        }
        *output = acc;
    }

    /// Branchless write: updates matching slots in-place via masked blend.
    pub fn write(&mut self, query: &[u64; 4], value: &[u64; 4]) {
        for s in 0..SLOTS {
            let dist = Self::hamming_256(query, &self.slots[s].key);
            let mask = 0u64.wrapping_sub((dist <= self.radius) as u64);
            let nmask = !mask;

            for k in 0..4 {
                self.slots[s].val[k] = (self.slots[s].val[k] & nmask) | (value[k] & mask);
            }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct BloomMemoryLayer {
    /// 64 * 8 = 512 bytes (4,096 bits) — fits in 8 L1 cache lines.
    pub bits: [u64; 64],
    pub salt_a: u64,
    pub salt_b: u64,
}

impl BloomMemoryLayer {
    pub fn new(salt_a: u64, salt_b: u64) -> Self {
        Self {
            bits: [0; 64],
            salt_a,
            salt_b,
        }
    }

    /// Fast multiply-shift hash (1 cycle mul + 1 cycle shr)
    #[inline(always)]
    fn hash_pos(x: u64, salt: u64) -> (usize, u64) {
        let h = (x ^ salt).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = ((h >> 58) & 63) as usize;
        let bit = 1u64 << ((h >> 52) & 63);
        (idx, bit)
    }

    /// Branchless read/write: `write_enable = true` inserts while returning prior membership.
    pub fn forward(&mut self, input: u64, write_enable: bool) -> bool {
        let (idx_a, mask_a) = Self::hash_pos(input, self.salt_a);
        let (idx_b, mask_b) = Self::hash_pos(input, self.salt_b);

        let seen_a = (self.bits[idx_a] & mask_a) != 0;
        let seen_b = (self.bits[idx_b] & mask_b) != 0;

        let w_mask = 0u64.wrapping_sub(write_enable as u64);
        self.bits[idx_a] |= mask_a & w_mask;
        self.bits[idx_b] |= mask_b & w_mask;

        seen_a & seen_b
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct ShiftRegisterDelayLayer<const N: usize> {
    pub ring: [u64; N],
    pub head: usize,
    /// Bit `k` selects whether `t - k` is XORed into the current activation.
    pub tap_mask: u64,
}

impl<const N: usize> ShiftRegisterDelayLayer<N> {
    pub fn new(tap_mask: u64) -> Self {
        const {
            assert!(
                N > 0 && N <= 64 && N.is_power_of_two(),
                "N must be power of 2 <= 64"
            );
        }
        Self {
            ring: [0; N],
            head: 0,
            tap_mask,
        }
    }

    pub fn forward(&mut self, input: u64) -> u64 {
        let idx_mask = N - 1;
        self.ring[self.head] = input;

        let mut acc = input;
        for lag in 1..N {
            let past = self.ring[self.head.wrapping_sub(lag) & idx_mask];
            let enable = 0u64.wrapping_sub((self.tap_mask >> lag) & 1);
            acc ^= past & enable;
        }

        self.head = (self.head + 1) & idx_mask;
        acc
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct ButterflyPermuteLayer {
    /// 6 evolvable swap masks for deltas 1, 2, 4, 8, 16, 32.
    pub masks: [u64; 6],
}

impl ButterflyPermuteLayer {
    pub fn new(masks: [u64; 6]) -> Self {
        Self {
            masks: [
                masks[0] & 0x5555_5555_5555_5555, // delta 1
                masks[1] & 0x3333_3333_3333_3333, // delta 2
                masks[2] & 0x0F0F_0F0F_0F0F_0F0F, // delta 4
                masks[3] & 0x00FF_00FF_00FF_00FF, // delta 8
                masks[4] & 0x0000_FFFF_0000_FFFF, // delta 16
                masks[5] & 0x0000_0000_FFFF_FFFF, // delta 32
            ],
        }
    }

    #[inline(always)]
    fn delta_swap(x: u64, mask: u64, delta: u32) -> u64 {
        let t = (x ^ (x >> delta)) & mask;
        x ^ t ^ (t << delta)
    }

    pub fn forward(&self, mut x: u64) -> u64 {
        x = Self::delta_swap(x, self.masks[0], 1);
        x = Self::delta_swap(x, self.masks[1], 2);
        x = Self::delta_swap(x, self.masks[2], 4);
        x = Self::delta_swap(x, self.masks[3], 8);
        x = Self::delta_swap(x, self.masks[4], 16);
        x = Self::delta_swap(x, self.masks[5], 32);
        x
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Lut4Layer<const OUT_CHUNKS: usize> {
    /// 64 LUT4s per output chunk (128 bytes = 2 cache lines per chunk).
    pub luts: [[u16; 64]; OUT_CHUNKS],
    /// Bit-shift offsets selecting which 4-bit nibble feeds each LUT4.
    pub shifts: [[u8; 64]; OUT_CHUNKS],
}

impl<const OUT_CHUNKS: usize> Lut4Layer<OUT_CHUNKS> {
    pub fn new() -> Self {
        Self {
            luts: [[0; 64]; OUT_CHUNKS],
            shifts: [[0; 64]; OUT_CHUNKS],
        }
    }

    pub fn forward(&self, input: u64, outputs: &mut [u64; OUT_CHUNKS]) {
        for c in 0..OUT_CHUNKS {
            let mut out_word = 0u64;
            let luts = &self.luts[c];
            let shifts = &self.shifts[c];

            for bit in 0..64 {
                let nibble = (input.rotate_right(shifts[bit] as u32) & 0x0F) as u32;
                let res = ((luts[bit] >> nibble) & 1) as u64;
                out_word |= res << bit;
            }
            outputs[c] = out_word;
        }
    }
}

// Mutation Helpers
use crate::prng_helpers::*;

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    SoftMISCVmLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Flips `mutations` random bits across the `[u16; 4]` register banks.
    pub fn mutate(&mut self, seed: &mut u64, mutations: usize) {
        for _ in 0..mutations {
            let r0 = next_u64(seed);
            let r1 = next_u64(seed);

            let n = fast_range(r0, OUT_NEURONS);
            let c = fast_range(r1, IN_CHUNKS);
            let reg = (r0 & 0b11) as usize;
            let bit = 1u16 << ((r1 >> 2) & 0x0F);

            self.registers[n][c][reg] ^= bit;
        }
    }
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    HardMISCVmLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Mutates `mutations` random register bits and occasionally flips a shared opcode bit.
    pub fn mutate(&mut self, seed: &mut u64, mutations: usize) {
        let r_op = next_u64(seed);
        let op_enable = 0u16.wrapping_sub(((r_op & 0b111) == 0) as u16);
        let op_bit = 1u16 << ((r_op >> 3) & 0x0F);
        self.instructions ^= op_bit & op_enable;

        for _ in 0..mutations {
            let r0 = next_u64(seed);
            let r1 = next_u64(seed);

            let n = fast_range(r0, OUT_NEURONS);
            let c = fast_range(r1, IN_CHUNKS);
            let bit = 1u64 << (r0 & 63);

            self.registers[n][c] ^= bit;
        }
    }
}

impl<const CHUNKS: usize> MemristorLayer<CHUNKS> {
    pub fn mutate(&mut self, seed: &mut u64, mutations: usize) {
        for _ in 0..mutations {
            let r = next_u64(seed);
            let c = fast_range(r, CHUNKS);
            let delta = ((r & 0b111) as i8) - 4;
            self.threshold[c] = self.threshold[c].saturating_add(delta);
        }

        let r_step = next_u64(seed);
        let enable = ((r_step & 0b111) == 0) as i8;
        let step_delta = (((r_step >> 3) & 1) as i8 * 2 - 1) * enable; // -1, 0, or +1
        self.step = self.step.saturating_add(step_delta).clamp(1, 32);
    }
}

impl<const CHUNKS: usize> Eca1DLayer<CHUNKS> {
    #[inline(always)]
    pub fn mutate(&mut self, seed: &mut u64) {
        let bit = 1u8 << (next_u64(seed) & 0b111);
        self.rule ^= bit;
    }
}

impl<const SLOTS: usize> KanervaSdmLayer<SLOTS> {
    /// Flips bits in `mutations` random key/value slots and nudges Hamming `radius`.
    pub fn mutate(&mut self, seed: &mut u64, mutations: usize) {
        for _ in 0..mutations {
            let r0 = next_u64(seed);
            let r1 = next_u64(seed);

            let s = fast_range(r0, SLOTS);
            let lane = (r0 & 0b11) as usize;
            let bit = 1u64 << ((r0 >> 2) & 63);

            let is_val = 0u64.wrapping_sub(r1 & 1);
            let is_key = !is_val;

            self.slots[s].key[lane] ^= bit & is_key;
            self.slots[s].val[lane] ^= bit & is_val;
        }

        let r_rad = next_u64(seed);
        let enable = ((r_rad & 0b11) == 0) as i32;
        let delta = (((r_rad >> 2) & 0b11) as i32 - 2) * enable;
        self.radius = (self.radius as i32 + delta).clamp(0, 256) as u32;
    }
}

impl BloomMemoryLayer {
    pub fn mutate(&mut self, seed: &mut u64) {
        let r = next_u64(seed);
        let mask = sparse_mask_8(seed);

        let flip_b = 0u64.wrapping_sub(r & 1);
        let flip_a = !flip_b;

        self.salt_a ^= mask & flip_a;
        self.salt_b ^= mask & flip_b;
    }
}

impl<const N: usize> ShiftRegisterDelayLayer<N> {
    #[inline(always)]
    pub fn mutate(&mut self, seed: &mut u64) {
        let lag = fast_range(next_u64(seed), N);
        self.tap_mask ^= 1u64 << lag;
    }
}

impl ButterflyPermuteLayer {
    const VALID_MASKS: [u64; 6] = [
        0x5555_5555_5555_5555, // delta 1
        0x3333_3333_3333_3333, // delta 2
        0x0F0F_0F0F_0F0F_0F0F, // delta 4
        0x00FF_00FF_00FF_00FF, // delta 8
        0x0000_FFFF_0000_FFFF, // delta 16
        0x0000_0000_FFFF_FFFF, // delta 32
    ];

    /// Flips `mutations` valid swap bits across the 6 butterfly stages.
    pub fn mutate(&mut self, seed: &mut u64, mutations: usize) {
        for _ in 0..mutations {
            let r = next_u64(seed);
            let stage = fast_range(r, 6);
            let bit = 1u64 << (r & 63);

            self.masks[stage] = (self.masks[stage] ^ bit) & Self::VALID_MASKS[stage];
        }
    }
}

impl<const OUT_CHUNKS: usize> Lut4Layer<OUT_CHUNKS> {
    /// Mutates `mutations` random LUT4 truth tables or their input nibble shift offsets.
    pub fn mutate(&mut self, seed: &mut u64, mutations: usize) {
        for _ in 0..mutations {
            let r0 = next_u64(seed);
            let r1 = next_u64(seed);

            let c = fast_range(r0, OUT_CHUNKS);
            let bit = (r0 & 63) as usize;

            let is_shift = ((r1 & 0b11) == 0) as u8;
            let lut_mask = 0u16.wrapping_sub((is_shift ^ 1) as u16);
            let shift_mask = 0u8.wrapping_sub(is_shift);

            let lut_flip = 1u16 << ((r1 >> 2) & 0x0F);
            self.luts[c][bit] ^= lut_flip & lut_mask;

            let new_shift = ((r1 >> 6) & 63) as u8;
            self.shifts[c][bit] = (self.shifts[c][bit] & !shift_mask) | (new_shift & shift_mask);
        }
    }
}

/// Attention Memory Layer: cellular-automata-style attention with shared memory.
///
/// This layer implements a deterministic, non-differentiable attention mechanism inspired by
/// cellular automata with memory cells. Each cell independently reads from a shared memory bank
/// using bitwise similarity matching.
///
/// The layer is purely forward-deterministic, no mutation function. It acts on its inputs
/// based on the instruction word, which controls:
/// Bitmask determining which neurons participate
/// Query source index selecting which input chunk serves as attention query
/// Similarity mode controlling how queries match stored keys
/// The layer above mutates the instruction word to change layer behavior without mutating
/// this layer itself, making it a pure function of its inputs.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct MemoryAttentionLayer<
    const OUT_NEURONS: usize,
    const MEM_BANKS: usize,
    const IN_CHUNKS: usize,
> {
    /// Shared memory bank storing key-value pairs.
    /// Each row is one neuron's set of key-value pairs.
    /// Each neuron independently reads from the shared memory bank using its own attention query.
    pub memory_bank: [[MemoryAttentionEntry; MEM_BANKS]; OUT_NEURONS],
    /// Instruction word controlling attention behavior.
    /// Bits: [7:0] = mode/selection bits
    /// Bit 0-6: neuron participation mask (bit i = 1 means neuron i participates)
    /// Bit 8-9: query-source index (selects which input chunk to use as attention query)
    /// Bits 10-11: similarity mode (00=XOR-popcount, 01=direct-match, 02=shifted-compare)
    /// Bits 4-7: reserved for future modes / neuron-group selection
    /// Bits 8-15: per-neuron group selection
    pub instructions: u16,
}

/// Entry in the attention memory bank: a key-value pair.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct MemoryAttentionEntry {
    /// Stored query key for similarity matching.
    pub key: u64,
    /// Stored value returned by attention read.
    pub value: u64,
}

impl<const OUT_NEURONS: usize, const MEM_BANKS: usize, const IN_CHUNKS: usize>
    MemoryAttentionLayer<OUT_NEURONS, MEM_BANKS, IN_CHUNKS>
{
    /// Creates a new attention memory layer with random key-value pairs.
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS <= 64,
                "OUT_NEURONS must be <= 64 (one per bit of instruction word)"
            );
        }

        let mut memory_bank = [[MemoryAttentionEntry { key: 0, value: 0 }; MEM_BANKS]; OUT_NEURONS];
        for n in 0..OUT_NEURONS {
            for m in 0..MEM_BANKS {
                memory_bank[n][m] = MemoryAttentionEntry {
                    key: splitmix64(seed),
                    value: splitmix64(seed),
                };
            }
        }

        Self {
            memory_bank,
            instructions: 0,
        }
    }

    #[inline(always)]
    fn compute_similarity(query: u64, key: u64) -> u32 {
        (query ^ key).count_ones()
    }

    /// Forward pass: each neuron reads from the shared memory bank.
    /// The instruction word determines:
    /// Which neurons participate (bitmask)
    /// Which input chunk serves as the query index
    /// Similarity mode
    /// Each neuron independently reads from the shared memory bank:
    /// Compute similarity between input-derived query and stored keys
    /// Select best-matching entry
    /// Return corresponding value
    #[inline(always)]
    pub fn forward(&self, input: &[u64; OUT_NEURONS], outputs: &mut [u64; OUT_NEURONS]) {
        let participate_mask = self.instructions & 0x7F;
        let similarity_mode = (self.instructions >> 10) & 0x03;

        for neuron_idx in 0..OUT_NEURONS {
            let participate = ((participate_mask >> neuron_idx) & 1) != 0;

            if !participate {
                outputs[neuron_idx] = input[neuron_idx];
                continue;
            }

            let query = input[neuron_idx];

            let mut best_idx = 0usize;
            let mut best_score = u32::MAX;

            for m in 0..MEM_BANKS {
                let entry = &self.memory_bank[neuron_idx][m];
                let score = match similarity_mode {
                    0 => Self::compute_similarity(query, entry.key),
                    1 => {
                        ((query ^ entry.key).count_ones() as u32)
                            + ((query & entry.key).count_ones() as u32)
                    }
                    2 => {
                        ((query.rotate_left(1) ^ entry.key).count_ones() as u32
                            + (query.rotate_right(1) ^ entry.key).count_ones() as u32)
                            >> 1
                    }
                    _ => Self::compute_similarity(query, entry.key),
                };

                if score < best_score {
                    best_score = score;
                    best_idx = m;
                }
            }

            outputs[neuron_idx] = self.memory_bank[neuron_idx][best_idx].value;
        }
    }
}

/*
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct RegisterBankLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub banks: [[[u64; 4]; IN_CHUNKS]; OUT_NEURONS],
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    RegisterBankLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            banks: [[[0_u64; 4]; IN_CHUNKS]; OUT_NEURONS],
        }
    }

    #[inline(always)]
    pub fn forward(&mut self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out in outputs.iter_mut() {
            *out = 0;
        }

        for neuron in 0..OUT_NEURONS {
            let out_chunk = neuron >> 6;
            let out_bit = neuron & 63;
            let mut acc: u64 = 0;

            for chunk in 0..IN_CHUNKS {
                let input = inputs[chunk];

                // decode mem op 0 (bits 0..=9)
                let dist_reg0 = ((input & 0b1111).count_ones() & 0b11) as usize;
                let arg_reg0 = (((input >> 4) & 0b1111).count_ones() & 0b11) as usize;
                let read_flag0 = (input >> 8) & 0b1;
                let write_flag0 = (input >> 9) & 0b1;

                // decode mem op 1 (bits 10..=19)
                let dist_reg1 = (((input >> 10) & 0b1111).count_ones() & 0b11) as usize;
                let arg_reg1 = (((input >> 14) & 0b1111).count_ones() & 0b11) as usize;
                let read_flag1 = (input >> 18) & 0b1;
                let write_flag1 = (input >> 19) & 0b1;

                // 44-bit immediate payload (bits 20..=63)
                let data = input >> 20;

                let bank = &mut self.banks[neuron][chunk];
                let mut out_acc = 0;

                // execute mem op 0
                out_acc = bank[dist_reg0] * read_flag0;

                // next stuff not used... WIP

                let read_mask0 = read_flag0.wrapping_neg();
                let write_mask0 = write_flag0.wrapping_neg();
                let arg_val0 = bank[arg_reg0];
                let dst_val0 = bank[dist_reg0];
                let new_val0 = arg_val0 ^ data;

                bank[dist_reg0] = (dst_val0 & !write_mask0) | (new_val0 & write_mask0);
                acc ^= arg_val0 & read_mask0;

                // execute mem op 1
                let read_mask1 = read_flag1.wrapping_neg();
                let write_mask1 = write_flag1.wrapping_neg();
                let arg_val1 = bank[arg_reg1];
                let dst_val1 = bank[dist_reg1];
                let new_val1 = arg_val1 ^ data;

                bank[dist_reg1] = (dst_val1 & !write_mask1) | (new_val1 & write_mask1);
                acc ^= arg_val1 & read_mask1;
            }

            let fired = (acc.count_ones() & 0b1) as u64;
            outputs[out_chunk] |= fired << out_bit;
        }
    }
}
*/
