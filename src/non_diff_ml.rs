//TODO!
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

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    SoftMISCVmLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn new() -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let result = Self {
            registers: [[[0; 4]; IN_CHUNKS]; OUT_NEURONS],
        };
        return result;
    }

    /// 4bits: OPCODES: { 0:XOR, 1:XNOR, 2:NAND, 3:POPCNT, 4:CLZ, 5:AND, 6:NOT, 7:OR, 8:ADD }
    /// 2bits: dist_reg, 2bits: arg_reg
    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for i in 0..IN_CHUNKS {
            let inst0 = inputs[i] & 0b1111_1111;
            let inst1 = (inputs[i] & 0b1111_1111_0000_0000) >> 16;
            let inst2 = (inputs[i] & 0b1111_1111_0000_0000_0000_0000) >> 24;
            let inst3 = (inputs[i] & 0b1111_1111_0000_0000_0000_0000_0000_0000) >> 32;
            //TODO!
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct HardMISCVmLayer<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub instructions: u16,
    /// Left public mostly for unique inputs or other types of mutations.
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
            )
        };

        let result = Self {
            instructions: 0,
            registers: [[0_u64; IN_CHUNKS]; OUT_NEURONS],
        };
        return result;
    }

    /// 4bits: OPCODES: { 0:XOR, 1:XNOR, 2:NAND, 3:POPCNT, 4:CLZ, 5:AND, 6:NOT, 7:OR, 8:ADD }
    /// 2bits: dist_reg, 2bits: arg_reg
    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for i in 0..OUT_CHUNKS {
            //TODO!
        }
    }
}
