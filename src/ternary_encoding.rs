/// High-performance Binary and 2-bit Packed Trinary encoding helpers for KrakeNetML.
///
/// Designed for Data-Oriented Design (DOD) and L1 cache residency:
/// - Zero `Option` overhead (branchless clamping/masking).
/// - True 2-bit packed trits (4 trits per `u8`, 32 trits per `u64`).
/// - Compile-time 65-byte LUT for O(1) branchless decimal -> trinary encoding.

/// Compile-time lookup table mapping decimal `0..=64` to 4x 2-bit packed trits in a `u8`.
/// Layout: [t3: bits 7..6][t2: bits 5..4][t1: bits 3..2][t0: bits 1..0]
/// Size: 65 bytes (fits in ~1 L1 cache line).
#[repr(align(64))]
struct AlignedLut([u8; 65]);

const TRINARY_LUT: AlignedLut = {
    let mut table = [0u8; 65];
    let mut i = 0;
    while i <= 64 {
        let t0 = (i % 3) as u8;
        let t1 = ((i / 3) % 3) as u8;
        let t2 = ((i / 9) % 3) as u8;
        let t3 = ((i / 27) % 3) as u8;
        table[i] = t0 | (t1 << 2) | (t2 << 4) | (t3 << 6);
        i += 1;
    }
    AlignedLut(table)
};

// ============================================================================
// TRINARY (2-BIT PACKED) ENCODING
// ============================================================================

/// Encodes a decimal value (clamped to `0..=64`) into 4x 2-bit packed trits (`u8`).
///
/// Branchless: clamps via `cmov` and performs a single L1 LUT load.
#[inline(always)]
pub const fn decimal_to_trinary_packed(decimal: u8) -> u8 {
    let idx = if decimal > 64 { 64 } else { decimal } as usize;
    TRINARY_LUT.0[idx]
}

/// Decodes 4x 2-bit packed trits (`u8`) back to decimal (`0..=80`).
///
/// Fully unrolled with zero loops and zero branches. All 4 trit extractions
/// are independent, allowing maximum Out-of-Order execution and ILP.
#[inline(always)]
pub const fn trinary_packed_to_decimal(packed: u8) -> u8 {
    let t0 = packed & 0b11;
    let t1 = (packed >> 2) & 0b11;
    let t2 = (packed >> 4) & 0b11;
    let t3 = (packed >> 6) & 0b11;

    // Independent multiplies allow the CPU to pipeline them concurrently
    (t0 + (t1 * 3)) + ((t2 * 9) + (t3 * 27))
}

/// Packs 4 trits (each clamped to `0..=2`) into a single `u8`.
#[inline(always)]
pub const fn pack_4_trits(t0: u8, t1: u8, t2: u8, t3: u8) -> u8 {
    let c0 = if t0 > 2 { 2 } else { t0 };
    let c1 = if t1 > 2 { 2 } else { t1 };
    let c2 = if t2 > 2 { 2 } else { t2 };
    let c3 = if t3 > 2 { 2 } else { t3 };
    c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
}

/// Unpacks 4 trits from a single `u8` as `(t0, t1, t2, t3)`.
#[inline(always)]
pub const fn unpack_4_trits(packed: u8) -> (u8, u8, u8, u8) {
    (
        packed & 0b11,
        (packed >> 2) & 0b11,
        (packed >> 4) & 0b11,
        (packed >> 6) & 0b11,
    )
}

// ============================================================================
// 64-BIT SPIKE BITFIELD OPERATIONS (1 BIT PER NEURON)
// ============================================================================

/// Sets bit at `pos` (masked to `0..64` to avoid shift-overflow branches).
#[inline(always)]
pub const fn set_bit(bitfield: u64, pos: u32) -> u64 {
    bitfield | 1u64.wrapping_shl(pos)
}

/// Clears bit at `pos` (masked to `0..64`).
#[inline(always)]
pub const fn clear_bit(bitfield: u64, pos: u32) -> u64 {
    bitfield & !1u64.wrapping_shl(pos)
}

/// Toggles bit at `pos` (masked to `0..64`).
#[inline(always)]
pub const fn toggle_bit(bitfield: u64, pos: u32) -> u64 {
    bitfield ^ 1u64.wrapping_shl(pos)
}

/// Returns `true` if bit at `pos` is set.
#[inline(always)]
pub const fn is_bit_set(bitfield: u64, pos: u32) -> bool {
    (bitfield & 1u64.wrapping_shl(pos)) != 0
}

/// Counts active spikes (compiles to a single `popcnt` instruction on x86_64).
#[inline(always)]
pub const fn count_bits(bitfield: u64) -> u32 {
    bitfield.count_ones()
}

// ============================================================================
// 64-BIT TRITFIELD OPERATIONS (32 TRINARY NEURONS PER u64)
// ============================================================================

/// Reads the 2-bit trit at `index` (`0..32`) from a packed `u64`.
#[inline(always)]
pub const fn get_trit(tritfield: u64, index: u32) -> u8 {
    let shift = (index & 31) << 1;
    ((tritfield >> shift) & 0b11) as u8
}

/// Sets the 2-bit trit at `index` (`0..32`) in a packed `u64`.
/// `value` is branchlessly clamped to `0..=2`.
#[inline(always)]
pub const fn set_trit(tritfield: u64, index: u32, value: u8) -> u64 {
    let shift = (index & 31) << 1;
    let clamped = (if value > 2 { 2 } else { value }) as u64;
    let mask = !(0b11u64 << shift);
    (tritfield & mask) | (clamped << shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trinary_lut_round_trip() {
        for d in 0..=64u8 {
            let packed = decimal_to_trinary_packed(d);
            assert_eq!(trinary_packed_to_decimal(packed), d, "Failed at {d}");
        }
        assert_eq!(
            decimal_to_trinary_packed(200),
            decimal_to_trinary_packed(64)
        );
    }

    #[test]
    fn test_pack_unpack_4_trits() {
        let packed = pack_4_trits(1, 2, 0, 5); // 5 clamps to 2
        assert_eq!(unpack_4_trits(packed), (1, 2, 0, 2));
    }

    #[test]
    fn test_bitfield_ops() {
        let mut bf = 0u64;
        bf = set_bit(bf, 5);
        assert!(is_bit_set(bf, 5));
        assert_eq!(count_bits(bf), 1);

        bf = toggle_bit(bf, 5);
        assert!(!is_bit_set(bf, 5));

        bf = set_bit(bf, 63);
        bf = clear_bit(bf, 63);
        assert_eq!(bf, 0);
    }

    #[test]
    fn test_tritfield_ops() {
        let mut tf = 0u64;
        tf = set_trit(tf, 0, 2);
        tf = set_trit(tf, 15, 1);
        tf = set_trit(tf, 31, 9); // clamps to 2

        assert_eq!(get_trit(tf, 0), 2);
        assert_eq!(get_trit(tf, 15), 1);
        assert_eq!(get_trit(tf, 31), 2);
    }
}
