/// Branchless Thermometer (Unary) Encoding helpers for KrakeNetML.
///
/// Represents a scalar magnitude `k` in `0..=64` as `k` set bits from the LSB:
/// - `0`  -> `0b0000`
/// - `1`  -> `0b0001`
/// - `3`  -> `0b0111`
/// - `64` -> `u64::MAX` (all 64 bits set)
///
/// Key property for bitwise NNs: Hamming distance `(a ^ b).count_ones()`
/// equals the exact L1 distance `|a - b|`.

// ============================================================================
// CORE THERMOMETER ENCODING / DECODING
// ============================================================================

/// Encodes `val` (branchlessly clamped to `0..=64`) into a 64-bit thermometer code.
///
/// Pure ALU, zero branches, zero LUT cache footprint.
#[inline(always)]
pub const fn encode_thermometer(val: u8) -> u64 {
    let k = if val > 64 { 64 } else { val } as u32;
    // All 1s if k != 0, all 0s if k == 0
    let non_zero_mask = 0u64.wrapping_sub((k != 0) as u64);
    // For k in 1..=64: (64 - k) & 63 yields 63..=0.
    // For k == 0: shift is 0, then masked to 0 by `non_zero_mask`.
    let shift = 64u32.wrapping_sub(k) & 0b0011_1111;
    (u64::MAX >> shift) & non_zero_mask
}

/// Decodes a 64-bit thermometer code back to `0..=64`.
///
/// Uses `popcnt` (`count_ones`), making it naturally noise-tolerant to
/// single-bit flips or spike dropouts inside the bitfield.
#[inline(always)]
pub const fn decode_thermometer(thermo: u64) -> u8 {
    thermo.count_ones() as u8
}

/// Strict contiguous decoder: counts consecutive `1` bits starting from bit 0.
/// Compiles to `not` + `tzcnt` (or `bsf`).
#[inline(always)]
pub const fn decode_thermometer_strict(thermo: u64) -> u8 {
    thermo.trailing_ones() as u8
}

/// Returns `true` if `thermo` is a valid contiguous thermometer code (`2^k - 1`).
/// Works for both `0` and `u64::MAX`.
#[inline(always)]
pub const fn is_valid_thermometer(thermo: u64) -> bool {
    (thermo & thermo.wrapping_add(1)) == 0
}

// ============================================================================
// NEURAL NETWORK HELPERS (DISTANCE, QUANTIZATION, DUAL-BITPLANE)
// ============================================================================

/// Exact L1 distance `|a - b|` between two thermometer-encoded values.
/// Compiles to `xor` + `popcnt` (2 instructions).
#[inline(always)]
pub const fn thermometer_l1_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Quantizes an arbitrary `u32` in `[min, max]` into a 64-bit thermometer code.
/// Branchlessly clamps out-of-range inputs; returns `0` if `max <= min`.
#[inline(always)]
pub const fn encode_thermometer_range(val: u32, min: u32, max: u32) -> u64 {
    let span = max.saturating_sub(min);
    let clamped = if val < min {
        0
    } else if val > max {
        span
    } else {
        val - min
    };
    // Avoid division by zero branchlessly: if span == 0, denom = 1 and clamped = 0
    let denom = if span == 0 { 1 } else { span };
    let scaled = ((clamped as u64) * 64) / (denom as u64);
    encode_thermometer(scaled as u8)
}

/// Encodes a signed `i8` (clamped to `-64..=64`) into dual-bitplane `(pos, neg)`
/// thermometer codes for ternary/bipolar layers.
///
/// - Positive `k` -> `(encode_thermometer(k), 0)`
/// - Negative `-k` -> `(0, encode_thermometer(k))`
/// - `0` -> `(0, 0)`
#[inline(always)]
pub const fn encode_thermometer_signed(val: i8) -> (u64, u64) {
    let mag = val.unsigned_abs();
    let thermo = encode_thermometer(mag);
    // Arithmetic shift right by 7: 0b1111_1111 (-1) if negative, 0 if non-negative
    let neg_mask = (val >> 7) as i64 as u64;
    let pos_mask = !neg_mask;
    (thermo & pos_mask, thermo & neg_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_decode_all_65_values() {
        assert_eq!(encode_thermometer(0), 0b0000);
        assert_eq!(encode_thermometer(1), 0b0001);
        assert_eq!(encode_thermometer(4), 0b1111);
        assert_eq!(encode_thermometer(64), u64::MAX);
        assert_eq!(encode_thermometer(255), u64::MAX); // clamped

        for k in 0..=64u8 {
            let t = encode_thermometer(k);
            assert!(is_valid_thermometer(t), "Invalid thermometer at {k}");
            assert_eq!(decode_thermometer(t), k);
            assert_eq!(decode_thermometer_strict(t), k);
        }
    }

    #[test]
    fn test_noise_tolerance_and_validation() {
        let noisy = 0b0101_1111; // 6 ones, 1 dropped bit
        assert!(!is_valid_thermometer(noisy));
        assert_eq!(decode_thermometer(noisy), 6); // noise-tolerant
        assert_eq!(decode_thermometer_strict(noisy), 5); // stops at first 0
    }

    #[test]
    fn test_l1_distance() {
        let a = encode_thermometer(12);
        let b = encode_thermometer(47);
        assert_eq!(thermometer_l1_distance(a, b), 35);
    }

    #[test]
    fn test_signed_dual_bitplane() {
        assert_eq!(encode_thermometer_signed(0), (0b0, 0b0));
        assert_eq!(encode_thermometer_signed(3), (0b0111, 0b0));
        assert_eq!(encode_thermometer_signed(-3), (0b0, 0b0111));
        assert_eq!(encode_thermometer_signed(-128), (0b0, u64::MAX));
    }

    #[test]
    fn test_range_quantization() {
        assert_eq!(encode_thermometer_range(0, 0, 100), 0b0);
        assert_eq!(encode_thermometer_range(50, 0, 100), encode_thermometer(32));
        assert_eq!(encode_thermometer_range(100, 0, 100), u64::MAX);
        assert_eq!(encode_thermometer_range(10, 50, 50), 0b0); // degenerate span
    }
}
