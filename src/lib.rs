//! KrakNetML Zero-dependency neural network framework for Rust.
//!
//! KrakNetML is a bitwise neural network framework that operates entirely on
//! discrete integer arithmetic, using XNOR-style population counts, dual-bitplane
//! ternary encoding, and spiking neuron models — no floating-point MAC operations required.
//!
//! # Architecture
//!
//! All neural layers use compile-time const generics to determine layer dimensions at compile time:
//! - `IN_CHUNKS` number of input chunks (64-bit words) feeding into each neuron
//! - `OUT_NEURONS` total number of output neurons (must equal `OUT_CHUNKS * 64`)
//! - `OUT_CHUNKS` number of output chunks (packed into `u64` bitfields)
//!
//! Core principles:
//! - **Zero external dependencies**: No external crates. Uses only `std` for allocation and I/O.
//! - **No floating-point in hot paths**: Forward passes use bit-counts (`count_ones`) instead of MACs.
//! - **64-byte alignment**: Core structs use `#[repr(C, align(64))]` for L1/L2 cache-line residency.
//! - **Dual-bitplane ternary weights**: Ternary weights (`-1, 0, +1`) stored as `(pos, neg)` bitmasks per neuron.
//! - **Ternary LUT (64 bytes)**: Compile-time lookup table mapping `0..=64` to 4×2-bit packed trits.
//!
//! # Modules
//!
//! - `binary_encoding` Fixed-point constants, thermometer encoding, dual-bitplane encoding.
//! - `ternary_encoding` 2-bit packed trinary encoding/decoding, bitfield/tritfield operations.
//! - `ternary_ml` Core neural layers (spiking, attention, scratchpad) and mutation functions.
//! - `binary_ste_ml` Binary STE layer with shadow weights, backward propagation, and mutation.
//! - `prng_helpers` PRNG (`splitmix64`, `xorshift64`), cycle-count timers, stack pointer access.
//! - `fs_net_helpers` File I/O and TCP network transport for model persistence.

pub mod binary_dlg;
pub mod binary_encoding;
pub mod binary_merging;
pub mod binary_meta_learning; // unfin
pub mod binary_ml;

#[cfg(feature = "wgpu")]
pub mod binary_ml_wgpu_acceleration;

pub mod binary_ste_ml;
pub mod binary_tessellation;
pub mod cross_talk;
pub mod fs_net_helpers;
pub mod mcp_harness; // unfin
pub mod non_diff_ml;
pub mod prng_helpers;
pub mod ternary_adv_ste;
pub mod ternary_dlg; // d.l.g. discrete learning gradients
pub mod ternary_encoding;
pub mod ternary_logging;
pub mod ternary_merging;
pub mod ternary_meta_learning; // unfin
pub mod ternary_ml;
pub mod ternary_tessellation;

// Library code is all grouped in contained in modules for
// organizational/maintenance purposes.
