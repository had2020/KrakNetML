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
//! # Feature Flags
//!
//! - `no_std` — Enables zero-dependency `no_std` mode. Disables modules requiring `std` (e.g., file I/O).
//! - `wgpu` — Enables GPU-accelerated search via WGPU.
//!
//! # Module Map
//!
//! ## Binary Layers
//!
//! - `binary_ml` — Core binary neural layer with forward pass (XNOR-popcount), evolutionary
//!   mutation, and threshold-based firing.
//! - `binary_ste_ml` — Binary Straight-Through Estimator layer with fixed-point shadow weights
//!   (`FP_SHIFT`), backward propagation, evolutionary mutation, and raw-memory duplication via
//!   `ptr::copy_nonoverlapping`.
//! - `binary_dlg` — Discrete Learning Gradients for binary layers.
//! - `binary_encoding` — Thermometer encoding/decoding, signed dual-bitplane encoding, L1 distance,
//!   quantization, and fixed-point constants.
//! - `binary_merging` — Arbitrary-depth binary network merging (BitwiseStochastic, ConsensusSparse,
//!   NeuronCrossover strategies), conflict healing via Metropolis acceptance, and the
//!   `impl_binary_net_merge!` macro for zero-allocation multi-layer merge-and-heal.
//! - `binary_tessellation` — Zero-allocation mutation primitives for binary layers: `BitXorDelta`
//!   undo tokens, sparsity-preserving rewiring, single-bit flips via register-resident LUT,
//!   `BinarySweepSchedule`, and full-layer tessellation optimization.
//! - `binary_ml_wgpu` — GPU-accelerated search via WGPU (`#[cfg(feature = "wgpu")`).
//!   `WgpuSearchEngine` provides batch mutation search with WGSL shaders and host→device data transfer.
//! - `binary_meta_learning` — *Unfinished/WIP* Meta-learning module for binary networks.
//!
//! ## Ternary Layers
//!
//! - `ternary_ml` — Core ternary neural layers: `TrinarizedSpikingLayer`,
//!   `TrinarizedLeakySpikingLayer` (LIF decay via `leak -= leak >> 2`),
//!   `TrinarizedAttentionLayer` (bitwise Q/K/V projections and dot-chunk scoring), and
//!   `TrinarizedScratchpadLayer` (bitwise conflict cancellation with `reset()`).
//! - `ternary_encoding` — 2-bit packed ternary encoding/decoding, bitfield/tritfield operations
//!   (32 ternary neurons per `u64`), and strict thermometer decoding.
//! - `ternary_adv_ste` — Advanced mutations for ternary spiking layers: `ChunkXorDelta` undo
//!   tokens, sparsity-preserving rewiring, single-synapse mutations via LUT, `SweepSchedule`,
//!   and annealed tessellation optimization.
//! - `ternary_dlg` — Discrete Learning Gradients for ternary spiking layers.
//! - `ternary_merging` — Ternary network merging (BitwiseStochastic, ConsensusSparse,
//!   NeuronCrossover), conflict healing, and the `impl_ternary_net_merge!` macro for
//!   zero-allocation multi-layer merge-and-heal.
//! - `ternary_tessellation` — Ternary tessellation primitives including `ChunkXorDelta`,
//!   `SweepSchedule`, and annealed tessellation passes.
//! - `ternary_logging` — Neural network logging and analysis: `TracingLayer` (forward pass
//!   tracing with spike pattern capture), `LayerStats` (neuron/synapse sparsity),
//!   `NeuralStats` (aggregate statistics), `Heatmap`, and analysis functions
//!   (`analyze_synapse`, `count_ternary_states`).
//! - `ternary_meta_learning` — *Unfinished/WIP* Meta-learning module for ternary networks.
//!
//! ## Shared / Utility Modules
//!
//! - `prng_helpers` — Fast deterministic PRNGs (`splitmix64`, `xorshift64`, `next_u64`),
//!   cycle-count timers (`get_cycle_count`), and stack pointer access.
//! - `fs_net_helpers` — Raw binary model persistence (`save_to_file`, `load_from_file`) and TCP
//!   transport (`send_over_tcp`, `recv_over_tcp`) for distributed evolutionary training.
//!   **Requires `std` feature (not `no_std`)**.
//! - `cross_talk` — Branchless inter-layer communication operators: toroidal mixing, CA rules
//!   (Rule 30/90/110/150), lateral inhibition, ARX mixing, majority gating, strided XOR, and
//!   gated XOR.
//! - `non_diff_ml` — Non-differentiable ML utilities: `FloatShadowLayer` (floating-point shadow
//!   teacher for STE quantization), `SoftMISCVmLayer`/`HardMISCVmLayer` (microcode ISA),
//!   `MemristorLayer`, `KanervaSdmLayer`, `BloomMemoryLayer`, `ShiftRegisterDelayLayer`,
//!   `ButterflyPermuteLayer`, `Lut4Layer`, and `Eca1DLayer`.
//!
//! ## Experimental Modules
//!
//! - `mcp_harness` — *Unfinished/WIP* MCP harness for LLM-managed network selection and mutation.
//!

#![cfg_attr(not(feature = "std"), no_std)]

pub mod binary_dlg;
pub mod binary_encoding;
pub mod binary_merging;
pub mod binary_meta_learning; // unfin
pub mod binary_ml;
pub mod binary_tessellation;
pub mod cross_talk;
pub mod non_diff_ml;
pub mod prng_helpers;
pub mod ternary_adv_ste;
pub mod ternary_dlg; // d.l.g. discrete learning gradients
pub mod ternary_encoding;
pub mod ternary_merging;
pub mod ternary_meta_learning; // unfin
pub mod ternary_ml;
pub mod ternary_tessellation;

#[cfg(feature = "wgpu")]
pub mod binary_ml_wgpu_acceleration;

#[cfg(feature = "std")]
pub mod binary_ste_ml;
#[cfg(feature = "std")]
pub mod fs_net_helpers;
#[cfg(feature = "std")]
pub mod mcp_harness;
#[cfg(feature = "std")]
pub mod ternary_logging;

// Library code is all grouped in contained in modules for
// organizational/maintenance purposes.
