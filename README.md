# KrakNetML

[![Crates.io](https://img.shields.io/crates/v/krak_net_ml.svg)](https://crates.io/crates/krak_net_ml)
[![Docs.rs](https://docs.rs/krak_net_ml/badge.svg)](https://docs.rs/krak_net_ml)
[![License](https://img.shields.io/crates/l/krak_net_ml.svg)](#license)

```bash
cargo add krak_net_ml
```

A zero-dependency, bitwise neural network framework in Rust. All forward passes and evolutionary training loops execute strictly on discrete integer arithmetic `XOR`, `AND`, bit-shifts, masks, and hardware `POPCNT` (`count_ones`). No floating-point MACs. No external crates beyond `std`.

## Core Architecture

- **Zero external dependencies:** Pure Rust (`std` only); optional `wgpu` feature adds GPU-accelerated search.
- **No floating-point in hot paths:** Forward propagation runs on bitwise logic and integer thresholds (`count_ones` for XNOR-popcount).
- **Cache-line aligned (`#[repr(C, align(64))]`):** Layer structs are aligned to 64-byte boundaries for L1/L2 cache residency and linear, prefetcher-friendly memory sweeps.
- **Compile-time const generics:** Layer dimensions (`IN_CHUNKS`, `OUT_NEURONS`, `OUT_CHUNKS`) are determined at compile time, enabling full monomorphization without heap allocation.
- **Dual-bitplane ternary weights:** Ternary weights (`-1`, `0`, `+1`) stored as `(pos, neg)` `u64` bitmask pairs per neuron, alongside 2-bit packed trits (32 trits per `u64`).
- **64-byte LUT:** Compile-time lookup table for 2-bit packed ternary encoding (`0..=64` mapped to 4×2-bit packed trits).

## Module Map

The crate is organized into binary layers, ternary layers, shared utilities, and experimental/unfinished modules:

### Binary Layers

| Module | Description |
| :--- | :--- |
| `binary_ml` | `BinarizedLayer`—core binary neural layer with forward pass (XNOR-popcount), evolutionary mutation, and threshold-based firing. |
| `binary_ste_ml` | Binary Straight-Through Estimator (STE) layer with fixed-point shadow weights (`FP_SHIFT = 16`), backward propagation, evolutionary mutation, and raw-memory duplication via `ptr::copy_nonoverlapping`. |
| `binary_dlg` | Discrete Learning Gradients for binary layers. |
| `binary_encoding` | Thermometer encoding/decoding, signed dual-bitplane encoding, L1 distance, quantization, and fixed-point constants. |
| `binary_merging` | Arbitrary-depth binary network merging (BitwiseStochastic, ConsensusSparse, NeuronCrossover strategies), conflict healing via Metropolis acceptance, and the `impl_binary_net_merge!` macro for zero-allocation multi-layer merge-and-heal. |
| `binary_tessellation` | Zero-allocation mutation primitives for binary layers: `BitXorDelta` undo tokens, sparsity-preserving rewiring, single-bit flips via register-resident LUT, `BinarySweepSchedule`, and full-layer tessellation optimization. |
| `binary_ml_wgpu` | GPU-accelerated search via WGPU (`#[cfg(feature = "wgpu")]`). `WgpuSearchEngine` provides batch mutation search with WGSL shaders and host→device data transfer. |
| `binary_meta_learning` | *(unfinished / WIP)* Meta-learning module for binary networks. |

### Ternary Layers

| Module | Description |
| :--- | :--- |
| `ternary_ml` | Core ternary neural layers: `TrinarizedSpikingLayer`, `TrinarizedLeakySpikingLayer` (LIF decay via `leak -= leak >> 2`), `TrinarizedAttentionLayer` (bitwise Q/K/V projections and dot-chunk scoring), and `TrinarizedScratchpadLayer` (bitwise conflict cancellation with `reset()`). |
| `ternary_encoding` | 2-bit packed ternary encoding/decoding, bitfield/tritfield operations (32 ternary neurons per `u64`), and strict thermometer decoding. |
| `ternary_adv_ste` | Advanced mutations for ternary spiking layers: `ChunkXorDelta` undo tokens, sparsity-preserving rewiring, single-synapse mutations via LUT, `SweepSchedule`, and annealed tessellation optimization. |
| `ternary_dlg` | Discrete Learning Gradients for ternary spiking layers. |
| `ternary_merging` | Ternary network merging (BitwiseStochastic, ConsensusSparse, NeuronCrossover), conflict healing, and the `impl_ternary_net_merge!` macro for zero-allocation multi-layer merge-and-heal. |
| `ternary_tessellation` | Ternary tessellation primitives including `ChunkXorDelta`, `SweepSchedule`, and annealed tessellation passes. |
| `ternary_meta_learning` | *(unfinished / WIP)* Meta-learning module for ternary networks. |
| `ternary_logging` | Neural network logging and analysis: `TracingLayer` (forward pass tracing with spike pattern capture), `LayerStats` (neuron/synapse sparsity), `NeuralStats` (aggregate statistics), `Heatmap`, and analysis functions (`analyze_synapse`, `count_ternary_states`). |

### Shared / Utility Modules

| Module | Description |
| :--- | :--- |
| `prng_helpers` | Fast deterministic PRNGs (`splitmix64`, `xorshift64`, `next_u64`), cycle-count timers (`get_cycle_count`), and stack pointer access. |
| `fs_net_helpers` | Raw binary model persistence (`save_to_file`, `load_from_file`) and TCP transport (`send_over_tcp`, `recv_over_tcp`) for distributed evolutionary training. |
| `cross_talk` | Branchless inter-layer communication operators: toroidal mixing, CA rules (Rule 30/90/110/150), lateral inhibition, ARX mixing, majority gating, strided XOR, and gated XOR. |
| `non_diff_ml` | Non-differentiable ML utilities: `FloatShadowLayer` (floating-point shadow teacher for STE quantization), `SoftMISCVmLayer`/`HardMISCVmLayer` (microcode instruction set architecture), `MemristorLayer`, `KanervaSdmLayer`, `BloomMemoryLayer`, `ShiftRegisterDelayLayer`, `ButterflyPermuteLayer`, `Lut4Layer`, and `Eca1DLayer`. |

### Experimental Modules

| Module | Description |
| :--- | :--- |
| `mcp_harness` | *(unfinished / WIP)* MCP harness for LLM-managed network selection and mutation. |

## Examples

Three examples demonstrate different training paradigms:

| Example | Command | Description |
|---------|---------|-------------|
| `xor_binary_st` | `cargo run --example xor_binary_st` | Single-threaded evolutionary XOR training on a 3-layer binary network. |
| `xor_binary_mt` | `cargo run --example xor_binary_mt` | Multi-threaded evolutionary XOR training using isolated worker islands with atomic best-error tracking. |
| `xor_binary_wgpu` | `cargo run --example xor_binary_wgpu --features wgpu` | GPU-accelerated evolutionary search using WGPU shaders for batch mutation evaluation. |

## Clean ABI

Set up your network's layers.
```rust
struct NeuralNet {
    // in: [2 chunks 128 bits] -> out: [4 chunks 256 neurons]
    l0: BinarizedLayer<2, 256, 4>,
    // in: [4 chunks 256 bits] -> out: [2 chunks 128 neurons]
    l1: BinarizedLayer<4, 128, 2>,
    // in: [2 chunks 128 bits] -> out: [1 chunk   64 neurons]
    l2: BinarizedLayer<2, 64, 1>,
}
```

Then set up a full forward pass and mutation helper wrapper functions.
```rust
impl NeuralNet {
    fn new(mut seed: u64) -> Self {
        Self {
            l0: BinarizedLayer::new(&mut seed),
            l1: BinarizedLayer::new(&mut seed),
            l2: BinarizedLayer::new(&mut seed),
        }
    }
    fn full_forward(&mut self, inputs: [u64; 2]) -> u64 {
        let mut hidden0: [u64; 4] = [0; 4];
        let mut hidden1: [u64; 2] = [0; 2];
        let mut output: [u64; 1] = [0; 1];
        self.l0.forward(&inputs, &mut hidden0);
        self.l1.forward(&hidden0, &mut hidden1);
        self.l2.forward(&hidden1, &mut output);
        output[0]
    }
    fn full_mutate(&mut self, prng: u64, mutation_rate: u64) {
        self.l0.mutate(prng, mutation_rate);
        self.l1.mutate(prng, mutation_rate);
        self.l2.mutate(prng, mutation_rate);
    }
}
```

Then a loop with your own fitness, selection, and mutation strategies. See the examples for a complete picture.

## Design Principles

- **Zero external dependencies:** Built purely on Rust's `std`. Drop it into a workspace or heterogeneous cluster node without pulling in a dependency tree.
- **No floating-point in hot paths:** Forward propagation runs strictly on bitwise logic and integer thresholds (`u32` for binary STE layers, `i32` for ternary layers). Fixed-point state uses `FP_SHIFT = 16`.
- **Cache-line aligned (`#[repr(C, align(64))]`):** Layer structs are aligned to 64-byte boundaries for L1/L2 cache residency and linear, prefetcher-friendly memory sweeps.
- **Dual-bitplane ternary representation:** Ternary weights (`-1`, `0`, `+1`) packed into `(pos, neg)` `u64` bitmask pairs per neuron, alongside 2-bit packed trits (32 trits per `u64`).
- **Built for evolution and local plasticity:** Every layer supports seeded bitwise `mutate()` via `splitmix64`/`xorshift64`. `BinarizedSTELayer` additionally supports fixed-point Straight-Through Estimator (STE) updates and fast cloning via `ptr::copy_nonoverlapping`.

## License

Licensed under BSD 3-Clause License


## Auditing done for no-std

Installing a test no-std target for compiling
``` bash
rustup target add thumbv7em-none-eabihf
cargo check --no-default-features --target thumbv7em-none-eabihf
```

Quick compiler checking
```bash
cargo rustc --example no_std_checker --no-default-features --target thumbv7em-none-eabihf -- --emit=obj
```

Compiling to test for UB in Qemu
```bash
cargo rustc \
  --example no_std_checker \
  --no-default-features \
  --features no-std-qemu \
  --target thumbv7em-none-eabihf \
  -- -Clink-arg=-L. -Clink-arg=-Tlink.x
```

Run example in Qemu
```bash
qemu-system-arm \
  -cpu cortex-m4 \
  -machine mps2-an386 \
  -nographic \
  -semihosting-config enable=on,target=native \
  -kernel target/thumbv7em-none-eabihf/debug/examples/no_std_checker
```
