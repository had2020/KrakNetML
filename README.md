# KrakNetML

[![Crates.io](https://img.shields.io/crates/v/krak_net_ml.svg)](https://crates.io/crates/krak_net_ml)
[![Docs.rs](https://docs.rs/krak_net_ml/badge.svg)](https://docs.rs/krak_net_ml)
[![License](https://img.shields.io/crates/l/krak_net_ml.svg)](#license)

```bash
cargo add krak_net_ml
```

A zero-dependency, bitwise (binary & ternary) neural network framework in Rust. 

All forward passes and evolutionary training loops execute strictly on discrete integer arithmetic—`XOR`, `AND`, bit-shifts, masks, and hardware `POPCNT` (`count_ones`). Zero IEEE-754 floating-point MACs. Zero external crates beyond `std`.

## Core Architecture
* **Bitwise Execution Engine:** Replaces floating-point matrix multiplications with packed bit-vector operations (`u64`/`u128`), mapping directly to single-cycle ALU instructions and hardware population counts.
* **L1/L2 Friendly & Branchless:** Designed for linear memory access, minimal pointer indirection, and bitmask-based operations to keep the hardware prefetcher fed and avoid branch misprediction stalls.
* **Zero-Dependency:** Pure Rust (`std` only) for minimal compile times, tiny binaries, and trivial portability.

## Supported Layers

### Binary
* **STE (Straight-Through Estimator):** Bit-packed binary weights and activations using `XOR` + `POPCNT` (XNOR-Net style) dot products with discrete gradient approximation.

### Ternary (`-1, 0, +1`)
* **Spiking:** Event-driven integer accumulation and threshold-based firing.
* **Leaking:** Shift-based leaky integrate-and-fire (LIF) decay without floating-point multipliers.
* **Attention:** Discrete bitmasking and integer similarity scoring for sequence routing.
* **Scratchpad:** Stateful ternary memory cells for persistent context across forward passes.

## Training & Distributed Utilities
* **Evolutionary Loop:** Derivative-free optimization operating directly on discrete bit/trit states via bitwise mutation and crossover.
* **Serialization:** Zero-overhead binary model saving and loading.
* **Cluster Networking:** Built-in `std::net` helpers for serializing and streaming compact bit-packed models across computers for distributed evolutionary training.

## Examples
Running them 

Multi-threaded evolutionary training
```bash
cargo run --release --example xor_binary_mt
```
simplist single-threaded evolutionary training
```bash
cargo run --release --example xor_binary_st
```
Note single-threaded runs will take much longer, 
this crate is best when multi-threaded and cluster computed

cargo run --release --example xor_binary_st

## Clean ABI
Setup your network's layers.
```rust
struct NueralNet {
    // in: [2 chunks 128 bits] -> out: [4 chunks 256 neurons]
    l0: BinarizedSTELayer<2, 256, 4>,
    // in: [4 chunks 256 bits] -> out: [2 chunks 128 neurons]
    l1: BinarizedSTELayer<4, 128, 2>,
    // in: [2 chunks 128 bits] -> out: [1 chunk   64 neurons]
    l2: BinarizedSTELayer<2, 64, 1>,
}
```
Then setup a full forward pass, and muation helper wrapper functions.
```rust
impl NueralNet {
    fn new(mut seed: u64) -> Self {
        Self {
            l0: BinarizedSTELayer::new(&mut seed),
            l1: BinarizedSTELayer::new(&mut seed),
            l2: BinarizedSTELayer::new(&mut seed),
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
Then a loop with your own fittness, selection, mutation statedgys.
See the examples if you want to get a cleaner idea on that.

## Modules

| Module | Description |
| :--- | :--- |
| `binary_encoding` | Thermometer encoding/decoding, signed dual-bitplane encoding, L1 distance, and quantization. |
| `binary_ste_ml` | `BinarizedSTELayer` with fixed-point shadow weights (`FP_SHIFT`, `FP_ONE`, `CLAMP_MAX`, `CLAMP_MIN`), forward pass, STE backward approximation, mutation, and raw-memory duplication. |
| `ternary_encoding` | 2-bit packed ternary encoding/decoding, bitfield/tritfield operations (32 ternary neurons per `u64`), and strict thermometer decoding. |
| `ternary_ml` | Dual-bitplane spiking and attention layers: `TrinarizedSpikingLayer`, `TrinarizedLeakySpikingLayer` (LIF decay via `leak -= leak >> 2`), `TrinarizedAttentionLayer` (bitwise Q/K/V projections and dot-chunk scoring), and `TrinarizedScratchpadLayer` (bitwise conflict cancellation with `reset()`). |
| `prng_helpers` | Fast deterministic PRNGs and low-level primitives (`splitmix64`, `xorshift64`, `get_cycle_count`, `get_stack_ptr`). |
| `fs_net_helpers` | Raw binary model persistence (`save_to_file`, `load_from_file`) and TCP transport (`send_over_tcp`, `recv_over_tcp`) for cluster nodes. |

## Design Principles

- **Zero external dependencies:** Built purely on Rust's `std`. Drop it into a workspace or heterogeneous cluster node without pulling in a dependency tree.
- **No floating-point in hot paths:** Forward propagation runs strictly on bitwise logic and integer thresholds (`u32` for binary STE layers, `i32` for ternary layers). Fixed-point state uses `FP_SHIFT = 16`.
- **Cache-line aligned (`#[repr(C, align(64))]`):** Layer structs are aligned to 64-byte boundaries for L1/L2 cache residency and linear, prefetcher-friendly memory sweeps.
- **Dual-bitplane ternary representation:** Ternary weights (`-1`, `0`, `+1`) are packed into `(pos, neg)` `u64` bitmask pairs per neuron, alongside 2-bit packed trits (32 trits per `u64`).
- **Built for evolution and local plasticity:** Every layer supports seeded bitwise `mutate()` via `xorshift64`. `BinarizedSTELayer` additionally supports fixed-point Straight-Through Estimator (STE) updates and fast cloning via `ptr::copy_nonoverlapping`.

## License

Licensed under BSD 3-Clause License
