# KrakNetML

**KrakNetML** is a zero-dependency, bitwise neural network framework for Rust that operates entirely on discrete integer arithmetic, using XNOR-style population counts, dual-bitplane ternary encoding, and spiking neuron models — no floating-point multiply-accumulate (MAC) operations required.

> Previously named `NueralBinarizedRS`. Designed for embedded, low-latency, and cache-resident workloads where IEEE-754 floating point is undesirable or unavailable.

## Core Invariants

| Invariant | Detail |
|---|---|
| **Zero External Dependencies** | No external crates. The only dependency is the Rust standard library (`std`). |
| **No Floating-Point in Hot Paths** | All forward pass arithmetic uses bit-counts (`count_ones` / `POPCCNT`), bit-shifts, and bitmasks. Fixed-point math uses 16-bit fractional precision (`FP_SHIFT = 16`). |
| **64-Byte Alignment** | Core structs use `#[repr(C, align(64))]` for L1/L2 cache-line residency and linear prefetcher-friendly access. |
| **Dual-Bitplane Ternary Weights** | Ternary weights (`-1, 0, +1`) are packed into `(pos, neg)` bitmasks per neuron. Each weight is stored as `(u64, u64)`. |
| **Ternary Encoding Layout** | 2-bit packed trits: 32 trits per `u64`, stored as 2 bits per neuron index. |
| **Ternary LUT (64 bytes)** | A compile-time lookup table mapping `0..=64` to 4×2-bit packed trits in a single `u8` (32 trits total per byte). |
| **Thresholds** | Thresholds are stored as `u32` (binary STE layer) or `i32` (ternary layer), representing the number of matching bits required to trigger a spike. |

## Architecture Overview

### Module Map

| Module | Purpose |
|--------|---------|
| `binary_encoding` | Thermometer encoding/decoding, signed dual-bitplane encoding, L1 distance, quantization. |
| `ternary_encoding` | 2-bit packed trinary encoding/decoding, bitfield/bitfield ops, tritfield operations (64-bit word containing 32 trinary neurons), strict thermometer decoding. |
| `ternary_ml` | Core neural layers: `TrinarizedLeakySpikingLayer`, `TrinarizedSpikingLayer`, `TrinarizedAttentionLayer`, `TrinarizedScratchpadLayer`, mutation functions, forward propagation. |
| `binary_ste_ml` | Binary Straight-Through Estimator (STE) layer with shadow weights, forward pass, backward STE gradient approximation, mutation, duplication. Fixed-point constants (`FP_SHIFT`, `FP_ONE`, `CLAMP_MAX`/`CLAMP_MIN`). |
| `prng_helpers` | PRNG (`splitmix64`, `xorshift64`), cycle-count timers (`get_cycle_count`), stack pointer access (`get_stack_ptr`). |
| `fs_net_helpers` | File I/O (`save_to_file`, `load_from_file`), TCP network transport (`send_over_tcp`, `recv_over_tcp`). |

### Layer Catalog

| Layer | Description |
|-------|-------------|
| `BinarizedSTELayer` | Binary weight layer with Straight-Through Estimator (STE) backpropagation. Uses shadow weights in fixed-point for gradient approximation. Supports mutation-based weight updates and duplication for evolutionary search. |
| `TrinarizedLeakySpikingLayer` | Leaky integrate-and-fire spiking neuron layer with leak decay (`leak -= leak >> 2`), dual-bitplane ternary weights (`(u64, u64)`), and threshold-based spike emission. Supports weight mutation. |
| `TrinarizedSpikingLayer` | Simplified ternary spiking neuron layer with dual-bitplane weights and threshold-based firing. |
| `TrinarizedAttentionLayer` | Bitwise attention mechanism using Q/K/V projections with ternary encoding, dot-chunk similarity scoring, and masked value accumulation. |
| `TrinarizedScratchpadLayer` | Scratchpad memory with bitwise conflict cancellation, gate thresholds, read thresholds, and mutation-based weight updates. Supports `reset()` for clearing memory slots between sequences. |

### Training & Adaptation

The framework supports two training paradigms:

1. **STE-based backpropagation**: Used by `BinarizedSTELayer`. Uses shadow weights to approximate the gradient of the step function via straight-through estimation, with threshold adaptation during training.

2. **Evolutionary mutation**: Used by all layers via `mutate()` methods. Uses `xorshift64` PRNG with seeded state and bitwise XOR-masking for weight mutation. Thresholds are mutated via directional +/- adjustments clamped to valid ranges.

## Memory Layout & Alignment

All core structs use `#[repr(C, align(64))]`:
- `ForwardSTELayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>` — aligned to 64 bytes
- `TrainSTEState<IN_CHUNKS, OUT_NEURONS>` — boxed heap, aligned to 64 bytes
- `TrinarizedLeakySpikingLayer`, `TrinarizedSpikingLayer`, `TrinarizedAttentionLayer`, `TrinarizedScratchpadLayer` — all aligned to 64 bytes

The `BinarizedSTELayer` uses `std::alloc::alloc()` for shadow weights, avoiding `Vec` overhead. Duplication via `duplicate()` performs a raw memory copy using `ptr::copy_nonoverlapping`.

## Quick Start

```rust
use krak_net_ml::*;

// Create a binary STE layer (2 input chunks, 64 output neurons = 1 chunk)
let mut layer = BinarizedSTELayer::<2, 64, 1>::new(&mut 0xDEADBEEF);

// Forward pass
let inputs: [u64; 2] = [0b1010_1010, 0b1100_1100];
let mut outputs: [u64; 1] = [0];
layer.forward(&inputs, &mut outputs);

// Backward STE (with learning rate in fixed-point)
let learning_rate_fp = (0.1 * (FP_ONE as f32)) as i32;
let output_errors: [i32; 64] = [0; 64]; // propagate error signals
layer.backward_ste(&inputs, &output_errors, None, learning_rate_fp);

// Mutate for evolutionary search
layer.mutate(0x12345678, 1 << 10);
```

## Running the Example

```bash
cargo run --example xor_test
# Currently prints "TODO!" placeholder
```

## Tests

```bash
cargo test
# All tests pass (10 tests: thermometer encoding, tritfield ops, L1 distance, signed dual-bitplane encoding, etc.)
```
