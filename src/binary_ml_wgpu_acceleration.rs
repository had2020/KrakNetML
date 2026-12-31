//! # Binary ML GPU Acceleration
//!
//! GPU-accelerated mutation and forward-pass search for binary neural networks.
//!
//! This module provides a zero-cost abstraction over WebGPU compute shaders for
//! performing fused mutation + forward evaluation of binary neural network layers.
//! It is designed to batch-search through multiple mutated versions of a base layer
//! in a single GPU dispatch, leveraging the WGPU backend.
//!
//! ## Architecture
//!
//! The module centers on three core components:
//!
//! - [`WgpuSearchEngine`]: Persistent GPU arena that holds the compiled compute
//!   pipeline, buffer allocations, and bind groups. Construct once and reuse across
//!   generations to avoid per-iteration shader compilation and VRAM allocation overhead.
//!
//! - [`RawSearchResult`]: Holds the original network plus flat Structure-of-Arrays
//!   outputs for every mutation. Supports per-layer reconstruction via
//!   [`RawSearchResult::reconstruct_net`], which zero-cost rebuilds any mutated
//!   network from the SoA outputs.
//!
//! - `build_wgsl_shader`: Dynamically generates WGSL source from const generic
//!   parameters, choosing between shared-memory (fast) or indirect access patterns.
//!
//! ## Performance Characteristics
//!
//! - Warp size is fixed at 64 (`WG_SIZE`), matching AMD RDNA or two NVIDIA warps.
//! - Shared memory is used when input fits within 16 KiB (`MAX_SHARED_INPUT_BYTES`).
//! - Results are returned as a Structure-of-Arrays layout for efficient downstream access.
//! - Readback uses `MapRead` + `mpsc::channel` for async-safe buffer mapping.
//!
//! ## Usage
//!
//! ```rust no_run
//! // Requires the "wgpu" feature gate.
//! use krak_net_ml::binary_ml_wgpu_acceleration::WgpuSearchEngine;
//!
//! let engine = WgpuSearchEngine::<16, 64, 1>::new(1024);
//! // ... use engine.run_search(...) ...
//! ```

//!

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::binary_ml::BinarizedLayer;
use crate::prng_helpers::splitmix64;

/// Candidate workgroup sizes to benchmark during init (covers NVIDIA warps, AMD RDNA Wave32/64, Apple SIMD32).
const CANDIDATE_WG_SIZES: [u32; 4] = [32, 64, 128, 256];
/// WebGPU guaranteed minimum `max_compute_workgroup_storage_size`.
const MAX_SHARED_INPUT_BYTES: usize = 16_384;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SearchParams {
    num_nets: u32,
    and_passes: u32,
    do_mutate: u32,
    thresh_prob_mask: u32,
    base_seed_lo: u32,
    base_seed_hi: u32,
    dispatch_stride: u32, // num_workgroups.x * wg_size
    _pad: u32,            // 32 bytes total (16-byte uniform aligned)
}

pub struct RawSearchResult<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    pub original: BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    pub base_seed: u64,
    pub mutation_rate: u64,
    pub num_nets: usize,
    /// Layout: `outputs_soa[out_word * num_nets + net_idx]`, where
    /// `out_word = out_c * 2` is the low 32 bits and `out_c * 2 + 1` is the high 32 bits.
    pub outputs_soa: Vec<u32>,
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    RawSearchResult<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    #[inline(always)]
    pub fn output_chunk(&self, net_idx: usize, out_c: usize) -> u64 {
        let base_w = out_c * 2;
        let lo = self.outputs_soa[base_w * self.num_nets + net_idx] as u64;
        let hi = self.outputs_soa[(base_w + 1) * self.num_nets + net_idx] as u64;
        lo | (hi << 32)
    }

    /// Contiguous slice of all `num_nets` outputs for a single 32-bit output word (L1-prefetcher friendly).
    #[inline(always)]
    pub fn output_word_slice(&self, out_word: usize) -> &[u32] {
        let start = out_word * self.num_nets;
        &self.outputs_soa[start..start + self.num_nets]
    }

    #[inline(always)]
    pub fn output_layer(&self, net_idx: usize) -> [u64; OUT_CHUNKS] {
        let mut out = [0u64; OUT_CHUNKS];
        for c in 0..OUT_CHUNKS {
            out[c] = self.output_chunk(net_idx, c);
        }
        out
    }

    #[inline(always)]
    pub fn seed_for(&self, net_idx: usize) -> u64 {
        let mut s = self.base_seed.wrapping_add(net_idx as u64);
        splitmix64(&mut s)
    }

    /// Reconstructs the exact mutated network for `net_idx` on CPU (zero VRAM/PCIe cost).
    #[inline]
    pub fn reconstruct_net(
        &self,
        net_idx: usize,
    ) -> BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS> {
        let mut net = self.original;
        net.mutate(self.seed_for(net_idx), self.mutation_rate);
        net
    }
}

/// Persistent GPU arena + auto-tuned compiled pipeline.
/// Construct once and reuse across generations to avoid per-iteration shader compilation and VRAM allocation.
pub struct WgpuSearchEngine<
    const IN_CHUNKS: usize,
    const OUT_NEURONS: usize,
    const OUT_CHUNKS: usize,
> {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    inputs_buf: wgpu::Buffer,
    base_weights_buf: wgpu::Buffer,
    base_thresh_buf: wgpu::Buffer,
    outputs_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    map_status: Arc<AtomicU8>,
    max_nets: usize,
    max_groups_x: u32,
    wg_size: u32,
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    WgpuSearchEngine<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    /// Initializes the engine and benchmarks candidate workgroup sizes to select the fastest wave size.
    pub fn new(requested_max_nets: usize) -> Self {
        Self::assert_const_invariants();
        pollster::block_on(Self::init_async(requested_max_nets, None))
    }

    /// Initializes the engine with an explicit workgroup size (skips auto-tuning).
    pub fn new_with_wg_size(requested_max_nets: usize, wg_size: u32) -> Self {
        Self::assert_const_invariants();
        assert!(
            wg_size > 0 && wg_size.is_power_of_two(),
            "wg_size must be a non-zero power of two"
        );
        pollster::block_on(Self::init_async(requested_max_nets, Some(wg_size)))
    }

    #[inline(always)]
    fn assert_const_invariants() {
        const {
            assert!(
                cfg!(target_endian = "little"),
                "u64 -> [u32; 2] zero-copy upload requires little-endian target"
            );
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            );
            assert!(
                IN_CHUNKS >= 1 && OUT_CHUNKS >= 1,
                "zero-sized layer unsupported"
            );
        }
    }

    #[inline(always)]
    pub fn max_nets(&self) -> usize {
        self.max_nets
    }

    #[inline(always)]
    pub fn wg_size(&self) -> u32 {
        self.wg_size
    }

    async fn init_async(requested_max_nets: usize, forced_wg_size: Option<u32>) -> Self {
        // wgpu 31: Instance::new takes InstanceDescriptor by value.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .expect("no suitable GPU adapter found");

        // Request adapter limits instead of wgpu's 128 MiB storage / 256 MiB buffer defaults.
        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("krak-net-ml-search"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter_limits.clone(),
                default_queue: wgpu::QueueDescriptor { label: None },
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .expect("failed to create wgpu device");

        let bytes_per_net_out = (OUT_CHUNKS * 8) as u64;
        let max_bind_bytes = adapter_limits
            .max_storage_buffer_binding_size
            .min(adapter_limits.max_buffer_size);
        let hardware_cap = (max_bind_bytes / bytes_per_net_out) as usize;
        let max_nets = requested_max_nets.min(hardware_cap).max(1);
        let max_out_bytes = (max_nets as u64) * bytes_per_net_out;

        let in_bytes = (IN_CHUNKS * 8) as u64;
        let weight_bytes = (OUT_NEURONS * IN_CHUNKS * 8) as u64;
        let thresh_bytes = (OUT_NEURONS * 4) as u64;

        assert!(
            weight_bytes <= max_bind_bytes,
            "layer weights exceed max_storage_buffer_binding_size"
        );

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("search_params"),
            contents: bytemuck::bytes_of(&SearchParams {
                num_nets: 0,
                and_passes: 2,
                do_mutate: 0,
                thresh_prob_mask: 3,
                base_seed_lo: 0,
                base_seed_hi: 0,
                dispatch_stride: 64,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let inputs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inputs"),
            size: in_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let base_weights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("base_weights"),
            size: weight_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let base_thresh_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("base_thresholds"),
            size: thresh_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let outputs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("outputs_soa"),
            size: max_out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("outputs_readback"),
            size: max_out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("krak_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("krak_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inputs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: base_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: base_thresh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: outputs_buf.as_entire_binding(),
                },
            ],
        });

        // wgpu 31: bind_group_layouts elements are Option<&BindGroupLayout>, plus immediate_size.
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("krak_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let max_groups_x = adapter_limits.max_compute_workgroups_per_dimension;
        let max_wg_x = adapter_limits
            .max_compute_workgroup_size_x
            .min(adapter_limits.max_compute_invocations_per_workgroup);

        let (wg_size, pipeline) = match forced_wg_size {
            Some(wg) => {
                assert!(
                    wg <= max_wg_x,
                    "requested wg_size {wg} exceeds adapter limit {max_wg_x}"
                );
                let p = compile_pipeline(
                    &device,
                    &pipeline_layout,
                    IN_CHUNKS,
                    OUT_NEURONS,
                    OUT_CHUNKS,
                    wg,
                );
                (wg, p)
            }
            None => autotune_wg_size(
                &device,
                &queue,
                &pipeline_layout,
                &bind_group,
                &params_buf,
                IN_CHUNKS,
                OUT_NEURONS,
                OUT_CHUNKS,
                max_nets,
                max_groups_x,
                max_wg_x,
            ),
        };

        Self {
            device,
            queue,
            pipeline,
            bind_group,
            params_buf,
            inputs_buf,
            base_weights_buf,
            base_thresh_buf,
            outputs_buf,
            readback_buf,
            map_status: Arc::new(AtomicU8::new(0)),
            max_nets,
            max_groups_x,
            wg_size,
        }
    }

    /// Uploads `base` weights and thresholds to VRAM.
    /// Call once per generation when `base` changes to avoid redundant PCIe transfers.
    pub fn upload_base(&self, base: &BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>) {
        self.queue.write_buffer(
            &self.base_weights_buf,
            0,
            bytemuck::cast_slice(base.weights.as_flattened()),
        );
        self.queue.write_buffer(
            &self.base_thresh_buf,
            0,
            bytemuck::cast_slice(&base.thresholds),
        );
    }

    /// Uploads `base` and `inputs`, runs `num_nets` fused mutation+forward passes on GPU,
    /// and returns every output layer result alongside the original network.
    pub fn run_search(
        &self,
        base: &BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
        inputs: &[u64; IN_CHUNKS],
        base_seed: u64,
        mutation_rate: u64,
        num_nets: usize,
    ) -> RawSearchResult<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS> {
        let mut outputs_soa = vec![0u32; num_nets * OUT_CHUNKS * 2];
        self.run_search_into(
            base,
            inputs,
            base_seed,
            mutation_rate,
            num_nets,
            &mut outputs_soa,
        );

        RawSearchResult {
            original: *base,
            base_seed,
            mutation_rate,
            num_nets,
            outputs_soa,
        }
    }

    /// Zero-allocation variant: uploads `base` + `inputs` and writes SoA outputs into `out_soa`.
    pub fn run_search_into(
        &self,
        base: &BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
        inputs: &[u64; IN_CHUNKS],
        base_seed: u64,
        mutation_rate: u64,
        num_nets: usize,
        out_soa: &mut [u32],
    ) {
        self.upload_base(base);
        self.run_search_cached_base(inputs, base_seed, mutation_rate, num_nets, out_soa);
    }

    /// Zero-allocation variant assuming `upload_base` was already called for the current generation.
    pub fn run_search_cached_base(
        &self,
        inputs: &[u64; IN_CHUNKS],
        base_seed: u64,
        mutation_rate: u64,
        num_nets: usize,
        out_soa: &mut [u32],
    ) {
        assert!(num_nets > 0 && num_nets <= self.max_nets);
        let needed_u32 = num_nets * OUT_CHUNKS * 2;
        assert!(out_soa.len() >= needed_u32);

        let do_mutate = (mutation_rate != 0) as u32;
        let and_passes = if mutation_rate == 0 {
            0
        } else {
            (mutation_rate.leading_zeros() + 2).min(10)
        };
        let thresh_prob_mask = if and_passes == 0 {
            0
        } else {
            (1u32 << and_passes) - 1
        };

        let (gx, gy) = dispatch_dims(num_nets as u32, self.wg_size, self.max_groups_x);

        let params = SearchParams {
            num_nets: num_nets as u32,
            and_passes,
            do_mutate,
            thresh_prob_mask,
            base_seed_lo: base_seed as u32,
            base_seed_hi: (base_seed >> 32) as u32,
            dispatch_stride: gx * self.wg_size,
            _pad: 0,
        };

        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(inputs));

        let copy_bytes = (needed_u32 * 4) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("krak_encoder"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("krak_search_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        encoder.copy_buffer_to_buffer(&self.outputs_buf, 0, &self.readback_buf, 0, copy_bytes);
        self.queue.submit(Some(encoder.finish()));

        // Zero-allocation readback synchronization.
        self.map_status.store(0, Ordering::Relaxed);
        let status = Arc::clone(&self.map_status);
        let slice = self.readback_buf.slice(..copy_bytes);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            status.store(if res.is_ok() { 1 } else { 2 }, Ordering::Release);
        });

        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");

        assert_eq!(
            self.map_status.load(Ordering::Acquire),
            1,
            "buffer map failed"
        );

        {
            // wgpu 31: get_mapped_range returns Result<BufferView, ...>.
            let view = slice.get_mapped_range().expect("get_mapped_range failed");
            out_soa[..needed_u32].copy_from_slice(bytemuck::cast_slice(&view));
        }
        self.readback_buf.unmap();
    }
}

#[inline(always)]
fn dispatch_dims(num_nets: u32, wg_size: u32, max_groups_x: u32) -> (u32, u32) {
    let total_groups = num_nets.div_ceil(wg_size);
    let gx = total_groups.min(max_groups_x);
    let gy = total_groups.div_ceil(gx);
    assert!(gy <= max_groups_x, "dispatch exceeds 2D workgroup limit");
    (gx, gy)
}

fn compile_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    in_chunks: usize,
    out_neurons: usize,
    out_chunks: usize,
    wg_size: u32,
) -> wgpu::ComputePipeline {
    let wgsl = build_wgsl_shader(in_chunks, out_neurons, out_chunks, wg_size);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bnn_fused_mutate_forward"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });

    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("krak_compute_pipeline"),
        layout: Some(pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn autotune_wg_size(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline_layout: &wgpu::PipelineLayout,
    bind_group: &wgpu::BindGroup,
    params_buf: &wgpu::Buffer,
    in_chunks: usize,
    out_neurons: usize,
    out_chunks: usize,
    max_nets: usize,
    max_groups_x: u32,
    max_wg_x: u32,
) -> (u32, wgpu::ComputePipeline) {
    // Use enough nets to saturate all CUs/SMs without stalling init.
    let bench_nets = max_nets.min(65_536) as u32;
    let mut best: Option<(u32, wgpu::ComputePipeline, std::time::Duration)> = None;

    for wg_size in CANDIDATE_WG_SIZES {
        if wg_size > max_wg_x {
            continue;
        }

        let pipeline = compile_pipeline(
            device,
            pipeline_layout,
            in_chunks,
            out_neurons,
            out_chunks,
            wg_size,
        );
        let (gx, gy) = dispatch_dims(bench_nets, wg_size, max_groups_x);
        let params = SearchParams {
            num_nets: bench_nets,
            and_passes: 4,
            do_mutate: 1,
            thresh_prob_mask: 15,
            base_seed_lo: 0x1234_5678,
            base_seed_hi: 0x9abc_def0,
            dispatch_stride: gx * wg_size,
            _pad: 0,
        };
        queue.write_buffer(params_buf, 0, bytemuck::bytes_of(&params));

        // 1 warmup dispatch to wake clocks / populate instruction caches.
        dispatch_bench_pass(device, queue, &pipeline, bind_group, gx, gy);

        // 3 timed dispatches (pure GPU compute, no PCIe readback).
        let start = Instant::now();
        for _ in 0..3 {
            dispatch_bench_pass(device, queue, &pipeline, bind_group, gx, gy);
        }
        let elapsed = start.elapsed();

        if best.as_ref().is_none_or(|(_, _, best_t)| elapsed < *best_t) {
            best = Some((wg_size, pipeline, elapsed));
        }
    }

    let (best_wg, best_pipeline, _) = best.expect("no valid candidate workgroup size for adapter");
    (best_wg, best_pipeline)
}

fn dispatch_bench_pass(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    gx: u32,
    gy: u32,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("krak_autotune_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("krak_autotune_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    queue.submit(Some(encoder.finish()));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed during autotune");
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_wgsl_shader(
    in_chunks: usize,
    out_neurons: usize,
    out_chunks: usize,
    wg_size: u32,
) -> String {
    let out_words = out_chunks * 2;
    let max_thresh = in_chunks * 64;
    let use_shared = in_chunks * 8 <= MAX_SHARED_INPUT_BYTES;

    let (input_decl, input_load_stmt, input_fn) = if use_shared {
        (
            format!("var<workgroup> s_inputs: array<vec2<u32>, {in_chunks}u>;"),
            format!(
                "for (var i: u32 = local_idx; i < {in_chunks}u; i += {wg_size}u) {{ s_inputs[i] = inputs[i]; }}\n    workgroupBarrier();"
            ),
            "fn load_input(c: u32) -> vec2<u32> { return s_inputs[c]; }",
        )
    } else {
        (
            String::new(),
            String::new(),
            "fn load_input(c: u32) -> vec2<u32> { return inputs[c]; }",
        )
    };

    format!(
        r#"
const IN_CHUNKS: u32 = {in_chunks}u;
const OUT_NEURONS: u32 = {out_neurons}u;
const OUT_WORDS: u32 = {out_words}u;
const MAX_THRESH_U32: u32 = {max_thresh}u;
const MAX_THRESH_I32: i32 = {max_thresh}i;

struct SearchParams {{
    num_nets: u32,
    and_passes: u32,
    do_mutate: u32,
    thresh_prob_mask: u32,
    base_seed_lo: u32,
    base_seed_hi: u32,
    dispatch_stride: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> params: SearchParams;
@group(0) @binding(1) var<storage, read> inputs: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> base_weights: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> base_thresholds: array<u32>;
@group(0) @binding(4) var<storage, read_write> outputs_soa: array<u32>;

{input_decl}

{input_fn}

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {{
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}}

// Exact wrapping u64 * u64 mod 2^64 via 16-bit limbs (no native u64 required).
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {{
    let a0 = a.x & 0xffffu;
    let a1 = a.x >> 16u;
    let b0 = b.x & 0xffffu;
    let b1 = b.x >> 16u;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi_from_lo = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);

    let hi = hi_from_lo + a.x * b.y + a.y * b.x;
    return vec2<u32>(lo, hi);
}}

fn splitmix64(state: ptr<function, vec2<u32>>) -> vec2<u32> {{
    let next = add64(*state, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    *state = next;
    var z = next;
    let z_r30 = vec2<u32>((z.x >> 30u) | (z.y << 2u), z.y >> 30u);
    z = mul64(z ^ z_r30, vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    let z_r27 = vec2<u32>((z.x >> 27u) | (z.y << 5u), z.y >> 27u);
    z = mul64(z ^ z_r27, vec2<u32>(0x133111ebu, 0x94d049bbu));
    let z_r31 = vec2<u32>((z.x >> 31u) | (z.y << 1u), z.y >> 31u);
    return z ^ z_r31;
}}

// Standard Marsaglia xorshift64 (13, 7, 17). Swap shifts if prng_helpers differs.
fn xorshift64(x_in: vec2<u32>) -> vec2<u32> {{
    var x = x_in;
    x = vec2<u32>(
        x.x ^ (x.x << 13u),
        x.y ^ ((x.y << 13u) | (x.x >> 19u)),
    );
    x = vec2<u32>(
        x.x ^ ((x.x >> 7u) | (x.y << 25u)),
        x.y ^ (x.y >> 7u),
    );
    x = vec2<u32>(
        x.x ^ (x.x << 17u),
        x.y ^ ((x.y << 17u) | (x.x >> 15u)),
    );
    return x;
}}

fn xor_popcnt64(a: vec2<u32>, b: vec2<u32>) -> u32 {{
    let d = a ^ b;
    return countOneBits(d.x) + countOneBits(d.y);
}}

@compute @workgroup_size({wg_size})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {{
    {input_load_stmt}

    let net_id = gid.y * params.dispatch_stride + gid.x;
    if (net_id >= params.num_nets) {{
        return;
    }}

    var s0 = vec2<u32>(1u, 0u);
    var s1 = vec2<u32>(1u, 0u);
    var s2 = vec2<u32>(1u, 0u);
    var s3 = vec2<u32>(1u, 0u);

    // Warp-uniform gate: zero divergence across all lanes.
    let mutating = params.do_mutate != 0u;
    if (mutating) {{
        var deriv = add64(
            vec2<u32>(params.base_seed_lo, params.base_seed_hi),
            vec2<u32>(net_id, 0u),
        );
        let prng = splitmix64(&deriv);
        var seed = vec2<u32>(prng.x | 1u, prng.y);
        let p0 = splitmix64(&seed);
        let p1 = splitmix64(&seed);
        let p2 = splitmix64(&seed);
        let p3 = splitmix64(&seed);
        s0 = vec2<u32>(p0.x | 1u, p0.y);
        s1 = vec2<u32>(p1.x | 1u, p1.y);
        s2 = vec2<u32>(p2.x | 1u, p2.y);
        s3 = vec2<u32>(p3.x | 1u, p3.y);
    }}

    for (var out_w: u32 = 0u; out_w < OUT_WORDS; out_w += 1u) {{
        var packed: u32 = 0u;
        let base_n = out_w * 32u;

        for (var bit: u32 = 0u; bit < 32u; bit += 1u) {{
            let n = base_n + bit;
            let row_off = n * IN_CHUNKS;

            var acc0: u32 = 0u;
            var acc1: u32 = 0u;
            var acc2: u32 = 0u;
            var acc3: u32 = 0u;

            var c: u32 = 0u;

            if (mutating) {{
                while (c + 4u <= IN_CHUNKS) {{
                    s0 = xorshift64(s0);
                    s1 = xorshift64(s1);
                    s2 = xorshift64(s2);
                    s3 = xorshift64(s3);
                    var m0 = s0;
                    var m1 = s1;
                    var m2 = s2;
                    var m3 = s3;

                    for (var p: u32 = 1u; p < params.and_passes; p += 1u) {{
                        s0 = xorshift64(s0);
                        s1 = xorshift64(s1);
                        s2 = xorshift64(s2);
                        s3 = xorshift64(s3);
                        m0 = m0 & s0;
                        m1 = m1 & s1;
                        m2 = m2 & s2;
                        m3 = m3 & s3;
                    }}

                    let idx = row_off + c;
                    acc0 += xor_popcnt64(load_input(c),      base_weights[idx]      ^ m0);
                    acc1 += xor_popcnt64(load_input(c + 1u), base_weights[idx + 1u] ^ m1);
                    acc2 += xor_popcnt64(load_input(c + 2u), base_weights[idx + 2u] ^ m2);
                    acc3 += xor_popcnt64(load_input(c + 3u), base_weights[idx + 3u] ^ m3);
                    c += 4u;
                }}

                while (c < IN_CHUNKS) {{
                    s0 = xorshift64(s0);
                    var m0 = s0;
                    for (var p: u32 = 1u; p < params.and_passes; p += 1u) {{
                        s0 = xorshift64(s0);
                        m0 = m0 & s0;
                    }}
                    acc0 += xor_popcnt64(load_input(c), base_weights[row_off + c] ^ m0);
                    c += 1u;
                }}
            }} else {{
                while (c + 4u <= IN_CHUNKS) {{
                    let idx = row_off + c;
                    acc0 += xor_popcnt64(load_input(c),      base_weights[idx]);
                    acc1 += xor_popcnt64(load_input(c + 1u), base_weights[idx + 1u]);
                    acc2 += xor_popcnt64(load_input(c + 2u), base_weights[idx + 2u]);
                    acc3 += xor_popcnt64(load_input(c + 3u), base_weights[idx + 3u]);
                    c += 4u;
                }}

                while (c < IN_CHUNKS) {{
                    acc0 += xor_popcnt64(load_input(c), base_weights[row_off + c]);
                    c += 1u;
                }}
            }}

            var new_t: u32 = base_thresholds[n];
            if (mutating) {{
                s0 = xorshift64(s0);
                let delta = select(
                    0i,
                    select(-1i, 1i, (s0.y >> 31u) != 0u),
                    (s0.x & params.thresh_prob_mask) == 0u,
                );
                new_t = u32(clamp(i32(new_t) + delta, 0i, MAX_THRESH_I32));
            }}

            let xor_popcnt = (acc0 + acc1) + (acc2 + acc3);
            let xnor_popcnt = MAX_THRESH_U32 - xor_popcnt;
            packed |= select(0u, 1u, xnor_popcnt >= new_t) << bit;
        }}

        // Coalesced 128-byte-aligned SoA store across warp lanes.
        outputs_soa[out_w * params.num_nets + net_id] = packed;
    }}
}}
"#
    )
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;

    #[test]
    fn gpu_matches_cpu_exact() {
        let mut init_seed = 0xDEAD_BEEF_CAFE_BABEu64;
        let base = BinarizedLayer::<16, 64, 1>::new(&mut init_seed);
        let inputs = [0xA5A5_5A5A_1234_5678u64; 16];

        let engine = WgpuSearchEngine::<16, 64, 1>::new(1024);
        let res = engine.run_search(&base, &inputs, 42, 0x00FF_0000, 1024);

        for i in 0..res.num_nets {
            let mut cpu_out = [0u64; 1];
            res.reconstruct_net(i).forward(&inputs, &mut cpu_out);
            assert_eq!(res.output_layer(i), cpu_out, "mismatch at net {i}");
        }
    }
}
