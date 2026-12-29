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

use std::sync::mpsc;
use wgpu::util::DeviceExt;

use crate::binary_ml::BinarizedLayer;
use crate::prng_helpers::splitmix64;

/// 64 matches 1 AMD RDNA wavefront / 2 NVIDIA warps; test 128 or 256
const WG_SIZE: u32 = 64;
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
    dispatch_stride: u32, // num_workgroups.x * WG_SIZE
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

/// Persistent GPU arena + compiled pipeline construct once and reuse across generations
/// to avoid per-iteration shader compilation and VRAM allocation overhead.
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
    max_nets: usize,
    max_groups_x: u32,
}

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    WgpuSearchEngine<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn new(requested_max_nets: usize) -> Self {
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

        pollster::block_on(Self::init_async(requested_max_nets))
    }

    #[inline(always)]
    pub fn max_nets(&self) -> usize {
        self.max_nets
    }

    async fn init_async(requested_max_nets: usize) -> Self {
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
                dispatch_stride: WG_SIZE,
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

        let wgsl = build_wgsl_shader(IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bnn_fused_mutate_forward"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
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

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("krak_compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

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
            max_nets,
            max_groups_x: adapter_limits.max_compute_workgroups_per_dimension,
        }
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

    /// Zero-allocation variant: writes SoA outputs directly into a caller-owned arena slice.
    pub fn run_search_into(
        &self,
        base: &BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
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

        let total_groups = (num_nets as u32).div_ceil(WG_SIZE);
        let gx = total_groups.min(self.max_groups_x);
        let gy = total_groups.div_ceil(gx);
        assert!(
            gy <= self.max_groups_x,
            "dispatch exceeds 2D workgroup limit"
        );

        let params = SearchParams {
            num_nets: num_nets as u32,
            and_passes,
            do_mutate,
            thresh_prob_mask,
            base_seed_lo: base_seed as u32,
            base_seed_hi: (base_seed >> 32) as u32,
            dispatch_stride: gx * WG_SIZE,
            _pad: 0,
        };

        // Note: on native backends `write_buffer` allocates short-lived staging memory per call.
        // If calling with huge `base` every tick, replace with a persistent StagingBelt / MAP_WRITE buffer.
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(inputs));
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

        let slice = self.readback_buf.slice(..copy_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
        rx.recv()
            .expect("map channel closed")
            .expect("buffer map failed");

        {
            // wgpu 31: get_mapped_range returns Result<BufferView, ...>.
            let view = slice.get_mapped_range().expect("get_mapped_range failed");
            out_soa[..needed_u32].copy_from_slice(bytemuck::cast_slice(&view));
        }
        self.readback_buf.unmap();
    }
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

fn build_wgsl_shader(in_chunks: usize, out_neurons: usize, out_chunks: usize) -> String {
    let in_words = in_chunks * 2;
    let out_words = out_chunks * 2;
    let max_thresh = in_chunks * 64;
    let use_shared = in_words * 4 <= MAX_SHARED_INPUT_BYTES;

    let (input_decl, input_load_stmt, input_fn) = if use_shared {
        (
            format!("var<workgroup> s_inputs: array<u32, {in_words}u>;"),
            format!(
                "for (var i: u32 = local_idx; i < {in_words}u; i += {WG_SIZE}u) {{ s_inputs[i] = inputs[i]; }}\n    workgroupBarrier();"
            ),
            "fn load_input(idx: u32) -> u32 { return s_inputs[idx]; }",
        )
    } else {
        (
            String::new(),
            String::new(),
            "fn load_input(idx: u32) -> u32 { return inputs[idx]; }",
        )
    };

    format!(
        r#"
const IN_CHUNKS: u32 = {in_chunks}u;
const IN_WORDS: u32 = {in_words}u;
const OUT_NEURONS: u32 = {out_neurons}u;
const OUT_WORDS: u32 = {out_words}u;
const MAX_THRESH: i32 = {max_thresh}i;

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
@group(0) @binding(1) var<storage, read> inputs: array<u32>;
@group(0) @binding(2) var<storage, read> base_weights: array<u32>;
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

@compute @workgroup_size({WG_SIZE})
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
    if (params.do_mutate != 0u) {{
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
            let row_off = n * IN_WORDS;

            var acc0: u32 = 0u;
            var acc1: u32 = 0u;
            var acc2: u32 = 0u;
            var acc3: u32 = 0u;

            var c: u32 = 0u;
            while (c + 4u <= IN_CHUNKS) {{
                var m0 = vec2<u32>(0u, 0u);
                var m1 = vec2<u32>(0u, 0u);
                var m2 = vec2<u32>(0u, 0u);
                var m3 = vec2<u32>(0u, 0u);

                if (params.do_mutate != 0u) {{
                    m0 = vec2<u32>(0xffffffffu, 0xffffffffu);
                    m1 = vec2<u32>(0xffffffffu, 0xffffffffu);
                    m2 = vec2<u32>(0xffffffffu, 0xffffffffu);
                    m3 = vec2<u32>(0xffffffffu, 0xffffffffu);
                    for (var p: u32 = 0u; p < params.and_passes; p += 1u) {{
                        s0 = xorshift64(s0);
                        s1 = xorshift64(s1);
                        s2 = xorshift64(s2);
                        s3 = xorshift64(s3);
                        m0 = m0 & s0;
                        m1 = m1 & s1;
                        m2 = m2 & s2;
                        m3 = m3 & s3;
                    }}
                }}

                let idx = row_off + c * 2u;
                let w0 = vec2<u32>(base_weights[idx],      base_weights[idx + 1u]) ^ m0;
                let w1 = vec2<u32>(base_weights[idx + 2u], base_weights[idx + 3u]) ^ m1;
                let w2 = vec2<u32>(base_weights[idx + 4u], base_weights[idx + 5u]) ^ m2;
                let w3 = vec2<u32>(base_weights[idx + 6u], base_weights[idx + 7u]) ^ m3;

                let in_idx = c * 2u;
                let i0 = vec2<u32>(load_input(in_idx),      load_input(in_idx + 1u));
                let i1 = vec2<u32>(load_input(in_idx + 2u), load_input(in_idx + 3u));
                let i2 = vec2<u32>(load_input(in_idx + 4u), load_input(in_idx + 5u));
                let i3 = vec2<u32>(load_input(in_idx + 6u), load_input(in_idx + 7u));

                acc0 += countOneBits(~(i0.x ^ w0.x)) + countOneBits(~(i0.y ^ w0.y));
                acc1 += countOneBits(~(i1.x ^ w1.x)) + countOneBits(~(i1.y ^ w1.y));
                acc2 += countOneBits(~(i2.x ^ w2.x)) + countOneBits(~(i2.y ^ w2.y));
                acc3 += countOneBits(~(i3.x ^ w3.x)) + countOneBits(~(i3.y ^ w3.y));
                c += 4u;
            }}

            while (c < IN_CHUNKS) {{
                var m0 = vec2<u32>(0u, 0u);
                if (params.do_mutate != 0u) {{
                    m0 = vec2<u32>(0xffffffffu, 0xffffffffu);
                    for (var p: u32 = 0u; p < params.and_passes; p += 1u) {{
                        s0 = xorshift64(s0);
                        m0 = m0 & s0;
                    }}
                }}
                let idx = row_off + c * 2u;
                let w0 = vec2<u32>(base_weights[idx], base_weights[idx + 1u]) ^ m0;
                let in_idx = c * 2u;
                let i0 = vec2<u32>(load_input(in_idx), load_input(in_idx + 1u));
                acc0 += countOneBits(~(i0.x ^ w0.x)) + countOneBits(~(i0.y ^ w0.y));
                c += 1u;
            }}

            var new_t: u32 = base_thresholds[n];
            if (params.do_mutate != 0u) {{
                s0 = xorshift64(s0);
                let do_t = select(0i, 1i, (s0.x & params.thresh_prob_mask) == 0u);
                let dir = i32((s0.y >> 31u) << 1u) - 1i;
                let delta = dir * do_t;
                new_t = u32(clamp(i32(new_t) + delta, 0i, MAX_THRESH));
            }}

            let popcnt = (acc0 + acc1) + (acc2 + acc3);
            packed |= select(0u, 1u, popcnt >= new_t) << bit;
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
