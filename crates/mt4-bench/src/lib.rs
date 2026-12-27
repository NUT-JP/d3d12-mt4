//! Metal 4 vs Metal 3 serial-fence A/B microbenchmark and parity verifier.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::time::Instant;

use mt4_hal::{
    ArgumentTableDescriptor, ColorAttachmentPassDesc, HalError, Mt4ArgumentTable, Mt4Buffer,
    Mt4CommandAllocator, Mt4CommandBuffer, Mt4CommandQueue, Mt4ComputePipeline, Mt4CounterHeap,
    Mt4CounterHeapType, Mt4Device, Mt4Library, Mt4LoadAction, Mt4PixelFormat, Mt4PrimitiveTopologyClass,
    Mt4PrimitiveType, Mt4RenderPipeline, Mt4RenderStages, Mt4ResidencySet, Mt4ResourceOptions,
    Mt4SharedEvent, Mt4Stages, Mt4StorageMode, Mt4StoreAction, Mt4Texture, Mt4TextureType,
    Mt4TextureUsage, Mt4VertexFormat, Mt4VertexStepFunction, Mt4VisibilityOptions,
    RenderColorAttachmentDesc, RenderPassDesc, RenderPipelineDescriptor, TextureDescriptor,
    VertexAttributeDesc, VertexBufferLayoutDesc,
};
use mt4_sys::{Mt4Origin, Mt4ScissorRect, Mt4Size, Mt4Viewport};

pub const BENCH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct PassParams {
    uint lane;
    uint pass_idx;
    uint seed_lo;
    uint seed_hi;
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
};

static inline uint hash_mix(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

kernel void bench_compute_pass(
    device const uint *in_pixels [[buffer(0)]],
    device uint *out_pixels [[buffer(1)]],
    constant PassParams &params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height) return;
    uint idx = gid.y * params.width + gid.x;
    uint prev = (params.pass_idx == 0u)
        ? (params.seed_lo ^ (params.seed_hi * 0x9e3779b9u) ^ (params.lane * 0x85ebca6bu))
        : in_pixels[idx];
    uint h = prev ^ (idx * 0x27d4eb2du) ^ (params.pass_idx * 0x165667b1u);
    for (uint i = 0; i < 8u; ++i) {
        h = hash_mix(h + i * 0x9e3779b9u + params.seed_lo);
    }
    uint r = h & 0xffu;
    uint g = (h >> 8) & 0xffu;
    uint b = (h >> 16) & 0xffu;
    uint a = 0xffu;
    out_pixels[idx] = r | (g << 8) | (b << 16) | (a << 24);
}

struct VsIn {
    float2 pos [[attribute(0)]];
    float2 uv  [[attribute(1)]];
};

struct VsOut {
    float4 pos [[position]];
    float2 uv;
};

vertex VsOut vs_quad(VsIn in [[stage_in]]) {
    VsOut out;
    out.pos = float4(in.pos, 0.0, 1.0);
    out.uv = in.uv;
    return out;
}

struct FsOut {
    float4 color0 [[color(0)]];
    float4 color1 [[color(1)]];
};

fragment FsOut fs_bench_pass(
    VsOut in [[stage_in]],
    constant PassParams &params [[buffer(2)]],
    texture2d<float> src_tex [[texture(0)]])
{
    uint2 coord = clamp(uint2(in.pos.xy), uint2(0), uint2(params.width - 1u, params.height - 1u));
    float4 c = src_tex.read(coord);
    uint r = uint(c.r * 255.0 + 0.5) & 0xffu;
    uint g = uint(c.g * 255.0 + 0.5) & 0xffu;
    uint b = uint(c.b * 255.0 + 0.5) & 0xffu;

    uint tweak = (params.pass_idx * 17u + params.lane * 31u + (params.seed_lo & 0xffu)) & 0xffu;
    uint nr = (r ^ tweak) & 0xffu;
    uint ng = ((g + 13u + (params.pass_idx & 0x1fu)) & 0xffu);
    uint nb = ((b ^ ((r + g) & 0xffu)) & 0xffu);

    FsOut out;
    out.color0 = float4(float(nr) / 255.0, float(ng) / 255.0, float(nb) / 255.0, 1.0);
    out.color1 = float4(float(nb) / 255.0, float(nr) / 255.0, float(ng) / 255.0, 1.0);
    return out;
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct M3HostInfoRaw {
    ncpu: u32,
    active_cpus: u32,
    load_1m: f64,
    load_5m: f64,
    load_15m: f64,
    thermal_state: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct M3FrameTimingRaw {
    cpu_encode_ns: u64,
    gpu_submit_wait_ns: u64,
    total_ns: u64,
    gpu_hw_ms: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct PassParams {
    lane: u32,
    pass_idx: u32,
    seed_lo: u32,
    seed_hi: u32,
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

const PARAM_STRIDE: usize = 256;

#[repr(C)]
struct M3ContextOpaque {
    _unused: [u8; 0],
}

extern "C" {
    fn m3_query_host_info(out_info: *mut M3HostInfoRaw);
    fn m3_mach_timebase(out_numer: *mut u32, out_denom: *mut u32);
    fn m3_context_create(
        msl_source: *const c_char,
        width: u32,
        height: u32,
        max_lanes: u32,
        max_passes: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut M3ContextOpaque;
    fn m3_context_destroy(ctx: *mut M3ContextOpaque);
    fn m3_run_frame(
        ctx: *mut M3ContextOpaque,
        seed: u64,
        passes: u32,
        lanes: u32,
        record_hw_timestamps: bool,
        out_timing: *mut M3FrameTimingRaw,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;
    fn m3_readback_lane(
        ctx: *const M3ContextOpaque,
        lane: u32,
        out_len: *mut usize,
    ) -> *const u8;
    fn m3_transient_storage_mode(ctx: *const M3ContextOpaque) -> u32;
}

fn cstr_from_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[inline]
pub fn lane_passes(lane: u32, total_passes: u32, lanes: u32) -> u32 {
    let base = total_passes / lanes;
    let rem = total_passes % lanes;
    base + u32::from(lane < rem)
}

#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub runs: usize,
    pub warmup: usize,
    pub passes: u32,
    pub threads: u32,
    pub width: u32,
    pub height: u32,
    pub profile_breakdown: bool,
    pub base_seed: u64,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            runs: 5,
            warmup: 2,
            passes: 32,
            threads: 4,
            width: 128,
            height: 128,
            profile_breakdown: true,
            base_seed: 0x4d54_345f_4245_4e43,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct FrameTiming {
    pub cpu_encode_ns: u64,
    pub gpu_submit_wait_ns: u64,
    pub total_ns: u64,
}

#[derive(Clone, Debug)]
pub struct HostInfo {
    pub device_name: String,
    pub ncpu: u32,
    pub active_cpus: u32,
    pub load_1m: f64,
    pub load_5m: f64,
    pub load_15m: f64,
    pub thermal_state: i32,
}

impl HostInfo {
    pub fn thermal_label(&self) -> &'static str {
        match self.thermal_state {
            0 => "Nominal",
            1 => "Fair",
            2 => "Serious",
            3 => "Critical",
            _ => "Unknown",
        }
    }
}

pub fn query_host_info(device_name: String) -> HostInfo {
    let mut raw = M3HostInfoRaw::default();
    unsafe { m3_query_host_info(&mut raw) };
    HostInfo {
        device_name,
        ncpu: raw.ncpu,
        active_cpus: raw.active_cpus,
        load_1m: raw.load_1m,
        load_5m: raw.load_5m,
        load_15m: raw.load_15m,
        thermal_state: raw.thermal_state,
    }
}

#[derive(Copy, Clone, Debug)]
pub struct StatsSummary {
    pub median_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

impl StatsSummary {
    pub fn from_ns(samples_ns: &[u64]) -> Self {
        assert!(!samples_ns.is_empty());
        let mut sorted: Vec<f64> = samples_ns.iter().map(|&ns| ns as f64 / 1_000_000.0).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let median_ms = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        };
        Self {
            median_ms,
            min_ms: sorted[0],
            max_ms: sorted[n - 1],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ArmReport {
    pub total: StatsSummary,
    pub cpu_encode: StatsSummary,
    pub gpu_submit_wait: StatsSummary,
    pub samples_ms: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ProfileBreakdown {
    pub m4_cpu_encode_ms: f64,
    pub m4_gpu_submit_wait_ms: f64,
    pub m4_gpu_hw_ms: f64,
    pub m3_cpu_encode_ms: f64,
    pub m3_gpu_submit_wait_ms: f64,
    pub m3_gpu_hw_ms: f64,
    pub limiter: String,
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub config: BenchConfig,
    pub host: HostInfo,
    pub m4: ArmReport,
    pub m3: ArmReport,
    pub speedup_median: f64,
    pub verdict: String,
    pub error_count: usize,
    pub mismatch_bytes_total: usize,
    pub seed_sensitivity_verified: bool,
    pub output_checksums: Vec<u64>,
    pub profile_breakdown: Option<ProfileBreakdown>,
}

impl BenchReport {
    pub fn format_report(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "=== mt4-bench: Metal 4 vs Metal 3 Serial-Fence A/B Report ===");
        let _ = writeln!(
            s,
            "Host: device=\"{}\" ncpu={} active_cpus={} loadavg=({:.2}, {:.2}, {:.2}) thermal={} ({})",
            self.host.device_name,
            self.host.ncpu,
            self.host.active_cpus,
            self.host.load_1m,
            self.host.load_5m,
            self.host.load_15m,
            self.host.thermal_label(),
            self.host.thermal_state,
        );
        let _ = writeln!(
            s,
            "Config: runs={} (interleaved M4/M3) warmup={} passes={} threads={} resolution={}x{} (RGBA8, {} bytes/lane)",
            self.config.runs,
            self.config.warmup,
            self.config.passes,
            self.config.threads,
            self.config.width,
            self.config.height,
            self.config.width as usize * self.config.height as usize * 4,
        );
        let _ = writeln!(
            s,
            "Verdict: {} (Metal 3 -> Metal 4 total p50 {:.3} ms -> {:.3} ms, {:.2}x; range M4 {:.3}..{:.3} ms vs M3 {:.3}..{:.3} ms)",
            self.verdict,
            self.m3.total.median_ms,
            self.m4.total.median_ms,
            self.speedup_median,
            self.m4.total.min_ms,
            self.m4.total.max_ms,
            self.m3.total.min_ms,
            self.m3.total.max_ms,
        );
        let _ = writeln!(s, "Breakdown (warm steady-state, median [min..max] ms):");
        let _ = writeln!(
            s,
            "  Metal 4 (Parallel {}T + Unified Compute/Blit + TBDR Memoryless): total={:.3} [{:.3}..{:.3}] ms | cpu_encode={:.3} [{:.3}..{:.3}] ms | gpu_submit_wait={:.3} [{:.3}..{:.3}] ms",
            self.config.threads.min(self.config.passes).max(1),
            self.m4.total.median_ms,
            self.m4.total.min_ms,
            self.m4.total.max_ms,
            self.m4.cpu_encode.median_ms,
            self.m4.cpu_encode.min_ms,
            self.m4.cpu_encode.max_ms,
            self.m4.gpu_submit_wait.median_ms,
            self.m4.gpu_submit_wait.min_ms,
            self.m4.gpu_submit_wait.max_ms,
        );
        let _ = writeln!(
            s,
            "  Metal 3 (Serial 1T + Separate Encoders + MTLFence + TBDR Memoryless): total={:.3} [{:.3}..{:.3}] ms | cpu_encode={:.3} [{:.3}..{:.3}] ms | gpu_submit_wait={:.3} [{:.3}..{:.3}] ms",
            self.m3.total.median_ms,
            self.m3.total.min_ms,
            self.m3.total.max_ms,
            self.m3.cpu_encode.median_ms,
            self.m3.cpu_encode.min_ms,
            self.m3.cpu_encode.max_ms,
            self.m3.gpu_submit_wait.median_ms,
            self.m3.gpu_submit_wait.min_ms,
            self.m3.gpu_submit_wait.max_ms,
        );
        let _ = writeln!(
            s,
            "Parity & Execution Checks: error_count={} mismatch_bytes={} seed_sensitivity_verified={} checksums={:?}",
            self.error_count,
            self.mismatch_bytes_total,
            self.seed_sensitivity_verified,
            self.output_checksums
                .iter()
                .map(|c| format!("0x{c:016x}"))
                .collect::<Vec<_>>(),
        );
        if let Some(pb) = &self.profile_breakdown {
            let _ = writeln!(s, "Non-Reported Profiler Breakdown (hardware timestamps):");
            let _ = writeln!(
                s,
                "  M4: cpu_encode={:.3} ms, gpu_submit_wait={:.3} ms, gpu_hw_timestamps={:.3} ms",
                pb.m4_cpu_encode_ms, pb.m4_gpu_submit_wait_ms, pb.m4_gpu_hw_ms,
            );
            let _ = writeln!(
                s,
                "  M3: cpu_encode={:.3} ms, gpu_submit_wait={:.3} ms, gpu_hw_timestamps={:.3} ms",
                pb.m3_cpu_encode_ms, pb.m3_gpu_submit_wait_ms, pb.m3_gpu_hw_ms,
            );
            let _ = writeln!(s, "  Limiter: {}", pb.limiter);
        } else {
            let _ = writeln!(
                s,
                "Non-Reported Profiler Breakdown: disabled (pass --profile-breakdown to enable)"
            );
        }
        s
    }
}

/// Safe wrapper over the Metal 3 serial-fence C/ObjC baseline.
pub struct M3Context {
    raw: NonNull<M3ContextOpaque>,
    max_lanes: u32,
}

impl Drop for M3Context {
    fn drop(&mut self) {
        unsafe { m3_context_destroy(self.raw.as_ptr()) };
    }
}

impl M3Context {
    pub fn new(width: u32, height: u32, max_lanes: u32, max_passes: u32) -> Result<Self, String> {
        let c_src = CString::new(BENCH_MSL).map_err(|_| "MSL contains NUL".to_string())?;
        let mut err_buf = [0 as c_char; 1024];
        let ptr = unsafe {
            m3_context_create(
                c_src.as_ptr(),
                width,
                height,
                max_lanes,
                max_passes,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        let raw = NonNull::new(ptr).ok_or_else(|| cstr_from_buf(&err_buf))?;
        Ok(Self { raw, max_lanes })
    }

    pub fn run_frame(
        &mut self,
        seed: u64,
        passes: u32,
        lanes: u32,
        record_hw_timestamps: bool,
    ) -> Result<(FrameTiming, f64), String> {
        let mut raw_timing = M3FrameTimingRaw::default();
        let mut err_buf = [0 as c_char; 1024];
        let ok = unsafe {
            m3_run_frame(
                self.raw.as_ptr(),
                seed,
                passes,
                lanes,
                record_hw_timestamps,
                &mut raw_timing,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if !ok {
            return Err(cstr_from_buf(&err_buf));
        }
        Ok((
            FrameTiming {
                cpu_encode_ns: raw_timing.cpu_encode_ns,
                gpu_submit_wait_ns: raw_timing.gpu_submit_wait_ns,
                total_ns: raw_timing.total_ns,
            },
            raw_timing.gpu_hw_ms,
        ))
    }

    pub fn readback_lane(&self, lane: u32) -> &[u8] {
        assert!(lane < self.max_lanes);
        let mut len = 0usize;
        let ptr = unsafe { m3_readback_lane(self.raw.as_ptr(), lane, &mut len) };
        assert!(!ptr.is_null() && len > 0);
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }

    pub fn transient_storage_mode(&self) -> Option<Mt4StorageMode> {
        match unsafe { m3_transient_storage_mode(self.raw.as_ptr()) } {
            0 => Some(Mt4StorageMode::Shared),
            2 => Some(Mt4StorageMode::Private),
            3 => Some(Mt4StorageMode::Memoryless),
            _ => None,
        }
    }
}

struct M4LaneState {
    alloc: Mt4CommandAllocator,
    cmd_buf: Mt4CommandBuffer,
    arg_table: Mt4ArgumentTable,
    lane_buf: Mt4Buffer,
    stage_buf: Mt4Buffer,
    readback_buf: Mt4Buffer,
    src_tex: Mt4Texture,
    rt_tex: Mt4Texture,
    transient_tex: Mt4Texture,
}

/// Metal 4 parallel N-thread + unified Compute/Blit + TBDR render arm built on `mt4-hal`.
pub struct M4Context {
    device: Mt4Device,
    queue: Mt4CommandQueue,
    event: Mt4SharedEvent,
    _library: Mt4Library,
    compute_pso: Mt4ComputePipeline,
    render_pso: Mt4RenderPipeline,
    _vb: Mt4Buffer,
    params_buf: Mt4Buffer,
    res_set: Mt4ResidencySet,
    lanes_state: Vec<M4LaneState>,
    counter_heap: Mt4CounterHeap,
    width: u32,
    height: u32,
    max_lanes: u32,
    max_passes: u32,
    transient_storage_mode: Mt4StorageMode,
    event_value: u64,
}

impl Drop for M4Context {
    fn drop(&mut self) {
        self.queue.remove_residency_set(&self.res_set);
    }
}

impl M4Context {
    pub fn new(width: u32, height: u32, max_lanes: u32, max_passes: u32) -> Result<Self, HalError> {
        let device = Mt4Device::create_system_default()?;
        let queue = device.new_command_queue(Some("mt4_bench_queue"))?;
        let event = device.new_shared_event()?;
        let compiler = device.new_compiler(None, Some("mt4_bench_compiler"))?;
        let library = compiler.new_library_with_source(BENCH_MSL, Some("mt4_bench_lib"))?;
        let compute_pso = compiler.new_compute_pipeline(&library, "bench_compute_pass", &[])?;
        let render_pso = compiler.new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &library,
                vertex_function: "vs_quad",
                fragment_library: Some(&library),
                fragment_function: Some("fs_bench_pass"),
                color_attachments: vec![
                    RenderColorAttachmentDesc {
                        pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                        ..Default::default()
                    },
                    RenderColorAttachmentDesc {
                        pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                        ..Default::default()
                    },
                ],
                raster_sample_count: 1,
                rasterization_enabled: true,
                input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
                vertex_attributes: vec![
                    VertexAttributeDesc {
                        format: Mt4VertexFormat::Float2,
                        offset: 0,
                        buffer_index: 16,
                    },
                    VertexAttributeDesc {
                        format: Mt4VertexFormat::Float2,
                        offset: 8,
                        buffer_index: 16,
                    },
                ],
                vertex_layouts: vec![VertexBufferLayoutDesc {
                    buffer_index: 16,
                    stride: 16,
                    step_function: Mt4VertexStepFunction::PerVertex,
                    step_rate: 1,
                }],
                label: Some("mt4_bench_quad"),
            },
            &[],
        )?;

        #[rustfmt::skip]
        let quad_verts: [f32; 24] = [
            -1.0,  1.0, 0.0, 0.0,
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 1.0,
             1.0,  1.0, 1.0, 0.0,
        ];
        let vb_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                quad_verts.as_ptr() as *const u8,
                core::mem::size_of_val(&quad_verts),
            )
        };
        let vb = device.new_buffer_with_bytes(vb_bytes, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
        let total_param_slots = (max_passes as usize) + (max_lanes as usize);
        let params_buf = device.new_buffer(
            (total_param_slots * PARAM_STRIDE) as u64,
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )?;

        let buf_bytes = (width as u64) * (height as u64) * 4;
        let res_set = device.new_residency_set(max_lanes * 6 + 4, Some("mt4_bench_res"))?;
        res_set.add_allocations(&[&vb, &params_buf]);

        let tex_desc = TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width,
            height,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::SHADER_READ | Mt4TextureUsage::RENDER_TARGET,
            ..Default::default()
        };
        let transient_desc = TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width,
            height,
            storage_mode: Mt4StorageMode::Memoryless,
            usage: Mt4TextureUsage::RENDER_TARGET,
            ..Default::default()
        };

        let mut lanes_state = Vec::with_capacity(max_lanes as usize);
        for l in 0..max_lanes {
            let alloc = device.new_command_allocator(Some(&format!("mt4_alloc_{l}")))?;
            let cmd_buf = device.new_command_buffer()?;
            let mut arg_table = device.new_argument_table(&ArgumentTableDescriptor {
                max_buffer_bind_count: 31,
                max_texture_bind_count: 128,
                max_sampler_state_bind_count: 16,
                initialize_bindings: true,
                support_attribute_strides: true,
                label: Some(format!("mt4_args_{l}")),
            })?;
            let lane_buf = device.new_buffer(buf_bytes, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)?;
            let stage_buf = device.new_buffer(buf_bytes, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)?;
            let readback_buf =
                device.new_buffer(buf_bytes, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
            let src_tex = device.new_texture(&tex_desc)?;
            let rt_tex = device.new_texture(&tex_desc)?;
            let transient_tex = device.new_texture(&transient_desc)?;

            arg_table.set_address(lane_buf.gpu_address(), 0);
            arg_table.set_address(stage_buf.gpu_address(), 1);
            arg_table.set_address_with_stride(vb.gpu_address(), 16, 16);
            arg_table.set_texture(&src_tex, 0);

            res_set.add_allocations(&[
                &lane_buf,
                &stage_buf,
                &readback_buf,
                &src_tex,
                &rt_tex,
                &transient_tex,
            ]);

            lanes_state.push(M4LaneState {
                alloc,
                cmd_buf,
                arg_table,
                lane_buf,
                stage_buf,
                readback_buf,
                src_tex,
                rt_tex,
                transient_tex,
            });
        }

        res_set.commit();
        queue.add_residency_set(&res_set);

        let counter_heap = device.new_counter_heap(Mt4CounterHeapType::Timestamp, max_lanes * 2)?;

        Ok(Self {
            device,
            queue,
            event,
            _library: library,
            compute_pso,
            render_pso,
            _vb: vb,
            params_buf,
            res_set,
            lanes_state,
            counter_heap,
            width,
            height,
            max_lanes,
            max_passes,
            transient_storage_mode: transient_desc.storage_mode,
            event_value: 0,
        })
    }

    pub fn device(&self) -> &Mt4Device {
        &self.device
    }

    pub fn transient_storage_mode(&self) -> Mt4StorageMode {
        self.transient_storage_mode
    }

    pub fn run_frame(
        &mut self,
        seed: u64,
        passes: u32,
        lanes: u32,
        record_hw_timestamps: bool,
    ) -> Result<(FrameTiming, f64), HalError> {
        if passes == 0 || lanes == 0 || lanes > self.max_lanes || passes > self.max_passes {
            return Err(HalError::InvalidArgument(
                "passes/lanes out of M4Context bounds".into(),
            ));
        }

        let params_base = self
            .params_buf
            .cpu_ptr()
            .ok_or(HalError::AllocationFailed("params_buf cpu_ptr"))?;
        let mut lane_offsets = Vec::with_capacity(lanes as usize);
        let mut slot_cursor = 0usize;
        for l in 0..lanes {
            lane_offsets.push(slot_cursor);
            let lp = lane_passes(l, passes, lanes);
            for step in 0..lp {
                let ptr = unsafe { params_base.add(slot_cursor * PARAM_STRIDE) as *mut PassParams };
                unsafe {
                    ptr.write(PassParams {
                        lane: l,
                        pass_idx: step,
                        seed_lo: (seed & 0xffff_ffff) as u32,
                        seed_hi: (seed >> 32) as u32,
                        width: self.width,
                        height: self.height,
                        _pad0: 0,
                        _pad1: 0,
                    });
                }
                slot_cursor += 1;
            }
        }

        let w = self.width;
        let h = self.height;
        let bpr = w * 4;
        let bpi = bpr * h;
        let tex_size = Mt4Size {
            width: w as u64,
            height: h as u64,
            depth: 1,
        };
        let origin = Mt4Origin { x: 0, y: 0, z: 0 };
        let tg_size = Mt4Size {
            width: 8,
            height: 8,
            depth: 1,
        };
        let tg_grid = Mt4Size {
            width: w.div_ceil(8) as u64,
            height: h.div_ceil(8) as u64,
            depth: 1,
        };
        let vp = Mt4Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: w as f64,
            height: h as f64,
            z_near: 0.0,
            z_far: 1.0,
        };
        let sc = Mt4ScissorRect {
            x: 0,
            y: 0,
            width: w as u64,
            height: h as u64,
        };

        let params_gpu_base = self.params_buf.gpu_address();
        let res_set = &self.res_set;
        let compute_pso = &self.compute_pso;
        let render_pso = &self.render_pso;
        let counter_heap = &self.counter_heap;

        let encode_start = Instant::now();

        let active_lanes = &mut self.lanes_state[..lanes as usize];
        let encode_lane = |l: usize, lane: &mut M4LaneState| -> Result<bool, HalError> {
            let lp = lane_passes(l as u32, passes, lanes);
            if lp == 0 {
                return Ok(false);
            }
            let base_slot = lane_offsets[l];

            lane.alloc.reset();
            lane.cmd_buf.begin(&mut lane.alloc);
            lane.cmd_buf.use_residency_set(res_set);

            if record_hw_timestamps {
                lane.cmd_buf.write_timestamp(counter_heap, (l * 2) as u32);
            }

            // Initial step 0: unified Compute + Blit (compute -> IntraEncoder -> copy_buffer_to_texture)
            {
                let slot0_gpu = params_gpu_base + (base_slot * PARAM_STRIDE) as u64;
                lane.arg_table.set_address(slot0_gpu, 2);

                let mut comp = lane.cmd_buf.compute_encoder()?;
                comp.set_pipeline_state(compute_pso);
                comp.set_argument_table(Some(&lane.arg_table));
                comp.dispatch_threadgroups(tg_grid, tg_size);
                comp.barrier_after_encoder_stages(
                    Mt4Stages::DISPATCH,
                    Mt4Stages::BLIT,
                    Mt4VisibilityOptions::DEVICE,
                );
                comp.copy_buffer_to_texture(
                    &lane.stage_buf,
                    0,
                    bpr,
                    bpi,
                    tex_size,
                    &lane.src_tex,
                    0,
                    0,
                    origin,
                );
                comp.end();
            }

            for step in 0..lp {
                let cur_gpu =
                    params_gpu_base + ((base_slot + step as usize) * PARAM_STRIDE) as u64;
                lane.arg_table.set_address(cur_gpu, 2);

                // TBDR-folded render pass: LoadAction::Clear + StoreAction::Store on output,
                // StoreAction::DontCare on Memoryless transient colorAttachments[1].
                {
                    let rp = RenderPassDesc {
                        color_attachments: vec![
                            ColorAttachmentPassDesc {
                                texture: &lane.rt_tex,
                                level: 0,
                                slice: 0,
                                depth_plane: 0,
                                load_action: Mt4LoadAction::Clear,
                                store_action: Mt4StoreAction::Store,
                                clear_color: [0.0, 0.0, 0.0, 1.0],
                            },
                            ColorAttachmentPassDesc {
                                texture: &lane.transient_tex,
                                level: 0,
                                slice: 0,
                                depth_plane: 0,
                                load_action: Mt4LoadAction::Clear,
                                store_action: Mt4StoreAction::DontCare,
                                clear_color: [0.0, 0.0, 0.0, 1.0],
                            },
                        ],
                        render_target_width: w,
                        render_target_height: h,
                        ..Default::default()
                    };
                    let mut ren = lane.cmd_buf.render_encoder(&rp)?;
                    ren.barrier_after_queue_stages(
                        Mt4Stages::BLIT,
                        Mt4Stages::FRAGMENT,
                        Mt4VisibilityOptions::DEVICE,
                    );
                    ren.set_pipeline_state(render_pso);
                    ren.set_viewport(vp);
                    ren.set_scissor_rect(sc);
                    ren.set_argument_table(
                        Some(&lane.arg_table),
                        Mt4RenderStages::VERTEX | Mt4RenderStages::FRAGMENT,
                    );
                    ren.draw_primitives(Mt4PrimitiveType::Triangle, 0, 6, 1, 0);
                    ren.end();
                }

                // Unified Compute+Blit encoder: rt_tex -> lane_buf, fused with either next step's
                // compute+blit OR final lane_buf -> readback_buf copy via IntraEncoder barriers.
                {
                    let mut comp = lane.cmd_buf.compute_encoder()?;
                    comp.barrier_after_queue_stages(
                        Mt4Stages::FRAGMENT,
                        Mt4Stages::BLIT,
                        Mt4VisibilityOptions::DEVICE,
                    );
                    comp.copy_texture_to_buffer(
                        &lane.rt_tex,
                        0,
                        0,
                        origin,
                        tex_size,
                        &lane.lane_buf,
                        0,
                        bpr,
                        bpi,
                    );

                    if step + 1 < lp {
                        let next_gpu = params_gpu_base
                            + ((base_slot + step as usize + 1) * PARAM_STRIDE) as u64;
                        comp.barrier_after_encoder_stages(
                            Mt4Stages::BLIT,
                            Mt4Stages::DISPATCH,
                            Mt4VisibilityOptions::DEVICE,
                        );
                        lane.arg_table.set_address(next_gpu, 2);
                        comp.set_pipeline_state(compute_pso);
                        comp.set_argument_table(Some(&lane.arg_table));
                        comp.dispatch_threadgroups(tg_grid, tg_size);
                        comp.barrier_after_encoder_stages(
                            Mt4Stages::DISPATCH,
                            Mt4Stages::BLIT,
                            Mt4VisibilityOptions::DEVICE,
                        );
                        comp.copy_buffer_to_texture(
                            &lane.stage_buf,
                            0,
                            bpr,
                            bpi,
                            tex_size,
                            &lane.src_tex,
                            0,
                            0,
                            origin,
                        );
                    } else {
                        comp.barrier_after_encoder_stages(
                            Mt4Stages::BLIT,
                            Mt4Stages::BLIT,
                            Mt4VisibilityOptions::DEVICE,
                        );
                        comp.copy_buffer_to_buffer(
                            &lane.lane_buf,
                            0,
                            &lane.readback_buf,
                            0,
                            bpi as u64,
                        );
                    }
                    comp.end();
                }
            }

            if record_hw_timestamps {
                lane.cmd_buf
                    .write_timestamp(counter_heap, (l * 2 + 1) as u32);
            }
            lane.cmd_buf.end();
            Ok(true)
        };

        let active_mask: Vec<bool> = if active_lanes.len() <= 1 {
            active_lanes
                .iter_mut()
                .enumerate()
                .map(|(l, lane)| encode_lane(l, lane))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            std::thread::scope(|s| {
                let (first, rest) = active_lanes.split_at_mut(1);
                let handles: Vec<_> = rest
                    .iter_mut()
                    .enumerate()
                    .map(|(idx, lane)| {
                        let lane_idx = idx + 1;
                        s.spawn(move || encode_lane(lane_idx, lane))
                    })
                    .collect();
                let first_res = encode_lane(0, &mut first[0]);
                let mut mask = Vec::with_capacity(handles.len() + 1);
                mask.push(first_res?);
                for h in handles {
                    let res = h
                        .join()
                        .map_err(|_| HalError::Metal("worker thread panicked".into()))??;
                    mask.push(res);
                }
                Ok::<Vec<bool>, HalError>(mask)
            })?
        };

        let encode_end = Instant::now();

        let cb_refs: Vec<&Mt4CommandBuffer> = active_lanes
            .iter()
            .zip(active_mask.iter())
            .filter_map(|(lane, &active)| active.then_some(&lane.cmd_buf))
            .collect();

        self.event_value += 1;
        let wait_val = self.event_value;
        self.queue.commit(&cb_refs);
        self.queue.signal_event(&self.event, wait_val);
        if !self.event.wait_until_signaled(wait_val, 10_000) {
            return Err(HalError::Metal("MTLSharedEvent wait timed out".into()));
        }
        let submit_end = Instant::now();

        let mut gpu_hw_ms = 0.0;
        if record_hw_timestamps {
            let mut numer = 1u32;
            let mut denom = 1u32;
            unsafe { m3_mach_timebase(&mut numer, &mut denom) };
            let ns_per_tick = (numer as f64) / (denom.max(1) as f64);
            let active_count = active_mask.iter().filter(|&&a| a).count();
            let raw_ts = self.counter_heap.resolve_range_u64(0, (active_count * 2) as u32);
            if raw_ts.len() >= 2 {
                let mut min_start = u64::MAX;
                let mut max_end = 0u64;
                for pair in raw_ts.chunks_exact(2) {
                    if pair[0] > 0 && pair[1] >= pair[0] {
                        min_start = min_start.min(pair[0]);
                        max_end = max_end.max(pair[1]);
                    }
                }
                if max_end > min_start && min_start < u64::MAX {
                    gpu_hw_ms = (max_end - min_start) as f64 * ns_per_tick / 1_000_000.0;
                }
            }
        }

        let cpu_encode_ns = encode_end.duration_since(encode_start).as_nanos() as u64;
        let gpu_submit_wait_ns = submit_end.duration_since(encode_end).as_nanos() as u64;
        let total_ns = submit_end.duration_since(encode_start).as_nanos() as u64;
        Ok((
            FrameTiming {
                cpu_encode_ns,
                gpu_submit_wait_ns,
                total_ns,
            },
            gpu_hw_ms,
        ))
    }

    pub fn readback_lane(&self, lane: u32) -> &[u8] {
        let b = &self.lanes_state[lane as usize].readback_buf;
        unsafe { b.as_slice().expect("shared readback_buf cpu slice") }
    }
}

#[inline]
fn fnv1a64(bytes: &[u8], init: u64) -> u64 {
    let mut h = init;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

pub fn check_parity(
    m4: &M4Context,
    m3: &M3Context,
    active_lanes: u32,
) -> (usize, usize, u64) {
    let mut mismatch_lanes = 0usize;
    let mut mismatch_bytes = 0usize;
    let mut checksum = 0xcbf2_9ce4_8422_2325u64;
    for l in 0..active_lanes {
        let b4 = m4.readback_lane(l);
        let b3 = m3.readback_lane(l);
        checksum = fnv1a64(b4, checksum);
        if b4.len() != b3.len() {
            mismatch_lanes += 1;
            mismatch_bytes += b4.len().abs_diff(b3.len());
            continue;
        }
        if b4 != b3 {
            mismatch_lanes += 1;
            mismatch_bytes += b4.iter().zip(b3.iter()).filter(|(a, b)| a != b).count();
        }
    }
    (mismatch_lanes, mismatch_bytes, checksum)
}

fn classify_verdict(m4: &ArmReport, m3: &ArmReport, runs: usize) -> (String, f64) {
    let speedup = m3.total.median_ms / m4.total.median_ms.max(1e-9);
    if runs < 5 {
        return ("inconclusive (< 5 runs per side)".to_string(), speedup);
    }
    // Check whether ranges overlap; if they do, use Mann-Whitney U test (two-sided p < 0.05)
    // or conservative overlap heuristic.
    let disjoint_faster = m4.total.max_ms < m3.total.min_ms;
    let disjoint_slower = m3.total.max_ms < m4.total.min_ms;
    if disjoint_faster {
        return ("faster (Metal 4 < Metal 3, non-overlapping ranges)".to_string(), speedup);
    }
    if disjoint_slower {
        return ("slower (Metal 4 > Metal 3, non-overlapping ranges)".to_string(), speedup);
    }

    // Compute Mann-Whitney U rank sum across the two sample sets.
    let n1 = m4.samples_ms.len();
    let n2 = m3.samples_ms.len();
    let mut wins_m4 = 0.0f64;
    for &a in &m4.samples_ms {
        for &b in &m3.samples_ms {
            if a < b {
                wins_m4 += 1.0;
            } else if (a - b).abs() < 1e-12 {
                wins_m4 += 0.5;
            }
        }
    }
    let total_pairs = (n1 * n2) as f64;
    let win_frac = wins_m4 / total_pairs;
    if win_frac >= 0.85 {
        ("faster (Metal 4 < Metal 3, rank-sum separated)".to_string(), speedup)
    } else if win_frac <= 0.15 {
        ("slower (Metal 4 > Metal 3, rank-sum separated)".to_string(), speedup)
    } else {
        ("no measurable difference (overlapping ranges)".to_string(), speedup)
    }
}

pub fn run_ab_benchmark(cfg: BenchConfig) -> Result<BenchReport, String> {
    if cfg.runs == 0 || cfg.passes == 0 || cfg.threads == 0 {
        return Err("runs, passes, and threads must all be >= 1".into());
    }
    let active_lanes = cfg.threads.min(cfg.passes).max(1);

    let mut m4 = M4Context::new(cfg.width, cfg.height, active_lanes, cfg.passes)
        .map_err(|e| format!("M4Context init failed: {e}"))?;
    let mut m3 = M3Context::new(cfg.width, cfg.height, active_lanes, cfg.passes)
        .map_err(|e| format!("M3Context init failed: {e}"))?;

    let host = query_host_info(m4.device().name());

    // Warmup runs (separated from steady-state measurements, still parity-checked).
    let mut error_count = 0usize;
    let mut mismatch_bytes_total = 0usize;
    for w in 0..cfg.warmup {
        let seed = cfg.base_seed.wrapping_add(w as u64 + 1);
        m4.run_frame(seed, cfg.passes, active_lanes, false)
            .map_err(|e| format!("M4 warmup {w} failed: {e}"))?;
        m3.run_frame(seed, cfg.passes, active_lanes, false)
            .map_err(|e| format!("M3 warmup {w} failed: {e}"))?;
        let (bad_lanes, bad_bytes, _) = check_parity(&m4, &m3, active_lanes);
        if bad_lanes > 0 {
            error_count += 1;
            mismatch_bytes_total += bad_bytes;
        }
    }

    // Interleaved A/B measured runs: M4, M3, M4, M3, ...
    let mut m4_total = Vec::with_capacity(cfg.runs);
    let mut m4_enc = Vec::with_capacity(cfg.runs);
    let mut m4_wait = Vec::with_capacity(cfg.runs);

    let mut m3_total = Vec::with_capacity(cfg.runs);
    let mut m3_enc = Vec::with_capacity(cfg.runs);
    let mut m3_wait = Vec::with_capacity(cfg.runs);

    let mut output_checksums = Vec::with_capacity(cfg.runs);

    for r in 0..cfg.runs {
        let seed = cfg
            .base_seed
            .wrapping_add((cfg.warmup + r + 1) as u64 * 0x9e37_79b9);

        let (t4, _) = m4
            .run_frame(seed, cfg.passes, active_lanes, false)
            .map_err(|e| format!("M4 run {r} failed: {e}"))?;
        let (t3, _) = m3
            .run_frame(seed, cfg.passes, active_lanes, false)
            .map_err(|e| format!("M3 run {r} failed: {e}"))?;

        let (bad_lanes, bad_bytes, checksum) = check_parity(&m4, &m3, active_lanes);
        if bad_lanes > 0 {
            error_count += 1;
            mismatch_bytes_total += bad_bytes;
        }
        output_checksums.push(checksum);

        m4_total.push(t4.total_ns);
        m4_enc.push(t4.cpu_encode_ns);
        m4_wait.push(t4.gpu_submit_wait_ns);

        m3_total.push(t3.total_ns);
        m3_enc.push(t3.cpu_encode_ns);
        m3_wait.push(t3.gpu_submit_wait_ns);
    }

    let seed_sensitivity_verified = if output_checksums.len() >= 2 {
        output_checksums.windows(2).all(|w| w[0] != w[1])
    } else {
        // Run one extra probe with a perturbed seed if runs == 1.
        let probe_seed = cfg.base_seed ^ 0x1234_5678_9abc_def0;
        m4.run_frame(probe_seed, cfg.passes, active_lanes, false)
            .map_err(|e| format!("M4 seed probe failed: {e}"))?;
        m3.run_frame(probe_seed, cfg.passes, active_lanes, false)
            .map_err(|e| format!("M3 seed probe failed: {e}"))?;
        let (bad_lanes, bad_bytes, probe_ck) = check_parity(&m4, &m3, active_lanes);
        if bad_lanes > 0 {
            error_count += 1;
            mismatch_bytes_total += bad_bytes;
        }
        probe_ck != output_checksums[0]
    };

    let m4_report = ArmReport {
        total: StatsSummary::from_ns(&m4_total),
        cpu_encode: StatsSummary::from_ns(&m4_enc),
        gpu_submit_wait: StatsSummary::from_ns(&m4_wait),
        samples_ms: m4_total.iter().map(|&n| n as f64 / 1e6).collect(),
    };
    let m3_report = ArmReport {
        total: StatsSummary::from_ns(&m3_total),
        cpu_encode: StatsSummary::from_ns(&m3_enc),
        gpu_submit_wait: StatsSummary::from_ns(&m3_wait),
        samples_ms: m3_total.iter().map(|&n| n as f64 / 1e6).collect(),
    };

    let profile_breakdown = if cfg.profile_breakdown {
        let prof_seed = cfg.base_seed ^ 0xfeed_face_cafe_beef;
        let (pt4, m4_hw_ms) = m4
            .run_frame(prof_seed, cfg.passes, active_lanes, true)
            .map_err(|e| format!("M4 profile run failed: {e}"))?;
        let (pt3, m3_hw_ms) = m3
            .run_frame(prof_seed, cfg.passes, active_lanes, true)
            .map_err(|e| format!("M3 profile run failed: {e}"))?;
        let (bad_lanes, bad_bytes, _) = check_parity(&m4, &m3, active_lanes);
        if bad_lanes > 0 {
            error_count += 1;
            mismatch_bytes_total += bad_bytes;
        }

        let m4_enc_med = m4_report.cpu_encode.median_ms;
        let m4_wait_med = m4_report.gpu_submit_wait.median_ms;
        let m3_enc_med = m3_report.cpu_encode.median_ms;
        let m3_wait_med = m3_report.gpu_submit_wait.median_ms;
        let limiter = if m4_enc_med > m4_wait_med && m3_enc_med > m3_wait_med {
            format!(
                "CPU command encoding bound (M3 serial encode {:.3} ms -> M4 parallel {}T unified encode {:.3} ms)",
                m3_enc_med, active_lanes, m4_enc_med
            )
        } else if m4_wait_med > m4_enc_med && m3_enc_med > m3_wait_med {
            format!(
                "M3 was CPU-encode bound ({:.3} ms encode vs {:.3} ms wait); M4 shifted limiter to GPU execution/wait ({:.3} ms wait, {:.3} ms hw)",
                m3_enc_med, m3_wait_med, m4_wait_med, m4_hw_ms
            )
        } else {
            format!(
                "GPU execution + submit/wait bound (M4 wait {:.3} ms / hw {:.3} ms; M3 wait {:.3} ms / hw {:.3} ms)",
                m4_wait_med, m4_hw_ms, m3_wait_med, m3_hw_ms
            )
        };

        Some(ProfileBreakdown {
            m4_cpu_encode_ms: pt4.cpu_encode_ns as f64 / 1e6,
            m4_gpu_submit_wait_ms: pt4.gpu_submit_wait_ns as f64 / 1e6,
            m4_gpu_hw_ms: m4_hw_ms,
            m3_cpu_encode_ms: pt3.cpu_encode_ns as f64 / 1e6,
            m3_gpu_submit_wait_ms: pt3.gpu_submit_wait_ns as f64 / 1e6,
            m3_gpu_hw_ms: m3_hw_ms,
            limiter,
        })
    } else {
        None
    };

    let (verdict, speedup_median) = classify_verdict(&m4_report, &m3_report, cfg.runs);

    Ok(BenchReport {
        config: cfg,
        host,
        m4: m4_report,
        m3: m3_report,
        speedup_median,
        verdict,
        error_count,
        mismatch_bytes_total,
        seed_sensitivity_verified,
        output_checksums,
        profile_breakdown,
    })
}
