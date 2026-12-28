//! D3D12 device state and shared object registry tables.

use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use mt4_hal::{
    Mt4ComputePipeline, Mt4Device, Mt4PixelFormat, Mt4PrimitiveTopologyClass, Mt4RenderPipeline,
    Mt4StorageMode, Mt4Texture, Mt4TextureType, Mt4TextureUsage, RenderColorAttachmentDesc,
    RenderPipelineDescriptor, TextureDescriptor,
};
use mt4_ir::{ResourceLayoutInfo, ResourceLayoutLookup};
use mt4_shader::CompositeTranslator;
use mt4_wire::{
    CommandAllocatorTag, CommandListTag, CommandQueueTag, CommandSignatureTag, DescriptorHeapTag,
    DeviceTag, FenceTag, Handle, HeapTag, PipelineStateTag, QueryHeapTag, ResourceTag,
    RootSignatureTag, SwapChainTag,
};

use crate::command_allocator::CommandAllocatorState;
use crate::command_list::CommandListState;
use crate::command_queue::CommandQueueState;
use crate::command_signature::CommandSignatureState;
use crate::descriptor_heap::{DescriptorEntry, DescriptorHeapState};
use crate::fence::FenceState;
use crate::handle_table::HandleTable;
use crate::heap::HeapState;
use crate::pso_cache::{PipelineState, PsoCache};
use crate::query_heap::QueryHeapState;
use crate::residency::ResidencyManager;
use crate::resource::ResourceState;
use crate::retire::{QueueTracker, RetirementQueue};
use crate::root_signature::RootSignatureState;
use crate::status::Mt4Result;
use crate::swapchain::{MetalLayerProvider, SwapChainState};

/// Central handle registry shared by `Mt4Engine` and `DeviceState`.
pub struct ObjectTables {
    pub devices: HandleTable<DeviceTag, Arc<DeviceState>>,
    pub queues: HandleTable<CommandQueueTag, Arc<CommandQueueState>>,
    pub allocators: HandleTable<CommandAllocatorTag, Arc<CommandAllocatorState>>,
    pub lists: HandleTable<CommandListTag, Arc<CommandListState>>,
    pub resources: HandleTable<ResourceTag, Arc<ResourceState>>,
    pub descriptor_heaps: HandleTable<DescriptorHeapTag, Arc<DescriptorHeapState>>,
    pub root_signatures: HandleTable<RootSignatureTag, Arc<RootSignatureState>>,
    pub pipelines: HandleTable<PipelineStateTag, Arc<PipelineState>>,
    pub fences: HandleTable<FenceTag, Arc<FenceState>>,
    pub swapchains: HandleTable<SwapChainTag, Arc<SwapChainState>>,
    pub heaps: HandleTable<HeapTag, Arc<HeapState>>,
    pub command_signatures: HandleTable<CommandSignatureTag, Arc<CommandSignatureState>>,
    pub query_heaps: HandleTable<QueryHeapTag, Arc<QueryHeapState>>,
}

impl Default for ObjectTables {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectTables {
    pub fn new() -> Self {
        Self {
            devices: HandleTable::new(),
            queues: HandleTable::new(),
            allocators: HandleTable::new(),
            lists: HandleTable::new(),
            resources: HandleTable::new(),
            descriptor_heaps: HandleTable::new(),
            root_signatures: HandleTable::new(),
            pipelines: HandleTable::new(),
            fences: HandleTable::new(),
            swapchains: HandleTable::new(),
            heaps: HandleTable::new(),
            command_signatures: HandleTable::new(),
            query_heaps: HandleTable::new(),
        }
    }
}

/// High-bit tag identifying an immutable CPU descriptor snapshot ID recorded at
/// `CreateRenderTargetView` / `CreateDepthStencilView` time.
pub const DESCRIPTOR_SNAPSHOT_TAG: u64 = 1u64 << 63;

pub struct DeviceState {
    pub hal: Mt4Device,
    pub tables: Arc<ObjectTables>,
    pub pso_cache: PsoCache,
    pub residency: ResidencyManager,
    pub retirement: RetirementQueue,
    pub layer_provider: Option<Arc<dyn MetalLayerProvider>>,
    queues: RwLock<Vec<Arc<QueueTracker>>>,
    cpu_heaps: RwLock<Vec<(u64, u64, Arc<DescriptorHeapState>)>>,
    gpu_heaps: RwLock<Vec<(u64, u64, Arc<DescriptorHeapState>)>>,
    gpu_vas: RwLock<Vec<(u64, u64, Arc<ResourceState>)>>,
    resource_handles: RwLock<HashMap<usize, u64>>,
    ir_pipelines: RwLock<HashSet<u64>>,
    next_view_snapshot_id: AtomicU64,
    view_snapshots: RwLock<HashMap<u64, DescriptorEntry>>,
    indirect_clamp_pso: OnceLock<Mt4ComputePipeline>,
    indirect_patch_pso: OnceLock<Mt4ComputePipeline>,
    pred_copy_buf_pso: OnceLock<Mt4ComputePipeline>,
    pred_clear_rt_psos: RwLock<HashMap<u32, Arc<Mt4RenderPipeline>>>,
    memoryless_dummy_rts: RwLock<HashMap<[u32; 5], Mt4Texture>>,
    clear_uav_buf_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex1d_u_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex1d_f_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex1da_u_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex1da_f_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex2d_u_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex2d_f_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex2da_u_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex2da_f_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex3d_u_pso: OnceLock<Mt4ComputePipeline>,
    clear_uav_tex3d_f_pso: OnceLock<Mt4ComputePipeline>,
}

impl DeviceState {
    pub fn new(
        hal: Mt4Device,
        tables: Arc<ObjectTables>,
        layer_provider: Option<Arc<dyn MetalLayerProvider>>,
    ) -> Mt4Result<Self> {
        let cache_dir = std::env::var_os("MT4_PSO_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::with_pso_cache_dir(hal, tables, layer_provider, cache_dir.as_deref())
    }

    pub fn with_pso_cache_dir(
        hal: Mt4Device,
        tables: Arc<ObjectTables>,
        layer_provider: Option<Arc<dyn MetalLayerProvider>>,
        cache_dir: Option<&Path>,
    ) -> Mt4Result<Self> {
        let pso_cache = PsoCache::with_cache_dir_and_translator(
            &hal,
            cache_dir,
            Arc::new(CompositeTranslator::from_env()),
        )?;
        let residency = ResidencyManager::new(&hal, 256)?;
        Ok(Self {
            hal,
            tables,
            pso_cache,
            residency,
            retirement: RetirementQueue::new(),
            layer_provider,
            queues: RwLock::new(Vec::new()),
            cpu_heaps: RwLock::new(Vec::new()),
            gpu_heaps: RwLock::new(Vec::new()),
            gpu_vas: RwLock::new(Vec::new()),
            resource_handles: RwLock::new(HashMap::new()),
            ir_pipelines: RwLock::new(HashSet::new()),
            next_view_snapshot_id: AtomicU64::new(1),
            view_snapshots: RwLock::new(HashMap::new()),
            indirect_clamp_pso: OnceLock::new(),
            indirect_patch_pso: OnceLock::new(),
            pred_copy_buf_pso: OnceLock::new(),
            pred_clear_rt_psos: RwLock::new(HashMap::new()),
            memoryless_dummy_rts: RwLock::new(HashMap::new()),
            clear_uav_buf_pso: OnceLock::new(),
            clear_uav_tex1d_u_pso: OnceLock::new(),
            clear_uav_tex1d_f_pso: OnceLock::new(),
            clear_uav_tex1da_u_pso: OnceLock::new(),
            clear_uav_tex1da_f_pso: OnceLock::new(),
            clear_uav_tex2d_u_pso: OnceLock::new(),
            clear_uav_tex2d_f_pso: OnceLock::new(),
            clear_uav_tex2da_u_pso: OnceLock::new(),
            clear_uav_tex2da_f_pso: OnceLock::new(),
            clear_uav_tex3d_u_pso: OnceLock::new(),
            clear_uav_tex3d_f_pso: OnceLock::new(),
        })
    }

    pub fn indirect_clamp_pso(&self) -> Mt4Result<&Mt4ComputePipeline> {
        if let Some(pso) = self.indirect_clamp_pso.get() {
            return Ok(pso);
        }
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct IndirectClampParams {
    uint max_count;
    uint byte_stride_u32;
    uint action_off_u32;
    uint action_kind;
    uint has_count_buf;
    uint has_pred;
    uint pred_op;
    uint _pad;
};
kernel void mt4_indirect_clamp(
    constant IndirectClampParams &p [[buffer(0)]],
    device const uint *src_args [[buffer(1)]],
    device const uint *cnt_buf [[buffer(2)]],
    device uint *dst_args [[buffer(3)]],
    device const uint *pred_buf [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.max_count) return;
    bool skip = false;
    if (p.has_pred != 0u) {
        uint64_t pv = uint64_t(pred_buf[0]) | (uint64_t(pred_buf[1]) << 32ul);
        skip = (p.pred_op == 0u) ? (pv == 0ul) : (pv != 0ul);
    }
    uint actual_count = skip ? 0u : (p.has_count_buf != 0u ? min(cnt_buf[0], p.max_count) : p.max_count);
    uint src_base = gid * p.byte_stride_u32 + p.action_off_u32;
    uint dst_base = gid * 8u;
    if (gid < actual_count) {
        if (p.action_kind == 0u) {
            dst_args[dst_base + 0] = src_args[src_base + 0];
            dst_args[dst_base + 1] = src_args[src_base + 1];
            dst_args[dst_base + 2] = src_args[src_base + 2];
            dst_args[dst_base + 3] = src_args[src_base + 3];
        } else if (p.action_kind == 1u) {
            dst_args[dst_base + 0] = src_args[src_base + 0];
            dst_args[dst_base + 1] = src_args[src_base + 1];
            dst_args[dst_base + 2] = src_args[src_base + 2];
            dst_args[dst_base + 3] = src_args[src_base + 3];
            dst_args[dst_base + 4] = src_args[src_base + 4];
        } else {
            dst_args[dst_base + 0] = src_args[src_base + 0];
            dst_args[dst_base + 1] = src_args[src_base + 1];
            dst_args[dst_base + 2] = src_args[src_base + 2];
        }
    } else {
        dst_args[dst_base + 0] = 0u;
        dst_args[dst_base + 1] = 0u;
        dst_args[dst_base + 2] = 0u;
        dst_args[dst_base + 3] = 0u;
        dst_args[dst_base + 4] = 0u;
    }
}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_indirect_clamp"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_indirect_clamp"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_indirect_clamp", &[])?;
        let _ = self.indirect_clamp_pso.set(pso);
        Ok(self.indirect_clamp_pso.get().unwrap())
    }

    pub fn indirect_patch_pso(&self) -> Mt4Result<&Mt4ComputePipeline> {
        if let Some(pso) = self.indirect_patch_pso.get() {
            return Ok(pso);
        }
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct IndirectPatchHeader {
    uint max_count;
    uint src_stride_u32;
    uint dst_stride_u32;
    uint num_ops;
};
struct IndirectPatchOp {
    uint src_off_u32;
    uint dst_off_u32;
    uint count_u32;
    uint _pad;
};
kernel void mt4_indirect_patch_top_ab(
    constant IndirectPatchHeader &h [[buffer(0)]],
    device const IndirectPatchOp *ops [[buffer(1)]],
    device const uint *src_args [[buffer(2)]],
    device uint *dst_top_abs [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= h.max_count) return;
    uint sbase = gid * h.src_stride_u32;
    uint dbase = gid * h.dst_stride_u32;
    for (uint o = 0; o < h.num_ops; ++o) {
        IndirectPatchOp op = ops[o];
        for (uint k = 0; k < op.count_u32; ++k) {
            dst_top_abs[dbase + op.dst_off_u32 + k] = src_args[sbase + op.src_off_u32 + k];
        }
    }
}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_indirect_patch"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_indirect_patch"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_indirect_patch_top_ab", &[])?;
        let _ = self.indirect_patch_pso.set(pso);
        Ok(self.indirect_patch_pso.get().unwrap())
    }

    pub fn pred_copy_buf_pso(&self) -> Mt4Result<&Mt4ComputePipeline> {
        if let Some(pso) = self.pred_copy_buf_pso.get() {
            return Ok(pso);
        }
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct PredCopyBufParams {
    uint64_t num_bytes;
    uint grid_threads;
    uint _pad;
};
kernel void mt4_pred_copy_buf(
    constant PredCopyBufParams &p [[buffer(0)]],
    device const uchar *src [[buffer(1)]],
    device uchar *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    for (uint64_t i = uint64_t(gid); i < p.num_bytes; i += uint64_t(p.grid_threads)) {
        dst[i] = src[i];
    }
}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_pred_copy_buf"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_pred_copy_buf"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_pred_copy_buf", &[])?;
        let _ = self.pred_copy_buf_pso.set(pso);
        Ok(self.pred_copy_buf_pso.get().unwrap())
    }

    pub fn pred_clear_rt_pso(&self, pixel_format: Mt4PixelFormat) -> Mt4Result<Arc<Mt4RenderPipeline>> {
        if let Some(pso) = self.pred_clear_rt_psos.read().unwrap().get(&pixel_format.0) {
            return Ok(pso.clone());
        }
        let int_bounds = crate::dxgi_format::mt4_format_integer_clear_bounds(pixel_format);
        let (ret_ty, ret_expr) = match int_bounds {
            Some((min_v, _)) if min_v < 0.0 => ("int4", "int4(trunc(c))"),
            Some(_) => ("uint4", "uint4(trunc(max(c, float4(0.0f))))"),
            None => ("float4", "c"),
        };
        let msl = format!(
            r#"#include <metal_stdlib>
using namespace metal;
vertex float4 mt4_pred_clear_vs(uint vid [[vertex_id]]) {{
    float2 pos[3] = {{ float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) }};
    return float4(pos[vid], 0.0f, 1.0f);
}}
fragment {ret_ty} mt4_pred_clear_ps(constant float4 &c [[buffer(0)]]) {{
    return {ret_expr};
}}"#
        );
        let compiler = self.hal.new_compiler(None, Some("mt4_pred_clear_rt"))?;
        let lib = compiler.new_library_with_source(&msl, Some("mt4_pred_clear_rt"))?;
        let rp_desc = RenderPipelineDescriptor {
            vertex_library: &lib,
            vertex_function: "mt4_pred_clear_vs",
            fragment_library: Some(&lib),
            fragment_function: Some("mt4_pred_clear_ps"),
            color_attachments: vec![RenderColorAttachmentDesc {
                pixel_format,
                ..Default::default()
            }],
            raster_sample_count: 1,
            rasterization_enabled: true,
            input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
            vertex_attributes: Vec::new(),
            vertex_layouts: Vec::new(),
            label: Some("mt4_pred_clear_rt"),
        };
        let pso = Arc::new(compiler.new_render_pipeline(&rp_desc, &[])?);
        self.pred_clear_rt_psos
            .write()
            .unwrap()
            .insert(pixel_format.0, pso.clone());
        Ok(pso)
    }

    /// Returns a zero-RAM Apple TBDR `StorageModeMemoryless` dummy render target used to
    /// back unbound D3D12 null RTV slots when the bound PSO expects a concrete pixel format.
    pub fn memoryless_dummy_rt(
        &self,
        width: u32,
        height: u32,
        array_len: u32,
        sample_count: u32,
        pixel_format: Mt4PixelFormat,
    ) -> Mt4Result<Mt4Texture> {
        let w = width.max(1);
        let h = height.max(1);
        let a = array_len.max(1);
        let s = sample_count.max(1);
        let key = [w, h, a, s, pixel_format.0];
        if let Some(tex) = self.memoryless_dummy_rts.read().unwrap().get(&key) {
            return Ok(tex.clone());
        }
        let texture_type = if s > 1 {
            if a > 1 {
                Mt4TextureType::D2MultisampleArray
            } else {
                Mt4TextureType::D2Multisample
            }
        } else if a > 1 {
            Mt4TextureType::D2Array
        } else {
            Mt4TextureType::D2
        };
        let tex = self.hal.new_texture(&TextureDescriptor {
            texture_type,
            pixel_format,
            width: w,
            height: h,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: s,
            array_length: a,
            storage_mode: Mt4StorageMode::Memoryless,
            usage: Mt4TextureUsage::RENDER_TARGET,
        })?;
        let mut cache = self.memoryless_dummy_rts.write().unwrap();
        if cache.len() >= 64 {
            cache.clear();
        }
        cache.insert(key, tex.clone());
        Ok(tex)
    }

    pub fn clear_uav_buf_pso(&self) -> Mt4Result<&Mt4ComputePipeline> {
        if let Some(pso) = self.clear_uav_buf_pso.get() {
            return Ok(pso);
        }
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct ClearUavBufParams {
    uint start_elem;
    uint num_elems;
    uint stride_u32;
    uint num_comps;
    uint v0;
    uint v1;
    uint v2;
    uint v3;
};
kernel void mt4_clear_uav_buf_u32(
    constant ClearUavBufParams &p [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.num_elems) return;
    uint vals[4] = { p.v0, p.v1, p.v2, p.v3 };
    uint base = (p.start_elem + gid) * p.stride_u32;
    for (uint c = 0; c < p.num_comps; ++c) {
        dst[base + c] = vals[c];
    }
}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_clear_uav_buf"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_clear_uav_buf"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_clear_uav_buf_u32", &[])?;
        let _ = self.clear_uav_buf_pso.set(pso);
        Ok(self.clear_uav_buf_pso.get().unwrap())
    }

    pub fn clear_uav_tex_pso(
        &self,
        dim_kind: u32,
        is_float_tex: bool,
    ) -> Mt4Result<&Mt4ComputePipeline> {
        let (slot, tex_decl, write_stmt) = match (dim_kind, is_float_tex) {
            (0, false) => (
                &self.clear_uav_tex2d_u_pso,
                "texture2d<uint, access::write> dst [[texture(0)]]",
                "dst.write(uint4(p.v0, p.v1, p.v2, p.v3), uint2(p.ox + gid.x, p.oy + gid.y));",
            ),
            (0, true) => (
                &self.clear_uav_tex2d_f_pso,
                "texture2d<float, access::write> dst [[texture(0)]]",
                "dst.write(as_type<float4>(uint4(p.v0, p.v1, p.v2, p.v3)), uint2(p.ox + gid.x, p.oy + gid.y));",
            ),
            (1, false) => (
                &self.clear_uav_tex2da_u_pso,
                "texture2d_array<uint, access::write> dst [[texture(0)]]",
                "dst.write(uint4(p.v0, p.v1, p.v2, p.v3), uint2(p.ox + gid.x, p.oy + gid.y), gid.z);",
            ),
            (1, true) => (
                &self.clear_uav_tex2da_f_pso,
                "texture2d_array<float, access::write> dst [[texture(0)]]",
                "dst.write(as_type<float4>(uint4(p.v0, p.v1, p.v2, p.v3)), uint2(p.ox + gid.x, p.oy + gid.y), gid.z);",
            ),
            (3, false) => (
                &self.clear_uav_tex1d_u_pso,
                "texture1d<uint, access::write> dst [[texture(0)]]",
                "dst.write(uint4(p.v0, p.v1, p.v2, p.v3), p.ox + gid.x);",
            ),
            (3, true) => (
                &self.clear_uav_tex1d_f_pso,
                "texture1d<float, access::write> dst [[texture(0)]]",
                "dst.write(as_type<float4>(uint4(p.v0, p.v1, p.v2, p.v3)), p.ox + gid.x);",
            ),
            (4, false) => (
                &self.clear_uav_tex1da_u_pso,
                "texture1d_array<uint, access::write> dst [[texture(0)]]",
                "dst.write(uint4(p.v0, p.v1, p.v2, p.v3), p.ox + gid.x, gid.z);",
            ),
            (4, true) => (
                &self.clear_uav_tex1da_f_pso,
                "texture1d_array<float, access::write> dst [[texture(0)]]",
                "dst.write(as_type<float4>(uint4(p.v0, p.v1, p.v2, p.v3)), p.ox + gid.x, gid.z);",
            ),
            (_, false) => (
                &self.clear_uav_tex3d_u_pso,
                "texture3d<uint, access::write> dst [[texture(0)]]",
                "dst.write(uint4(p.v0, p.v1, p.v2, p.v3), uint3(p.ox + gid.x, p.oy + gid.y, p.oz + gid.z));",
            ),
            (_, true) => (
                &self.clear_uav_tex3d_f_pso,
                "texture3d<float, access::write> dst [[texture(0)]]",
                "dst.write(as_type<float4>(uint4(p.v0, p.v1, p.v2, p.v3)), uint3(p.ox + gid.x, p.oy + gid.y, p.oz + gid.z));",
            ),
        };
        if let Some(pso) = slot.get() {
            return Ok(pso);
        }
        let msl = format!(
            r#"#include <metal_stdlib>
using namespace metal;
struct ClearUavTexParams {{
    uint ox; uint oy; uint oz; uint w;
    uint h; uint d; uint _p0; uint _p1;
    uint v0; uint v1; uint v2; uint v3;
}};
kernel void mt4_clear_uav_tex(
    constant ClearUavTexParams &p [[buffer(0)]],
    {tex_decl},
    uint3 gid [[thread_position_in_grid]])
{{
    if (gid.x >= p.w || gid.y >= p.h || gid.z >= p.d) return;
    {write_stmt}
}}"#
        );
        let compiler = self.hal.new_compiler(None, Some("mt4_clear_uav_tex"))?;
        let lib = compiler.new_library_with_source(&msl, Some("mt4_clear_uav_tex"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_clear_uav_tex", &[])?;
        let _ = slot.set(pso);
        Ok(slot.get().unwrap())
    }

    pub fn register_queue(&self, tracker: Arc<QueueTracker>) {
        self.queues.write().unwrap().push(tracker);
    }

    pub fn unregister_queue(&self, tracker: &Arc<QueueTracker>) {
        self.queues
            .write()
            .unwrap()
            .retain(|q| q.id != tracker.id);
    }

    pub fn queue_trackers(&self) -> Vec<Arc<QueueTracker>> {
        self.queues.read().unwrap().clone()
    }

    pub fn register_resource_handle(&self, res: &Arc<ResourceState>, handle: u64) {
        if handle != 0 {
            self.resource_handles
                .write()
                .unwrap()
                .insert(Arc::as_ptr(res) as usize, handle);
        }
    }

    pub fn resolve_resource_handle(&self, res: &Arc<ResourceState>) -> Option<u64> {
        self.resource_handles
            .read()
            .unwrap()
            .get(&(Arc::as_ptr(res) as usize))
            .copied()
    }

    pub fn mark_ir_pipeline(&self, handle: u64) {
        if handle != 0 {
            self.ir_pipelines.write().unwrap().insert(handle);
        }
    }

    pub fn unmark_ir_pipeline(&self, handle: u64) {
        if handle != 0 {
            self.ir_pipelines.write().unwrap().remove(&handle);
        }
    }

    pub fn is_ir_pipeline(&self, handle: u64) -> bool {
        handle != 0 && self.ir_pipelines.read().unwrap().contains(&handle)
    }

    pub fn register_resource_va(&self, res: &Arc<ResourceState>) {
        let va = res.gpu_va();
        if va != 0 {
            let len = res.as_buffer().map_or(0, |b| b.len());
            if len > 0 {
                self.gpu_vas.write().unwrap().push((va, va + len, res.clone()));
            }
        }
        let raw = res.allocation_raw();
        if raw != 0 {
            // Queue addition into global residency set
            self.residency.add_allocation(&RawAllocWrapper(raw));
        }
    }

    pub fn unregister_resource_va(&self, res: &Arc<ResourceState>) {
        self.resource_handles
            .write()
            .unwrap()
            .remove(&(Arc::as_ptr(res) as usize));
        let va = res.gpu_va();
        if va != 0 {
            let mut g = self.gpu_vas.write().unwrap();
            g.retain(|(start, _, r)| !(*start == va && Arc::ptr_eq(r, res)));
        }
    }

    pub fn register_descriptor_heap(&self, heap: &Arc<DescriptorHeapState>) {
        self.cpu_heaps
            .write()
            .unwrap()
            .push((heap.cpu_start, heap.cpu_end(), heap.clone()));
        if heap.gpu_start != 0 {
            self.gpu_heaps
                .write()
                .unwrap()
                .push((heap.gpu_start, heap.gpu_end(), heap.clone()));
            let raw = heap.allocation_raw();
            if raw != 0 {
                self.residency.add_allocation(&RawAllocWrapper(raw));
            }
        }
    }

    pub fn unregister_descriptor_heap(&self, heap: &Arc<DescriptorHeapState>) {
        self.cpu_heaps
            .write()
            .unwrap()
            .retain(|(_, _, h)| !Arc::ptr_eq(h, heap));
        if heap.gpu_start != 0 {
            self.gpu_heaps
                .write()
                .unwrap()
                .retain(|(_, _, h)| !Arc::ptr_eq(h, heap));
        }
    }

    pub fn resolve_cpu_heap(&self, cpu_ptr: u64) -> Option<(Arc<DescriptorHeapState>, usize)> {
        let guard = self.cpu_heaps.read().unwrap();
        for (start, end, heap) in guard.iter() {
            if cpu_ptr >= *start && cpu_ptr < *end {
                if let Some(idx) = heap.cpu_slot_index(cpu_ptr) {
                    return Some((heap.clone(), idx));
                }
            }
        }
        None
    }

    pub fn resolve_gpu_heap(&self, gpu_ptr: u64) -> Option<(Arc<DescriptorHeapState>, usize)> {
        let guard = self.gpu_heaps.read().unwrap();
        for (start, end, heap) in guard.iter() {
            if gpu_ptr >= *start && gpu_ptr < *end {
                if let Some(idx) = heap.gpu_slot_index(gpu_ptr) {
                    return Some((heap.clone(), idx));
                }
            }
        }
        None
    }

    pub fn record_view_snapshot(&self, mut entry: DescriptorEntry) -> u64 {
        let id = DESCRIPTOR_SNAPSHOT_TAG | self.next_view_snapshot_id.fetch_add(1, Ordering::Relaxed);
        entry.snapshot_id = id;
        self.view_snapshots.write().unwrap().insert(id, entry);
        id
    }

    pub fn resolve_cpu_descriptor(&self, cpu_ptr: u64) -> Option<DescriptorEntry> {
        if (cpu_ptr & DESCRIPTOR_SNAPSHOT_TAG) != 0 {
            return self.view_snapshots.read().unwrap().get(&cpu_ptr).cloned();
        }
        let (heap, idx) = self.resolve_cpu_heap(cpu_ptr)?;
        heap.get_slot(idx)
    }

    pub fn resolve_gpu_va(&self, va: u64) -> Option<(Arc<ResourceState>, u64)> {
        let guard = self.gpu_vas.read().unwrap();
        for (start, end, res) in guard.iter() {
            if va >= *start && va < *end {
                return Some((res.clone(), va - *start));
            }
        }
        None
    }

    pub fn collect_retired(&self) {
        self.residency.commit_pending();
        self.retirement.collect();
    }
}

struct RawAllocWrapper(usize);
impl mt4_hal::Mt4Allocation for RawAllocWrapper {
    fn allocation_raw(&self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

impl ResourceLayoutLookup for DeviceState {
    fn lookup_resource(&self, handle: u64) -> Option<ResourceLayoutInfo> {
        let res = self.tables.resources.get(Handle::from_raw(handle))?;
        Some(res.layout_info())
    }

    fn lookup_rtv_extent(&self, rtv_handle: u64) -> Option<(u32, u32)> {
        let entry = self.resolve_cpu_descriptor(rtv_handle)?;
        if entry.width > 0 && entry.height > 0 {
            Some((entry.width, entry.height))
        } else {
            None
        }
    }

    fn lookup_dsv_extent(&self, dsv_handle: u64) -> Option<(u32, u32)> {
        let entry = self.resolve_cpu_descriptor(dsv_handle)?;
        if entry.width > 0 && entry.height > 0 {
            Some((entry.width, entry.height))
        } else {
            None
        }
    }

    fn lookup_rtv_resource(&self, rtv_handle: u64) -> Option<(u64, u32)> {
        let entry = self.resolve_cpu_descriptor(rtv_handle)?;
        let res = entry.resource.as_ref()?;
        let handle = self.resolve_resource_handle(res)?;
        Some((handle, entry.mip_level))
    }

    fn lookup_dsv_resource(&self, dsv_handle: u64) -> Option<(u64, u32)> {
        let entry = self.resolve_cpu_descriptor(dsv_handle)?;
        let res = entry.resource.as_ref()?;
        let handle = self.resolve_resource_handle(res)?;
        Some((handle, entry.mip_level))
    }

    fn lookup_rtv_subresource(&self, rtv_handle: u64) -> Option<(u64, u32, u32)> {
        let entry = self.resolve_cpu_descriptor(rtv_handle)?;
        let res = entry.resource.as_ref()?;
        let handle = self.resolve_resource_handle(res)?;
        Some((handle, entry.mip_level, entry.array_slice))
    }

    fn lookup_dsv_subresource(&self, dsv_handle: u64) -> Option<(u64, u32, u32)> {
        let entry = self.resolve_cpu_descriptor(dsv_handle)?;
        let res = entry.resource.as_ref()?;
        let handle = self.resolve_resource_handle(res)?;
        Some((handle, entry.mip_level, entry.array_slice))
    }

    fn lookup_rtv_subresource_range(&self, rtv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        let entry = self.resolve_cpu_descriptor(rtv_handle)?;
        let res = entry.resource.as_ref()?;
        let handle = self.resolve_resource_handle(res)?;
        Some((handle, entry.mip_level, entry.array_slice, entry.array_size.max(1)))
    }

    fn lookup_dsv_subresource_range(&self, dsv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        let entry = self.resolve_cpu_descriptor(dsv_handle)?;
        let res = entry.resource.as_ref()?;
        let handle = self.resolve_resource_handle(res)?;
        Some((handle, entry.mip_level, entry.array_slice, entry.array_size.max(1)))
    }

    fn lookup_command_signature_is_graphics(&self, cmd_sig_handle: u64) -> Option<bool> {
        let sig = self
            .tables
            .command_signatures
            .get(Handle::from_raw(cmd_sig_handle))?;
        Some(sig.is_graphics())
    }
}
