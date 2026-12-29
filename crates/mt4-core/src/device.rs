//! D3D12 device state and shared object registry tables.

use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use mt4_hal::{
    Mt4Buffer, Mt4ComputePipeline, Mt4Device, Mt4PixelFormat, Mt4PrimitiveTopologyClass,
    Mt4RenderPipeline, Mt4ResourceOptions, Mt4StorageMode, Mt4Texture, Mt4TextureType,
    Mt4TextureUsage, RenderColorAttachmentDesc, RenderPipelineDescriptor, TextureDescriptor,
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
    so_prepare_pso: OnceLock<Mt4ComputePipeline>,
    pred_copy_buf_pso: OnceLock<Mt4ComputePipeline>,
    pred_clear_rt_psos: RwLock<HashMap<(u32, u32, bool), Arc<Mt4RenderPipeline>>>,
    clear_dsv_psos: RwLock<HashMap<u32, Arc<Mt4RenderPipeline>>>,
    clear_dsv_dss: RwLock<HashMap<u32, Arc<mt4_hal::Mt4DepthStencilState>>>,
    write_buf_imm_pso: OnceLock<Mt4ComputePipeline>,
    null_vbv_buffer: OnceLock<Mt4Buffer>,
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
            .filter(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("off"))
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
            so_prepare_pso: OnceLock::new(),
            pred_copy_buf_pso: OnceLock::new(),
            pred_clear_rt_psos: RwLock::new(HashMap::new()),
            clear_dsv_psos: RwLock::new(HashMap::new()),
            clear_dsv_dss: RwLock::new(HashMap::new()),
            write_buf_imm_pso: OnceLock::new(),
            null_vbv_buffer: OnceLock::new(),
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

    pub fn null_vbv_va(&self) -> Mt4Result<u64> {
        if let Some(buf) = self.null_vbv_buffer.get() {
            return Ok(buf.gpu_address());
        }
        let buf = self
            .hal
            .new_buffer(65536, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
        if let Some(ptr) = buf.cpu_ptr() {
            unsafe { core::ptr::write_bytes(ptr, 0, 65536) };
        }
        if self.null_vbv_buffer.set(buf).is_ok() {
            self.residency
                .add_allocation(self.null_vbv_buffer.get().unwrap());
        }
        Ok(self.null_vbv_buffer.get().unwrap().gpu_address())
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

    pub fn so_prepare_pso(&self) -> Mt4Result<&Mt4ComputePipeline> {
        if let Some(pso) = self.so_prepare_pso.get() {
            return Ok(pso);
        }
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct Mt4SoTarget {
    uint64_t buf_va;
    uint64_t buf_size;
    uint64_t base_offset;
    uint32_t stride;
    uint32_t max_verts;
};
struct Mt4SoVb {
    uint64_t va;
    uint32_t size;
    uint32_t stride;
};
struct Mt4SoDrawInfo {
    uint32_t total_verts;
    uint32_t emitted_per_inst;
    uint32_t start_vertex;
    uint32_t start_instance;
    uint32_t topology;
    uint32_t is_indexed;
    uint32_t ib_is_u16;
    uint32_t start_index;
    uint64_t ib_va;
    uint32_t ib_size;
    uint32_t strip_cut;
    uint64_t expanded_va;
    uint32_t use_expanded;
    uint32_t _pad0;
    Mt4SoTarget targets[4];
    Mt4SoVb vbs[16];
};
struct Mt4SoPrepareParams {
    uint32_t mode;
    uint32_t cmd_index;
    uint32_t max_count;
    uint32_t byte_stride;
    uint32_t action_offset;
    uint32_t has_count_buf;
    uint32_t has_pred;
    uint32_t pred_op;
    uint32_t topology;
    uint32_t strip_cut;
    uint32_t direct_a0;
    uint32_t direct_a1;
    uint32_t direct_a2;
    uint32_t direct_a3;
    uint32_t direct_a4;
    uint32_t has_ib_override;
    uint32_t ib_override_off;
    uint32_t num_vb_overrides;
    uint64_t arg_buf_va;
    uint64_t count_buf_va;
    uint64_t pred_buf_va;
    uint64_t ib_va;
    uint32_t ib_size;
    uint32_t ib_is_u16;
    uint64_t expanded_va;
    uint32_t expanded_cap;
    uint32_t _pad_exp;
    uint64_t so_buf_va[4];
    uint64_t so_buf_size[4];
    uint64_t so_filled_va[4];
    uint32_t so_stride[4];
    uint32_t vb_override_slot[16];
    uint32_t vb_override_off[16];
    uint64_t cpu_vb_va[16];
    uint32_t cpu_vb_size[16];
    uint32_t cpu_vb_stride[16];
};

static inline uint32_t so_load_u32(uint64_t addr) {
    const device uchar* p = reinterpret_cast<const device uchar*>(addr);
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}
static inline uint64_t so_load_u64(uint64_t addr) {
    return uint64_t(so_load_u32(addr)) | (uint64_t(so_load_u32(addr + 4ul)) << 32ul);
}
static inline void so_store_u64(uint64_t addr, uint64_t v) {
    device uchar* p = reinterpret_cast<device uchar*>(addr);
    for (uint i = 0u; i < 8u; ++i) p[i] = uchar((v >> (i * 8u)) & 0xFFul);
}

kernel void mt4_so_prepare(
    constant Mt4SoPrepareParams& p [[buffer(0)]],
    device Mt4SoDrawInfo& out_info [[buffer(1)]],
    device uint32_t* out_dispatch [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    bool skip = false;
    if (p.has_pred != 0u && p.pred_buf_va != 0ul) {
        uint64_t pv = so_load_u64(p.pred_buf_va);
        skip = (p.pred_op == 0u) ? (pv == 0ul) : (pv != 0ul);
    }
    if (!skip && p.mode >= 2u && p.has_count_buf != 0u && p.count_buf_va != 0ul) {
        uint32_t actual = min(so_load_u32(p.count_buf_va), p.max_count);
        if (p.cmd_index >= actual) skip = true;
    }

    for (uint i = 0u; i < 16u; ++i) {
        out_info.vbs[i].va = p.cpu_vb_va[i];
        out_info.vbs[i].size = p.cpu_vb_size[i];
        out_info.vbs[i].stride = p.cpu_vb_stride[i];
    }
    uint64_t ib_va = p.ib_va;
    uint32_t ib_size = p.ib_size;
    uint32_t ib_is_u16 = p.ib_is_u16;

    uint32_t count = 0u, inst_count = 0u, start_vert = 0u, start_idx = 0u, start_inst = 0u;
    uint32_t is_indexed = (p.mode == 1u || p.mode == 3u) ? 1u : 0u;
    if (!skip) {
        if (p.mode == 0u) {
            count = p.direct_a0;
            inst_count = p.direct_a1;
            start_vert = p.direct_a2;
            start_inst = p.direct_a3;
        } else if (p.mode == 1u) {
            count = p.direct_a0;
            inst_count = p.direct_a1;
            start_idx = p.direct_a2;
            start_vert = p.direct_a3;
            start_inst = p.direct_a4;
        } else if (p.arg_buf_va != 0ul) {
            uint64_t entry_va = p.arg_buf_va + uint64_t(p.cmd_index) * uint64_t(p.byte_stride);
            for (uint k = 0u; k < p.num_vb_overrides && k < 16u; ++k) {
                uint slot = p.vb_override_slot[k];
                if (slot < 16u) {
                    uint64_t v_va = entry_va + uint64_t(p.vb_override_off[k]);
                    out_info.vbs[slot].va = so_load_u64(v_va);
                    out_info.vbs[slot].size = so_load_u32(v_va + 8ul);
                    out_info.vbs[slot].stride = so_load_u32(v_va + 12ul);
                }
            }
            if (p.has_ib_override != 0u) {
                uint64_t i_va = entry_va + uint64_t(p.ib_override_off);
                ib_va = so_load_u64(i_va);
                ib_size = so_load_u32(i_va + 8ul);
                uint32_t fmt = so_load_u32(i_va + 12ul);
                ib_is_u16 = (fmt != 42u) ? 1u : 0u;
            }
            uint64_t act_va = entry_va + uint64_t(p.action_offset);
            if (p.mode == 2u) {
                count = so_load_u32(act_va + 0ul);
                inst_count = so_load_u32(act_va + 4ul);
                start_vert = so_load_u32(act_va + 8ul);
                start_inst = so_load_u32(act_va + 12ul);
            } else {
                count = so_load_u32(act_va + 0ul);
                inst_count = so_load_u32(act_va + 4ul);
                start_idx = so_load_u32(act_va + 8ul);
                start_vert = so_load_u32(act_va + 12ul);
                start_inst = so_load_u32(act_va + 16ul);
            }
        }
    }

    uint32_t vpp = 1u;
    uint32_t emitted_per_inst = 0u;
    uint32_t use_expanded = 0u;
    if (p.topology == 1u) {
        vpp = 1u; emitted_per_inst = count;
    } else if (p.topology == 2u) {
        vpp = 2u; emitted_per_inst = (count / 2u) * 2u;
    } else if (p.topology == 3u) {
        vpp = 2u;
        if (is_indexed != 0u && p.strip_cut != 0u && ib_va != 0ul && p.expanded_va != 0ul) {
            use_expanded = 1u;
            uint32_t cut = (p.strip_cut == 1u) ? 0xFFFFu : 0xFFFFFFFFu;
            device uint32_t* exp = reinterpret_cast<device uint32_t*>(p.expanded_va);
            bool has_prev = false;
            uint32_t prev = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                uint32_t idx = 0u;
                uint32_t pos = start_idx + i;
                if (ib_is_u16 != 0u) {
                    if (uint64_t(pos) * 2ul + 2ul <= uint64_t(ib_size)) {
                        const device uchar* q = reinterpret_cast<const device uchar*>(ib_va + uint64_t(pos) * 2ul);
                        idx = uint32_t(q[0]) | (uint32_t(q[1]) << 8u);
                    }
                } else {
                    if (uint64_t(pos) * 4ul + 4ul <= uint64_t(ib_size)) idx = so_load_u32(ib_va + uint64_t(pos) * 4ul);
                }
                if (idx == cut) { has_prev = false; continue; }
                if (has_prev && emitted_per_inst + 2u <= p.expanded_cap) {
                    exp[emitted_per_inst++] = prev;
                    exp[emitted_per_inst++] = idx;
                }
                prev = idx;
                has_prev = true;
            }
        } else {
            emitted_per_inst = (count >= 2u) ? (count - 1u) * 2u : 0u;
        }
    } else if (p.topology == 4u) {
        vpp = 3u; emitted_per_inst = (count / 3u) * 3u;
    } else if (p.topology == 5u) {
        vpp = 3u;
        if (is_indexed != 0u && p.strip_cut != 0u && ib_va != 0ul && p.expanded_va != 0ul) {
            use_expanded = 1u;
            uint32_t cut = (p.strip_cut == 1u) ? 0xFFFFu : 0xFFFFFFFFu;
            device uint32_t* exp = reinterpret_cast<device uint32_t*>(p.expanded_va);
            uint32_t run = 0u, v0 = 0u, v1 = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                uint32_t idx = 0u;
                uint32_t pos = start_idx + i;
                if (ib_is_u16 != 0u) {
                    if (uint64_t(pos) * 2ul + 2ul <= uint64_t(ib_size)) {
                        const device uchar* q = reinterpret_cast<const device uchar*>(ib_va + uint64_t(pos) * 2ul);
                        idx = uint32_t(q[0]) | (uint32_t(q[1]) << 8u);
                    }
                } else {
                    if (uint64_t(pos) * 4ul + 4ul <= uint64_t(ib_size)) idx = so_load_u32(ib_va + uint64_t(pos) * 4ul);
                }
                if (idx == cut) { run = 0u; continue; }
                if (run >= 2u && emitted_per_inst + 3u <= p.expanded_cap) {
                    if ((run & 1u) == 0u) {
                        exp[emitted_per_inst++] = v0;
                        exp[emitted_per_inst++] = v1;
                        exp[emitted_per_inst++] = idx;
                    } else {
                        exp[emitted_per_inst++] = v1;
                        exp[emitted_per_inst++] = v0;
                        exp[emitted_per_inst++] = idx;
                    }
                }
                v0 = v1;
                v1 = idx;
                run++;
            }
        } else {
            emitted_per_inst = (count >= 3u) ? (count - 2u) * 3u : 0u;
        }
    } else {
        vpp = 1u; emitted_per_inst = count;
    }

    uint64_t total_verts64 = uint64_t(emitted_per_inst) * uint64_t(inst_count);
    uint32_t total_verts = (total_verts64 > 0xFFFFFFFFul) ? 0xFFFFFFFFu : uint32_t(total_verts64);

    out_info.total_verts = total_verts;
    out_info.emitted_per_inst = emitted_per_inst;
    out_info.start_vertex = start_vert;
    out_info.start_instance = start_inst;
    out_info.topology = p.topology;
    out_info.is_indexed = is_indexed;
    out_info.ib_is_u16 = ib_is_u16;
    out_info.start_index = start_idx;
    out_info.ib_va = ib_va;
    out_info.ib_size = ib_size;
    out_info.strip_cut = p.strip_cut;
    out_info.expanded_va = p.expanded_va;
    out_info.use_expanded = use_expanded;
    out_info._pad0 = 0u;

    uint64_t total_prims = (vpp > 0u) ? (uint64_t(total_verts) / uint64_t(vpp)) : 0ul;
    uint64_t global_fit_prims = total_prims;
    uint64_t old_filled_arr[4] = { 0ul, 0ul, 0ul, 0ul };
    uint64_t prim_bytes_arr[4] = { 0ul, 0ul, 0ul, 0ul };
    bool slot_active[4] = { false, false, false, false };
    for (uint s = 0u; s < 4u; ++s) {
        if (p.so_buf_va[s] != 0ul && p.so_buf_size[s] > 0ul && p.so_stride[s] > 0u && total_prims > 0ul) {
            slot_active[s] = true;
            old_filled_arr[s] = (p.so_filled_va[s] != 0ul) ? so_load_u64(p.so_filled_va[s]) : 0ul;
            uint64_t rem = (old_filled_arr[s] < p.so_buf_size[s]) ? (p.so_buf_size[s] - old_filled_arr[s]) : 0ul;
            prim_bytes_arr[s] = uint64_t(vpp) * uint64_t(p.so_stride[s]);
            uint64_t slot_fit = (prim_bytes_arr[s] > 0ul) ? min(total_prims, rem / prim_bytes_arr[s]) : 0ul;
            global_fit_prims = min(global_fit_prims, slot_fit);
        }
    }
    uint32_t global_fit_verts = uint32_t(global_fit_prims * uint64_t(vpp));
    for (uint s = 0u; s < 4u; ++s) {
        if (slot_active[s]) {
            out_info.targets[s].buf_va = p.so_buf_va[s];
            out_info.targets[s].buf_size = p.so_buf_size[s];
            out_info.targets[s].base_offset = old_filled_arr[s];
            out_info.targets[s].stride = p.so_stride[s];
            out_info.targets[s].max_verts = global_fit_verts;
            if (p.so_filled_va[s] != 0ul) {
                so_store_u64(p.so_filled_va[s], old_filled_arr[s] + global_fit_prims * prim_bytes_arr[s]);
            }
        } else {
            out_info.targets[s].buf_va = 0ul;
            out_info.targets[s].buf_size = 0ul;
            out_info.targets[s].base_offset = 0ul;
            out_info.targets[s].stride = 0u;
            out_info.targets[s].max_verts = 0u;
        }
    }

    if (total_verts > 0u) {
        out_dispatch[0] = (total_verts + 63u) / 64u;
        out_dispatch[1] = 1u;
        out_dispatch[2] = 1u;
    } else {
        out_dispatch[0] = 0u;
        out_dispatch[1] = 0u;
        out_dispatch[2] = 0u;
    }
}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_so_prepare"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_so_prepare"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_so_prepare", &[])?;
        let _ = self.so_prepare_pso.set(pso);
        Ok(self.so_prepare_pso.get().unwrap())
    }

    pub fn pred_clear_rt_pso(
        &self,
        pixel_format: Mt4PixelFormat,
        sample_count: u32,
        layered: bool,
    ) -> Mt4Result<Arc<Mt4RenderPipeline>> {
        let sc = sample_count.max(1);
        let key = (pixel_format.0, sc, layered);
        if let Some(pso) = self.pred_clear_rt_psos.read().unwrap().get(&key) {
            return Ok(pso.clone());
        }
        let int_bounds = crate::dxgi_format::mt4_format_integer_clear_bounds(pixel_format);
        let (ret_ty, ret_expr) = match int_bounds {
            Some((min_v, _)) if min_v < 0.0 => ("int4", "int4(trunc(c))"),
            Some(_) => ("uint4", "uint4(trunc(max(c, float4(0.0f))))"),
            None => ("float4", "c"),
        };
        let vs_code = if layered {
            r#"struct Mt4ClearVsOut {
    float4 pos [[position]];
    uint layer [[render_target_array_index]];
};
vertex Mt4ClearVsOut mt4_pred_clear_vs(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    Mt4ClearVsOut out;
    out.pos = float4(pos[vid], 0.0f, 1.0f);
    out.layer = iid;
    return out;
}"#
        } else {
            r#"vertex float4 mt4_pred_clear_vs(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    return float4(pos[vid], 0.0f, 1.0f);
}"#
        };
        let msl = format!(
            r#"#include <metal_stdlib>
using namespace metal;
{vs_code}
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
            raster_sample_count: sc,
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
            .insert(key, pso.clone());
        Ok(pso)
    }

    pub fn clear_dsv_pso(&self, sample_count: u32) -> Mt4Result<Arc<Mt4RenderPipeline>> {
        let sc = sample_count.max(1);
        if let Some(pso) = self.clear_dsv_psos.read().unwrap().get(&sc) {
            return Ok(pso.clone());
        }
        let msl = r#"#include <metal_stdlib>
using namespace metal;
vertex float4 mt4_clear_dsv_vs(uint vid [[vertex_id]], constant float &depth [[buffer(0)]]) {
    float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    return float4(pos[vid], depth, 1.0f);
}
fragment void mt4_clear_dsv_ps() {}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_clear_dsv"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_clear_dsv"))?;
        let rp_desc = RenderPipelineDescriptor {
            vertex_library: &lib,
            vertex_function: "mt4_clear_dsv_vs",
            fragment_library: Some(&lib),
            fragment_function: Some("mt4_clear_dsv_ps"),
            color_attachments: Vec::new(),
            raster_sample_count: sc,
            rasterization_enabled: true,
            input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
            vertex_attributes: Vec::new(),
            vertex_layouts: Vec::new(),
            label: Some("mt4_clear_dsv"),
        };
        let pso = Arc::new(compiler.new_render_pipeline(&rp_desc, &[])?);
        self.clear_dsv_psos.write().unwrap().insert(sc, pso.clone());
        Ok(pso)
    }

    pub fn clear_dsv_dss(&self, clear_flags: u32) -> Mt4Result<Arc<mt4_hal::Mt4DepthStencilState>> {
        let key = clear_flags & 3;
        if let Some(dss) = self.clear_dsv_dss.read().unwrap().get(&key) {
            return Ok(dss.clone());
        }
        let write_depth = (key & 1) != 0;
        let write_stencil = (key & 2) != 0;
        let st_op = mt4_sys::Mt4StencilOpDesc {
            stencil_compare_function: mt4_hal::Mt4CompareFunction::Always as u32,
            stencil_failure_operation: mt4_hal::Mt4StencilOperation::Replace as u32,
            depth_failure_operation: mt4_hal::Mt4StencilOperation::Replace as u32,
            depth_stencil_pass_operation: mt4_hal::Mt4StencilOperation::Replace as u32,
            read_mask: 0xFF,
            write_mask: if write_stencil { 0xFF } else { 0 },
        };
        let dsd = mt4_sys::Mt4DepthStencilDesc {
            depth_compare_function: mt4_hal::Mt4CompareFunction::Always as u32,
            depth_write_enabled: write_depth,
            stencil_enabled: write_stencil,
            front_face: st_op,
            back_face: st_op,
        };
        let dss = Arc::new(self.hal.new_depth_stencil_state(&dsd)?);
        self.clear_dsv_dss.write().unwrap().insert(key, dss.clone());
        Ok(dss)
    }

    pub fn write_buf_imm_pso(&self) -> Mt4Result<&Mt4ComputePipeline> {
        if let Some(pso) = self.write_buf_imm_pso.get() {
            return Ok(pso);
        }
        let msl = r#"#include <metal_stdlib>
using namespace metal;
kernel void mt4_write_buf_imm(
    constant uint &val [[buffer(0)]],
    device uint *dst [[buffer(1)]])
{
    dst[0] = val;
}
"#;
        let compiler = self.hal.new_compiler(None, Some("mt4_write_buf_imm"))?;
        let lib = compiler.new_library_with_source(msl, Some("mt4_write_buf_imm"))?;
        let pso = compiler.new_compute_pipeline(&lib, "mt4_write_buf_imm", &[])?;
        let _ = self.write_buf_imm_pso.set(pso);
        Ok(self.write_buf_imm_pso.get().unwrap())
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
    uint elem_bytes;
    uint num_comps;
    uint v0;
    uint v1;
    uint v2;
    uint v3;
};
kernel void mt4_clear_uav_buf_u32(
    constant ClearUavBufParams &p [[buffer(0)]],
    device uchar *dst_bytes [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.num_elems) return;
    uint idx = p.start_elem + gid;
    if (p.elem_bytes == 1u) {
        dst_bytes[idx] = uchar(p.v0 & 0xFFu);
    } else if (p.elem_bytes == 2u) {
        device ushort *dst16 = reinterpret_cast<device ushort *>(dst_bytes);
        dst16[idx] = ushort(p.v0 & 0xFFFFu);
    } else {
        device uint *dst32 = reinterpret_cast<device uint *>(dst_bytes);
        uint vals[4] = { p.v0, p.v1, p.v2, p.v3 };
        uint stride_u32 = p.elem_bytes >> 2u;
        uint base = idx * stride_u32;
        for (uint c = 0; c < p.num_comps; ++c) {
            dst32[base + c] = vals[c];
        }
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
