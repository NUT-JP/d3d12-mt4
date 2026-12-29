//! Shared `#[repr(C)]` ABI, generational handles, flat POD command stream, and C header codegen.

pub mod codegen;

use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

pub use codegen::generate_c_header;

/// Wire ABI version verified during `Mt4UnixOp::Init`.
pub const MT4_WIRE_ABI_VERSION: u32 = 2;

/// Raw sentinel value representing a null handle.
pub const NULL_HANDLE_RAW: u64 = 0;

/// Single-source generational handle passed across PE <-> arm64 boundary.
/// Lower 32 bits: slot index; upper 32 bits: non-zero generation counter (0 reserved for null).
#[repr(transparent)]
pub struct Handle<T> {
    raw: u64,
    _marker: PhantomData<fn() -> T>,
}

// `fn() -> T` is always Send + Sync regardless of T.
unsafe impl<T> Send for Handle<T> {}
unsafe impl<T> Sync for Handle<T> {}

impl<T> Copy for Handle<T> {}
impl<T> Clone for Handle<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for Handle<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}
impl<T> Eq for Handle<T> {}

impl<T> Hash for Handle<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> Default for Handle<T> {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Handle(slot={}, gen={})",
            self.slot_index(),
            self.generation()
        )
    }
}

impl<T> Handle<T> {
    #[inline]
    pub const fn null() -> Self {
        Self {
            raw: NULL_HANDLE_RAW,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self {
            raw,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn from_parts(slot_index: u32, generation: u32) -> Self {
        debug_assert!(generation != 0 || slot_index == 0);
        Self {
            raw: ((generation as u64) << 32) | (slot_index as u64),
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.raw
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.raw == NULL_HANDLE_RAW
    }

    #[inline]
    pub const fn slot_index(self) -> u32 {
        (self.raw & 0xFFFF_FFFF) as u32
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        (self.raw >> 32) as u32
    }
}

// Handle marker tags
pub enum DeviceTag {}
pub enum CommandQueueTag {}
pub enum CommandAllocatorTag {}
pub enum CommandListTag {}
pub enum ResourceTag {}
pub enum DescriptorHeapTag {}
pub enum RootSignatureTag {}
pub enum PipelineStateTag {}
pub enum FenceTag {}
pub enum SwapChainTag {}
pub enum HeapTag {}
pub enum CommandSignatureTag {}
pub enum QueryHeapTag {}

#[repr(u32)]
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Mt4ObjectKind {
    Device = 1,
    CommandQueue = 2,
    CommandAllocator = 3,
    CommandList = 4,
    Resource = 5,
    DescriptorHeap = 6,
    RootSignature = 7,
    PipelineState = 8,
    Fence = 9,
    SwapChain = 10,
    Heap = 11,
    CommandSignature = 12,
    QueryHeap = 13,
}

/// Tag-length-value header written into 64 KB command staging chunks.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CmdHeader {
    pub op: u16,
    pub flags: u16,
    /// Total command size in bytes including this 8-byte header. MUST be >= 8 and a multiple of 8.
    pub byte_len: u32,
}

/// Slice describing a PE-allocated command recording chunk in shared 64-bit address space.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ChunkSlice {
    pub ptr: *const u8,
    pub len: u32,
    pub _pad: u32,
}

#[repr(u16)]
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum CmdOp {
    SetPipelineState = 1,
    SetGraphicsRootSignature = 2,
    SetComputeRootSignature = 3,
    SetDescriptorHeaps = 4,
    SetGraphicsRoot32BitConstants = 5,
    SetComputeRoot32BitConstants = 6,
    SetGraphicsRootDescriptorTable = 7,
    SetComputeRootDescriptorTable = 8,
    SetGraphicsRootCbvSrvUav = 9,
    SetComputeRootCbvSrvUav = 10,

    OmSetRenderTargets = 20,
    ClearRenderTargetView = 21,
    ClearDepthStencilView = 22,
    IaSetPrimitiveTopology = 23,
    IaSetVertexBuffers = 24,
    IaSetIndexBuffer = 25,
    RsSetViewports = 26,
    RsSetScissorRects = 27,
    OmSetBlendFactor = 28,
    OmSetStencilRef = 29,

    DrawInstanced = 40,
    DrawIndexedInstanced = 41,
    Dispatch = 42,
    ExecuteIndirect = 43,

    CopyBufferRegion = 50,
    CopyTextureRegion = 51,
    ResourceBarrier = 52,
    EnhancedBarrier = 53,
    BeginQuery = 54,
    EndQuery = 55,
    ResolveQueryData = 56,
    ClearUnorderedAccessView = 57,
    ResolveSubresource = 58,
    SetPredication = 59,
    SoSetTargets = 60,
    EndRenderPass = 61,
    WriteBufferImmediate = 62,
}

impl CmdOp {
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::SetPipelineState),
            2 => Some(Self::SetGraphicsRootSignature),
            3 => Some(Self::SetComputeRootSignature),
            4 => Some(Self::SetDescriptorHeaps),
            5 => Some(Self::SetGraphicsRoot32BitConstants),
            6 => Some(Self::SetComputeRoot32BitConstants),
            7 => Some(Self::SetGraphicsRootDescriptorTable),
            8 => Some(Self::SetComputeRootDescriptorTable),
            9 => Some(Self::SetGraphicsRootCbvSrvUav),
            10 => Some(Self::SetComputeRootCbvSrvUav),
            20 => Some(Self::OmSetRenderTargets),
            21 => Some(Self::ClearRenderTargetView),
            22 => Some(Self::ClearDepthStencilView),
            23 => Some(Self::IaSetPrimitiveTopology),
            24 => Some(Self::IaSetVertexBuffers),
            25 => Some(Self::IaSetIndexBuffer),
            26 => Some(Self::RsSetViewports),
            27 => Some(Self::RsSetScissorRects),
            28 => Some(Self::OmSetBlendFactor),
            29 => Some(Self::OmSetStencilRef),
            40 => Some(Self::DrawInstanced),
            41 => Some(Self::DrawIndexedInstanced),
            42 => Some(Self::Dispatch),
            43 => Some(Self::ExecuteIndirect),
            50 => Some(Self::CopyBufferRegion),
            51 => Some(Self::CopyTextureRegion),
            52 => Some(Self::ResourceBarrier),
            53 => Some(Self::EnhancedBarrier),
            54 => Some(Self::BeginQuery),
            55 => Some(Self::EndQuery),
            56 => Some(Self::ResolveQueryData),
            57 => Some(Self::ClearUnorderedAccessView),
            58 => Some(Self::ResolveSubresource),
            59 => Some(Self::SetPredication),
            60 => Some(Self::SoSetTargets),
            61 => Some(Self::EndRenderPass),
            62 => Some(Self::WriteBufferImmediate),
            _ => None,
        }
    }
}

// =============================================================================
// Command Stream POD Payloads (all 8-byte aligned multiples)
// =============================================================================

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdSetHandle {
    pub handle: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdSetDescriptorHeaps {
    pub count: u32,
    pub _pad: u32,
    pub handles: [u64; 2],
}

/// Followed inline by `num_32bit` `u32` words padded to an 8-byte boundary.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdSetRoot32BitConstants {
    pub root_param: u32,
    pub num_32bit: u32,
    pub dest_offset: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdSetRootDescriptorTable {
    pub root_param: u32,
    pub _pad: u32,
    pub base_gpu_ptr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdSetRootCbvSrvUav {
    pub root_param: u32,
    pub kind: u32,
    pub gpu_va: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdOmSetRenderTargets {
    pub num_rtvs: u32,
    pub has_dsv: u32,
    pub rtv_handles: [u64; 8],
    pub dsv_handle: u64,
}

/// Followed inline by `rect_count` `ScissorWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdClearRenderTargetView {
    pub rtv_handle: u64,
    pub color: [f32; 4],
    pub rect_count: u32,
    pub _pad_rect: u32,
}

/// Followed inline by `rect_count` `ScissorWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdClearDepthStencilView {
    pub dsv_handle: u64,
    pub flags: u32,
    pub stencil: u8,
    pub _pad: [u8; 3],
    pub depth: f32,
    pub rect_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdIaSetPrimitiveTopology {
    pub topology: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VertexBufferViewWire {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub stride_bytes: u32,
}

/// Followed inline by `num_views` `VertexBufferViewWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdIaSetVertexBuffers {
    pub start_slot: u32,
    pub num_views: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdIaSetIndexBuffer {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ViewportWire {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub min_z: f32,
    pub max_z: f32,
}

/// Followed inline by `count` `ViewportWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdRsSetViewports {
    pub count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ScissorWire {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Followed inline by `count` `ScissorWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdRsSetScissorRects {
    pub count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdOmSetBlendFactor {
    pub rgba: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdOmSetStencilRef {
    pub stencil_ref: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdDrawInstanced {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub start_vertex: u32,
    pub start_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdDrawIndexedInstanced {
    pub index_count: u32,
    pub instance_count: u32,
    pub start_index: u32,
    pub base_vertex: i32,
    pub start_instance: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdDispatch {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdExecuteIndirect {
    pub cmd_sig_handle: u64,
    pub max_count: u32,
    pub _pad: u32,
    pub arg_buf: u64,
    pub arg_off: u64,
    pub count_buf: u64,
    pub count_off: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdCopyBufferRegion {
    pub dst: u64,
    pub dst_off: u64,
    pub src: u64,
    pub src_off: u64,
    pub num_bytes: u64,
}

/// D3D12_TEXTURE_COPY_TYPE equivalent on wire.
pub const TEXTURE_COPY_SUBRESOURCE_INDEX: u32 = 0;
pub const TEXTURE_COPY_PLACED_FOOTPRINT: u32 = 1;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdCopyTextureRegion {
    pub dst: u64,
    pub src: u64,
    pub dst_subresource: u32,
    pub src_subresource: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_z: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub src_z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub has_src_box: u32,
    pub dst_kind: u32,
    pub src_kind: u32,
    pub footprint_offset: u64,
    pub footprint_row_pitch: u32,
    pub footprint_format: u32,
    pub footprint_width: u32,
    pub footprint_height: u32,
    pub footprint_depth: u32,
    pub _pad_end: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct LegacyBarrierWire {
    pub kind: u32,
    pub flags: u32,
    pub resource: u64,
    pub resource_after: u64,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
    pub _pad: u32,
}

/// Followed inline by `count` `LegacyBarrierWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdResourceBarrier {
    pub count: u32,
    pub _pad: u32,
}

pub const ENHANCED_BARRIER_GLOBAL: u32 = 0;
pub const ENHANCED_BARRIER_TEXTURE: u32 = 1;
pub const ENHANCED_BARRIER_BUFFER: u32 = 2;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct EnhancedBarrierGroupWire {
    pub barrier_type: u32,
    pub num_barriers: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct GlobalBarrierWire {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BufferBarrierWire {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub resource: u64,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct TextureBarrierWire {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub resource: u64,
    pub first_mip: u32,
    pub num_mips: u32,
    pub first_slice: u32,
    pub num_slices: u32,
    pub first_plane: u32,
    pub num_planes: u32,
    pub flags: u32,
    pub _pad: u32,
}

/// Followed inline by `num_groups` `EnhancedBarrierGroupWire` sections.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdEnhancedBarrier {
    pub num_groups: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdQueryOp {
    pub query_heap: u64,
    pub query_type: u32,
    pub index: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdResolveQueryData {
    pub query_heap: u64,
    pub query_type: u32,
    pub start_index: u32,
    pub count: u32,
    pub _pad: u32,
    pub dst_resource: u64,
    pub aligned_dst_offset: u64,
}

/// Followed inline by `num_rects` `ScissorWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdClearUnorderedAccessView {
    pub resource: u64,
    pub cpu_handle: u64,
    pub values: [u32; 4],
    pub is_float: u32,
    pub num_rects: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdResolveSubresource {
    pub dst: u64,
    pub src: u64,
    pub dst_subresource: u32,
    pub src_subresource: u32,
    pub format: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdSetPredication {
    pub resource: u64,
    pub offset: u64,
    pub op: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamOutputViewWire {
    pub buffer_location: u64,
    pub size_in_bytes: u64,
    pub buffer_filled_size_location: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CmdSoSetTargets {
    pub start_slot: u32,
    pub num_views: u32,
    pub views: [StreamOutputViewWire; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct WriteBufferImmediateParamWire {
    pub dest_gpu_va: u64,
    pub value: u32,
    pub mode: u32,
}

/// Followed inline by `count` `WriteBufferImmediateParamWire` entries.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CmdWriteBufferImmediate {
    pub count: u32,
    pub _pad: u32,
}

// =============================================================================
// Wine Unixlib ABI (`Mt4UnixOp`)
// =============================================================================

#[repr(u32)]
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Mt4UnixOp {
    Init = 0,
    CreateDevice = 1,
    DestroyObject = 2,
    CreateCommandQueue = 3,
    CreateCommandAllocator = 4,
    ResetCommandAllocator = 5,
    CreateCommandList = 6,
    ResetCommandList = 7,
    CloseCommandList = 8,
    ExecuteCommandLists = 9,
    CreateCommittedResource = 10,
    MapResource = 11,
    UnmapResource = 12,
    CreateFence = 13,
    FenceGetCompletedValue = 14,
    WaitForFence = 15,
    FenceSignalCpu = 16,
    QueueSignal = 17,
    QueueWait = 18,
    CreateDescriptorHeap = 19,
    CreateView = 20,
    CopyDescriptorsSimple = 21,
    CreateRootSignature = 22,
    CreateGraphicsPipelineState = 23,
    CreateComputePipelineState = 24,
    CreateSwapChainForHwnd = 25,
    SwapChainPresent = 26,
    SwapChainResizeBuffers = 27,
    QueryAdapterInfo = 28,
    SwapChainGetCurrentBackBufferIndex = 29,
    CreateHeap = 30,
    CreatePlacedResource = 31,
    CreateCommandSignature = 32,
    CreateQueryHeap = 33,
    GetResourceAllocationInfo = 34,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixInitArgs {
    pub abi_version: u32,
    pub out_metal4_supported: u32,
    pub out_adapter_name: [u8; 128],
    pub out_vram_bytes: u64,
    pub out_luid_low: u32,
    pub out_luid_high: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateDeviceArgs {
    pub adapter_index: u32,
    pub min_feature_level: u32,
    pub out_device: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixDestroyObjectArgs {
    pub handle: u64,
    pub kind: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateCommandQueueArgs {
    pub device: u64,
    pub queue_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
    pub out_queue: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateCommandAllocatorArgs {
    pub device: u64,
    pub list_type: u32,
    pub _pad: u32,
    pub out_alloc: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixResetCommandAllocatorArgs {
    pub alloc: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateCommandListArgs {
    pub device: u64,
    pub node_mask: u32,
    pub list_type: u32,
    pub alloc: u64,
    pub initial_pso: u64,
    pub out_list: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixResetCommandListArgs {
    pub list: u64,
    pub alloc: u64,
    pub initial_pso: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCloseCommandListArgs {
    pub list: u64,
    pub chunks_ptr: *const ChunkSlice,
    pub chunk_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixExecuteCommandListsArgs {
    pub queue: u64,
    pub lists_ptr: *const u64,
    pub count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateCommittedResourceArgs {
    pub device: u64,
    pub heap_type: u32,
    pub heap_flags: u32,
    pub dimension: u32,
    pub resource_flags: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub initial_state: u32,
    pub has_clear_value: u32,
    pub clear_format: u32,
    pub clear_depth: f32,
    pub clear_color: [f32; 4],
    pub clear_stencil: u8,
    pub _pad: [u8; 7],
    pub out_resource: u64,
    pub out_gpu_va: u64,
    pub out_cpu_ptr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixMapResourceArgs {
    pub resource: u64,
    pub subresource: u32,
    pub _pad: u32,
    pub out_cpu_ptr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixUnmapResourceArgs {
    pub resource: u64,
    pub subresource: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateFenceArgs {
    pub device: u64,
    pub initial_value: u64,
    pub flags: u32,
    pub _pad: u32,
    pub out_fence: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixFenceGetCompletedValueArgs {
    pub fence: u64,
    pub out_value: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixWaitForFenceArgs {
    pub fence: u64,
    pub value: u64,
    pub timeout_ms: u64,
    pub out_timed_out: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixFenceSignalCpuArgs {
    pub fence: u64,
    pub value: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixQueueSignalWaitArgs {
    pub queue: u64,
    pub fence: u64,
    pub value: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateDescriptorHeapArgs {
    pub device: u64,
    pub heap_type: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub node_mask: u32,
    pub out_heap: u64,
    pub out_cpu_start: u64,
    pub out_gpu_start: u64,
    pub out_stride: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateViewArgs {
    pub device: u64,
    pub kind: u32,
    pub format: u32,
    pub resource: u64,
    pub dest_cpu_ptr: u64,
    pub counter_resource: u64,
    pub counter_offset: u64,
    pub buffer_first_elem: u64,
    pub buffer_num_elems: u32,
    pub buffer_stride: u32,
    pub buffer_flags: u32,
    pub cbv_size_bytes: u32,
    pub view_dimension: u32,
    pub shader_4_comp_mapping: u32,
    pub tex_most_detailed_mip: u32,
    pub tex_mip_levels: u32,
    pub tex_first_array_slice: u32,
    pub tex_array_size: u32,
    pub tex_plane_slice: u32,
    pub resource_min_lod_clamp: f32,
    pub sampler_filter: u32,
    pub sampler_addr: [u32; 3],
    pub sampler_mip_lod_bias: f32,
    pub sampler_max_aniso: u32,
    pub sampler_cmp_func: u32,
    pub sampler_min_lod: f32,
    pub sampler_max_lod: f32,
    pub sampler_border_color: [f32; 4],
    pub dsv_flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCopyDescriptorsSimpleArgs {
    pub device: u64,
    pub num: u32,
    pub _pad: u32,
    pub dst_cpu: u64,
    pub src_cpu: u64,
    pub heap_type: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateRootSignatureArgs {
    pub device: u64,
    pub blob_ptr: *const u8,
    pub blob_len: u32,
    pub node_mask: u32,
    pub out_rs: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct InputElementWire {
    pub semantic_name: [u8; 64],
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SoDeclarationEntryWire {
    pub semantic_name: [u8; 64],
    pub stream: u32,
    pub semantic_index: u32,
    pub start_component: u8,
    pub component_count: u8,
    pub output_slot: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateGraphicsPipelineStateArgs {
    pub device: u64,
    pub root_signature: u64,
    pub vs_ptr: *const u8,
    pub vs_len: u32,
    pub _pad_vs: u32,
    pub ps_ptr: *const u8,
    pub ps_len: u32,
    pub _pad_ps: u32,
    pub input_elements_ptr: *const InputElementWire,
    pub num_input_elements: u32,
    pub primitive_topology_type: u32,
    pub num_render_targets: u32,
    pub dsv_format: u32,
    pub rtv_formats: [u32; 8],
    pub sample_count: u32,
    pub sample_quality: u32,
    pub sample_mask: u32,
    pub cull_mode: u32,
    pub fill_mode: u32,
    pub front_counter_clockwise: u32,
    pub depth_clip_enable: u32,
    pub depth_enable: u32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: u32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub has_stream_output: u8,
    pub _pad_st: [u8; 1],
    pub front_stencil_fail_op: u8,
    pub front_stencil_depth_fail_op: u8,
    pub front_stencil_pass_op: u8,
    pub front_stencil_func: u8,
    pub back_stencil_fail_op: u8,
    pub back_stencil_depth_fail_op: u8,
    pub back_stencil_pass_op: u8,
    pub back_stencil_func: u8,
    pub blend_enable: [u32; 8],
    pub src_blend: [u32; 8],
    pub dst_blend: [u32; 8],
    pub blend_op: [u32; 8],
    pub src_blend_alpha: [u32; 8],
    pub dst_blend_alpha: [u32; 8],
    pub blend_op_alpha: [u32; 8],
    pub render_target_write_mask: [u8; 8],
    pub so_entries_ptr: *const SoDeclarationEntryWire,
    pub num_so_entries: u32,
    pub so_num_strides: u32,
    pub so_strides: [u32; 4],
    pub so_rasterized_stream: u32,
    pub ib_strip_cut_value: u32,
    pub out_pso: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateComputePipelineStateArgs {
    pub device: u64,
    pub root_signature: u64,
    pub cs_ptr: *const u8,
    pub cs_len: u32,
    pub node_mask: u32,
    pub out_pso: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateSwapChainForHwndArgs {
    pub queue: u64,
    pub hwnd: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub buffer_count: u32,
    pub out_swapchain: u64,
    pub out_buffers: [u64; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixSwapChainPresentArgs {
    pub swapchain: u64,
    pub sync_interval: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixSwapChainResizeBuffersArgs {
    pub swapchain: u64,
    pub buffer_count: u32,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub out_buffers: [u64; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixQueryAdapterInfoArgs {
    pub adapter_index: u32,
    pub _pad: u32,
    pub out_name_utf8: [u8; 128],
    pub out_luid_low: u32,
    pub out_luid_high: i32,
    pub out_vram_bytes: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixSwapChainGetCurrentBackBufferIndexArgs {
    pub swapchain: u64,
    pub out_index: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateHeapArgs {
    pub device: u64,
    pub size_in_bytes: u64,
    pub alignment: u64,
    pub heap_type: u32,
    pub heap_flags: u32,
    pub cpu_page_property: u32,
    pub memory_pool: u32,
    pub out_heap: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreatePlacedResourceArgs {
    pub device: u64,
    pub heap: u64,
    pub heap_offset: u64,
    pub dimension: u32,
    pub resource_flags: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub initial_state: u32,
    pub has_clear_value: u32,
    pub clear_format: u32,
    pub clear_depth: f32,
    pub clear_color: [f32; 4],
    pub clear_stencil: u8,
    pub _pad: [u8; 7],
    pub out_resource: u64,
    pub out_gpu_va: u64,
    pub out_cpu_ptr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct IndirectArgumentWire {
    pub arg_type: u32,
    pub u0: u32,
    pub u1: u32,
    pub u2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateCommandSignatureArgs {
    pub device: u64,
    pub root_signature: u64,
    pub args_ptr: *const IndirectArgumentWire,
    pub byte_stride: u32,
    pub num_arguments: u32,
    pub node_mask: u32,
    pub _pad: u32,
    pub out_cmd_sig: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixCreateQueryHeapArgs {
    pub device: u64,
    pub query_type: u32,
    pub count: u32,
    pub node_mask: u32,
    pub _pad: u32,
    pub out_query_heap: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct UnixGetResourceAllocationInfoArgs {
    pub device: u64,
    pub dimension: u32,
    pub resource_flags: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub _pad: u32,
    pub out_size_in_bytes: u64,
    pub out_alignment: u64,
}
