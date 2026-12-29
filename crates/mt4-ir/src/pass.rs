//! Pass segmentation and Metal 4 IR compilation from decoded command streams.

use mt4_wire::{
    CmdCopyBufferRegion, CmdCopyTextureRegion, CmdDispatch, CmdDrawIndexedInstanced,
    CmdDrawInstanced, CmdExecuteIndirect, CmdResolveQueryData, CmdResolveSubresource,
    CmdSoSetTargets, ScissorWire, StreamOutputViewWire, VertexBufferViewWire, ViewportWire,
};

use crate::barrier::{
    enhanced_access_is_potential_read, enhanced_layout_is_potential_read,
    legacy_state_is_potential_read, resolve_enhanced_barriers, resolve_legacy_barrier,
    stages_from_barrier_access, stages_from_barrier_sync, BarrierScope, Mt4Barrier, Mt4Stages,
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_BARRIER_SYNC_SPLIT, D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY,
    D3D12_RESOURCE_BARRIER_FLAG_END_ONLY, D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
};
use crate::decode::{decode_command_chunks, DecodeError, DecodedCmd};

/// Resource dimension / kind exposed to `mt4-ir` without importing HAL types.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ResourceKind {
    Buffer,
    Texture1D,
    Texture2D,
    Texture3D,
    Unknown,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ResourceLayoutInfo {
    pub kind: ResourceKind,
    pub width: u32,
    pub height: u32,
    pub depth_or_array: u16,
    pub mip_levels: u16,
    pub pixel_format: u32,
}

/// Pure lookup trait implemented by `mt4-core` for resource and view dimensions.
pub trait ResourceLayoutLookup {
    fn lookup_resource(&self, handle: u64) -> Option<ResourceLayoutInfo>;
    fn lookup_rtv_extent(&self, rtv_handle: u64) -> Option<(u32, u32)>;
    fn lookup_dsv_extent(&self, dsv_handle: u64) -> Option<(u32, u32)>;

    /// Optional mapping from an RTV handle to `(resource_handle, subresource_key)` for
    /// cross-pass alias, copy, barrier, and `StoreAction::DontCare` tracking.
    fn lookup_rtv_resource(&self, _rtv_handle: u64) -> Option<(u64, u32)> {
        None
    }

    /// Optional mapping from a DSV handle to `(resource_handle, subresource_key)` for
    /// cross-pass alias, copy, barrier, and `StoreAction::DontCare` tracking.
    fn lookup_dsv_resource(&self, _dsv_handle: u64) -> Option<(u64, u32)> {
        None
    }

    /// Optional mapping from an RTV handle to `(resource_handle, mip_level, array_slice)` for
    /// cross-pass alias, copy, barrier, and `StoreAction::DontCare` tracking.
    fn lookup_rtv_subresource(&self, rtv_handle: u64) -> Option<(u64, u32, u32)> {
        self.lookup_rtv_resource(rtv_handle)
            .map(|(res, mip)| (res, mip, 0))
    }

    /// Optional mapping from a DSV handle to `(resource_handle, mip_level, array_slice)` for
    /// cross-pass alias, copy, barrier, and `StoreAction::DontCare` tracking.
    fn lookup_dsv_subresource(&self, dsv_handle: u64) -> Option<(u64, u32, u32)> {
        self.lookup_dsv_resource(dsv_handle)
            .map(|(res, mip)| (res, mip, 0))
    }

    /// Optional mapping from an RTV handle to `(resource_handle, mip_level, first_slice, slice_count)`
    /// for cross-pass alias, copy, barrier, and `StoreAction::DontCare` tracking.
    fn lookup_rtv_subresource_range(&self, rtv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        self.lookup_rtv_subresource(rtv_handle).map(|(r, m, s)| {
            (r, m, s, if s == u32::MAX { u32::MAX } else { 1 })
        })
    }

    /// Optional mapping from a DSV handle to `(resource_handle, mip_level, first_slice, slice_count)`
    /// for cross-pass alias, copy, barrier, and `StoreAction::DontCare` tracking.
    fn lookup_dsv_subresource_range(&self, dsv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        self.lookup_dsv_subresource(dsv_handle).map(|(r, m, s)| {
            (r, m, s, if s == u32::MAX { u32::MAX } else { 1 })
        })
    }

    /// Optional check returning `Some(true)` if `cmd_sig_handle` is a graphics indirect signature
    /// (`DRAW`/`DRAW_INDEXED`), `Some(false)` if compute (`DISPATCH`), or `None` if unknown.
    fn lookup_command_signature_is_graphics(&self, _cmd_sig_handle: u64) -> Option<bool> {
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LoadAction {
    DontCare,
    Load,
    Clear,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StoreAction {
    DontCare,
    Store,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColorAttachmentIR {
    pub rtv_handle: u64,
    pub load_action: LoadAction,
    pub store_action: StoreAction,
    pub clear_color: [f32; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub struct DepthAttachmentIR {
    pub dsv_handle: u64,
    pub load_action: LoadAction,
    pub store_action: StoreAction,
    pub clear_depth: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StencilAttachmentIR {
    pub dsv_handle: u64,
    pub load_action: LoadAction,
    pub store_action: StoreAction,
    pub clear_stencil: u32,
}

#[derive(Clone, Debug)]
pub enum RootBindingValue {
    Constants { dest_offset: u32, words: Vec<u32> },
    DescriptorTable { base_gpu_ptr: u64 },
    CbvSrvUav { kind: u32, gpu_va: u64 },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PredicationState {
    pub resource: u64,
    pub offset: u64,
    pub op: u32,
}

#[derive(Clone, Debug, Default)]
pub struct GraphicsStateSnapshot {
    pub pipeline: Option<u64>,
    pub root_signature: Option<u64>,
    pub descriptor_heaps: Vec<u64>,
    pub root_bindings: Vec<(u32, RootBindingValue)>,
    pub primitive_topology: Option<u32>,
    pub vertex_buffers: Vec<(u32, VertexBufferViewWire)>,
    pub index_buffer: Option<(u64, u32, u32)>,
    pub viewports: Vec<ViewportWire>,
    pub scissors: Vec<ScissorWire>,
    pub blend_factor: Option<[f32; 4]>,
    pub stencil_ref: Option<u32>,
    pub predication: Option<PredicationState>,
    pub so_targets: [StreamOutputViewWire; 4],
}

#[derive(Clone, Debug, Default)]
pub struct ComputeStateSnapshot {
    pub pipeline: Option<u64>,
    pub root_signature: Option<u64>,
    pub descriptor_heaps: Vec<u64>,
    pub root_bindings: Vec<(u32, RootBindingValue)>,
    pub predication: Option<PredicationState>,
}

#[derive(Clone, Debug)]
pub enum RenderCmd {
    Barrier(Mt4Barrier),
    SetPipelineState(u64),
    SetRootSignature(u64),
    SetDescriptorHeaps(Vec<u64>),
    SetRoot32BitConstants {
        root_param: u32,
        dest_offset: u32,
        words: Vec<u32>,
    },
    SetRootDescriptorTable {
        root_param: u32,
        base_gpu_ptr: u64,
    },
    SetRootCbvSrvUav {
        root_param: u32,
        kind: u32,
        gpu_va: u64,
    },
    SetPrimitiveTopology(u32),
    SetVertexBuffers {
        start_slot: u32,
        views: Vec<VertexBufferViewWire>,
    },
    SetIndexBuffer {
        gpu_va: u64,
        size_bytes: u32,
        format: u32,
    },
    SetViewports(Vec<ViewportWire>),
    SetScissorRects(Vec<ScissorWire>),
    SetBlendFactor([f32; 4]),
    SetStencilRef(u32),
    SetPredication(Option<PredicationState>),
    SoSetTargets(CmdSoSetTargets),
    PredicatedClearRtv {
        rtv_handle: u64,
        color: [f32; 4],
        rects: Vec<ScissorWire>,
    },
    ClearDsvRect {
        dsv_handle: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: Vec<ScissorWire>,
    },
    DrawInstanced(CmdDrawInstanced),
    DrawIndexedInstanced(CmdDrawIndexedInstanced),
    ExecuteIndirect(CmdExecuteIndirect),
    BeginVisibilityQuery {
        query_heap: u64,
        boolean: bool,
        index: u32,
    },
    EndVisibilityQuery {
        query_heap: u64,
        index: u32,
    },
    WriteTimestamp {
        query_heap: u64,
        index: u32,
    },
}

#[derive(Clone, Debug)]
pub enum ComputeCmd {
    Barrier(Mt4Barrier),
    SetPipelineState(u64),
    SetRootSignature(u64),
    SetDescriptorHeaps(Vec<u64>),
    SetRoot32BitConstants {
        root_param: u32,
        dest_offset: u32,
        words: Vec<u32>,
    },
    SetRootDescriptorTable {
        root_param: u32,
        base_gpu_ptr: u64,
    },
    SetRootCbvSrvUav {
        root_param: u32,
        kind: u32,
        gpu_va: u64,
    },
    SetPredication(Option<PredicationState>),
    Dispatch(CmdDispatch),
    ExecuteIndirect(CmdExecuteIndirect),
    CopyBufferRegion(CmdCopyBufferRegion),
    CopyTextureRegion(CmdCopyTextureRegion),
    WriteTimestamp {
        query_heap: u64,
        index: u32,
    },
    ResolveQueryData(CmdResolveQueryData),
    ClearUnorderedAccessView {
        resource: u64,
        cpu_handle: u64,
        values: [u32; 4],
        is_float: bool,
        rects: Vec<ScissorWire>,
    },
    WriteBufferImmediate(Vec<mt4_wire::WriteBufferImmediateParamWire>),
}

#[derive(Clone, Debug)]
pub struct CompiledRenderPass {
    pub color_attachments: Vec<ColorAttachmentIR>,
    pub depth_attachment: Option<DepthAttachmentIR>,
    pub stencil_attachment: Option<StencilAttachmentIR>,
    pub render_target_width: u32,
    pub render_target_height: u32,
    pub visibility_query_heap: Option<u64>,
    pub visibility_zero_slots: Vec<(u64, u32)>,
    pub initial_state: GraphicsStateSnapshot,
    pub commands: Vec<RenderCmd>,
}

impl CompiledRenderPass {
    pub fn has_draws(&self) -> bool {
        self.commands.iter().any(|c| {
            matches!(
                c,
                RenderCmd::DrawInstanced(_)
                    | RenderCmd::DrawIndexedInstanced(_)
                    | RenderCmd::ExecuteIndirect(_)
            )
        })
    }
}

#[derive(Clone, Debug)]
pub struct CompiledComputePass {
    pub initial_state: ComputeStateSnapshot,
    pub commands: Vec<ComputeCmd>,
}

#[derive(Clone, Debug)]
pub enum CompiledPass {
    Render(Box<CompiledRenderPass>),
    Compute(CompiledComputePass),
    WriteTimestamp { query_heap: u64, index: u32 },
    ResolveSubresource(CmdResolveSubresource),
}

fn upsert_root_binding(bindings: &mut Vec<(u32, RootBindingValue)>, param: u32, val: RootBindingValue) {
    if let Some(entry) = bindings.iter_mut().find(|(p, _)| *p == param) {
        match (&mut entry.1, val) {
            (
                RootBindingValue::Constants {
                    dest_offset: old_off,
                    words: old_words,
                },
                RootBindingValue::Constants { dest_offset, words },
            ) => {
                // Normalize to offset 0 and merge.
                if *old_off != 0 {
                    let shift = *old_off as usize;
                    let mut normalized = vec![0u32; shift + old_words.len()];
                    normalized[shift..].copy_from_slice(old_words);
                    *old_words = normalized;
                    *old_off = 0;
                }
                let start = dest_offset as usize;
                let end = start + words.len();
                if old_words.len() < end {
                    old_words.resize(end, 0);
                }
                old_words[start..end].copy_from_slice(&words);
            }
            (slot, new_val) => *slot = new_val,
        }
    } else {
        bindings.push((param, val));
    }
}

fn upsert_vertex_buffers(
    vbs: &mut Vec<(u32, VertexBufferViewWire)>,
    start_slot: u32,
    views: &[VertexBufferViewWire],
) {
    for (idx, view) in views.iter().enumerate() {
        let slot = start_slot.saturating_add(idx as u32);
        if let Some(entry) = vbs.iter_mut().find(|(s, _)| *s == slot) {
            entry.1 = *view;
        } else {
            vbs.push((slot, *view));
        }
    }
}

struct PendingDsvClear {
    dsv_handle: u64,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AttachmentPlane {
    Color,
    Depth,
    Stencil,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TargetKey {
    Resource(u64, u32, u32, u32),
    View(u64),
}

#[derive(Debug)]
enum TimelineEvent {
    AttachmentAccess {
        pass_idx: usize,
        plane: AttachmentPlane,
        view_handle: u64,
        key: TargetKey,
        loads: bool,
        clears: bool,
    },
    CopyTexture {
        src_res: Option<u64>,
    },
    BarrierRead {
        resource: Option<u64>,
        plane_mask: u8,
    },
    DiscardTexture {
        resource: u64,
        first_mip: u32,
        num_mips: u32,
        first_slice: u32,
        num_slices: u32,
        first_plane: u32,
        num_planes: u32,
    },
}

struct PassBuilder<'a> {
    ctx: &'a dyn ResourceLayoutLookup,
    passes: Vec<CompiledPass>,
    timeline: Vec<TimelineEvent>,
    open_render: Option<CompiledRenderPass>,
    open_compute: Option<CompiledComputePass>,

    current_rtvs: Vec<u64>,
    current_dsv: Option<u64>,

    pending_rtv_clears: Vec<(u64, [f32; 4])>,
    pending_dsv_clears: Vec<PendingDsvClear>,

    gfx_state: GraphicsStateSnapshot,
    compute_state: ComputeStateSnapshot,

    pending_gfx_cmds: Vec<RenderCmd>,
    pending_compute_cmds: Vec<ComputeCmd>,

    pending_after_queue: Option<(Mt4Stages, Mt4Stages, bool)>,
    pending_split_barriers: Vec<(u64, u32, Mt4Stages, Mt4Stages, bool)>,
    active_copy_writes: Vec<(u64, u64, u128)>,
    active_copy_reads: Vec<(u64, u64, u128)>,
    has_pending_render_work: bool,
}

fn ranges_overlap(a: (u64, u64, u128), b: (u64, u64, u128)) -> bool {
    a.0 == b.0 && (a.1 as u128) < b.2 && (b.1 as u128) < a.2
}

fn enhanced_split_begin_after_stages(sync_before: u32, access_before: u32) -> Mt4Stages {
    let mut a = stages_from_barrier_sync(sync_before);
    if a.is_empty() && access_before != D3D12_BARRIER_ACCESS_NO_ACCESS {
        a = stages_from_barrier_access(access_before);
    }
    if a.is_empty() {
        Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE
    } else {
        a
    }
}

#[inline]
fn plane_range_covers(plane_idx: u32, first_plane: u32, num_planes: u32) -> bool {
    num_planes > 0
        && plane_idx >= first_plane
        && (num_planes == u32::MAX || (plane_idx as u64) < (first_plane as u64) + (num_planes as u64))
}

#[inline]
fn discard_covered_plane_mask(
    first_mip: u32,
    num_mips: u32,
    num_slices: u32,
    first_plane: u32,
    num_planes: u32,
) -> u8 {
    if first_mip == u32::MAX {
        return 0x3;
    }
    if num_mips == 0 || num_slices == 0 {
        return 0;
    }
    let mut mask = 0u8;
    if plane_range_covers(0, first_plane, num_planes) {
        mask |= 0x1;
    }
    if plane_range_covers(1, first_plane, num_planes) {
        mask |= 0x2;
    }
    mask
}

impl<'a> PassBuilder<'a> {
    fn new(ctx: &'a dyn ResourceLayoutLookup) -> Self {
        Self {
            ctx,
            passes: Vec::new(),
            timeline: Vec::new(),
            open_render: None,
            open_compute: None,
            current_rtvs: Vec::new(),
            current_dsv: None,
            pending_rtv_clears: Vec::new(),
            pending_dsv_clears: Vec::new(),
            gfx_state: GraphicsStateSnapshot::default(),
            compute_state: ComputeStateSnapshot::default(),
            pending_gfx_cmds: Vec::new(),
            pending_compute_cmds: Vec::new(),
            pending_after_queue: None,
            pending_split_barriers: Vec::new(),
            active_copy_writes: Vec::new(),
            active_copy_reads: Vec::new(),
            has_pending_render_work: false,
        }
    }

    fn rtv_key(&self, rtv_handle: u64) -> TargetKey {
        match self.ctx.lookup_rtv_subresource_range(rtv_handle) {
            Some((res, mip, first_slice, slice_count)) if res != 0 => {
                TargetKey::Resource(res, mip, first_slice, slice_count)
            }
            _ => TargetKey::View(rtv_handle),
        }
    }

    fn dsv_key(&self, dsv_handle: u64) -> TargetKey {
        match self.ctx.lookup_dsv_subresource_range(dsv_handle) {
            Some((res, mip, first_slice, slice_count)) if res != 0 => {
                TargetKey::Resource(res, mip, first_slice, slice_count)
            }
            _ => TargetKey::View(dsv_handle),
        }
    }

    fn record_render_pass_timeline(&mut self, pass_idx: usize, rp: &CompiledRenderPass) {
        for ca in &rp.color_attachments {
            if ca.rtv_handle == 0 {
                continue;
            }
            self.timeline.push(TimelineEvent::AttachmentAccess {
                pass_idx,
                plane: AttachmentPlane::Color,
                view_handle: ca.rtv_handle,
                key: self.rtv_key(ca.rtv_handle),
                loads: ca.load_action == LoadAction::Load,
                clears: ca.load_action == LoadAction::Clear
                    || ca.load_action == LoadAction::DontCare,
            });
        }
        if let Some(da) = &rp.depth_attachment {
            self.timeline.push(TimelineEvent::AttachmentAccess {
                pass_idx,
                plane: AttachmentPlane::Depth,
                view_handle: da.dsv_handle,
                key: self.dsv_key(da.dsv_handle),
                loads: da.load_action == LoadAction::Load,
                clears: da.load_action == LoadAction::Clear
                    || da.load_action == LoadAction::DontCare,
            });
        }
        if let Some(sa) = &rp.stencil_attachment {
            self.timeline.push(TimelineEvent::AttachmentAccess {
                pass_idx,
                plane: AttachmentPlane::Stencil,
                view_handle: sa.dsv_handle,
                key: self.dsv_key(sa.dsv_handle),
                loads: sa.load_action == LoadAction::Load,
                clears: sa.load_action == LoadAction::Clear
                    || sa.load_action == LoadAction::DontCare,
            });
        }
    }

    fn flush_open_render(&mut self) {
        self.pending_gfx_cmds.clear();
        if let Some(rp) = self.open_render.take() {
            let pass_idx = self.passes.len();
            self.record_render_pass_timeline(pass_idx, &rp);
            self.passes.push(CompiledPass::Render(Box::new(rp)));
            self.has_pending_render_work = true;
        }
    }

    fn flush_open_compute(&mut self) {
        self.pending_compute_cmds.clear();
        self.active_copy_writes.clear();
        self.active_copy_reads.clear();
        if let Some(cp) = self.open_compute.take() {
            self.passes.push(CompiledPass::Compute(cp));
        }
    }

    fn clear_only_initial_state(&self) -> GraphicsStateSnapshot {
        let mut s = self.gfx_state.clone();
        s.pipeline = None;
        s
    }

    fn take_after_queue_barrier_for(
        &mut self,
        domain: Mt4Stages,
        default_after: Mt4Stages,
        default_before: Mt4Stages,
    ) -> Option<Mt4Barrier> {
        let (after, before, vis) = self.pending_after_queue.take()?;
        let domain_before = before & domain;
        let remaining_before = Mt4Stages(before.0 & !domain.0);
        if !remaining_before.is_empty() {
            self.pending_after_queue = Some((after, remaining_before, vis));
        }
        if !domain_before.is_empty() || before.is_empty() {
            Some(Mt4Barrier {
                scope: BarrierScope::AfterQueue,
                after_stages: if after.is_empty() {
                    default_after
                } else {
                    after
                },
                before_stages: if domain_before.is_empty() {
                    default_before
                } else {
                    domain_before
                },
                visibility_device: vis,
            })
        } else {
            None
        }
    }

    fn emit_standalone_rtv_clear(&mut self, rtv_handle: u64, color: [f32; 4]) {
        let (w, h) = self.ctx.lookup_rtv_extent(rtv_handle).unwrap_or((0, 0));
        let mut cmds = Vec::new();
        if let Some(b) = self.take_after_queue_barrier_for(
            Mt4Stages::ALL_RENDER,
            Mt4Stages::ALL_COMPUTE,
            Mt4Stages::FRAGMENT,
        ) {
            cmds.push(RenderCmd::Barrier(b));
        }
        let rp = CompiledRenderPass {
            color_attachments: vec![ColorAttachmentIR {
                rtv_handle,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_color: color,
            }],
            depth_attachment: None,
            stencil_attachment: None,
            render_target_width: w,
            render_target_height: h,
            visibility_query_heap: None,
            visibility_zero_slots: Vec::new(),
            initial_state: self.clear_only_initial_state(),
            commands: cmds,
        };
        let pass_idx = self.passes.len();
        self.record_render_pass_timeline(pass_idx, &rp);
        self.passes.push(CompiledPass::Render(Box::new(rp)));
        self.record_barrier(
            Mt4Stages::ALL_RENDER,
            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
            true,
        );
    }

    fn emit_standalone_dsv_clear(&mut self, clear: PendingDsvClear) {
        let (w, h) = self.ctx.lookup_dsv_extent(clear.dsv_handle).unwrap_or((0, 0));
        let mut cmds = Vec::new();
        if let Some(b) = self.take_after_queue_barrier_for(
            Mt4Stages::ALL_RENDER,
            Mt4Stages::ALL_COMPUTE,
            Mt4Stages::FRAGMENT,
        ) {
            cmds.push(RenderCmd::Barrier(b));
        }
        let rp = CompiledRenderPass {
            color_attachments: Vec::new(),
            depth_attachment: clear.clear_depth.map(|d| DepthAttachmentIR {
                dsv_handle: clear.dsv_handle,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_depth: d,
            }),
            stencil_attachment: clear.clear_stencil.map(|s| StencilAttachmentIR {
                dsv_handle: clear.dsv_handle,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_stencil: s,
            }),
            render_target_width: w,
            render_target_height: h,
            visibility_query_heap: None,
            visibility_zero_slots: Vec::new(),
            initial_state: self.clear_only_initial_state(),
            commands: cmds,
        };
        let pass_idx = self.passes.len();
        self.record_render_pass_timeline(pass_idx, &rp);
        self.passes.push(CompiledPass::Render(Box::new(rp)));
        self.record_barrier(
            Mt4Stages::ALL_RENDER,
            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
            true,
        );
    }

    /// Emits any pending clears that cannot fold into an upcoming draw on `current_rtvs`/`current_dsv`.
    fn flush_unmatched_pending_clears(&mut self) {
        let mut remaining_rtv = Vec::new();
        let rtv_clears = core::mem::take(&mut self.pending_rtv_clears);
        let cleared_handles: Vec<u64> = rtv_clears.iter().map(|(h, _)| *h).collect();
        for (h, color) in rtv_clears {
            let key_h = self.rtv_key(h);
            let aliases_loaded_rtv = self.current_rtvs.iter().any(|&other| {
                other != 0
                    && other != h
                    && !cleared_handles.contains(&other)
                    && targets_overlap(key_h, h, self.rtv_key(other), other)
            });
            if self.current_rtvs.contains(&h) && !aliases_loaded_rtv {
                remaining_rtv.push((h, color));
            } else {
                self.emit_standalone_rtv_clear(h, color);
            }
        }
        self.pending_rtv_clears = remaining_rtv;

        let mut remaining_dsv = Vec::new();
        let dsv_clears = core::mem::take(&mut self.pending_dsv_clears);
        for c in dsv_clears {
            let matches_current = self.current_dsv == Some(c.dsv_handle);
            let aliases_other = self.current_dsv.is_some_and(|cur| {
                cur != c.dsv_handle
                    && targets_overlap(self.dsv_key(c.dsv_handle), c.dsv_handle, self.dsv_key(cur), cur)
            });
            if matches_current && !aliases_other {
                remaining_dsv.push(c);
            } else {
                self.emit_standalone_dsv_clear(c);
            }
        }
        self.pending_dsv_clears = remaining_dsv;
    }

    /// Flushes all pending clears as clear-only render passes (combining bound OM targets together).
    fn flush_all_pending_clears(&mut self) {
        if self.pending_rtv_clears.is_empty() && self.pending_dsv_clears.is_empty() {
            return;
        }
        self.flush_unmatched_pending_clears();
        if self.pending_rtv_clears.is_empty() && self.pending_dsv_clears.is_empty() {
            return;
        }
        // Remaining clears all match `current_rtvs` / `current_dsv`, so group them into one clear-only pass.
        let rtv_clears = core::mem::take(&mut self.pending_rtv_clears);
        let dsv_clears = core::mem::take(&mut self.pending_dsv_clears);

        let rtv_handles: Vec<u64> = rtv_clears.iter().map(|(h, _)| *h).collect();
        let dsv_handle = dsv_clears.first().map(|d| d.dsv_handle);
        let (w, h) = self.infer_rt_dims(&rtv_handles, dsv_handle);

        let mut cmds = Vec::new();
        if let Some(b) = self.take_after_queue_barrier_for(
            Mt4Stages::ALL_RENDER,
            Mt4Stages::ALL_COMPUTE,
            Mt4Stages::FRAGMENT,
        ) {
            cmds.push(RenderCmd::Barrier(b));
        }

        let color_attachments = rtv_clears
            .into_iter()
            .map(|(rtv_handle, clear_color)| ColorAttachmentIR {
                rtv_handle,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_color,
            })
            .collect();

        let (depth_attachment, stencil_attachment) = if let Some(dc) = dsv_clears.into_iter().next() {
            (
                dc.clear_depth.map(|d| DepthAttachmentIR {
                    dsv_handle: dc.dsv_handle,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_depth: d,
                }),
                dc.clear_stencil.map(|s| StencilAttachmentIR {
                    dsv_handle: dc.dsv_handle,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_stencil: s,
                }),
            )
        } else {
            (None, None)
        };

        let rp = CompiledRenderPass {
            color_attachments,
            depth_attachment,
            stencil_attachment,
            render_target_width: w,
            render_target_height: h,
            visibility_query_heap: None,
            visibility_zero_slots: Vec::new(),
            initial_state: self.clear_only_initial_state(),
            commands: cmds,
        };
        let pass_idx = self.passes.len();
        self.record_render_pass_timeline(pass_idx, &rp);
        self.passes.push(CompiledPass::Render(Box::new(rp)));
        self.record_barrier(
            Mt4Stages::ALL_RENDER,
            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
            true,
        );
    }

    fn infer_rt_dims(&self, rtvs: &[u64], dsv: Option<u64>) -> (u32, u32) {
        for &rtv in rtvs {
            if rtv != 0 {
                if let Some(dims) = self.ctx.lookup_rtv_extent(rtv) {
                    return dims;
                }
            }
        }
        if let Some(d) = dsv {
            if d != 0 {
                if let Some(dims) = self.ctx.lookup_dsv_extent(d) {
                    return dims;
                }
            }
        }
        (0, 0)
    }

    fn new_render_pass_from_current(&mut self) -> CompiledRenderPass {
        let (w, h) = self.infer_rt_dims(&self.current_rtvs, self.current_dsv);
        let rtv_clears = core::mem::take(&mut self.pending_rtv_clears);
        let dsv_clears = core::mem::take(&mut self.pending_dsv_clears);

        let trimmed_len = self
            .current_rtvs
            .iter()
            .rposition(|&h| h != 0)
            .map_or(0, |i| i + 1);
        let color_attachments = self.current_rtvs[..trimmed_len]
            .iter()
            .map(|&rtv_handle| {
                if rtv_handle == 0 {
                    ColorAttachmentIR {
                        rtv_handle: 0,
                        load_action: LoadAction::DontCare,
                        store_action: StoreAction::DontCare,
                        clear_color: [0.0; 4],
                    }
                } else if let Some((_, clear_color)) =
                    rtv_clears.iter().find(|(h, _)| *h == rtv_handle)
                {
                    ColorAttachmentIR {
                        rtv_handle,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_color: *clear_color,
                    }
                } else {
                    ColorAttachmentIR {
                        rtv_handle,
                        load_action: LoadAction::Load,
                        store_action: StoreAction::Store,
                        clear_color: [0.0; 4],
                    }
                }
            })
            .collect();

        let matched_dsv = self
            .current_dsv
            .and_then(|d| dsv_clears.iter().find(|c| c.dsv_handle == d));

        let depth_attachment = self.current_dsv.map(|dsv_handle| {
            if let Some(d) = matched_dsv.and_then(|c| c.clear_depth) {
                DepthAttachmentIR {
                    dsv_handle,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_depth: d,
                }
            } else {
                DepthAttachmentIR {
                    dsv_handle,
                    load_action: LoadAction::Load,
                    store_action: StoreAction::Store,
                    clear_depth: 1.0,
                }
            }
        });
        let stencil_attachment = self.current_dsv.map(|dsv_handle| {
            if let Some(s) = matched_dsv.and_then(|c| c.clear_stencil) {
                StencilAttachmentIR {
                    dsv_handle,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_stencil: s,
                }
            } else {
                StencilAttachmentIR {
                    dsv_handle,
                    load_action: LoadAction::Load,
                    store_action: StoreAction::Store,
                    clear_stencil: 0,
                }
            }
        });
        CompiledRenderPass {
            color_attachments,
            depth_attachment,
            stencil_attachment,
            render_target_width: w,
            render_target_height: h,
            visibility_query_heap: None,
            visibility_zero_slots: Vec::new(),
            initial_state: self.gfx_state.clone(),
            commands: Vec::new(),
        }
    }

    fn ensure_open_render(&mut self) -> &mut CompiledRenderPass {
        self.flush_open_compute();
        if let Some(rp) = &mut self.open_render {
            if !self.pending_gfx_cmds.is_empty() {
                let cmds = core::mem::take(&mut self.pending_gfx_cmds);
                rp.commands.extend(cmds);
            }
        } else {
            self.flush_unmatched_pending_clears();
            let mut rp = self.new_render_pass_from_current();
            if let Some(b) = self.take_after_queue_barrier_for(
                Mt4Stages::ALL_RENDER,
                Mt4Stages::ALL_COMPUTE,
                Mt4Stages::ALL_RENDER,
            ) {
                rp.commands.push(RenderCmd::Barrier(b));
            }
            self.pending_gfx_cmds.clear();
            self.open_render = Some(rp);
        }
        self.open_render.as_mut().unwrap()
    }

    fn ensure_open_compute(&mut self) -> &mut CompiledComputePass {
        self.flush_open_render();
        self.flush_all_pending_clears();
        if let Some(cp) = &mut self.open_compute {
            if !self.pending_compute_cmds.is_empty() {
                let cmds = core::mem::take(&mut self.pending_compute_cmds);
                cp.commands.extend(cmds);
            }
        } else {
            let mut cp = CompiledComputePass {
                initial_state: self.compute_state.clone(),
                commands: Vec::new(),
            };
            if let Some(b) = self.take_after_queue_barrier_for(
                Mt4Stages::ALL_COMPUTE,
                Mt4Stages::ALL_RENDER,
                Mt4Stages::ALL_COMPUTE,
            ) {
                cp.commands.push(ComputeCmd::Barrier(b));
            }
            self.pending_compute_cmds.clear();
            self.open_compute = Some(cp);
        }
        self.open_compute.as_mut().unwrap()
    }

    fn record_barrier(&mut self, after: Mt4Stages, before: Mt4Stages, vis: bool) {
        if after.is_empty() && before.is_empty() {
            return;
        }

        let after_compute = after.intersects(Mt4Stages::ALL_COMPUTE);
        let before_compute = before.intersects(Mt4Stages::ALL_COMPUTE);
        let after_render = after.intersects(Mt4Stages::ALL_RENDER);
        let before_render = before.intersects(Mt4Stages::ALL_RENDER);

        if after_compute && before_compute {
            if let Some(cp) = &mut self.open_compute {
                // An intra-encoder compute barrier cannot wait on prior render encoders; when
                // `after` also includes render stages and a prior render pass has not yet been
                // synchronized, emit a queue-stage barrier for those render stages first.
                if after_render && self.has_pending_render_work {
                    let q_barrier = Mt4Barrier {
                        scope: BarrierScope::AfterQueue,
                        after_stages: after & Mt4Stages::ALL_RENDER,
                        before_stages: before & Mt4Stages::ALL_COMPUTE,
                        visibility_device: vis,
                    };
                    if let Some(ComputeCmd::Barrier(prev)) = cp.commands.last_mut() {
                        if prev.scope == BarrierScope::AfterQueue {
                            prev.after_stages |= q_barrier.after_stages;
                            prev.before_stages |= q_barrier.before_stages;
                            prev.visibility_device |= q_barrier.visibility_device;
                        } else {
                            cp.commands.push(ComputeCmd::Barrier(q_barrier));
                        }
                    } else {
                        cp.commands.push(ComputeCmd::Barrier(q_barrier));
                    }
                    if q_barrier.after_stages.intersects(Mt4Stages::FRAGMENT) {
                        self.has_pending_render_work = false;
                    }
                }
                let new_barrier = Mt4Barrier {
                    scope: BarrierScope::IntraEncoder,
                    after_stages: after & Mt4Stages::ALL_COMPUTE,
                    before_stages: before & Mt4Stages::ALL_COMPUTE,
                    visibility_device: vis,
                };
                if let Some(ComputeCmd::Barrier(prev)) = cp.commands.last_mut() {
                    if prev.scope == BarrierScope::IntraEncoder {
                        prev.after_stages |= new_barrier.after_stages;
                        prev.before_stages |= new_barrier.before_stages;
                        prev.visibility_device |= new_barrier.visibility_device;
                    } else {
                        cp.commands.push(ComputeCmd::Barrier(new_barrier));
                    }
                } else {
                    cp.commands.push(ComputeCmd::Barrier(new_barrier));
                }
                if new_barrier.after_stages.intersects(Mt4Stages::BLIT)
                    && new_barrier.before_stages.intersects(Mt4Stages::BLIT)
                {
                    self.active_copy_writes.clear();
                    self.active_copy_reads.clear();
                }
                if !before_render {
                    return;
                }
            }
        }

        if after_render && !after_compute && before_compute {
            self.flush_open_render();
        } else if after_compute && before_render && !before_compute {
            self.flush_open_compute();
        } else if self.open_render.is_some() {
            self.flush_open_render();
        } else if self.open_compute.is_some() && !(after_compute && before_compute) {
            self.flush_open_compute();
        }

        match &mut self.pending_after_queue {
            Some((a, b, v)) => {
                *a |= after;
                *b |= before;
                *v |= vis;
            }
            None => {
                self.pending_after_queue = Some((after, before, vis));
            }
        }
    }

    fn pending_clears_may_alias_resources(&self, resources: &[Option<u64>]) -> bool {
        if self.pending_rtv_clears.is_empty() && self.pending_dsv_clears.is_empty() {
            return false;
        }
        for res_opt in resources {
            let Some(res) = *res_opt else {
                // Global / unknown-resource barrier conservatively flushes pending clears.
                return true;
            };
            for &(rtv, _) in &self.pending_rtv_clears {
                match self.ctx.lookup_rtv_subresource_range(rtv) {
                    Some((r, _, _, _)) if r != 0 => {
                        if r == res {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
            for dsv in &self.pending_dsv_clears {
                match self.ctx.lookup_dsv_subresource_range(dsv.dsv_handle) {
                    Some((r, _, _, _)) if r != 0 => {
                        if r == res {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
        }
        false
    }

    fn process(&mut self, cmd: DecodedCmd) -> Result<(), DecodeError> {
        match cmd {
            DecodedCmd::SetPipelineState(h) => {
                self.gfx_state.pipeline = Some(h);
                self.compute_state.pipeline = Some(h);
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetPipelineState(h));
                }
                if self.open_compute.is_some() {
                    self.pending_compute_cmds.push(ComputeCmd::SetPipelineState(h));
                }
            }
            DecodedCmd::SetGraphicsRootSignature(h) => {
                if self.gfx_state.root_signature != Some(h) {
                    self.gfx_state.root_signature = Some(h);
                    self.gfx_state.root_bindings.clear();
                }
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetRootSignature(h));
                }
            }
            DecodedCmd::SetComputeRootSignature(h) => {
                if self.compute_state.root_signature != Some(h) {
                    self.compute_state.root_signature = Some(h);
                    self.compute_state.root_bindings.clear();
                }
                if self.open_compute.is_some() {
                    self.pending_compute_cmds.push(ComputeCmd::SetRootSignature(h));
                }
            }
            DecodedCmd::SetDescriptorHeaps(heaps) => {
                self.gfx_state.descriptor_heaps = heaps.clone();
                self.compute_state.descriptor_heaps = heaps.clone();
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetDescriptorHeaps(heaps.clone()));
                }
                if self.open_compute.is_some() {
                    self.pending_compute_cmds.push(ComputeCmd::SetDescriptorHeaps(heaps));
                }
            }
            DecodedCmd::SetGraphicsRoot32BitConstants { root_param, dest_offset, words } => {
                if dest_offset > 64
                    || (dest_offset as usize)
                        .checked_add(words.len())
                        .is_none_or(|end| end > 64)
                {
                    return Err(DecodeError::InvalidCount {
                        chunk: 0,
                        offset: 0,
                        detail: "root constants exceed 64 DWORD limit",
                    });
                }
                upsert_root_binding(
                    &mut self.gfx_state.root_bindings,
                    root_param,
                    RootBindingValue::Constants { dest_offset, words: words.clone() },
                );
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetRoot32BitConstants {
                        root_param,
                        dest_offset,
                        words,
                    });
                }
            }
            DecodedCmd::SetComputeRoot32BitConstants { root_param, dest_offset, words } => {
                if dest_offset > 64
                    || (dest_offset as usize)
                        .checked_add(words.len())
                        .is_none_or(|end| end > 64)
                {
                    return Err(DecodeError::InvalidCount {
                        chunk: 0,
                        offset: 0,
                        detail: "root constants exceed 64 DWORD limit",
                    });
                }
                upsert_root_binding(
                    &mut self.compute_state.root_bindings,
                    root_param,
                    RootBindingValue::Constants { dest_offset, words: words.clone() },
                );
                if self.open_compute.is_some() {
                    self.pending_compute_cmds.push(ComputeCmd::SetRoot32BitConstants {
                        root_param,
                        dest_offset,
                        words,
                    });
                }
            }
            DecodedCmd::SetGraphicsRootDescriptorTable { root_param, base_gpu_ptr } => {
                upsert_root_binding(
                    &mut self.gfx_state.root_bindings,
                    root_param,
                    RootBindingValue::DescriptorTable { base_gpu_ptr },
                );
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetRootDescriptorTable {
                        root_param,
                        base_gpu_ptr,
                    });
                }
            }
            DecodedCmd::SetComputeRootDescriptorTable { root_param, base_gpu_ptr } => {
                upsert_root_binding(
                    &mut self.compute_state.root_bindings,
                    root_param,
                    RootBindingValue::DescriptorTable { base_gpu_ptr },
                );
                if self.open_compute.is_some() {
                    self.pending_compute_cmds.push(ComputeCmd::SetRootDescriptorTable {
                        root_param,
                        base_gpu_ptr,
                    });
                }
            }
            DecodedCmd::SetGraphicsRootCbvSrvUav { root_param, kind, gpu_va } => {
                upsert_root_binding(
                    &mut self.gfx_state.root_bindings,
                    root_param,
                    RootBindingValue::CbvSrvUav { kind, gpu_va },
                );
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetRootCbvSrvUav {
                        root_param,
                        kind,
                        gpu_va,
                    });
                }
            }
            DecodedCmd::SetComputeRootCbvSrvUav { root_param, kind, gpu_va } => {
                upsert_root_binding(
                    &mut self.compute_state.root_bindings,
                    root_param,
                    RootBindingValue::CbvSrvUav { kind, gpu_va },
                );
                if self.open_compute.is_some() {
                    self.pending_compute_cmds.push(ComputeCmd::SetRootCbvSrvUav {
                        root_param,
                        kind,
                        gpu_va,
                    });
                }
            }
            DecodedCmd::OmSetRenderTargets { rtv_handles, dsv_handle } => {
                if self.current_rtvs != rtv_handles || self.current_dsv != dsv_handle {
                    self.flush_open_render();
                    self.current_rtvs = rtv_handles;
                    self.current_dsv = dsv_handle;
                }
            }
            DecodedCmd::ClearRenderTargetView {
                rtv_handle,
                color,
                rects,
            } => {
                self.flush_open_compute();
                let had_open_render = self.open_render.is_some();
                if had_open_render {
                    self.flush_open_render();
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                }
                if self.gfx_state.predication.is_some() || !rects.is_empty() {
                    let had_pending = !self.pending_rtv_clears.is_empty()
                        || !self.pending_dsv_clears.is_empty();
                    self.flush_all_pending_clears();
                    if had_pending {
                        self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                    }
                    let (w, h) = self.infer_rt_dims(&[rtv_handle], None);
                    let mut cmds = Vec::new();
                    let barrier = self
                        .take_after_queue_barrier_for(
                            Mt4Stages::ALL_RENDER,
                            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            Mt4Stages::ALL_RENDER,
                        )
                        .unwrap_or(Mt4Barrier {
                            scope: BarrierScope::AfterQueue,
                            after_stages: Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            before_stages: Mt4Stages::ALL_RENDER,
                            visibility_device: true,
                        });
                    cmds.push(RenderCmd::Barrier(barrier));
                    cmds.push(RenderCmd::PredicatedClearRtv {
                        rtv_handle,
                        color,
                        rects,
                    });
                    let rp = CompiledRenderPass {
                        color_attachments: vec![ColorAttachmentIR {
                            rtv_handle,
                            load_action: LoadAction::Load,
                            store_action: StoreAction::Store,
                            clear_color: [0.0; 4],
                        }],
                        depth_attachment: None,
                        stencil_attachment: None,
                        render_target_width: w,
                        render_target_height: h,
                        visibility_query_heap: None,
                        visibility_zero_slots: Vec::new(),
                        initial_state: self.gfx_state.clone(),
                        commands: cmds,
                    };
                    let pass_idx = self.passes.len();
                    self.record_render_pass_timeline(pass_idx, &rp);
                    self.passes.push(CompiledPass::Render(Box::new(rp)));
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                    return Ok(());
                }
                let new_key = self.rtv_key(rtv_handle);
                let aliases_other = self.pending_rtv_clears.iter().any(|&(h, _)| {
                    h != rtv_handle && targets_overlap(self.rtv_key(h), h, new_key, rtv_handle)
                });
                if aliases_other {
                    self.flush_all_pending_clears();
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                }
                if let Some(entry) = self
                    .pending_rtv_clears
                    .iter_mut()
                    .find(|(h, _)| *h == rtv_handle)
                {
                    entry.1 = color;
                } else {
                    self.pending_rtv_clears.push((rtv_handle, color));
                }
            }
            DecodedCmd::ClearDepthStencilView {
                dsv_handle,
                flags,
                stencil,
                depth,
                rects,
            } => {
                self.flush_open_compute();
                let had_open_render = self.open_render.is_some();
                if had_open_render {
                    self.flush_open_render();
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                }
                let clear_depth = (flags & 1) != 0;
                let clear_stencil = (flags & 2) != 0;
                if !clear_depth && !clear_stencil {
                    return Ok(());
                }
                if self.gfx_state.predication.is_some() || !rects.is_empty() {
                    let had_pending = !self.pending_rtv_clears.is_empty()
                        || !self.pending_dsv_clears.is_empty();
                    self.flush_all_pending_clears();
                    if had_pending {
                        self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                    }
                    let (w, h) = self.infer_rt_dims(&[], Some(dsv_handle));
                    let mut cmds = Vec::new();
                    let barrier = self
                        .take_after_queue_barrier_for(
                            Mt4Stages::ALL_RENDER,
                            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            Mt4Stages::ALL_RENDER,
                        )
                        .unwrap_or(Mt4Barrier {
                            scope: BarrierScope::AfterQueue,
                            after_stages: Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            before_stages: Mt4Stages::ALL_RENDER,
                            visibility_device: true,
                        });
                    cmds.push(RenderCmd::Barrier(barrier));
                    cmds.push(RenderCmd::ClearDsvRect {
                        dsv_handle,
                        flags,
                        depth,
                        stencil,
                        rects,
                    });
                    let rp = CompiledRenderPass {
                        color_attachments: Vec::new(),
                        depth_attachment: clear_depth.then_some(DepthAttachmentIR {
                            dsv_handle,
                            load_action: LoadAction::Load,
                            store_action: StoreAction::Store,
                            clear_depth: depth,
                        }),
                        stencil_attachment: clear_stencil.then_some(StencilAttachmentIR {
                            dsv_handle,
                            load_action: LoadAction::Load,
                            store_action: StoreAction::Store,
                            clear_stencil: stencil as u32,
                        }),
                        render_target_width: w,
                        render_target_height: h,
                        visibility_query_heap: None,
                        visibility_zero_slots: Vec::new(),
                        initial_state: self.gfx_state.clone(),
                        commands: cmds,
                    };
                    let pass_idx = self.passes.len();
                    self.record_render_pass_timeline(pass_idx, &rp);
                    self.passes.push(CompiledPass::Render(Box::new(rp)));
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                    return Ok(());
                }
                let new_key = self.dsv_key(dsv_handle);
                let aliases_other = self.pending_dsv_clears.iter().any(|c| {
                    c.dsv_handle != dsv_handle
                        && targets_overlap(self.dsv_key(c.dsv_handle), c.dsv_handle, new_key, dsv_handle)
                });
                if aliases_other {
                    self.flush_all_pending_clears();
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                }
                if let Some(entry) = self
                    .pending_dsv_clears
                    .iter_mut()
                    .find(|c| c.dsv_handle == dsv_handle)
                {
                    if clear_depth {
                        entry.clear_depth = Some(depth);
                    }
                    if clear_stencil {
                        entry.clear_stencil = Some(stencil as u32);
                    }
                } else {
                    self.pending_dsv_clears.push(PendingDsvClear {
                        dsv_handle,
                        clear_depth: clear_depth.then_some(depth),
                        clear_stencil: clear_stencil.then_some(stencil as u32),
                    });
                }
            }
            DecodedCmd::IaSetPrimitiveTopology(t) => {
                self.gfx_state.primitive_topology = Some(t);
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetPrimitiveTopology(t));
                }
            }
            DecodedCmd::IaSetVertexBuffers { start_slot, views } => {
                upsert_vertex_buffers(&mut self.gfx_state.vertex_buffers, start_slot, &views);
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetVertexBuffers { start_slot, views });
                }
            }
            DecodedCmd::IaSetIndexBuffer { gpu_va, size_bytes, format } => {
                self.gfx_state.index_buffer = Some((gpu_va, size_bytes, format));
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetIndexBuffer {
                        gpu_va,
                        size_bytes,
                        format,
                    });
                }
            }
            DecodedCmd::RsSetViewports(vps) => {
                self.gfx_state.viewports = vps.clone();
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetViewports(vps));
                }
            }
            DecodedCmd::RsSetScissorRects(rects) => {
                self.gfx_state.scissors = rects.clone();
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetScissorRects(rects));
                }
            }
            DecodedCmd::OmSetBlendFactor(rgba) => {
                self.gfx_state.blend_factor = Some(rgba);
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetBlendFactor(rgba));
                }
            }
            DecodedCmd::OmSetStencilRef(sref) => {
                self.gfx_state.stencil_ref = Some(sref);
                if self.open_render.is_some() {
                    self.pending_gfx_cmds.push(RenderCmd::SetStencilRef(sref));
                }
            }
            DecodedCmd::DrawInstanced(d) => {
                let rp = self.ensure_open_render();
                rp.commands.push(RenderCmd::DrawInstanced(d));
            }
            DecodedCmd::DrawIndexedInstanced(d) => {
                let rp = self.ensure_open_render();
                rp.commands.push(RenderCmd::DrawIndexedInstanced(d));
            }
            DecodedCmd::Dispatch(d) => {
                let cp = self.ensure_open_compute();
                cp.commands.push(ComputeCmd::Dispatch(d));
            }
            DecodedCmd::ExecuteIndirect(ind) => {
                let is_gfx = self
                    .ctx
                    .lookup_command_signature_is_graphics(ind.cmd_sig_handle)
                    .unwrap_or_else(|| {
                        self.open_render.is_some()
                            || !self.current_rtvs.is_empty()
                            || self.current_dsv.is_some()
                    });
                if is_gfx {
                    let rp = self.ensure_open_render();
                    rp.commands.push(RenderCmd::ExecuteIndirect(ind));
                } else {
                    let cp = self.ensure_open_compute();
                    cp.commands.push(ComputeCmd::ExecuteIndirect(ind));
                }
            }
            DecodedCmd::BeginQuery(q) => {
                // D3D12_QUERY_TYPE_OCCLUSION = 0, BINARY_OCCLUSION = 1
                if q.query_type == 0 || q.query_type == 1 {
                    let rp = self.ensure_open_render();
                    if rp.visibility_query_heap.is_none() {
                        rp.visibility_query_heap = Some(q.query_heap);
                    }
                    rp.visibility_zero_slots.push((q.query_heap, q.index));
                    rp.commands.push(RenderCmd::BeginVisibilityQuery {
                        query_heap: q.query_heap,
                        boolean: q.query_type == 1,
                        index: q.index,
                    });
                }
            }
            DecodedCmd::EndQuery(q) => {
                if q.query_type == 0 || q.query_type == 1 {
                    if let Some(rp) = self.open_render.as_mut() {
                        rp.commands.push(RenderCmd::EndVisibilityQuery {
                            query_heap: q.query_heap,
                            index: q.index,
                        });
                    }
                } else if q.query_type == 2 {
                    // D3D12_QUERY_TYPE_TIMESTAMP = 2
                    if let Some(rp) = self.open_render.as_mut() {
                        rp.commands.push(RenderCmd::WriteTimestamp {
                            query_heap: q.query_heap,
                            index: q.index,
                        });
                    } else if let Some(cp) = self.open_compute.as_mut() {
                        cp.commands.push(ComputeCmd::WriteTimestamp {
                            query_heap: q.query_heap,
                            index: q.index,
                        });
                    } else {
                        self.flush_all_pending_clears();
                        self.passes.push(CompiledPass::WriteTimestamp {
                            query_heap: q.query_heap,
                            index: q.index,
                        });
                    }
                }
            }
            DecodedCmd::ResolveQueryData(r) => {
                self.flush_open_render();
                let cp = self.ensure_open_compute();
                cp.commands.push(ComputeCmd::ResolveQueryData(r));
            }
            DecodedCmd::ClearUnorderedAccessView {
                resource,
                cpu_handle,
                values,
                is_float,
                rects,
            } => {
                self.flush_open_render();
                let cp = self.ensure_open_compute();
                cp.commands.push(ComputeCmd::ClearUnorderedAccessView {
                    resource,
                    cpu_handle,
                    values,
                    is_float,
                    rects,
                });
            }
            DecodedCmd::ResolveSubresource(r) => {
                self.flush_open_render();
                self.flush_open_compute();
                self.flush_all_pending_clears();
                self.passes.push(CompiledPass::ResolveSubresource(r));
                self.timeline.push(TimelineEvent::CopyTexture {
                    src_res: if r.src != 0 { Some(r.src) } else { None },
                });
            }
            DecodedCmd::SetPredication(p) => {
                let pred = if p.resource != 0 {
                    Some(PredicationState {
                        resource: p.resource,
                        offset: p.offset,
                        op: p.op,
                    })
                } else {
                    None
                };
                self.gfx_state.predication = pred;
                self.compute_state.predication = pred;
                if let Some(rp) = self.open_render.as_mut() {
                    rp.commands.append(&mut self.pending_gfx_cmds);
                    rp.commands.push(RenderCmd::SetPredication(pred));
                }
                if let Some(cp) = self.open_compute.as_mut() {
                    cp.commands.push(ComputeCmd::SetPredication(pred));
                }
            }
            DecodedCmd::SoSetTargets(so) => {
                let start = so.start_slot as usize;
                let count = so.num_views as usize;
                for (i, &view) in so.views.iter().enumerate().take(count) {
                    let slot = start + i;
                    if slot < 4 {
                        self.gfx_state.so_targets[slot] = view;
                    }
                }
                if let Some(rp) = self.open_render.as_mut() {
                    rp.commands.append(&mut self.pending_gfx_cmds);
                    rp.commands.push(RenderCmd::SoSetTargets(so));
                }
            }
            DecodedCmd::EndRenderPass => {
                if self.open_render.is_some() {
                    self.flush_open_render();
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::ALL_RENDER, true);
                }
                self.flush_all_pending_clears();
            }
            DecodedCmd::WriteBufferImmediate(params) => {
                let had_render = self.open_render.is_some() || self.has_pending_render_work;
                self.flush_open_render();
                if had_render {
                    self.record_barrier(Mt4Stages::ALL_RENDER, Mt4Stages::DISPATCH, true);
                }
                if !params.is_empty() {
                    let cp = self.ensure_open_compute();
                    cp.commands.push(ComputeCmd::WriteBufferImmediate(params));
                }
            }
            DecodedCmd::CopyBufferRegion(c) => {
                self.flush_open_render();
                let dst_range = (c.dst, c.dst_off, (c.dst_off as u128) + (c.num_bytes as u128));
                let src_range = (c.src, c.src_off, (c.src_off as u128) + (c.num_bytes as u128));
                let needs_hazard_barrier = c.num_bytes > 0
                    && (self
                        .active_copy_writes
                        .iter()
                        .any(|&w| ranges_overlap(w, dst_range) || ranges_overlap(w, src_range))
                        || self
                            .active_copy_reads
                            .iter()
                            .any(|&r| ranges_overlap(r, dst_range)));
                let cp = self.ensure_open_compute();
                if needs_hazard_barrier {
                    cp.commands.push(ComputeCmd::Barrier(Mt4Barrier {
                        scope: BarrierScope::IntraEncoder,
                        after_stages: Mt4Stages::BLIT,
                        before_stages: Mt4Stages::BLIT,
                        visibility_device: true,
                    }));
                }
                cp.commands.push(ComputeCmd::CopyBufferRegion(c));
                if needs_hazard_barrier {
                    self.active_copy_writes.clear();
                    self.active_copy_reads.clear();
                }
                if c.num_bytes > 0 {
                    self.active_copy_writes.push(dst_range);
                    self.active_copy_reads.push(src_range);
                }
            }
            DecodedCmd::CopyTextureRegion(c) => {
                self.flush_open_render();
                let cp = self.ensure_open_compute();
                cp.commands.push(ComputeCmd::CopyTextureRegion(c));
                self.timeline.push(TimelineEvent::CopyTexture {
                    src_res: if c.src != 0 { Some(c.src) } else { None },
                });
            }
            DecodedCmd::ResourceBarrier(barriers) => {
                let mut after = Mt4Stages::NONE;
                let mut before = Mt4Stages::NONE;
                let mut vis = false;
                let mut touched_resources: Vec<Option<u64>> = Vec::with_capacity(barriers.len());
                let mut read_events: Vec<Option<u64>> = Vec::new();

                for b in &barriers {
                    if b.kind == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                        if b.state_before == b.state_after {
                            continue;
                        }
                        if (b.flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY) != 0 {
                            let (a, bf, v) = resolve_legacy_barrier(b);
                            if !a.is_empty() || !bf.is_empty() {
                                self.pending_split_barriers.push((
                                    b.resource,
                                    b.subresource,
                                    a,
                                    bf,
                                    v,
                                ));
                            }
                            if legacy_state_is_potential_read(b.state_after) {
                                read_events.push((b.resource != 0).then_some(b.resource));
                            }
                            continue;
                        }
                        if (b.flags & D3D12_RESOURCE_BARRIER_FLAG_END_ONLY) != 0 {
                            self.pending_split_barriers
                                .retain(|(r, sub, _, _, _)| !(*r == b.resource && *sub == b.subresource));
                        }
                        if legacy_state_is_potential_read(b.state_after) {
                            read_events.push((b.resource != 0).then_some(b.resource));
                        }
                        touched_resources.push((b.resource != 0).then_some(b.resource));
                    } else if b.kind == D3D12_RESOURCE_BARRIER_TYPE_UAV
                        || b.kind == D3D12_RESOURCE_BARRIER_TYPE_ALIASING
                    {
                        touched_resources.push(None);
                        read_events.push(None);
                    }

                    let (a, bf, v) = resolve_legacy_barrier(b);
                    after |= a;
                    before |= bf;
                    vis |= v;
                }

                if !after.is_empty() || !before.is_empty() {
                    self.flush_open_render();
                }
                if self.pending_clears_may_alias_resources(&touched_resources) {
                    self.flush_all_pending_clears();
                }
                for r in read_events {
                    self.timeline.push(TimelineEvent::BarrierRead {
                        resource: r,
                        plane_mask: 0x3,
                    });
                }
                self.record_barrier(after, before, vis);
            }
            DecodedCmd::EnhancedBarrier { global, buffer, texture } => {
                let (after, before, vis) = resolve_enhanced_barriers(&global, &buffer, &texture);

                let mut touched_resources: Vec<Option<u64>> = Vec::new();
                let mut read_events: Vec<(Option<u64>, u8)> = Vec::new();
                let mut discard_events: Vec<(u64, u32, u32, u32, u32, u32, u32)> = Vec::new();

                for g in &global {
                    if g.sync_after == D3D12_BARRIER_SYNC_SPLIT {
                        let a = enhanced_split_begin_after_stages(g.sync_before, g.access_before);
                        self.pending_split_barriers.push((
                            0,
                            u32::MAX,
                            a,
                            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            true,
                        ));
                    } else if g.sync_before == D3D12_BARRIER_SYNC_SPLIT {
                        self.pending_split_barriers.retain(|(r, _, _, _, _)| *r != 0);
                    }
                    touched_resources.push(None);
                    if enhanced_access_is_potential_read(g.access_after) {
                        read_events.push((None, 0x3));
                    }
                }
                for b in &buffer {
                    if b.sync_after == D3D12_BARRIER_SYNC_SPLIT {
                        let a = enhanced_split_begin_after_stages(b.sync_before, b.access_before);
                        self.pending_split_barriers.push((
                            b.resource,
                            u32::MAX,
                            a,
                            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            true,
                        ));
                    } else if b.sync_before == D3D12_BARRIER_SYNC_SPLIT {
                        self.pending_split_barriers
                            .retain(|(r, _, _, _, _)| *r != b.resource);
                    }
                    touched_resources.push((b.resource != 0).then_some(b.resource));
                    if enhanced_access_is_potential_read(b.access_after) {
                        read_events.push(((b.resource != 0).then_some(b.resource), 0x3));
                    }
                }
                for t in &texture {
                    if t.sync_after == D3D12_BARRIER_SYNC_SPLIT {
                        let a = enhanced_split_begin_after_stages(t.sync_before, t.access_before);
                        self.pending_split_barriers.push((
                            t.resource,
                            t.first_mip,
                            a,
                            Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE,
                            true,
                        ));
                    } else if t.sync_before == D3D12_BARRIER_SYNC_SPLIT {
                        self.pending_split_barriers
                            .retain(|(r, _, _, _, _)| *r != t.resource);
                    }
                    let is_discard = (t.flags & D3D12_TEXTURE_BARRIER_FLAG_DISCARD) != 0
                        || t.layout_after == D3D12_BARRIER_LAYOUT_UNDEFINED;
                    let discarded_plane_mask = if is_discard && t.resource != 0 {
                        let m = discard_covered_plane_mask(
                            t.first_mip,
                            t.num_mips,
                            t.num_slices,
                            t.first_plane,
                            t.num_planes,
                        );
                        if m != 0 {
                            discard_events.push((
                                t.resource,
                                t.first_mip,
                                t.num_mips,
                                t.first_slice,
                                t.num_slices,
                                t.first_plane,
                                t.num_planes,
                            ));
                        }
                        m
                    } else {
                        0
                    };
                    touched_resources.push((t.resource != 0).then_some(t.resource));
                    let non_discarded_planes = 0x3u8 & !discarded_plane_mask;
                    if non_discarded_planes != 0
                        && (enhanced_access_is_potential_read(t.access_after)
                            || enhanced_layout_is_potential_read(t.layout_after)
                            || t.layout_after == D3D12_BARRIER_LAYOUT_PRESENT)
                    {
                        read_events.push((
                            (t.resource != 0).then_some(t.resource),
                            non_discarded_planes,
                        ));
                    }
                }

                if !after.is_empty() || !before.is_empty() || !discard_events.is_empty() {
                    self.flush_open_render();
                }
                if self.pending_clears_may_alias_resources(&touched_resources) {
                    self.flush_all_pending_clears();
                }
                // Emit BarrierRead events before DiscardTexture so a global/resource read
                // in the same EnhancedBarrier batch always blocks StoreAction::DontCare.
                for (r, plane_mask) in read_events {
                    self.timeline.push(TimelineEvent::BarrierRead {
                        resource: r,
                        plane_mask,
                    });
                }
                for (res, first_mip, num_mips, first_slice, num_slices, first_plane, num_planes) in
                    discard_events
                {
                    self.timeline.push(TimelineEvent::DiscardTexture {
                        resource: res,
                        first_mip,
                        num_mips,
                        first_slice,
                        num_slices,
                        first_plane,
                        num_planes,
                    });
                }
                self.record_barrier(after, before, vis);
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Vec<CompiledPass> {
        self.flush_open_render();
        self.flush_all_pending_clears();
        self.flush_open_compute();

        // Drain any unclosed split barriers into pending_after_queue.
        for (_, _, a, b, v) in core::mem::take(&mut self.pending_split_barriers) {
            match &mut self.pending_after_queue {
                Some((pa, pb, pv)) => {
                    *pa |= a;
                    *pb |= b;
                    *pv |= v;
                }
                None => self.pending_after_queue = Some((a, b, v)),
            }
        }

        // Attach any trailing queue-boundary barrier as `BeforeQueue` on the last producer pass
        // so cross-command-list or Present synchronization is never silently dropped.
        if let Some((after, before, vis)) = self.pending_after_queue.take() {
            if !after.is_empty() || !before.is_empty() {
                if let Some(last_pass) = self.passes.last_mut() {
                    match last_pass {
                        CompiledPass::Render(rp) => {
                            let a = if after.is_empty() {
                                Mt4Stages::ALL_RENDER
                            } else {
                                after
                            };
                            let b = if before.is_empty() {
                                Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE
                            } else {
                                before
                            };
                            rp.commands.push(RenderCmd::Barrier(Mt4Barrier {
                                scope: BarrierScope::BeforeQueue,
                                after_stages: a,
                                before_stages: b,
                                visibility_device: vis,
                            }));
                        }
                        CompiledPass::Compute(cp) => {
                            let a = if after.is_empty() {
                                Mt4Stages::ALL_COMPUTE
                            } else {
                                after
                            };
                            let b = if before.is_empty() {
                                Mt4Stages::ALL_RENDER | Mt4Stages::ALL_COMPUTE
                            } else {
                                before
                            };
                            cp.commands.push(ComputeCmd::Barrier(Mt4Barrier {
                                scope: BarrierScope::BeforeQueue,
                                after_stages: a,
                                before_stages: b,
                                visibility_device: vis,
                            }));
                        }
                        CompiledPass::WriteTimestamp { .. }
                        | CompiledPass::ResolveSubresource(_) => {}
                    }
                }
            }
        }

        infer_transient_store_actions(&mut self.passes, &self.timeline);
        self.passes
    }
}

#[inline]
fn slice_range_for_overlap(first_slice: u32, slice_count: u32) -> (u64, u64) {
    if first_slice == u32::MAX {
        (0, u64::MAX)
    } else if slice_count == u32::MAX || slice_count == 0 {
        (first_slice as u64, u64::MAX)
    } else {
        let start = first_slice as u64;
        (start, start + slice_count as u64)
    }
}

#[inline]
fn slice_range_for_overwrite(first_slice: u32, slice_count: u32) -> Option<(u64, u64)> {
    if first_slice == u32::MAX {
        Some((0, u64::MAX))
    } else if slice_count == 0 {
        None
    } else if slice_count == u32::MAX {
        Some((first_slice as u64, u64::MAX))
    } else {
        let start = first_slice as u64;
        Some((start, start + slice_count as u64))
    }
}

#[inline]
fn slices_overlap(s1: u32, c1: u32, s2: u32, c2: u32) -> bool {
    let (a_start, a_end) = slice_range_for_overlap(s1, c1);
    let (b_start, b_end) = slice_range_for_overlap(s2, c2);
    a_start < b_end && b_start < a_end
}

#[inline]
fn slices_cover(earlier_s: u32, earlier_c: u32, later_s: u32, later_c: u32) -> bool {
    let (a_start, a_end) = slice_range_for_overlap(earlier_s, earlier_c);
    let Some((b_start, b_end)) = slice_range_for_overwrite(later_s, later_c) else {
        return false;
    };
    b_start <= a_start && b_end >= a_end
}

#[inline]
fn targets_overlap(a: TargetKey, _va: u64, b: TargetKey, _vb: u64) -> bool {
    match (a, b) {
        (TargetKey::Resource(r1, m1, s1, c1), TargetKey::Resource(r2, m2, s2, c2)) => {
            r1 == r2
                && (m1 == m2 || m1 == u32::MAX || m2 == u32::MAX)
                && slices_overlap(s1, c1, s2, c2)
        }
        (TargetKey::View(v1), TargetKey::View(v2)) => v1 == v2,
        (TargetKey::Resource(..), TargetKey::View(_))
        | (TargetKey::View(_), TargetKey::Resource(..)) => true,
    }
}

#[inline]
fn same_target(earlier: TargetKey, va: u64, later: TargetKey, vb: u64) -> bool {
    match (earlier, later) {
        (TargetKey::Resource(r1, m1, s1, c1), TargetKey::Resource(r2, m2, s2, c2)) => {
            r1 == r2 && (m2 == u32::MAX || m1 == m2) && slices_cover(s1, c1, s2, c2)
        }
        (TargetKey::View(v1), TargetKey::View(v2)) => v1 == v2,
        _ => va != 0 && va == vb,
    }
}

fn infer_transient_store_actions(passes: &mut [CompiledPass], timeline: &[TimelineEvent]) {
    for (ev_idx, ev) in timeline.iter().enumerate() {
        let TimelineEvent::AttachmentAccess {
            pass_idx,
            plane,
            view_handle,
            key,
            ..
        } = *ev
        else {
            continue;
        };

        let mut can_drop_store = false;
        let mut cursor = ev_idx + 1;
        while cursor < timeline.len() {
            match timeline[cursor] {
                TimelineEvent::AttachmentAccess {
                    pass_idx: later_pass,
                    ..
                } => {
                    // Inspect all AttachmentAccess events belonging to `later_pass` together
                    // so a Load on MRT slot 1 overrides a Clear on MRT slot 0 in the same pass.
                    let mut group_end = cursor + 1;
                    while group_end < timeline.len() {
                        if matches!(
                            timeline[group_end],
                            TimelineEvent::AttachmentAccess { pass_idx: p, .. } if p == later_pass
                        ) {
                            group_end += 1;
                        } else {
                            break;
                        }
                    }
                    if later_pass != pass_idx {
                        let mut any_load = false;
                        let mut any_full_clear = false;
                        for later in &timeline[cursor..group_end] {
                            if let TimelineEvent::AttachmentAccess {
                                plane: later_plane,
                                view_handle: later_view,
                                key: later_key,
                                loads,
                                clears,
                                ..
                            } = *later
                            {
                                if later_plane == plane {
                                    if loads && targets_overlap(key, view_handle, later_key, later_view) {
                                        any_load = true;
                                    }
                                    if clears && same_target(key, view_handle, later_key, later_view) {
                                        any_full_clear = true;
                                    }
                                }
                            }
                        }
                        if any_load {
                            can_drop_store = false;
                            break;
                        }
                        if any_full_clear {
                            can_drop_store = true;
                            break;
                        }
                    }
                    cursor = group_end;
                }
                TimelineEvent::DiscardTexture {
                    resource,
                    first_mip,
                    num_mips,
                    first_slice,
                    num_slices,
                    first_plane,
                    num_planes,
                } => {
                    if let TargetKey::Resource(res, m, s, c) = key {
                        if res == resource {
                            let covers_all = first_mip == u32::MAX;
                            let plane_idx = match plane {
                                AttachmentPlane::Color | AttachmentPlane::Depth => 0u32,
                                AttachmentPlane::Stencil => 1u32,
                            };
                            let covers_plane = covers_all
                                || plane_range_covers(plane_idx, first_plane, num_planes);
                            let covers_mip = covers_all
                                || (num_mips > 0
                                    && if m == u32::MAX {
                                        first_mip == 0 && num_mips == u32::MAX
                                    } else {
                                        m >= first_mip
                                            && (num_mips == u32::MAX
                                                || (m as u64)
                                                    < (first_mip as u64) + (num_mips as u64))
                                    });
                            let covers_slice =
                                covers_all || slices_cover(s, c, first_slice, num_slices);
                            if covers_plane && covers_mip && covers_slice {
                                can_drop_store = true;
                                break;
                            }
                        }
                    }
                    cursor += 1;
                }
                TimelineEvent::CopyTexture { src_res } => {
                    match (key, src_res) {
                        (TargetKey::Resource(res, _, _, _), Some(src)) if res != src => {}
                        _ => {
                            can_drop_store = false;
                            break;
                        }
                    }
                    cursor += 1;
                }
                TimelineEvent::BarrierRead { resource, plane_mask } => {
                    let pbit = match plane {
                        AttachmentPlane::Color | AttachmentPlane::Depth => 0x1u8,
                        AttachmentPlane::Stencil => 0x2u8,
                    };
                    if (plane_mask & pbit) != 0 {
                        match (key, resource) {
                            (TargetKey::Resource(res, _, _, _), Some(r)) if res != r => {}
                            _ => {
                                can_drop_store = false;
                                break;
                            }
                        }
                    }
                    cursor += 1;
                }
            }
        }

        if can_drop_store {
            if let Some(CompiledPass::Render(rp)) = passes.get_mut(pass_idx) {
                match plane {
                    AttachmentPlane::Color => {
                        for ca in &mut rp.color_attachments {
                            if ca.rtv_handle == view_handle {
                                ca.store_action = StoreAction::DontCare;
                            }
                        }
                    }
                    AttachmentPlane::Depth => {
                        if let Some(da) = &mut rp.depth_attachment {
                            if da.dsv_handle == view_handle {
                                da.store_action = StoreAction::DontCare;
                            }
                        }
                    }
                    AttachmentPlane::Stencil => {
                        if let Some(sa) = &mut rp.stencil_attachment {
                            if sa.dsv_handle == view_handle {
                                sa.store_action = StoreAction::DontCare;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Pure IR compiler: decodes `chunks` and emits Metal 4 `CompiledPass`es with barrier resolution.
pub fn compile_command_stream(
    chunks: &[&[u8]],
    ctx: &dyn ResourceLayoutLookup,
) -> Result<Vec<CompiledPass>, DecodeError> {
    let cmds = decode_command_chunks(chunks)?;
    let mut builder = PassBuilder::new(ctx);
    for cmd in cmds {
        builder.process(cmd)?;
    }
    Ok(builder.finish())
}
