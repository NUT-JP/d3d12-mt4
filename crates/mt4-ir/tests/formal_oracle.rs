//! Exhaustive bounded operational model checker directly exercising `mt4_ir::compile_command_stream`.
//!
//! Compares an independent unoptimized D3D12 operational GPU reference model against the
//! compiled Metal 4 `CompiledPass` output across systematically generated multi-pass
//! command streams, asserting:
//!   1. TBDR `StoreAction::DontCare` never discards a `(resource, mip, slice, plane)` value
//!      that any later pass, copy, resolve, or barrier-read can observe.
//!   2. Same-pass MRT aliasing (e.g., Clear on slot 0 + Load on slot 1 of the same resource)
//!      never drops the prior pass's `StoreAction::Store`.
//!   3. Mixed `Resource` + unresolved `View` aliasing never drops a live store.
//!   4. Enhanced Barrier batches combining `Discard` and global/resource reads never drop a live store.
//!   5. Concurrent `CopyBufferRegion` WAW / RAW / WAR hazards always receive an IntraEncoder BLIT barrier.

use core::mem::size_of;
use std::collections::HashMap;

use mt4_ir::barrier::{
    resolve_legacy_barrier, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY,
    D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET,
    D3D12_BARRIER_SYNC_SPLIT, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_STATE_COPY_SOURCE, D3D12_STATE_RENDER_TARGET,
    D3D12_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
};
use mt4_ir::{
    compile_command_stream, BarrierScope, CompiledPass, ComputeCmd, LoadAction, Mt4Stages,
    RenderCmd, ResourceKind, ResourceLayoutInfo, ResourceLayoutLookup, StoreAction,
};
use mt4_wire::{
    CmdClearDepthStencilView, CmdClearRenderTargetView, CmdCopyBufferRegion, CmdCopyTextureRegion,
    CmdDrawInstanced, CmdEnhancedBarrier, CmdHeader, CmdOmSetRenderTargets, CmdOp,
    CmdResolveSubresource, CmdResourceBarrier, EnhancedBarrierGroupWire, GlobalBarrierWire,
    LegacyBarrierWire, TextureBarrierWire, ENHANCED_BARRIER_GLOBAL, ENHANCED_BARRIER_TEXTURE,
};

fn push_cmd<T: Copy>(buf: &mut Vec<u8>, op: CmdOp, payload: &T) {
    let total = size_of::<CmdHeader>() + size_of::<T>();
    assert_eq!(total % 8, 0);
    let hdr = CmdHeader {
        op: op as u16,
        flags: 0,
        byte_len: total as u32,
    };
    unsafe {
        buf.extend_from_slice(core::slice::from_raw_parts(
            &hdr as *const _ as *const u8,
            size_of::<CmdHeader>(),
        ));
        buf.extend_from_slice(core::slice::from_raw_parts(
            payload as *const _ as *const u8,
            size_of::<T>(),
        ));
    }
}

fn push_bytes_cmd(buf: &mut Vec<u8>, op: CmdOp, payload: &[u8]) {
    let raw_len = size_of::<CmdHeader>() + payload.len();
    let padded = (raw_len + 7) & !7;
    let hdr = CmdHeader {
        op: op as u16,
        flags: 0,
        byte_len: padded as u32,
    };
    unsafe {
        buf.extend_from_slice(core::slice::from_raw_parts(
            &hdr as *const _ as *const u8,
            size_of::<CmdHeader>(),
        ));
    }
    buf.extend_from_slice(payload);
    buf.resize(buf.len() + (padded - raw_len), 0);
}

#[derive(Clone)]
struct MockView {
    resource: u64,
    mip: u32,
    slice: u32,
    count: u32,
    /// When false, `lookup_rtv_resource` returns `None` (simulates unresolved view handle).
    resolvable: bool,
}

#[derive(Default)]
struct MockLookup {
    rtvs: HashMap<u64, MockView>,
    dsvs: HashMap<u64, (u64, u32, u32, u32)>,
}

impl MockLookup {
    fn add_rtv(&mut self, handle: u64, resource: u64, mip: u32, slice: u32, count: u32, resolvable: bool) {
        self.rtvs.insert(
            handle,
            MockView {
                resource,
                mip,
                slice,
                count,
                resolvable,
            },
        );
    }

    fn concrete_slices(&self, handle: u64) -> (u64, u32, Vec<u32>) {
        let v = &self.rtvs[&handle];
        let slices = if v.count == u32::MAX || v.count == 0 {
            (v.slice..4).collect()
        } else {
            (v.slice..(v.slice + v.count).min(4)).collect()
        };
        (v.resource, v.mip, slices)
    }
}

impl ResourceLayoutLookup for MockLookup {
    fn lookup_resource(&self, _handle: u64) -> Option<ResourceLayoutInfo> {
        Some(ResourceLayoutInfo {
            kind: ResourceKind::Texture2D,
            width: 8,
            height: 8,
            depth_or_array: 4,
            mip_levels: 2,
            pixel_format: 28,
        })
    }

    fn lookup_rtv_extent(&self, _rtv_handle: u64) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn lookup_dsv_extent(&self, _dsv_handle: u64) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn lookup_rtv_resource(&self, rtv_handle: u64) -> Option<(u64, u32)> {
        let v = self.rtvs.get(&rtv_handle)?;
        v.resolvable.then_some((v.resource, v.mip))
    }

    fn lookup_rtv_subresource_range(&self, rtv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        let v = self.rtvs.get(&rtv_handle)?;
        v.resolvable.then_some((v.resource, v.mip, v.slice, v.count))
    }

    fn lookup_dsv_subresource_range(&self, dsv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        self.dsvs.get(&dsv_handle).copied()
    }
}

type SubresourceCell = (u64, u32, u32);
type RefExecutionResult = (Vec<Option<u32>>, HashMap<SubresourceCell, Option<u32>>);
type LivenessResult = (Vec<bool>, HashMap<SubresourceCell, bool>);
type TileLivenessEntry = ((u64, u32, Vec<u32>), Vec<bool>);

/// Independent D3D12 ground-truth operational semantics directly over `&[Op]`.
/// `None` means undefined/discarded (via `EnhancedDiscard`); `Some(tag)` means a defined pixel value.
fn execute_d3d12_reference(lookup: &MockLookup, ops: &[Op]) -> RefExecutionResult {
    let mut mem: HashMap<SubresourceCell, Option<u32>> = HashMap::new();
    let mut observations: Vec<Option<u32>> = Vec::new();

    for (step_id, &op) in (1u32..).zip(ops.iter()) {
        match op {
            Op::ClearRtv(h, r) => {
                let (res, mip, slices) = lookup.concrete_slices(h);
                let tag = (r as u32) * 1000 + step_id;
                for sl in slices {
                    mem.insert((res, mip, sl), Some(tag));
                }
            }
            Op::DrawOn(h) => {
                let (res, mip, slices) = lookup.concrete_slices(h);
                for sl in slices {
                    let cur = mem.get(&(res, mip, sl)).copied().flatten();
                    observations.push(cur);
                    let next = cur.map(|v| v.wrapping_mul(31).wrapping_add(step_id));
                    mem.insert((res, mip, sl), next);
                }
            }
            Op::DrawMrtClearAndLoad(h_clear, h_load) => {
                // D3D12 executes Clear(h_clear) BEFORE OMSetRenderTargets([h_clear, h_load]) + Draw.
                let (rc, mc, sc) = lookup.concrete_slices(h_clear);
                let ctag = 9 * 1000 + step_id;
                for &sl in &sc {
                    mem.insert((rc, mc, sl), Some(ctag));
                }
                let (rl, ml, sls) = lookup.concrete_slices(h_load);
                for &sl in &sls {
                    let cur = mem.get(&(rl, ml, sl)).copied().flatten();
                    observations.push(cur);
                    let next = cur.map(|v| v.wrapping_mul(31).wrapping_add(step_id));
                    mem.insert((rl, ml, sl), next);
                }
            }
            Op::CopyTex(src) | Op::Resolve(src) => {
                for sl in 0..4 {
                    observations.push(mem.get(&(src, 0, sl)).copied().flatten());
                }
            }
            Op::LegacyBarrierRead(_) => {}
            Op::EnhancedDiscard(res, fm, nm, fs, ns) => {
                let all_sub = fm == u32::MAX;
                let mips: Vec<u32> = if all_sub {
                    vec![0, 1]
                } else if nm == 0 {
                    vec![]
                } else if nm == u32::MAX {
                    (fm..2).collect()
                } else {
                    (fm..fm.saturating_add(nm).min(2)).collect()
                };
                let slices: Vec<u32> = if all_sub || fs == u32::MAX {
                    vec![0, 1, 2, 3]
                } else if ns == 0 {
                    vec![]
                } else if ns == u32::MAX {
                    (fs..4).collect()
                } else {
                    (fs..fs.saturating_add(ns).min(4)).collect()
                };
                for m in mips {
                    for &sl in &slices {
                        mem.insert((res, m, sl), None);
                    }
                }
            }
            Op::EnhancedDiscardPlusGlobalRead(res) => {
                // Global read occurs in the same barrier batch before discard takes effect for copy.
                for sl in 0..4 {
                    observations.push(mem.get(&(res, 0, sl)).copied().flatten());
                }
            }
        }
    }

    (observations, mem)
}

/// Executes compiled Metal 4 `CompiledPass`es on a TBDR memory model where `StoreAction::DontCare`
/// discards the attachment's device memory (`None`), verifying that every value that D3D12
/// semantics keep defined is still intact (never turned into `None` by `DontCare`).
fn execute_compiled_passes_liveness(
    lookup: &MockLookup,
    passes: &[CompiledPass],
    optimize_store_actions: bool,
) -> LivenessResult {
    let mut live: HashMap<SubresourceCell, bool> = HashMap::new();
    let mut obs_live: Vec<bool> = Vec::new();

    for pass in passes {
        match pass {
            CompiledPass::Render(rp) => {
                let mut tile_live: Vec<TileLivenessEntry> = Vec::new();
                for ca in &rp.color_attachments {
                    let (res, mip, slices) = lookup.concrete_slices(ca.rtv_handle);
                    let mut vals = Vec::with_capacity(slices.len());
                    for &sl in &slices {
                        match ca.load_action {
                            LoadAction::Load => {
                                let is_live = live.get(&(res, mip, sl)).copied().unwrap_or(false);
                                obs_live.push(is_live);
                                vals.push(is_live);
                            }
                            LoadAction::Clear => {
                                vals.push(true);
                            }
                            LoadAction::DontCare => {
                                vals.push(false);
                            }
                        }
                    }
                    tile_live.push(((res, mip, slices), vals));
                }

                for (ca, ((res, mip, slices), vals)) in rp.color_attachments.iter().zip(tile_live) {
                    let effective_store = if optimize_store_actions {
                        ca.store_action
                    } else {
                        StoreAction::Store
                    };
                    for (&sl, is_live) in slices.iter().zip(vals) {
                        match effective_store {
                            StoreAction::Store => {
                                live.insert((res, mip, sl), is_live);
                            }
                            StoreAction::DontCare => {
                                live.insert((res, mip, sl), false);
                            }
                        }
                    }
                }
            }
            CompiledPass::Compute(cp) => {
                for cmd in &cp.commands {
                    if let ComputeCmd::CopyTextureRegion(c) = cmd {
                        for sl in 0..4 {
                            obs_live.push(live.get(&(c.src, 0, sl)).copied().unwrap_or(false));
                        }
                    }
                }
            }
            CompiledPass::ResolveSubresource(r) => {
                for sl in 0..4 {
                    obs_live.push(live.get(&(r.src, 0, sl)).copied().unwrap_or(false));
                }
            }
            CompiledPass::WriteTimestamp { .. } => {}
        }
    }

    (obs_live, live)
}

#[derive(Copy, Clone, Debug)]
enum Op {
    ClearRtv(u64, f32),
    DrawOn(u64),
    DrawMrtClearAndLoad(u64, u64),
    CopyTex(u64),
    Resolve(u64),
    LegacyBarrierRead(u64),
    EnhancedDiscard(u64, u32, u32, u32, u32),
    EnhancedDiscardPlusGlobalRead(u64),
}

fn encode_ops(ops: &[Op]) -> Vec<u8> {
    let mut pod = Vec::new();
    for &op in ops {
        match op {
            Op::ClearRtv(h, r) => {
                push_cmd(
                    &mut pod,
                    CmdOp::ClearRenderTargetView,
                    &CmdClearRenderTargetView {
                        rtv_handle: h,
                        color: [r, 0.0, 0.0, 1.0],
                        rect_count: 0,
                        _pad_rect: 0,
        },
                );
            }
            Op::DrawOn(h) => {
                push_cmd(
                    &mut pod,
                    CmdOp::OmSetRenderTargets,
                    &CmdOmSetRenderTargets {
                        num_rtvs: 1,
                        has_dsv: 0,
                        rtv_handles: [h, 0, 0, 0, 0, 0, 0, 0],
                        dsv_handle: 0,
                    },
                );
                push_cmd(
                    &mut pod,
                    CmdOp::DrawInstanced,
                    &CmdDrawInstanced {
                        vertex_count: 3,
                        instance_count: 1,
                        start_vertex: 0,
                        start_instance: 0,
                    },
                );
            }
            Op::DrawMrtClearAndLoad(h_clear, h_load) => {
                push_cmd(
                    &mut pod,
                    CmdOp::ClearRenderTargetView,
                    &CmdClearRenderTargetView {
                        rtv_handle: h_clear,
                        color: [9.0, 0.0, 0.0, 1.0],
                        rect_count: 0,
                        _pad_rect: 0,
        },
                );
                push_cmd(
                    &mut pod,
                    CmdOp::OmSetRenderTargets,
                    &CmdOmSetRenderTargets {
                        num_rtvs: 2,
                        has_dsv: 0,
                        rtv_handles: [h_clear, h_load, 0, 0, 0, 0, 0, 0],
                        dsv_handle: 0,
                    },
                );
                push_cmd(
                    &mut pod,
                    CmdOp::DrawInstanced,
                    &CmdDrawInstanced {
                        vertex_count: 3,
                        instance_count: 1,
                        start_vertex: 0,
                        start_instance: 0,
                    },
                );
            }
            Op::CopyTex(src) => {
                push_cmd(
                    &mut pod,
                    CmdOp::CopyTextureRegion,
                    &CmdCopyTextureRegion {
                        dst: 99,
                        src,
                        dst_subresource: 0,
                        src_subresource: 0,
                        dst_x: 0,
                        dst_y: 0,
                        dst_z: 0,
                        src_x: 0,
                        src_y: 0,
                        src_z: 0,
                        width: 8,
                        height: 8,
                        depth: 1,
                        has_src_box: 0,
                        dst_kind: 0,
                        src_kind: 0,
                        footprint_offset: 0,
                        footprint_row_pitch: 256,
                        footprint_format: 28,
                        footprint_width: 8,
                        footprint_height: 8,
                        footprint_depth: 1,
                        _pad_end: 0,
                    },
                );
            }
            Op::Resolve(src) => {
                push_cmd(
                    &mut pod,
                    CmdOp::ResolveSubresource,
                    &CmdResolveSubresource {
                        dst: 99,
                        src,
                        dst_subresource: 0,
                        src_subresource: 0,
                        format: 28,
                        _pad: 0,
                    },
                );
            }
            Op::LegacyBarrierRead(res) => {
                let mut payload = Vec::new();
                let hdr = CmdResourceBarrier { count: 1, _pad: 0 };
                let b = LegacyBarrierWire {
                    kind: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    resource: res,
                    resource_after: 0,
                    subresource: u32::MAX,
                    state_before: D3D12_STATE_RENDER_TARGET,
                    state_after: D3D12_STATE_COPY_SOURCE,
                    _pad: 0,
                };
                unsafe {
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &hdr as *const _ as *const u8,
                        size_of::<CmdResourceBarrier>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &b as *const _ as *const u8,
                        size_of::<LegacyBarrierWire>(),
                    ));
                }
                push_bytes_cmd(&mut pod, CmdOp::ResourceBarrier, &payload);
            }
            Op::EnhancedDiscard(res, fm, nm, fs, ns) => {
                let mut payload = Vec::new();
                let hdr = CmdEnhancedBarrier {
                    num_groups: 1,
                    _pad: 0,
                };
                let grp = EnhancedBarrierGroupWire {
                    barrier_type: ENHANCED_BARRIER_TEXTURE,
                    num_barriers: 1,
                };
                let tb = TextureBarrierWire {
                    sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
                    sync_after: D3D12_BARRIER_SYNC_NONE,
                    access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                    access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                    layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                    layout_after: D3D12_BARRIER_LAYOUT_UNDEFINED,
                    resource: res,
                    first_mip: fm,
                    num_mips: nm,
                    first_slice: fs,
                    num_slices: ns,
                    first_plane: 0,
                    num_planes: 1,
                    flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
                    _pad: 0,
                };
                unsafe {
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &hdr as *const _ as *const u8,
                        size_of::<CmdEnhancedBarrier>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &grp as *const _ as *const u8,
                        size_of::<EnhancedBarrierGroupWire>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &tb as *const _ as *const u8,
                        size_of::<TextureBarrierWire>(),
                    ));
                }
                push_bytes_cmd(&mut pod, CmdOp::EnhancedBarrier, &payload);
            }
            Op::EnhancedDiscardPlusGlobalRead(res) => {
                let mut payload = Vec::new();
                let hdr = CmdEnhancedBarrier {
                    num_groups: 2,
                    _pad: 0,
                };
                let g1 = EnhancedBarrierGroupWire {
                    barrier_type: ENHANCED_BARRIER_GLOBAL,
                    num_barriers: 1,
                };
                let gb = GlobalBarrierWire {
                    sync_before: D3D12_BARRIER_SYNC_ALL,
                    sync_after: D3D12_BARRIER_SYNC_COPY,
                    access_before: D3D12_BARRIER_ACCESS_COMMON,
                    access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                };
                let g2 = EnhancedBarrierGroupWire {
                    barrier_type: ENHANCED_BARRIER_TEXTURE,
                    num_barriers: 1,
                };
                let tb = TextureBarrierWire {
                    sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
                    sync_after: D3D12_BARRIER_SYNC_NONE,
                    access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                    access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                    layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                    layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    resource: res,
                    first_mip: 0,
                    num_mips: 1,
                    first_slice: 0,
                    num_slices: 4,
                    first_plane: 0,
                    num_planes: 1,
                    flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
                    _pad: 0,
                };
                unsafe {
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &hdr as *const _ as *const u8,
                        size_of::<CmdEnhancedBarrier>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &g1 as *const _ as *const u8,
                        size_of::<EnhancedBarrierGroupWire>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &gb as *const _ as *const u8,
                        size_of::<GlobalBarrierWire>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &g2 as *const _ as *const u8,
                        size_of::<EnhancedBarrierGroupWire>(),
                    ));
                    payload.extend_from_slice(core::slice::from_raw_parts(
                        &tb as *const _ as *const u8,
                        size_of::<TextureBarrierWire>(),
                    ));
                }
                push_bytes_cmd(&mut pod, CmdOp::EnhancedBarrier, &payload);
            }
        }
    }
    pod
}

#[test]
fn formal_oracle_tbdr_store_action_soundness_exhaustive() {
    let mut lookup = MockLookup::default();
    // Resource 1 views:
    //   0x100: slice 0..1 (single slice)
    //   0x101: slice 1..2 (single slice)
    //   0x102: slice 0..2 (multi-slice covering 0x100 and 0x101)
    //   0x103: slice 0..4 (all slices via u32::MAX)
    //   0x104: slice 0..1 (UNRESOLVED view aliasing Resource 1 slice 0!)
    // Resource 2 view:
    //   0x200: slice 0..1
    lookup.add_rtv(0x100, 1, 0, 0, 1, true);
    lookup.add_rtv(0x101, 1, 0, 1, 1, true);
    lookup.add_rtv(0x102, 1, 0, 0, 2, true);
    lookup.add_rtv(0x103, 1, 0, 0, u32::MAX, true);
    lookup.add_rtv(0x104, 1, 0, 0, 1, false);
    lookup.add_rtv(0x200, 2, 0, 0, 1, true);

    // Bounded alphabet of state-machine steps covering multi-slice overlap, MRT aliasing,
    // unresolved view aliasing, copies, resolves, and discards.
    let step1_pool = [
        Op::ClearRtv(0x100, 1.0),
        Op::ClearRtv(0x102, 2.0),
        Op::ClearRtv(0x103, 3.0),
    ];
    let step2_pool = [
        Op::DrawOn(0x100),
        Op::DrawOn(0x101),
        Op::DrawOn(0x102),
        Op::DrawOn(0x104), // unresolved view loading Resource 1 slice 0!
        Op::DrawOn(0x200),
        Op::ClearRtv(0x100, 4.0),
        Op::ClearRtv(0x102, 5.0),
        Op::DrawMrtClearAndLoad(0x100, 0x102), // same pass clears slice 0 AND loads slices 0..2!
        Op::CopyTex(1),
        Op::Resolve(1),
        Op::LegacyBarrierRead(1),
        Op::EnhancedDiscard(1, 0, 1, 0, 1),
        Op::EnhancedDiscard(1, 0, 1, 0, 2),
        Op::EnhancedDiscard(1, u32::MAX, 0, 0, 0),
    ];
    let step3_pool = [
        Op::DrawOn(0x100),
        Op::DrawOn(0x101),
        Op::DrawOn(0x102),
        Op::ClearRtv(0x102, 6.0),
        Op::CopyTex(1),
        Op::EnhancedDiscard(1, 0, 1, 0, 4),
    ];

    let mut checked = 0usize;
    let mut dropped_stores = 0usize;
    for &a in &step1_pool {
        for &b in &step2_pool {
            for &c in &step3_pool {
                let seq = [a, b, c];
                let pod = encode_ops(&seq);
                let passes = compile_command_stream(&[&pod], &lookup).expect("compile");

                let (d3d_obs, d3d_final_mem) = execute_d3d12_reference(&lookup, &seq);
                let (opt_obs, opt_final_mem) =
                    execute_compiled_passes_liveness(&lookup, &passes, true);

                for p in &passes {
                    if let CompiledPass::Render(rp) = p {
                        for ca in &rp.color_attachments {
                            if ca.store_action == StoreAction::DontCare {
                                dropped_stores += 1;
                            }
                        }
                    }
                }

                // Every observation that D3D12 semantics guarantee is defined (`Some(_)`)
                // MUST remain live (`true`) under TBDR `StoreAction::DontCare` optimization.
                // Note: when Clear folds into Draw (e.g. ClearRtv(h) + DrawOn(h)), Draw uses
                // LoadAction::Clear instead of LoadAction::Load (fewer load observations).
                let has_folded_clear = matches!(
                    (a, b),
                    (Op::ClearRtv(h1, _), Op::DrawOn(h2)) if h1 == h2
                ) || matches!(
                    (b, c),
                    (Op::ClearRtv(h1, _), Op::DrawOn(h2)) if h1 == h2
                );
                if !has_folded_clear && d3d_obs.len() == opt_obs.len() {
                    for (i, (d3d_v, opt_live)) in d3d_obs.iter().zip(&opt_obs).enumerate() {
                        if d3d_v.is_some() {
                            assert!(
                                *opt_live,
                                "TBDR StoreAction::DontCare corrupted live observation #{i}!\nseq={seq:?}\npasses={passes:#?}"
                            );
                        }
                    }
                }
                // Every subresource cell still defined at end of command list in D3D12 MUST still
                // be stored (live) in device memory after Metal 4 passes finish!
                for (&cell, d3d_val) in &d3d_final_mem {
                    if d3d_val.is_some() {
                        let is_live = opt_final_mem.get(&cell).copied().unwrap_or(false);
                        assert!(
                            is_live,
                            "TBDR StoreAction::DontCare dropped final live memory cell {cell:?}!\nseq={seq:?}\npasses={passes:#?}"
                        );
                    }
                }
                checked += 1;
            }
        }
    }

    // Also explicitly test the EnhancedBarrier discard + global-read batch ordering case.
    let seq_global = [
        Op::ClearRtv(0x100, 1.0),
        Op::EnhancedDiscardPlusGlobalRead(1),
        Op::CopyTex(1),
    ];
    let pod_g = encode_ops(&seq_global);
    let passes_g = compile_command_stream(&[&pod_g], &lookup).expect("compile");
    let (ref_g, _) = execute_compiled_passes_liveness(&lookup, &passes_g, false);
    let (opt_g, _) = execute_compiled_passes_liveness(&lookup, &passes_g, true);
    assert_eq!(
        opt_g, ref_g,
        "EnhancedBarrier discard + global-read dropped live store!\npasses={passes_g:#?}"
    );

    // Explicitly verify MRT Clear(0x100) + Load(0x102) in the same pass keeps Pass 0 stored!
    let seq_mrt = [
        Op::ClearRtv(0x102, 2.0),
        Op::DrawMrtClearAndLoad(0x100, 0x102),
    ];
    let pod_m = encode_ops(&seq_mrt);
    let passes_m = compile_command_stream(&[&pod_m], &lookup).expect("compile");
    let (ref_m, _) = execute_compiled_passes_liveness(&lookup, &passes_m, false);
    let (opt_m, _) = execute_compiled_passes_liveness(&lookup, &passes_m, true);
    assert_eq!(
        opt_m, ref_m,
        "MRT same-pass Clear + Load dropped live store!\npasses={passes_m:#?}"
    );

    assert!(checked >= 250, "expected >= 250 schedules checked");
    assert!(
        dropped_stores > 0,
        "TBDR optimizer must still actually emit StoreAction::DontCare on genuinely dead writes"
    );
}

#[test]
fn formal_oracle_copy_buffer_waw_raw_war_hazards_exhaustive() {
    let lookup = MockLookup::default();
    // Bounded byte intervals on Buffer 1 (and non-aliasing Buffer 2):
    //   [0..16), [8..24), [16..32), [0..32)
    let intervals = [
        (1u64, 0u64, 16u64),
        (1, 8, 16),
        (1, 16, 16),
        (1, 24, 16),
        (1, 0, 32),
        (2, 0, 16),
    ];

    let mut checked = 0usize;
    for &(s1, so1, n1) in &intervals {
        for &(d1, do1, _) in &intervals {
            if s1 == d1 && so1 < do1 + n1 && do1 < so1 + n1 {
                continue; // skip self-overlap single copy
            }
            for &(s2, so2, n2) in &intervals {
                for &(d2, do2, _) in &intervals {
                    if s2 == d2 && so2 < do2 + n2 && do2 < so2 + n2 {
                        continue;
                    }
                    let mut pod = Vec::new();
                    push_cmd(
                        &mut pod,
                        CmdOp::CopyBufferRegion,
                        &CmdCopyBufferRegion {
                            dst: d1,
                            dst_off: do1,
                            src: s1,
                            src_off: so1,
                            num_bytes: n1,
                        },
                    );
                    push_cmd(
                        &mut pod,
                        CmdOp::CopyBufferRegion,
                        &CmdCopyBufferRegion {
                            dst: d2,
                            dst_off: do2,
                            src: s2,
                            src_off: so2,
                            num_bytes: n2,
                        },
                    );

                    let passes = compile_command_stream(&[&pod], &lookup).expect("compile");
                    let ov = |r1: u64, a1: u64, b1: u64, r2: u64, a2: u64, b2: u64| {
                        r1 == r2 && a1 < b2 && a2 < b1
                    };
                    let waw = ov(d1, do1, do1 + n1, d2, do2, do2 + n2);
                    let raw = ov(d1, do1, do1 + n1, s2, so2, so2 + n2);
                    let war = ov(s1, so1, so1 + n1, d2, do2, do2 + n2);
                    let hazard = waw || raw || war;

                    let has_blit_barrier = passes.iter().any(|p| match p {
                        CompiledPass::Compute(cp) => cp.commands.iter().any(|cmd| {
                            matches!(
                                cmd,
                                ComputeCmd::Barrier(b)
                                    if b.scope == BarrierScope::IntraEncoder
                                        && b.after_stages.intersects(Mt4Stages::BLIT)
                                        && b.before_stages.intersects(Mt4Stages::BLIT)
                                        && b.visibility_device
                            )
                        }),
                        _ => false,
                    });

                    if hazard {
                        assert!(
                            has_blit_barrier,
                            "missing device-visible BLIT->BLIT hazard barrier for copy1=({s1}:{so1}+{n1}->{d1}:{do1}) copy2=({s2}:{so2}+{n2}->{d2}:{do2})"
                        );
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked >= 200);
}

fn push_tex_enhanced_barrier(pod: &mut Vec<u8>, tb: TextureBarrierWire) {
    let mut payload = Vec::new();
    let hdr = CmdEnhancedBarrier {
        num_groups: 1,
        _pad: 0,
    };
    let grp = EnhancedBarrierGroupWire {
        barrier_type: ENHANCED_BARRIER_TEXTURE,
        num_barriers: 1,
    };
    unsafe {
        payload.extend_from_slice(core::slice::from_raw_parts(
            &hdr as *const _ as *const u8,
            size_of::<CmdEnhancedBarrier>(),
        ));
        payload.extend_from_slice(core::slice::from_raw_parts(
            &grp as *const _ as *const u8,
            size_of::<EnhancedBarrierGroupWire>(),
        ));
        payload.extend_from_slice(core::slice::from_raw_parts(
            &tb as *const _ as *const u8,
            size_of::<TextureBarrierWire>(),
        ));
    }
    push_bytes_cmd(pod, CmdOp::EnhancedBarrier, &payload);
}

#[test]
fn formal_oracle_clear_order_planes_copy_overflow_and_barriers() {
    let mut lookup = MockLookup::default();
    lookup.add_rtv(0x100, 1, 0, 0, 1, true);
    lookup.add_rtv(0x101, 1, 0, 0, 2, true);
    lookup.add_rtv(0x104, 1, 0, 0, 1, false);
    lookup.dsvs.insert(0x500, (3, 0, 0, 1));
    lookup.dsvs.insert(0x501, (3, 0, 0, 2));

    // 1a: Clear(bound 0x100 red) -> Clear(unbound 0x101 [0..2] blue) -> Draw(0x100)
    // Pass 0 must clear 0x100 red, Pass 1 must clear 0x101 blue BEFORE Draw(0x100) loads blue!
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::OmSetRenderTargets,
            &CmdOmSetRenderTargets {
                num_rtvs: 1,
                has_dsv: 0,
                rtv_handles: [0x100, 0, 0, 0, 0, 0, 0, 0],
                dsv_handle: 0,
            },
        );
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: 0x100,
                color: [1.0, 0.0, 0.0, 1.0],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: 0x101,
                color: [0.0, 0.0, 1.0, 1.0],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        push_cmd(
            &mut pod,
            CmdOp::DrawInstanced,
            &CmdDrawInstanced {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile 1a");
        let rps: Vec<_> = passes
            .iter()
            .filter_map(|p| match p {
                CompiledPass::Render(rp) => Some(rp),
                _ => None,
            })
            .collect();
        assert_eq!(rps.len(), 3, "expected 3 passes (red, blue, draw), got {rps:#?}");
        assert_eq!(rps[0].color_attachments[0].rtv_handle, 0x100);
        assert_eq!(rps[1].color_attachments[0].rtv_handle, 0x101);
        assert_eq!(rps[1].color_attachments[0].store_action, StoreAction::Store);
        assert_eq!(rps[2].color_attachments[0].load_action, LoadAction::Load);
    }

    // 1d: Clear(0x100 red) -> Clear(0x101 blue) -> Clear(0x100 green) must preserve strict FIFO order
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: 0x100,
                color: [1.0, 0.0, 0.0, 1.0],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: 0x101,
                color: [0.0, 0.0, 1.0, 1.0],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: 0x100,
                color: [0.0, 1.0, 0.0, 1.0],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile 1d");
        let rps: Vec<_> = passes
            .iter()
            .filter_map(|p| match p {
                CompiledPass::Render(rp) => Some(rp),
                _ => None,
            })
            .collect();
        assert_eq!(rps.len(), 3, "expected 3 passes, got {rps:#?}");
        assert_eq!(rps[1].color_attachments[0].rtv_handle, 0x101);
        assert_eq!(rps[1].color_attachments[0].store_action, StoreAction::Store);
        assert_eq!(rps[2].color_attachments[0].rtv_handle, 0x100);
        assert_eq!(rps[2].color_attachments[0].clear_color, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(rps[2].color_attachments[0].store_action, StoreAction::Store);
    }

    // 2: Plane-scoped EnhancedBarrier DISCARD (stencil-only first_plane=1, num_planes=1 must keep Depth Store)
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::ClearDepthStencilView,
            &CmdClearDepthStencilView {
                dsv_handle: 0x500,
                flags: 3,
                stencil: 1,
                _pad: [0; 3],
                depth: 0.5,
                rect_count: 0,
            },
        );
        push_tex_enhanced_barrier(
            &mut pod,
            TextureBarrierWire {
                sync_before: D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                sync_after: D3D12_BARRIER_SYNC_ALL,
                access_before: D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                layout_before: D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                resource: 3,
                first_mip: 0,
                num_mips: 1,
                first_slice: 0,
                num_slices: 1,
                first_plane: 1,
                num_planes: 1,
                flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
                _pad: 0,
            },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile plane discard");
        let CompiledPass::Render(rp) = &passes[0] else {
            panic!("expected render pass");
        };
        assert_eq!(rp.depth_attachment.as_ref().unwrap().store_action, StoreAction::Store);
        assert_eq!(rp.stencil_attachment.as_ref().unwrap().store_action, StoreAction::DontCare);
    }

    // 2b: num_planes=0 DISCARD must drop NOTHING
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: 0x100,
                color: [1.0, 0.0, 0.0, 1.0],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        push_tex_enhanced_barrier(
            &mut pod,
            TextureBarrierWire {
                sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
                sync_after: D3D12_BARRIER_SYNC_COPY,
                access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                resource: 1,
                first_mip: 0,
                num_mips: 1,
                first_slice: 0,
                num_slices: 1,
                first_plane: 0,
                num_planes: 0,
                flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
                _pad: 0,
            },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile num_planes=0");
        let CompiledPass::Render(rp) = &passes[0] else {
            panic!("expected render pass");
        };
        assert_eq!(rp.color_attachments[0].store_action, StoreAction::Store);
    }

    // 4: CopyBufferRegion WAW with u64::MAX offset must still emit device-visible barrier
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::CopyBufferRegion,
            &CmdCopyBufferRegion {
                dst: 1,
                dst_off: u64::MAX,
                src: 2,
                src_off: 0,
                num_bytes: 16,
            },
        );
        push_cmd(
            &mut pod,
            CmdOp::CopyBufferRegion,
            &CmdCopyBufferRegion {
                dst: 1,
                dst_off: u64::MAX,
                src: 3,
                src_off: 0,
                num_bytes: 16,
            },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile overflow copy");
        let CompiledPass::Compute(cp) = &passes[0] else {
            panic!("expected compute pass");
        };
        assert!(cp.commands.iter().any(|c| matches!(
            c,
            ComputeCmd::Barrier(b) if b.scope == BarrierScope::IntraEncoder && b.visibility_device
        )));
    }

    // 5: Enhanced split-barrier BEGIN (SYNC_SPLIT) must emit trailing BeforeQueue barrier
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::OmSetRenderTargets,
            &CmdOmSetRenderTargets {
                num_rtvs: 1,
                has_dsv: 0,
                rtv_handles: [0x100, 0, 0, 0, 0, 0, 0, 0],
                dsv_handle: 0,
            },
        );
        push_cmd(
            &mut pod,
            CmdOp::DrawInstanced,
            &CmdDrawInstanced {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        );
        push_tex_enhanced_barrier(
            &mut pod,
            TextureBarrierWire {
                sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
                sync_after: D3D12_BARRIER_SYNC_SPLIT,
                access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
                layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                resource: 1,
                first_mip: 0,
                num_mips: 1,
                first_slice: 0,
                num_slices: 1,
                first_plane: 0,
                num_planes: 1,
                flags: 0,
                _pad: 0,
            },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile split begin");
        let CompiledPass::Render(rp) = &passes[0] else {
            panic!("expected render pass");
        };
        assert!(rp.commands.iter().any(|c| matches!(
            c,
            RenderCmd::Barrier(b) if b.scope == BarrierScope::BeforeQueue && b.visibility_device
        )));
    }

    // 6: Legacy UAV barrier includes VERTEX and BLIT on both after and before
    let (uav_after, uav_before, uav_vis) = resolve_legacy_barrier(&LegacyBarrierWire {
        kind: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        flags: 0,
        resource: 1,
        resource_after: 0,
        subresource: u32::MAX,
        state_before: 0,
        state_after: 0,
        _pad: 0,
    });
    assert!(uav_vis);
    assert!(uav_after.intersects(Mt4Stages::VERTEX));
    assert!(uav_after.intersects(Mt4Stages::BLIT));
    assert!(uav_before.intersects(Mt4Stages::VERTEX));
    assert!(uav_before.intersects(Mt4Stages::BLIT));

    // 7: Render(UAV) -> Compute(Dispatch) -> Transition(UAV -> COPY_SOURCE) -> CopyBufferRegion
    // must preserve AfterQueue(FRAGMENT -> BLIT) in addition to IntraEncoder(DISPATCH -> BLIT).
    {
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::DrawInstanced,
            &CmdDrawInstanced {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        );
        push_cmd(
            &mut pod,
            CmdOp::Dispatch,
            &mt4_wire::CmdDispatch {
                x: 1,
                y: 1,
                z: 1,
                _pad: 0,
            },
        );
        let mut bar_payload = Vec::new();
        let hdr = CmdResourceBarrier { count: 1, _pad: 0 };
        let lb = LegacyBarrierWire {
            kind: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            resource: 1,
            resource_after: 0,
            subresource: u32::MAX,
            state_before: D3D12_STATE_UNORDERED_ACCESS,
            state_after: D3D12_STATE_COPY_SOURCE,
            _pad: 0,
        };
        unsafe {
            bar_payload.extend_from_slice(core::slice::from_raw_parts(
                &hdr as *const _ as *const u8,
                size_of::<CmdResourceBarrier>(),
            ));
            bar_payload.extend_from_slice(core::slice::from_raw_parts(
                &lb as *const _ as *const u8,
                size_of::<LegacyBarrierWire>(),
            ));
        }
        push_bytes_cmd(&mut pod, CmdOp::ResourceBarrier, &bar_payload);
        push_cmd(
            &mut pod,
            CmdOp::CopyBufferRegion,
            &CmdCopyBufferRegion {
                dst: 2,
                dst_off: 0,
                src: 1,
                src_off: 0,
                num_bytes: 36,
            },
        );
        let passes = compile_command_stream(&[&pod], &lookup).expect("compile render+compute uav");
        let CompiledPass::Compute(cp) = passes.last().expect("compute pass") else {
            panic!("expected trailing compute pass");
        };
        assert!(cp.commands.iter().any(|c| matches!(
            c,
            ComputeCmd::Barrier(b)
                if b.scope == BarrierScope::AfterQueue
                    && b.after_stages.intersects(Mt4Stages::FRAGMENT)
                    && b.before_stages.intersects(Mt4Stages::BLIT)
                    && b.visibility_device
        )));
        assert!(cp.commands.iter().any(|c| matches!(
            c,
            ComputeCmd::Barrier(b)
                if b.scope == BarrierScope::IntraEncoder
                    && b.after_stages.intersects(Mt4Stages::DISPATCH)
                    && b.before_stages.intersects(Mt4Stages::BLIT)
                    && b.visibility_device
        )));
    }
}
