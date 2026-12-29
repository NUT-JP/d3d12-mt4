use core::mem::size_of;

use mt4_ir::{
    compile_command_stream, decode_command_chunks, resolve_enhanced_barriers,
    resolve_legacy_barrier, stages_from_barrier_sync, BarrierScope, CompiledPass, ComputeCmd,
    DecodeError, LoadAction, Mt4Stages, RenderCmd, ResourceKind, ResourceLayoutInfo,
    ResourceLayoutLookup, RootBindingValue, StoreAction,
};
use mt4_wire::*;

struct TestLookup;
impl ResourceLayoutLookup for TestLookup {
    fn lookup_resource(&self, _handle: u64) -> Option<ResourceLayoutInfo> {
        Some(ResourceLayoutInfo {
            kind: ResourceKind::Texture2D,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mip_levels: 1,
            pixel_format: 28,
        })
    }

    fn lookup_rtv_extent(&self, rtv_handle: u64) -> Option<(u32, u32)> {
        if rtv_handle == 0x1000 {
            Some((128, 96))
        } else {
            None
        }
    }

    fn lookup_dsv_extent(&self, _dsv_handle: u64) -> Option<(u32, u32)> {
        Some((128, 96))
    }
}

fn push_cmd<T: Copy>(buf: &mut Vec<u8>, op: CmdOp, payload: &T) {
    let total = size_of::<CmdHeader>() + size_of::<T>();
    assert_eq!(total % 8, 0);
    let hdr = CmdHeader {
        op: op as u16,
        flags: 0,
        byte_len: total as u32,
    };
    let hdr_bytes = unsafe {
        core::slice::from_raw_parts(&hdr as *const CmdHeader as *const u8, size_of::<CmdHeader>())
    };
    let pay_bytes = unsafe {
        core::slice::from_raw_parts(payload as *const T as *const u8, size_of::<T>())
    };
    buf.extend_from_slice(hdr_bytes);
    buf.extend_from_slice(pay_bytes);
}

fn push_cmd_with_tail<T: Copy, E: Copy>(buf: &mut Vec<u8>, op: CmdOp, payload: &T, tail: &[E]) {
    let raw_len = size_of::<CmdHeader>() + size_of::<T>() + core::mem::size_of_val(tail);
    let padded = (raw_len + 7) & !7;
    let hdr = CmdHeader {
        op: op as u16,
        flags: 0,
        byte_len: padded as u32,
    };
    let hdr_bytes = unsafe {
        core::slice::from_raw_parts(&hdr as *const CmdHeader as *const u8, size_of::<CmdHeader>())
    };
    let pay_bytes = unsafe {
        core::slice::from_raw_parts(payload as *const T as *const u8, size_of::<T>())
    };
    let tail_bytes = unsafe {
        core::slice::from_raw_parts(tail.as_ptr() as *const u8, core::mem::size_of_val(tail))
    };
    buf.extend_from_slice(hdr_bytes);
    buf.extend_from_slice(pay_bytes);
    buf.extend_from_slice(tail_bytes);
    buf.resize(buf.len() + (padded - raw_len), 0);
}

#[test]
fn decoder_rejects_malformed_streams_without_panic() {
    // 1. Truncated header
    assert_eq!(
        decode_command_chunks(&[&[1, 2, 3]]).unwrap_err(),
        DecodeError::TruncatedHeader { chunk: 0, offset: 0 }
    );

    // 2. byte_len < 8
    let mut bad = Vec::new();
    bad.extend_from_slice(&1u16.to_le_bytes());
    bad.extend_from_slice(&0u16.to_le_bytes());
    bad.extend_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        decode_command_chunks(&[&bad]).unwrap_err(),
        DecodeError::InvalidByteLen { chunk: 0, offset: 0, byte_len: 4 }
    );

    // 3. Unaligned byte_len (not multiple of 8)
    bad.clear();
    bad.extend_from_slice(&1u16.to_le_bytes());
    bad.extend_from_slice(&0u16.to_le_bytes());
    bad.extend_from_slice(&12u32.to_le_bytes());
    bad.resize(16, 0);
    assert_eq!(
        decode_command_chunks(&[&bad]).unwrap_err(),
        DecodeError::AlignmentViolation { chunk: 0, offset: 0, byte_len: 12 }
    );

    // 4. Truncated payload (header says 24 bytes, chunk only has 16)
    bad.clear();
    bad.extend_from_slice(&(CmdOp::Dispatch as u16).to_le_bytes());
    bad.extend_from_slice(&0u16.to_le_bytes());
    bad.extend_from_slice(&24u32.to_le_bytes());
    bad.resize(16, 0);
    assert_eq!(
        decode_command_chunks(&[&bad]).unwrap_err(),
        DecodeError::TruncatedPayload {
            chunk: 0,
            offset: 0,
            expected: 24,
            available: 16,
        }
    );

    // 5. Unknown opcode
    bad.clear();
    bad.extend_from_slice(&999u16.to_le_bytes());
    bad.extend_from_slice(&0u16.to_le_bytes());
    bad.extend_from_slice(&16u32.to_le_bytes());
    bad.resize(16, 0);
    assert_eq!(
        decode_command_chunks(&[&bad]).unwrap_err(),
        DecodeError::UnknownOp { chunk: 0, offset: 0, op: 999 }
    );

    // 6. Excessive count inside valid-sized header
    bad.clear();
    let om = CmdOmSetRenderTargets {
        num_rtvs: 99,
        has_dsv: 0,
        rtv_handles: [0; 8],
        dsv_handle: 0,
    };
    push_cmd(&mut bad, CmdOp::OmSetRenderTargets, &om);
    assert!(matches!(
        decode_command_chunks(&[&bad]).unwrap_err(),
        DecodeError::InvalidCount { .. }
    ));

    // 7. Variable-length count overflows cmd payload
    bad.clear();
    let vp_hdr = CmdRsSetViewports { count: 100, _pad: 0 };
    push_cmd(&mut bad, CmdOp::RsSetViewports, &vp_hdr);
    assert!(matches!(
        decode_command_chunks(&[&bad]).unwrap_err(),
        DecodeError::TruncatedPayload { .. }
    ));
}

#[test]
fn compile_compute_copy_render_copy_passes_and_barriers() {
    let mut chunk1 = Vec::new();
    let mut chunk2 = Vec::new();

    // Compute pass: PSO + RootSig + RootConstants (2 partial updates) + Dispatch
    push_cmd(&mut chunk1, CmdOp::SetComputeRootSignature, &CmdSetHandle { handle: 0x11 });
    push_cmd(&mut chunk1, CmdOp::SetPipelineState, &CmdSetHandle { handle: 0x22 });
    push_cmd_with_tail(
        &mut chunk1,
        CmdOp::SetComputeRoot32BitConstants,
        &CmdSetRoot32BitConstants { root_param: 0, num_32bit: 1, dest_offset: 0, _pad: 0 },
        &[42u32],
    );
    push_cmd_with_tail(
        &mut chunk1,
        CmdOp::SetComputeRoot32BitConstants,
        &CmdSetRoot32BitConstants { root_param: 0, num_32bit: 1, dest_offset: 1, _pad: 0 },
        &[99u32],
    );
    push_cmd(&mut chunk1, CmdOp::Dispatch, &CmdDispatch { x: 1, y: 1, z: 1, _pad: 0 });

    // Intra-encoder barrier UAV (0x8) -> COPY_SOURCE (0x800)
    push_cmd_with_tail(
        &mut chunk1,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 0x33,
            resource_after: 0,
            subresource: 0,
            state_before: 0x8,
            state_after: 0x800,
            _pad: 0,
        }],
    );

    // CopyBufferRegion inside same unified compute pass
    push_cmd(
        &mut chunk1,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion { dst: 0x44, dst_off: 0, src: 0x33, src_off: 0, num_bytes: 64 },
    );

    // Cross-pass barrier COPY_DEST (0x400) -> PIXEL_SHADER_RESOURCE (0x80)
    push_cmd_with_tail(
        &mut chunk2,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 0x44,
            resource_after: 0,
            subresource: 0,
            state_before: 0x400,
            state_after: 0x80,
            _pad: 0,
        }],
    );

    // Render pass: OM + Clear + PSO + VB + Draw
    push_cmd(
        &mut chunk2,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut chunk2,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0x1000,
            color: [0.1, 0.2, 0.3, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(&mut chunk2, CmdOp::SetGraphicsRootSignature, &CmdSetHandle { handle: 0x55 });
    push_cmd(&mut chunk2, CmdOp::SetPipelineState, &CmdSetHandle { handle: 0x66 });
    push_cmd_with_tail(
        &mut chunk2,
        CmdOp::IaSetVertexBuffers,
        &CmdIaSetVertexBuffers { start_slot: 0, num_views: 1 },
        &[VertexBufferViewWire { gpu_va: 0xDEAD_0000, size_bytes: 96, stride_bytes: 16 }],
    );
    push_cmd(
        &mut chunk2,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 6, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );

    let passes = compile_command_stream(&[&chunk1, &chunk2], &TestLookup).expect("compile IR");
    assert_eq!(passes.len(), 2);

    // Verify pass 0: unified Compute + IntraEncoder barrier + CopyBufferRegion
    match &passes[0] {
        CompiledPass::Compute(cp) => {
            assert_eq!(cp.initial_state.pipeline, Some(0x22));
            assert_eq!(cp.initial_state.root_signature, Some(0x11));
            assert_eq!(cp.initial_state.root_bindings.len(), 1);
            match &cp.initial_state.root_bindings[0].1 {
                RootBindingValue::Constants { dest_offset, words } => {
                    assert_eq!(*dest_offset, 0);
                    assert_eq!(words, &[42, 99]);
                }
                _ => panic!("expected constants"),
            }
            assert!(matches!(cp.commands[0], ComputeCmd::Dispatch(_)));
            match &cp.commands[1] {
                ComputeCmd::Barrier(b) => {
                    assert_eq!(b.scope, BarrierScope::IntraEncoder);
                    assert!(b.after_stages.intersects(Mt4Stages::DISPATCH));
                    assert!(b.before_stages.intersects(Mt4Stages::BLIT));
                    assert!(b.visibility_device);
                }
                other => panic!("expected IntraEncoder barrier, got {other:?}"),
            }
            assert!(matches!(cp.commands[2], ComputeCmd::CopyBufferRegion(_)));
        }
        other => panic!("expected Compute pass, got {other:?}"),
    }

    // Verify pass 1: Render pass with Clear folded + AfterQueue barrier + Draw
    match &passes[1] {
        CompiledPass::Render(rp) => {
            assert_eq!(rp.render_target_width, 128);
            assert_eq!(rp.render_target_height, 96);
            assert_eq!(rp.color_attachments.len(), 1);
            assert_eq!(rp.color_attachments[0].load_action, LoadAction::Clear);
            assert_eq!(rp.color_attachments[0].clear_color, [0.1, 0.2, 0.3, 1.0]);
            assert!(rp.commands.iter().any(|c| matches!(
                c,
                RenderCmd::Barrier(b) if b.scope == BarrierScope::AfterQueue
            )));
            assert!(rp.commands.iter().any(|c| matches!(c, RenderCmd::DrawInstanced(_))));
        }
        other => panic!("expected Render pass, got {other:?}"),
    }
}

#[test]
fn enhanced_barrier_decoding_and_stage_mapping() {
    let mut chunk = Vec::new();

    // Start compute pass with Dispatch
    push_cmd(&mut chunk, CmdOp::Dispatch, &CmdDispatch { x: 2, y: 1, z: 1, _pad: 0 });

    // EnhancedBarrier with 1 buffer barrier: COMPUTE_SHADING (0x80) -> COPY (0x200)
    let hdr_eb = CmdEnhancedBarrier { num_groups: 1, _pad: 0 };
    let grp = EnhancedBarrierGroupWire {
        barrier_type: ENHANCED_BARRIER_BUFFER,
        num_barriers: 1,
    };
    let bb = BufferBarrierWire {
        sync_before: 0x80,
        sync_after: 0x200,
        access_before: 0x10,
        access_after: 0x20,
        resource: 0xABCD,
        offset: 0,
        size: 1024,
    };
    let raw_len = size_of::<CmdHeader>()
        + size_of::<CmdEnhancedBarrier>()
        + size_of::<EnhancedBarrierGroupWire>()
        + size_of::<BufferBarrierWire>();
    let padded = (raw_len + 7) & !7;
    let ch = CmdHeader { op: CmdOp::EnhancedBarrier as u16, flags: 0, byte_len: padded as u32 };
    unsafe {
        chunk.extend_from_slice(core::slice::from_raw_parts(&ch as *const _ as *const u8, size_of::<CmdHeader>()));
        chunk.extend_from_slice(core::slice::from_raw_parts(&hdr_eb as *const _ as *const u8, size_of::<CmdEnhancedBarrier>()));
        chunk.extend_from_slice(core::slice::from_raw_parts(&grp as *const _ as *const u8, size_of::<EnhancedBarrierGroupWire>()));
        chunk.extend_from_slice(core::slice::from_raw_parts(&bb as *const _ as *const u8, size_of::<BufferBarrierWire>()));
    }
    chunk.resize(chunk.len() + (padded - raw_len), 0);

    push_cmd(
        &mut chunk,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion { dst: 2, dst_off: 0, src: 1, src_off: 0, num_bytes: 256 },
    );

    let passes = compile_command_stream(&[&chunk], &TestLookup).unwrap();
    assert_eq!(passes.len(), 1);
    match &passes[0] {
        CompiledPass::Compute(cp) => {
            assert_eq!(cp.commands.len(), 3);
            match &cp.commands[1] {
                ComputeCmd::Barrier(b) => {
                    assert_eq!(b.scope, BarrierScope::IntraEncoder);
                    assert_eq!(b.after_stages, Mt4Stages::DISPATCH);
                    assert_eq!(b.before_stages, Mt4Stages::BLIT);
                    assert!(b.visibility_device);
                }
                other => panic!("unexpected cmd: {other:?}"),
            }
        }
        _ => panic!("expected compute pass"),
    }
}

struct ResourceAwareLookup;
impl ResourceLayoutLookup for ResourceAwareLookup {
    fn lookup_resource(&self, _handle: u64) -> Option<ResourceLayoutInfo> {
        Some(ResourceLayoutInfo {
            kind: ResourceKind::Texture2D,
            width: 256,
            height: 256,
            depth_or_array: 1,
            mip_levels: 1,
            pixel_format: 28,
        })
    }

    fn lookup_rtv_extent(&self, _rtv_handle: u64) -> Option<(u32, u32)> {
        Some((256, 256))
    }

    fn lookup_dsv_extent(&self, _dsv_handle: u64) -> Option<(u32, u32)> {
        Some((256, 256))
    }

    fn lookup_rtv_resource(&self, rtv_handle: u64) -> Option<(u64, u32)> {
        match rtv_handle {
            0x1000 | 0x1001 => Some((100, 0)), // aliased views of resource 100
            0x2000 => Some((200, 0)),
            0x3000 => Some((300, 0)),
            _ => None,
        }
    }

    fn lookup_dsv_resource(&self, dsv_handle: u64) -> Option<(u64, u32)> {
        match dsv_handle {
            0x5000 => Some((500, 0)),
            _ => None,
        }
    }
}

fn push_enhanced_barrier(
    chunk: &mut Vec<u8>,
    global: &[GlobalBarrierWire],
    buffer: &[BufferBarrierWire],
    texture: &[TextureBarrierWire],
) {
    let mut num_groups = 0u32;
    if !global.is_empty() {
        num_groups += 1;
    }
    if !buffer.is_empty() {
        num_groups += 1;
    }
    if !texture.is_empty() {
        num_groups += 1;
    }
    let mut payload = Vec::new();
    let hdr_eb = CmdEnhancedBarrier {
        num_groups,
        _pad: 0,
    };
    unsafe {
        payload.extend_from_slice(core::slice::from_raw_parts(
            &hdr_eb as *const _ as *const u8,
            size_of::<CmdEnhancedBarrier>(),
        ));
    }
    if !global.is_empty() {
        let grp = EnhancedBarrierGroupWire {
            barrier_type: ENHANCED_BARRIER_GLOBAL,
            num_barriers: global.len() as u32,
        };
        unsafe {
            payload.extend_from_slice(core::slice::from_raw_parts(
                &grp as *const _ as *const u8,
                size_of::<EnhancedBarrierGroupWire>(),
            ));
            payload.extend_from_slice(core::slice::from_raw_parts(
                global.as_ptr() as *const u8,
                core::mem::size_of_val(global),
            ));
        }
    }
    if !buffer.is_empty() {
        let grp = EnhancedBarrierGroupWire {
            barrier_type: ENHANCED_BARRIER_BUFFER,
            num_barriers: buffer.len() as u32,
        };
        unsafe {
            payload.extend_from_slice(core::slice::from_raw_parts(
                &grp as *const _ as *const u8,
                size_of::<EnhancedBarrierGroupWire>(),
            ));
            payload.extend_from_slice(core::slice::from_raw_parts(
                buffer.as_ptr() as *const u8,
                core::mem::size_of_val(buffer),
            ));
        }
    }
    if !texture.is_empty() {
        let grp = EnhancedBarrierGroupWire {
            barrier_type: ENHANCED_BARRIER_TEXTURE,
            num_barriers: texture.len() as u32,
        };
        unsafe {
            payload.extend_from_slice(core::slice::from_raw_parts(
                &grp as *const _ as *const u8,
                size_of::<EnhancedBarrierGroupWire>(),
            ));
            payload.extend_from_slice(core::slice::from_raw_parts(
                texture.as_ptr() as *const u8,
                core::mem::size_of_val(texture),
            ));
        }
    }
    let raw_len = size_of::<CmdHeader>() + payload.len();
    let padded = (raw_len + 7) & !7;
    let ch = CmdHeader {
        op: CmdOp::EnhancedBarrier as u16,
        flags: 0,
        byte_len: padded as u32,
    };
    unsafe {
        chunk.extend_from_slice(core::slice::from_raw_parts(
            &ch as *const _ as *const u8,
            size_of::<CmdHeader>(),
        ));
    }
    chunk.extend_from_slice(&payload);
    chunk.resize(chunk.len() + (padded - raw_len), 0);
}

#[test]
fn tbdr_clear_folding_before_om_multiple_partial_and_clear_only() {
    // 1. Clear BEFORE OmSetRenderTargets + multiple clears + partial clear before Draw -> 0 standalone clear passes
    let mut chunk = Vec::new();
    push_cmd(
        &mut chunk,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0x1000,
            color: [1.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0x1000,
            color: [0.2, 0.4, 0.6, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: 0x5000,
            flags: 1, // depth only
            stencil: 7,
            _pad: [0; 3],
            depth: 0.75,
            rect_count: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 2,
            has_dsv: 1,
            rtv_handles: [0x1000, 0x2000, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0x5000,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let passes = compile_command_stream(&[&chunk], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 1, "standalone clear pass count must be 0");
    match &passes[0] {
        CompiledPass::Render(rp) => {
            assert!(rp.has_draws());
            assert_eq!(rp.color_attachments.len(), 2);
            assert_eq!(rp.color_attachments[0].load_action, LoadAction::Clear);
            assert_eq!(rp.color_attachments[0].clear_color, [0.2, 0.4, 0.6, 1.0]);
            assert_eq!(rp.color_attachments[1].load_action, LoadAction::Load);
            let da = rp.depth_attachment.as_ref().unwrap();
            assert_eq!(da.load_action, LoadAction::Clear);
            assert_eq!(da.clear_depth, 0.75);
            let sa = rp.stencil_attachment.as_ref().unwrap();
            assert_eq!(sa.load_action, LoadAction::Load);
        }
        other => panic!("expected Render pass, got {other:?}"),
    }

    // 2. Clear-only pass (no draws) preserved cleanly
    let mut clear_only = Vec::new();
    push_cmd(
        &mut clear_only,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 1,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0x5000,
        },
    );
    push_cmd(
        &mut clear_only,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0x1000,
            color: [0.5, 0.5, 0.5, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut clear_only,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: 0x5000,
            flags: 3,
            stencil: 4,
            _pad: [0; 3],
            depth: 1.0,
            rect_count: 0,
        },
    );

    let passes = compile_command_stream(&[&clear_only], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 1);
    match &passes[0] {
        CompiledPass::Render(rp) => {
            assert!(!rp.has_draws());
            assert_eq!(rp.color_attachments[0].load_action, LoadAction::Clear);
            assert_eq!(rp.color_attachments[0].store_action, StoreAction::Store);
            assert_eq!(rp.depth_attachment.as_ref().unwrap().load_action, LoadAction::Clear);
            assert_eq!(rp.stencil_attachment.as_ref().unwrap().load_action, LoadAction::Clear);
            assert_eq!(rp.stencil_attachment.as_ref().unwrap().clear_stencil, 4);
        }
        other => panic!("expected Render pass, got {other:?}"),
    }

    // 3. Unrelated clear before OM + draw emits standalone clear-only pass first
    let mut mixed = Vec::new();
    push_cmd(
        &mut mixed,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0x3000,
            color: [0.1, 0.1, 0.1, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut mixed,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut mixed,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    let passes = compile_command_stream(&[&mixed], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 2);
    match (&passes[0], &passes[1]) {
        (CompiledPass::Render(p0), CompiledPass::Render(p1)) => {
            assert!(!p0.has_draws());
            assert_eq!(p0.color_attachments[0].rtv_handle, 0x3000);
            assert_eq!(p0.color_attachments[0].load_action, LoadAction::Clear);
            assert!(p1.has_draws());
            assert_eq!(p1.color_attachments[0].rtv_handle, 0x1000);
            assert_eq!(p1.color_attachments[0].load_action, LoadAction::Load);
        }
        _ => panic!("expected two render passes"),
    }
}

#[test]
fn transient_store_action_dont_care_positive_and_negative() {
    // Positive 1: Pass 0 writes rtv1 + dsv1 (depth+stencil), Pass 1 draws rtv2,
    // Pass 2 clears rtv1 (via aliased view 0x1001) and clears ONLY depth of dsv1.
    let mut pos = Vec::new();
    push_cmd(
        &mut pos,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 1,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0x5000,
        },
    );
    push_cmd(
        &mut pos,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [0.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut pos,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: 0x5000,
            flags: 3,
            stencil: 0,
            _pad: [0; 3],
            depth: 1.0,
            rect_count: 0,
        },
    );
    push_cmd(
        &mut pos,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );

    // Pass 1 on rtv2 (unrelated)
    push_cmd(
        &mut pos,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x2000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pos,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x2000, color: [0.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut pos,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );

    // Pass 2 clears aliased view 0x1001 and clears ONLY depth of 0x5000
    push_cmd(
        &mut pos,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 1,
            rtv_handles: [0x1001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0x5000,
        },
    );
    push_cmd(
        &mut pos,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1001, color: [1.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut pos,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: 0x5000,
            flags: 1, // depth only!
            stencil: 0,
            _pad: [0; 3],
            depth: 1.0,
            rect_count: 0,
        },
    );
    push_cmd(
        &mut pos,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );

    let passes = compile_command_stream(&[&pos], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 3);
    match (&passes[0], &passes[1], &passes[2]) {
        (CompiledPass::Render(p0), CompiledPass::Render(p1), CompiledPass::Render(p2)) => {
            assert_eq!(p0.color_attachments[0].store_action, StoreAction::DontCare);
            assert_eq!(p0.depth_attachment.as_ref().unwrap().store_action, StoreAction::DontCare);
            // Stencil was loaded in Pass 2 -> MUST Store in Pass 0!
            assert_eq!(p0.stencil_attachment.as_ref().unwrap().store_action, StoreAction::Store);
            // Final writes in command list MUST Store!
            assert_eq!(p1.color_attachments[0].store_action, StoreAction::Store);
            assert_eq!(p2.color_attachments[0].store_action, StoreAction::Store);
            assert_eq!(p2.depth_attachment.as_ref().unwrap().store_action, StoreAction::Store);
        }
        _ => panic!("expected 3 render passes"),
    }

    // Positive 2: Explicit DISCARD flag via EnhancedBarrier on resource 100
    let mut discard_stream = Vec::new();
    push_cmd(
        &mut discard_stream,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut discard_stream,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [0.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut discard_stream,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    push_enhanced_barrier(
        &mut discard_stream,
        &[],
        &[],
        &[TextureBarrierWire {
            sync_before: 0x40,         // RENDER_TARGET
            sync_after: 0x0,           // NONE
            access_before: 0x8,        // RENDER_TARGET
            access_after: 0x8000_0000, // NO_ACCESS
            layout_before: 2,          // RENDER_TARGET
            layout_after: 0xFFFF_FFFF, // UNDEFINED
            resource: 100,
            first_mip: 0,
            num_mips: 1,
            first_slice: 0,
            num_slices: 1,
            first_plane: 0,
            num_planes: 1,
            flags: 0x1, // DISCARD
            _pad: 0,
        }],
    );
    let passes = compile_command_stream(&[&discard_stream], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 1);
    if let CompiledPass::Render(rp) = &passes[0] {
        assert_eq!(rp.color_attachments[0].store_action, StoreAction::DontCare);
    } else {
        panic!("expected render pass");
    }

    // Negative 1: Intermediate LoadAction::Load prevents DontCare
    let mut neg_load = Vec::new();
    push_cmd(
        &mut neg_load,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut neg_load,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [0.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut neg_load,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    // Switch away and back with LoadAction::Load
    push_cmd(
        &mut neg_load,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x2000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut neg_load,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    push_cmd(
        &mut neg_load,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut neg_load,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    // Finally clear rtv1 in Pass 3
    push_cmd(
        &mut neg_load,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [1.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut neg_load,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    let passes = compile_command_stream(&[&neg_load], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 4);
    if let (
        CompiledPass::Render(p0),
        CompiledPass::Render(p2),
        CompiledPass::Render(p3),
    ) = (&passes[0], &passes[2], &passes[3])
    {
        assert_eq!(p0.color_attachments[0].store_action, StoreAction::Store);
        assert_eq!(p2.color_attachments[0].store_action, StoreAction::DontCare);
        assert_eq!(p3.color_attachments[0].store_action, StoreAction::Store);
    } else {
        panic!("expected render passes");
    }

    // Negative 2: Intermediate SRV barrier & CopyTextureRegion prevent DontCare
    let mut neg_read = Vec::new();
    push_cmd(
        &mut neg_read,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut neg_read,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [0.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut neg_read,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    push_cmd_with_tail(
        &mut neg_read,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 100,
            resource_after: 0,
            subresource: 0,
            state_before: 0x4,  // RENDER_TARGET
            state_after: 0x800, // COPY_SOURCE
            _pad: 0,
        }],
    );
    push_cmd(
        &mut neg_read,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: 999,
            src: 100,
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 256,
            height: 256,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: 0,
            footprint_format: 0,
            footprint_width: 0,
            footprint_height: 0,
            footprint_depth: 0,
            _pad_end: 0,
        },
    );
    push_cmd_with_tail(
        &mut neg_read,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 100,
            resource_after: 0,
            subresource: 0,
            state_before: 0x800,
            state_after: 0x4,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut neg_read,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [1.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut neg_read,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    let passes = compile_command_stream(&[&neg_read], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 3);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(p0.color_attachments[0].store_action, StoreAction::Store);
    } else {
        panic!("expected render pass 0");
    }

    // Negative 3: Conservative preservation when lookup_rtv_resource returns None and CopyTextureRegion intervenes
    let passes_conservative = compile_command_stream(&[&neg_read], &TestLookup).unwrap();
    if let CompiledPass::Render(p0) = &passes_conservative[0] {
        assert_eq!(p0.color_attachments[0].store_action, StoreAction::Store);
    } else {
        panic!("expected render pass 0");
    }

    // Negative 4: Trailing RENDER_TARGET -> PRESENT barrier preserves StoreAction::Store and emits BeforeQueue
    let mut present_stream = Vec::new();
    push_cmd(
        &mut present_stream,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut present_stream,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView { rtv_handle: 0x1000, color: [0.0; 4], rect_count: 0, _pad_rect: 0 },
    );
    push_cmd(
        &mut present_stream,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );
    push_cmd_with_tail(
        &mut present_stream,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 100,
            resource_after: 0,
            subresource: 0,
            state_before: 0x4, // RENDER_TARGET
            state_after: 0x0,  // PRESENT
            _pad: 0,
        }],
    );
    let passes = compile_command_stream(&[&present_stream], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 1);
    if let CompiledPass::Render(rp) = &passes[0] {
        assert_eq!(rp.color_attachments[0].store_action, StoreAction::Store);
        assert!(rp.commands.iter().any(|c| matches!(
            c,
            RenderCmd::Barrier(b) if b.scope == BarrierScope::BeforeQueue && b.visibility_device
        )));
    } else {
        panic!("expected render pass");
    }
}

#[test]
fn enhanced_barrier_sync_access_layout_and_coalescing() {
    // 1. Exact D3D12_BARRIER_SYNC bit mappings (verified against d3d12.h)
    assert_eq!(
        stages_from_barrier_sync(0x1000), // ALL_SHADING
        Mt4Stages::VERTEX | Mt4Stages::FRAGMENT | Mt4Stages::DISPATCH
    );
    assert_eq!(
        stages_from_barrier_sync(0x2000), // NON_PIXEL_SHADING
        Mt4Stages::VERTEX | Mt4Stages::DISPATCH
    );
    assert_eq!(
        stages_from_barrier_sync(0x4000), // EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
        Mt4Stages::ACCEL_STRUCT | Mt4Stages::DISPATCH
    );
    assert_eq!(
        stages_from_barrier_sync(0x8000), // CLEAR_UNORDERED_ACCESS_VIEW
        Mt4Stages::DISPATCH | Mt4Stages::BLIT
    );
    assert_eq!(
        stages_from_barrier_sync(0x2), // DRAW
        Mt4Stages::VERTEX | Mt4Stages::FRAGMENT
    );

    // 2. Access & layout visibility inference
    // Read-after-read with identical layout -> visibility_device == false
    let (a, b, vis) = resolve_enhanced_barriers(
        &[],
        &[BufferBarrierWire {
            sync_before: 0x10,    // PIXEL_SHADING
            sync_after: 0x200,    // COPY
            access_before: 0x80,  // SHADER_RESOURCE (read)
            access_after: 0x800,  // COPY_SOURCE (read)
            resource: 1,
            offset: 0,
            size: 64,
        }],
        &[],
    );
    assert_eq!(a, Mt4Stages::FRAGMENT);
    assert_eq!(b, Mt4Stages::BLIT);
    assert!(!vis);

    // Write-after-read / read-after-write -> visibility_device == true
    let (_, _, vis_raw) = resolve_enhanced_barriers(
        &[GlobalBarrierWire {
            sync_before: 0x80,   // COMPUTE_SHADING
            sync_after: 0x10,    // PIXEL_SHADING
            access_before: 0x10, // UNORDERED_ACCESS (write)
            access_after: 0x80,  // SHADER_RESOURCE (read)
        }],
        &[],
        &[],
    );
    assert!(vis_raw);

    // Initial UNDEFINED -> RENDER_TARGET transition with SYNC_NONE + NO_ACCESS -> elided no-op
    let (a_nop, b_nop, v_nop) = resolve_enhanced_barriers(
        &[],
        &[],
        &[TextureBarrierWire {
            sync_before: 0x0,
            sync_after: 0x40,
            access_before: 0x8000_0000,
            access_after: 0x8,
            layout_before: 0xFFFF_FFFF,
            layout_after: 2,
            resource: 100,
            first_mip: 0,
            num_mips: 1,
            first_slice: 0,
            num_slices: 1,
            first_plane: 0,
            num_planes: 1,
            flags: 0,
            _pad: 0,
        }],
    );
    assert!(a_nop.is_empty() && b_nop.is_empty() && !v_nop);

    // Legacy state_before == state_after -> elided no-op
    let (la, lb, lv) = resolve_legacy_barrier(&LegacyBarrierWire {
        kind: 0,
        flags: 0,
        resource: 100,
        resource_after: 0,
        subresource: 0,
        state_before: 0x80,
        state_after: 0x80,
        _pad: 0,
    });
    assert!(la.is_empty() && lb.is_empty() && !lv);

    // 3. Coalescing consecutive IntraEncoder barriers in Compute+Copy pass
    let mut chunk = Vec::new();
    push_cmd(&mut chunk, CmdOp::Dispatch, &CmdDispatch { x: 1, y: 1, z: 1, _pad: 0 });
    // Consecutive barrier 1: UAV -> COPY_SOURCE (legacy)
    push_cmd_with_tail(
        &mut chunk,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 1,
            resource_after: 0,
            subresource: 0,
            state_before: 0x8,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    // Consecutive barrier 2: COMPUTE -> BLIT (enhanced)
    push_enhanced_barrier(
        &mut chunk,
        &[],
        &[BufferBarrierWire {
            sync_before: 0x80,
            sync_after: 0x200,
            access_before: 0x10,
            access_after: 0x800,
            resource: 2,
            offset: 0,
            size: 128,
        }],
        &[],
    );
    // Redundant no-op legacy barrier should not break anything
    push_cmd_with_tail(
        &mut chunk,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: 2,
            resource_after: 0,
            subresource: 0,
            state_before: 0x800,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut chunk,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion { dst: 3, dst_off: 0, src: 1, src_off: 0, num_bytes: 64 },
    );

    let passes = compile_command_stream(&[&chunk], &ResourceAwareLookup).unwrap();
    assert_eq!(passes.len(), 1);
    match &passes[0] {
        CompiledPass::Compute(cp) => {
            let barrier_count = cp
                .commands
                .iter()
                .filter(|c| matches!(c, ComputeCmd::Barrier(_)))
                .count();
            assert_eq!(
                barrier_count, 1,
                "consecutive IntraEncoder barriers must coalesce into 1"
            );
            assert_eq!(cp.commands.len(), 3);
        }
        other => panic!("expected compute pass, got {other:?}"),
    }
}

#[test]
fn mixed_compute_and_render_resource_barrier_emits_intra_encoder_and_cross_pass_barriers() {
    let mut chunk = Vec::new();
    push_cmd(
        &mut chunk,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion { dst: 10, dst_off: 0, src: 11, src_off: 0, num_bytes: 64 },
    );
    // Mixed barrier batch: BLIT->BLIT (COPY_DEST->COPY_SOURCE) AND BLIT->RENDER_TARGET (COPY_SOURCE->RT)
    push_cmd_with_tail(
        &mut chunk,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 2, _pad: 0 },
        &[
            LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: 10,
                resource_after: 0,
                subresource: 0,
                state_before: 0x400, // COPY_DEST
                state_after: 0x800,  // COPY_SOURCE
                _pad: 0,
            },
            LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: 12,
                resource_after: 0,
                subresource: 0,
                state_before: 0x800, // COPY_SOURCE
                state_after: 0x4,    // RENDER_TARGET
                _pad: 0,
            },
        ],
    );
    push_cmd(
        &mut chunk,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion { dst: 13, dst_off: 0, src: 10, src_off: 0, num_bytes: 64 },
    );
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x100, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 },
    );

    let passes = compile_command_stream(&[&chunk], &TestLookup).expect("compile IR");
    assert_eq!(passes.len(), 2);
    match &passes[0] {
        CompiledPass::Compute(cp) => {
            assert!(
                matches!(
                    cp.commands.get(1),
                    Some(ComputeCmd::Barrier(b)) if b.scope == BarrierScope::IntraEncoder
                ),
                "mixed barrier batch must emit IntraEncoder barrier before second compute/copy op: {:?}",
                cp.commands
            );
        }
        other => panic!("expected compute pass, got {other:?}"),
    }
    match &passes[1] {
        CompiledPass::Render(rp) => {
            assert!(
                rp.commands.iter().any(|c| matches!(c, RenderCmd::Barrier(b) if b.scope == BarrierScope::AfterQueue)),
                "mixed barrier batch must also emit AfterQueue barrier on subsequent render pass"
            );
        }
        other => panic!("expected render pass, got {other:?}"),
    }
}

struct SubresourceArrayLookup;
impl ResourceLayoutLookup for SubresourceArrayLookup {
    fn lookup_resource(&self, _handle: u64) -> Option<ResourceLayoutInfo> {
        Some(ResourceLayoutInfo {
            kind: ResourceKind::Texture2D,
            width: 256,
            height: 256,
            depth_or_array: 6,
            mip_levels: 1,
            pixel_format: 28,
        })
    }

    fn lookup_rtv_extent(&self, _rtv_handle: u64) -> Option<(u32, u32)> {
        Some((256, 256))
    }

    fn lookup_dsv_extent(&self, _dsv_handle: u64) -> Option<(u32, u32)> {
        Some((256, 256))
    }

    fn lookup_rtv_subresource(&self, rtv_handle: u64) -> Option<(u64, u32, u32)> {
        match rtv_handle {
            0xA000 => Some((700, 0, 0)),        // slice 0 (e.g. cubemap face 0)
            0xA001 => Some((700, 0, 1)),        // slice 1 (e.g. cubemap face 1)
            0xA0FF => Some((700, 0, u32::MAX)), // all slices of mip 0
            0xA100 => Some((700, 1, 0)),        // mip 1, slice 0
            _ => None,
        }
    }

    fn lookup_dsv_subresource(&self, dsv_handle: u64) -> Option<(u64, u32, u32)> {
        match dsv_handle {
            0xD000 => Some((800, 0, 0)),
            0xD001 => Some((800, 0, 1)),
            0xD0FF => Some((800, 0, u32::MAX)),
            _ => None,
        }
    }

    fn lookup_rtv_subresource_range(&self, rtv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        match rtv_handle {
            0xA020 => Some((700, 0, 0, 2)), // slices 0..2
            _ => self.lookup_rtv_subresource(rtv_handle).map(|(r, m, s)| {
                (r, m, s, if s == u32::MAX { u32::MAX } else { 1 })
            }),
        }
    }

    fn lookup_dsv_subresource_range(&self, dsv_handle: u64) -> Option<(u64, u32, u32, u32)> {
        match dsv_handle {
            0xD020 => Some((800, 0, 0, 2)), // slices 0..2
            _ => self.lookup_dsv_subresource(dsv_handle).map(|(r, m, s)| {
                (r, m, s, if s == u32::MAX { u32::MAX } else { 1 })
            }),
        }
    }
}

#[test]
fn cubemap_array_slice_isolation_preserves_store_action() {
    // Pass 0 renders cubemap face 0 (0xA000) + DSV slice 0 (0xD000),
    // Pass 1 clears cubemap face 1 (0xA001) + DSV slice 1 (0xD001).
    // Different array slices of the same resource MUST NOT allow DontCare on slice 0.
    let mut chunk = Vec::new();
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 1,
            rtv_handles: [0xA000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0xD000,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA000,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: 0xD000,
            flags: 3,
            stencil: 0,
            _pad: [0; 3],
            depth: 1.0,
            rect_count: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Pass 1: Clear & draw on slice 1 (0xA001 / 0xD001) of the same resources (700 / 800)
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 1,
            rtv_handles: [0xA001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0xD001,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA001,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: 0xD001,
            flags: 3,
            stencil: 0,
            _pad: [0; 3],
            depth: 0.5,
            rect_count: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Also test that a DISCARD enhanced barrier targeting only slice 1 does NOT discard slice 0
    push_enhanced_barrier(
        &mut chunk,
        &[],
        &[],
        &[TextureBarrierWire {
            sync_before: 0x40,
            sync_after: 0x0,
            access_before: 0x8,
            access_after: 0x8000_0000,
            layout_before: 2,
            layout_after: 0xFFFF_FFFF,
            resource: 700,
            first_mip: 0,
            num_mips: 1,
            first_slice: 1,
            num_slices: 1,
            first_plane: 0,
            num_planes: 1,
            flags: 0x1, // DISCARD
            _pad: 0,
        }],
    );

    let passes = compile_command_stream(&[&chunk], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 2);
    match (&passes[0], &passes[1]) {
        (CompiledPass::Render(p0), CompiledPass::Render(p1)) => {
            assert_eq!(
                p0.color_attachments[0].store_action,
                StoreAction::Store,
                "slice 0 color must preserve Store when slice 1 is cleared/discarded"
            );
            assert_eq!(
                p0.depth_attachment.as_ref().unwrap().store_action,
                StoreAction::Store,
                "slice 0 depth must preserve Store when slice 1 is cleared"
            );
            assert_eq!(
                p0.stencil_attachment.as_ref().unwrap().store_action,
                StoreAction::Store,
                "slice 0 stencil must preserve Store when slice 1 is cleared"
            );
            // Slice 1 was explicitly discarded via TextureBarrierWire on slice 1 -> DontCare!
            assert_eq!(p1.color_attachments[0].store_action, StoreAction::DontCare);
        }
        _ => panic!("expected 2 render passes"),
    }
}

#[test]
fn full_resource_render_followed_by_single_slice_clear_preserves_store() {
    // 1. Pass 0 renders to all slices (0xA0FF, array_slice = u32::MAX),
    //    Pass 1 clears only slice 0 (0xA000). Pass 0 MUST preserve StoreAction::Store!
    let mut partial_clear = Vec::new();
    push_cmd(
        &mut partial_clear,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA0FF, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut partial_clear,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA0FF,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut partial_clear,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd(
        &mut partial_clear,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut partial_clear,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA000,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut partial_clear,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let passes = compile_command_stream(&[&partial_clear], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 2);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(
            p0.color_attachments[0].store_action,
            StoreAction::Store,
            "full-resource render (u32::MAX) must NOT be dropped by single-slice clear"
        );
    } else {
        panic!("expected render pass 0");
    }

    // 2. Pass 0 renders all slices (0xA0FF), Pass 1 LOADS single slice 0 (0xA000),
    //    Pass 2 clears all slices (0xA0FF). Pass 0 MUST preserve StoreAction::Store!
    let mut load_between = Vec::new();
    push_cmd(
        &mut load_between,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA0FF, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA0FF,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA0FF, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA0FF,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut load_between,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let passes = compile_command_stream(&[&load_between], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 3);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(
            p0.color_attachments[0].store_action,
            StoreAction::Store,
            "intermediate single-slice Load must block DontCare on preceding u32::MAX pass"
        );
    } else {
        panic!("expected render pass 0");
    }

    // 3. Full-resource render (0xA0FF) followed directly by full-resource clear (0xA0FF)
    //    CAN safely drop store (DontCare).
    let mut full_overwrite = Vec::new();
    push_cmd(
        &mut full_overwrite,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA0FF, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut full_overwrite,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA0FF,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut full_overwrite,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd(
        &mut full_overwrite,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA0FF,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut full_overwrite,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let passes = compile_command_stream(&[&full_overwrite], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 2);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(p0.color_attachments[0].store_action, StoreAction::DontCare);
    } else {
        panic!("expected render pass 0");
    }
}

#[test]
fn root_constants_reject_out_of_bounds_dest_offset_without_allocating() {
    // 1. Huge dest_offset in SetComputeRoot32BitConstants (Challenger 1 Finding #7)
    let mut bad_compute = Vec::new();
    push_cmd_with_tail(
        &mut bad_compute,
        CmdOp::SetComputeRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 1,
            dest_offset: 0x1000_0000,
            _pad: 0,
        },
        &[42u32],
    );
    assert!(matches!(
        decode_command_chunks(&[&bad_compute]),
        Err(DecodeError::InvalidCount { .. })
    ));
    assert!(matches!(
        compile_command_stream(&[&bad_compute], &TestLookup),
        Err(DecodeError::InvalidCount { .. })
    ));

    // 2. Boundary overflow: dest_offset = 63, num_32bit = 2 (63 + 2 = 65 > 64) in Graphics
    let mut bad_gfx = Vec::new();
    push_cmd_with_tail(
        &mut bad_gfx,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 2,
            dest_offset: 63,
            _pad: 0,
        },
        &[1u32, 2u32],
    );
    assert!(matches!(
        compile_command_stream(&[&bad_gfx], &TestLookup),
        Err(DecodeError::InvalidCount { .. })
    ));

    // 3. Valid boundary: dest_offset = 62, num_32bit = 2 (62 + 2 = 64 <= 64) succeeds
    let mut ok_gfx = Vec::new();
    push_cmd_with_tail(
        &mut ok_gfx,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 2,
            dest_offset: 62,
            _pad: 0,
        },
        &[7u32, 8u32],
    );
    push_cmd(
        &mut ok_gfx,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut ok_gfx,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    assert!(compile_command_stream(&[&ok_gfx], &TestLookup).is_ok());
}

#[test]
fn multi_slice_range_overlap_and_overwrite_soundness() {
    // 1. Pass 0 renders slice 1 (0xA001, first_slice=1, count=1),
    //    Pass 1 draws with LoadAction::Load on multi-slice RTV 0..2 (0xA020, first_slice=0, count=2),
    //    Pass 2 clears & draws slice 1 (0xA001).
    //    Pass 1 reads slice 1 via range 0..2, so Pass 0 MUST preserve StoreAction::Store!
    let mut chunk = Vec::new();
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA001,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Pass 1: LoadAction::Load on slices 0..2 (0xA020)
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA020, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Pass 2: Clear & draw slice 1 (0xA001)
    push_cmd(
        &mut chunk,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA001,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut chunk,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let passes = compile_command_stream(&[&chunk], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 3);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(
            p0.color_attachments[0].store_action,
            StoreAction::Store,
            "multi-slice Load on 0..2 overlaps slice 1 and must keep StoreAction::Store"
        );
    } else {
        panic!("expected render pass 0");
    }

    // 2. Pass 0 renders slices 0..2 (0xA020), Pass 1 clears only slice 1 (0xA001).
    //    Single-slice clear does NOT cover 0..2 -> Pass 0 MUST preserve StoreAction::Store!
    let mut partial_range_clear = Vec::new();
    push_cmd(
        &mut partial_range_clear,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA020, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut partial_range_clear,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA020,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut partial_range_clear,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd(
        &mut partial_range_clear,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut partial_range_clear,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA001,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut partial_range_clear,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    let passes = compile_command_stream(&[&partial_range_clear], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 2);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(
            p0.color_attachments[0].store_action,
            StoreAction::Store,
            "single-slice clear (1) must not drop Store on multi-slice target (0..2)"
        );
    } else {
        panic!("expected render pass 0");
    }

    // 3. Pass 0 renders slice 1 (0xA001), Pass 1 clears slices 0..2 (0xA020).
    //    0..2 covers slice 1 -> Pass 0 CAN use StoreAction::DontCare!
    let mut superset_clear = Vec::new();
    push_cmd(
        &mut superset_clear,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut superset_clear,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA001,
            color: [0.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut superset_clear,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd(
        &mut superset_clear,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA020, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut superset_clear,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: 0xA020,
            color: [1.0; 4],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut superset_clear,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    let passes = compile_command_stream(&[&superset_clear], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 2);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(
            p0.color_attachments[0].store_action,
            StoreAction::DontCare,
            "superset clear (0..2) covers slice 1 and allows StoreAction::DontCare"
        );
    } else {
        panic!("expected render pass 0");
    }
}

#[test]
fn switching_root_signature_clears_stale_bindings_while_repeating_preserves() {
    let mut stream = Vec::new();
    // Bind rs_a and root param 5
    push_cmd(&mut stream, CmdOp::SetGraphicsRootSignature, &CmdSetHandle { handle: 0xAA });
    push_cmd_with_tail(
        &mut stream,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 5,
            num_32bit: 1,
            dest_offset: 0,
            _pad: 0,
        },
        &[123u32],
    );
    // Switching to rs_b invalidates previous bindings (root param 5 must disappear)
    push_cmd(&mut stream, CmdOp::SetGraphicsRootSignature, &CmdSetHandle { handle: 0xBB });
    push_cmd(
        &mut stream,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA001, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut stream,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    // Repeating rs_b preserves bindings set under rs_b
    push_cmd_with_tail(
        &mut stream,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 1,
            num_32bit: 1,
            dest_offset: 0,
            _pad: 0,
        },
        &[77u32],
    );
    push_cmd(&mut stream, CmdOp::SetGraphicsRootSignature, &CmdSetHandle { handle: 0xBB });
    push_cmd(
        &mut stream,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [0xA002, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut stream,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let passes = compile_command_stream(&[&stream], &SubresourceArrayLookup).unwrap();
    assert_eq!(passes.len(), 2);
    if let CompiledPass::Render(p0) = &passes[0] {
        assert_eq!(p0.initial_state.root_signature, Some(0xBB));
        assert!(
            p0.initial_state.root_bindings.is_empty(),
            "switching root signature must clear stale bindings, got {:?}",
            p0.initial_state.root_bindings
        );
    } else {
        panic!("expected render pass 0");
    }
    if let CompiledPass::Render(p1) = &passes[1] {
        assert_eq!(p1.initial_state.root_signature, Some(0xBB));
        assert_eq!(p1.initial_state.root_bindings.len(), 1);
        assert_eq!(p1.initial_state.root_bindings[0].0, 1);
    } else {
        panic!("expected render pass 1");
    }
}
