use core::ffi::c_void;
use core::mem::size_of;

use mt4_core::{
    Mt4Engine, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES, D3D12_HEAP_TYPE_CUSTOM,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, E_INVALIDARG, STATUS_SUCCESS, VIEW_KIND_DSV,
    VIEW_KIND_RTV,
};
use mt4_shader::{encode_mt4m, RootDescriptorType, RootParameter, RootSignatureLayout};
use mt4_core::serialize_v1_rts0;
use mt4_wire::*;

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

fn push_cmd_tail<T: Copy, E: Copy>(buf: &mut Vec<u8>, op: CmdOp, payload: &T, tail: &[E]) {
    let raw_len = size_of::<CmdHeader>() + size_of::<T>() + core::mem::size_of_val(tail);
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
        buf.extend_from_slice(core::slice::from_raw_parts(
            payload as *const _ as *const u8,
            size_of::<T>(),
        ));
        buf.extend_from_slice(core::slice::from_raw_parts(
            tail.as_ptr() as *const u8,
            core::mem::size_of_val(tail),
        ));
    }
    buf.resize(buf.len() + (padded - raw_len), 0);
}

unsafe fn call_op<T>(engine: &Mt4Engine, op: Mt4UnixOp, args: &mut T) -> i32 {
    engine.dispatch_unix_op(op as u32, args as *mut T as *mut c_void)
}

fn setup_device_queue(engine: &Mt4Engine) -> (u64, u64, u64, u64, u64) {
    let mut dev = UnixCreateDeviceArgs {
        adapter_index: 0,
        min_feature_level: 0xc000,
        out_device: 0,
    };
    assert_eq!(unsafe { call_op(engine, Mt4UnixOp::CreateDevice, &mut dev) }, STATUS_SUCCESS);
    let device = dev.out_device;

    let mut q = UnixCreateCommandQueueArgs {
        device,
        queue_type: 0,
        priority: 0,
        flags: 0,
        node_mask: 0,
        out_queue: 0,
    };
    assert_eq!(unsafe { call_op(engine, Mt4UnixOp::CreateCommandQueue, &mut q) }, STATUS_SUCCESS);

    let mut a = UnixCreateCommandAllocatorArgs {
        device,
        list_type: 0,
        _pad: 0,
        out_alloc: 0,
    };
    assert_eq!(
        unsafe { call_op(engine, Mt4UnixOp::CreateCommandAllocator, &mut a) },
        STATUS_SUCCESS
    );

    let mut l = UnixCreateCommandListArgs {
        device,
        node_mask: 0,
        list_type: 0,
        alloc: a.out_alloc,
        initial_pso: 0,
        out_list: 0,
    };
    assert_eq!(unsafe { call_op(engine, Mt4UnixOp::CreateCommandList, &mut l) }, STATUS_SUCCESS);

    let mut f = UnixCreateFenceArgs {
        device,
        initial_value: 0,
        flags: 0,
        _pad: 0,
        out_fence: 0,
    };
    assert_eq!(unsafe { call_op(engine, Mt4UnixOp::CreateFence, &mut f) }, STATUS_SUCCESS);
    (device, q.out_queue, a.out_alloc, l.out_list, f.out_fence)
}

fn submit_and_wait(engine: &Mt4Engine, queue: u64, list: u64, fence: u64, val: u64, pod: &[u8]) {
    let chunk = ChunkSlice {
        ptr: pod.as_ptr(),
        len: pod.len() as u32,
        _pad: 0,
    };
    let mut close_args = UnixCloseCommandListArgs {
        list,
        chunks_ptr: &chunk,
        chunk_count: 1,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(engine, Mt4UnixOp::CloseCommandList, &mut close_args) },
        STATUS_SUCCESS
    );
    let mut exec_args = UnixExecuteCommandListsArgs {
        queue,
        lists_ptr: &list,
        count: 1,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(engine, Mt4UnixOp::ExecuteCommandLists, &mut exec_args) },
        STATUS_SUCCESS
    );
    let mut sig = UnixQueueSignalWaitArgs {
        queue,
        fence,
        value: val,
    };
    assert_eq!(
        unsafe { call_op(engine, Mt4UnixOp::QueueSignal, &mut sig) },
        STATUS_SUCCESS
    );
    let mut wait = UnixWaitForFenceArgs {
        fence,
        value: val,
        timeout_ms: 5_000,
        out_timed_out: 1,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(engine, Mt4UnixOp::WaitForFence, &mut wait) },
        STATUS_SUCCESS
    );
    assert_eq!(wait.out_timed_out, 0);
}

#[test]
fn heap_and_placed_resources_buffer_and_texture_gpu_roundtrip() {
    let engine = Mt4Engine::new();
    let (device, queue, _alloc, list, fence) = setup_device_queue(&engine);

    // 1. Validation: heap with DENY_BUFFERS rejects placed buffer
    let mut deny_buf_heap = UnixCreateHeapArgs {
        device,
        size_in_bytes: 256 * 1024,
        alignment: 65536,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: D3D12_HEAP_FLAG_DENY_BUFFERS,
        cpu_page_property: 0,
        memory_pool: 0,
        out_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateHeap, &mut deny_buf_heap) },
        STATUS_SUCCESS
    );

    let mut bad_buf = UnixCreatePlacedResourceArgs {
        device,
        heap: deny_buf_heap.out_heap,
        heap_offset: 0,
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        resource_flags: 0,
        alignment: 0,
        width: 4096,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        initial_state: 0,
        has_clear_value: 0,
        clear_format: 0,
        clear_depth: 0.0,
        clear_color: [0.0; 4],
        clear_stencil: 0,
        _pad: [0; 7],
        out_resource: 0,
        out_gpu_va: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut bad_buf) },
        E_INVALIDARG
    );

    // Heap with DENY_RT_DS_TEXTURES rejects RT texture
    let mut deny_rt_heap = deny_buf_heap;
    deny_rt_heap.heap_flags = D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateHeap, &mut deny_rt_heap) },
        STATUS_SUCCESS
    );
    let mut bad_rt = bad_buf;
    bad_rt.heap = deny_rt_heap.out_heap;
    bad_rt.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    bad_rt.resource_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    bad_rt.width = 4;
    bad_rt.height = 4;
    bad_rt.format = 28;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut bad_rt) },
        E_INVALIDARG
    );

    // 2. Real DEFAULT heap + placed buffer at offset 0 + placed RT texture at offset 64KB
    let mut def_heap = UnixCreateHeapArgs {
        device,
        size_in_bytes: 512 * 1024,
        alignment: 65536,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        cpu_page_property: 0,
        memory_pool: 0,
        out_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateHeap, &mut def_heap) },
        STATUS_SUCCESS
    );

    let mut placed_uav = bad_buf;
    placed_uav.heap = def_heap.out_heap;
    placed_uav.heap_offset = 0;
    placed_uav.resource_flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    placed_uav.width = 256;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut placed_uav) },
        STATUS_SUCCESS
    );
    assert_ne!(placed_uav.out_gpu_va, 0);

    let mut placed_tex = bad_rt;
    placed_tex.heap = def_heap.out_heap;
    placed_tex.heap_offset = 65536;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut placed_tex) },
        STATUS_SUCCESS
    );

    // 3. Shared UPLOAD heap + placed upload buffer + READBACK committed buffer
    let mut upload_heap = UnixCreateHeapArgs {
        device,
        size_in_bytes: 65536,
        alignment: 65536,
        heap_type: D3D12_HEAP_TYPE_UPLOAD,
        heap_flags: 0,
        cpu_page_property: 0,
        memory_pool: 0,
        out_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateHeap, &mut upload_heap) },
        STATUS_SUCCESS
    );
    let mut placed_upload = bad_buf;
    placed_upload.heap = upload_heap.out_heap;
    placed_upload.heap_offset = 0;
    placed_upload.width = 256;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut placed_upload) },
        STATUS_SUCCESS
    );
    assert_ne!(placed_upload.out_cpu_ptr, 0);
    unsafe {
        let p = placed_upload.out_cpu_ptr as *mut u32;
        for i in 0..16u32 {
            *p.add(i as usize) = 0xFF00_0000 | (i * 0x1111);
        }
    }

    let mut rb_buf = UnixCreateCommittedResourceArgs {
        device,
        heap_type: D3D12_HEAP_TYPE_READBACK,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        resource_flags: 0,
        alignment: 0,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        initial_state: 0,
        has_clear_value: 0,
        clear_format: 0,
        clear_depth: 0.0,
        clear_color: [0.0; 4],
        clear_stencil: 0,
        _pad: [0; 7],
        out_resource: 0,
        out_gpu_va: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut rb_buf) },
        STATUS_SUCCESS
    );

    // Copy placed_upload -> placed_uav -> placed_tex -> rb_buf
    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion {
            dst: placed_uav.out_resource,
            dst_off: 0,
            src: placed_upload.out_resource,
            src_off: 0,
            num_bytes: 64,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: placed_uav.out_resource,
            resource_after: 0,
            subresource: 0,
            state_before: 0x400,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: placed_tex.out_resource,
            src: placed_uav.out_resource,
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 4,
            height: 4,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            src_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            footprint_offset: 0,
            footprint_row_pitch: 16,
            footprint_format: 28,
            footprint_width: 4,
            footprint_height: 4,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: placed_tex.out_resource,
            resource_after: 0,
            subresource: 0,
            state_before: 0x400,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb_buf.out_resource,
            src: placed_tex.out_resource,
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 4,
            height: 4,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: 16,
            footprint_format: 28,
            footprint_width: 4,
            footprint_height: 4,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );

    submit_and_wait(&engine, queue, list, fence, 1, &pod);

    let out = unsafe { core::slice::from_raw_parts(rb_buf.out_cpu_ptr as *const u32, 16) };
    for (i, &val) in out.iter().enumerate() {
        assert_eq!(val, 0xFF00_0000 | ((i as u32) * 0x1111));
    }
}

#[test]
fn command_signature_and_execute_indirect_dispatch_and_draw() {
    let engine = Mt4Engine::new();
    let (device, queue, alloc, list, fence) = setup_device_queue(&engine);

    // Compute signature (DISPATCH, stride=16) and Graphics signatures (DRAW stride=16, DRAW_INDEXED stride=20)
    let dispatch_arg = IndirectArgumentWire {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        u0: 0,
        u1: 0,
        u2: 0,
    };
    let mut cs_sig = UnixCreateCommandSignatureArgs {
        device,
        root_signature: 0,
        args_ptr: &dispatch_arg,
        byte_stride: 16,
        num_arguments: 1,
        node_mask: 0,
        _pad: 0,
        out_cmd_sig: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandSignature, &mut cs_sig) },
        STATUS_SUCCESS
    );

    let draw_arg = IndirectArgumentWire {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        u0: 0,
        u1: 0,
        u2: 0,
    };
    let mut draw_sig = UnixCreateCommandSignatureArgs {
        device,
        root_signature: 0,
        args_ptr: &draw_arg,
        byte_stride: 16,
        num_arguments: 1,
        node_mask: 0,
        _pad: 0,
        out_cmd_sig: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandSignature, &mut draw_sig) },
        STATUS_SUCCESS
    );

    let draw_idx_arg = IndirectArgumentWire {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
        u0: 0,
        u1: 0,
        u2: 0,
    };
    let mut draw_idx_sig = UnixCreateCommandSignatureArgs {
        device,
        root_signature: 0,
        args_ptr: &draw_idx_arg,
        byte_stride: 20,
        num_arguments: 1,
        node_mask: 0,
        _pad: 0,
        out_cmd_sig: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandSignature, &mut draw_idx_sig) },
        STATUS_SUCCESS
    );

    // Compute root sig & PSO: writes gid.x + instance-like marker
    let cs_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::Descriptor {
            kind: RootDescriptorType::Uav,
            shader_register: 0,
            register_space: 0,
            flags: 0,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let mut cs_rs = UnixCreateRootSignatureArgs {
        device,
        blob_ptr: cs_rs_blob.as_ptr(),
        blob_len: cs_rs_blob.len() as u32,
        node_mask: 0,
        out_rs: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateRootSignature, &mut cs_rs) },
        STATUS_SUCCESS
    );

    let gfx_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: Vec::new(),
        static_samplers: Vec::new(),
        flags: 0,
    });
    let mut gfx_rs = UnixCreateRootSignatureArgs {
        device,
        blob_ptr: gfx_rs_blob.as_ptr(),
        blob_len: gfx_rs_blob.len() as u32,
        node_mask: 0,
        out_rs: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateRootSignature, &mut gfx_rs) },
        STATUS_SUCCESS
    );

    let msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void bump_uav(device atomic_uint *out_buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 16u) {
        atomic_fetch_add_explicit(&out_buf[gid], 1u, memory_order_relaxed);
    }
}
struct VsOut {
    float4 pos [[position]];
    float4 color;
};
vertex VsOut vs_ind(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    VsOut out;
    // Fullscreen triangle when vid in 0..3; green for iid==0, red if iid>0
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    out.pos = float4(pos, 0.0, 1.0);
    out.color = (iid == 0) ? float4(0.0, 1.0, 0.0, 1.0) : float4(1.0, 0.0, 0.0, 1.0);
    return out;
}
fragment float4 fs_ind(VsOut in [[stage_in]]) {
    return in.color;
}
"#;
    let cs_blob = encode_mt4m("bump_uav", msl);
    let vs_blob = encode_mt4m("vs_ind", msl);
    let ps_blob = encode_mt4m("fs_ind", msl);

    let mut cs_pso = UnixCreateComputePipelineStateArgs {
        device,
        root_signature: cs_rs.out_rs,
        cs_ptr: cs_blob.as_ptr(),
        cs_len: cs_blob.len() as u32,
        node_mask: 0,
        out_pso: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateComputePipelineState, &mut cs_pso) },
        STATUS_SUCCESS
    );

    let mut gfx_pso = UnixCreateGraphicsPipelineStateArgs {
        device,
        root_signature: gfx_rs.out_rs,
        vs_ptr: vs_blob.as_ptr(),
        vs_len: vs_blob.len() as u32,
        _pad_vs: 0,
        ps_ptr: ps_blob.as_ptr(),
        ps_len: ps_blob.len() as u32,
        _pad_ps: 0,
        input_elements_ptr: core::ptr::null(),
        num_input_elements: 0,
        primitive_topology_type: 3,
        num_render_targets: 1,
        dsv_format: 0,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        sample_count: 1,
        sample_quality: 0,
        sample_mask: u32::MAX,
        cull_mode: 1,
        fill_mode: 3,
        front_counter_clockwise: 0,
        depth_clip_enable: 1,
        depth_enable: 0,
        depth_write_mask: 0,
        depth_func: 2,
        stencil_enable: 0,
        stencil_read_mask: 0xff,
        stencil_write_mask: 0xff,
        has_stream_output: 0,
        _pad_st: [0; 1],
        front_stencil_fail_op: 1,
        front_stencil_depth_fail_op: 1,
        front_stencil_pass_op: 1,
        front_stencil_func: 8,
        back_stencil_fail_op: 1,
        back_stencil_depth_fail_op: 1,
        back_stencil_pass_op: 1,
        back_stencil_func: 8,
        blend_enable: [0; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        render_target_write_mask: [0x0f; 8],
        so_entries_ptr: core::ptr::null(),
        num_so_entries: 0,
        so_num_strides: 0,
        so_strides: [0; 4],
        so_rasterized_stream: 0,
        ib_strip_cut_value: 0,
        out_pso: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateGraphicsPipelineState, &mut gfx_pso) },
        STATUS_SUCCESS
    );

    // Buffers: Shared UAV output (16 u32s zeroed), indirect dispatch args (4 entries, stride 16), count buf (= 2)
    let make_shared_buf = |bytes: u64, flags: u32| -> UnixCreateCommittedResourceArgs {
        let mut a = UnixCreateCommittedResourceArgs {
            device,
            heap_type: if (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                D3D12_HEAP_TYPE_CUSTOM
            } else {
                D3D12_HEAP_TYPE_UPLOAD
            },
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: flags,
            alignment: 0,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            initial_state: 0,
            has_clear_value: 0,
            clear_format: 0,
            clear_depth: 0.0,
            clear_color: [0.0; 4],
            clear_stencil: 0,
            _pad: [0; 7],
            out_resource: 0,
            out_gpu_va: 0,
            out_cpu_ptr: 0,
        };
        assert_eq!(
            unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut a) },
            STATUS_SUCCESS
        );
        a
    };

    let uav_buf = make_shared_buf(64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    unsafe { core::ptr::write_bytes(uav_buf.out_cpu_ptr as *mut u8, 0, 64) };

    let disp_args_buf = make_shared_buf(128, 0);
    unsafe {
        let p = disp_args_buf.out_cpu_ptr as *mut u32;
        // 4 dispatch entries at stride=16 (4 u32s each): (4,1,1), (4,1,1), (4,1,1), (4,1,1)
        for i in 0..4usize {
            *p.add(i * 4) = 4;
            *p.add(i * 4 + 1) = 1;
            *p.add(i * 4 + 2) = 1;
            *p.add(i * 4 + 3) = 0;
        }
    }

    let cnt_buf = make_shared_buf(16, 0);
    unsafe { *(cnt_buf.out_cpu_ptr as *mut u32) = 2 }; // clamp max_count=4 down to 2

    // Render targets & draw indirect args + index buffer
    let mut rt_tex = UnixCreateCommittedResourceArgs {
        device,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        resource_flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        alignment: 0,
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        initial_state: 0,
        has_clear_value: 0,
        clear_format: 0,
        clear_depth: 0.0,
        clear_color: [0.0; 4],
        clear_stencil: 0,
        _pad: [0; 7],
        out_resource: 0,
        out_gpu_va: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut rt_tex) },
        STATUS_SUCCESS
    );

    let mut rtv_heap = UnixCreateDescriptorHeapArgs {
        device,
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 2,
        flags: 0,
        node_mask: 0,
        out_heap: 0,
        out_cpu_start: 0,
        out_gpu_start: 0,
        out_stride: 0,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateDescriptorHeap, &mut rtv_heap) },
        STATUS_SUCCESS
    );
    let mut create_rtv = UnixCreateViewArgs {
        device,
        kind: VIEW_KIND_RTV,
        format: 28,
        resource: rt_tex.out_resource,
        dest_cpu_ptr: rtv_heap.out_cpu_start,
        counter_resource: 0,
        counter_offset: 0,
        buffer_first_elem: 0,
        buffer_num_elems: 0,
        buffer_stride: 0,
        buffer_flags: 0,
        cbv_size_bytes: 0,
        view_dimension: 4,
        shader_4_comp_mapping: 0,
        tex_most_detailed_mip: 0,
        tex_mip_levels: 1,
        tex_first_array_slice: 0,
        tex_array_size: 1,
        tex_plane_slice: 0,
        resource_min_lod_clamp: 0.0,
        sampler_filter: 0,
        sampler_addr: [0; 3],
        sampler_mip_lod_bias: 0.0,
        sampler_max_aniso: 1,
        sampler_cmp_func: 0,
        sampler_min_lod: 0.0,
        sampler_max_lod: 0.0,
        sampler_border_color: [0.0; 4],
        dsv_flags: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut create_rtv) },
        STATUS_SUCCESS
    );

    let draw_args_buf = make_shared_buf(64, 0);
    unsafe {
        let p = draw_args_buf.out_cpu_ptr as *mut u32;
        // Draw #0: 3 verts, 1 instance, start_v=0, start_inst=0 (green)
        *p.add(0) = 3;
        *p.add(1) = 1;
        *p.add(2) = 0;
        *p.add(3) = 0;
        // Draw #1: 3 verts, 1 instance, start_v=0, start_inst=1 (red - must be skipped by count=1!)
        *p.add(4) = 3;
        *p.add(5) = 1;
        *p.add(6) = 0;
        *p.add(7) = 1;
    }
    let draw_cnt_buf = make_shared_buf(16, 0);
    unsafe { *(draw_cnt_buf.out_cpu_ptr as *mut u32) = 1 };

    let draw_idx_args_buf = make_shared_buf(64, 0);
    unsafe {
        let p = draw_idx_args_buf.out_cpu_ptr as *mut u32;
        // DrawIndexed: 3 indices, 1 instance, start_idx=0, base_v=0, start_inst=0
        *p.add(0) = 3;
        *p.add(1) = 1;
        *p.add(2) = 0;
        *p.add(3) = 0;
        *p.add(4) = 0;
    }
    let ib_buf = make_shared_buf(16, 0);
    unsafe {
        let p = ib_buf.out_cpu_ptr as *mut u32;
        *p.add(0) = 0;
        *p.add(1) = 1;
        *p.add(2) = 2;
    }
    let mut rb_tex_buf = make_shared_buf(256, 0);
    rb_tex_buf.heap_type = D3D12_HEAP_TYPE_READBACK;

    // Run Dispatch indirect (max_count=4, count=2 -> adds 2 per element) + Draw indirect (max_count=2, count=1 -> green)
    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::SetComputeRootSignature,
        &CmdSetHandle {
            handle: cs_rs.out_rs,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle {
            handle: cs_pso.out_pso,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetComputeRootCbvSrvUav,
        &CmdSetRootCbvSrvUav {
            root_param: 0,
            kind: 2,
            gpu_va: uav_buf.out_gpu_va,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ExecuteIndirect,
        &CmdExecuteIndirect {
            cmd_sig_handle: cs_sig.out_cmd_sig,
            max_count: 4,
            _pad: 0,
            arg_buf: disp_args_buf.out_resource,
            arg_off: 0,
            count_buf: cnt_buf.out_resource,
            count_off: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_heap.out_cpu_start,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_heap.out_cpu_start, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle {
            handle: gfx_rs.out_rs,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle {
            handle: gfx_pso.out_pso,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ExecuteIndirect,
        &CmdExecuteIndirect {
            cmd_sig_handle: draw_sig.out_cmd_sig,
            max_count: 2,
            _pad: 0,
            arg_buf: draw_args_buf.out_resource,
            arg_off: 0,
            count_buf: draw_cnt_buf.out_resource,
            count_off: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: rt_tex.out_resource,
            resource_after: 0,
            subresource: 0,
            state_before: 0x4,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb_tex_buf.out_resource,
            src: rt_tex.out_resource,
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 4,
            height: 4,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: 16,
            footprint_format: 28,
            footprint_width: 4,
            footprint_height: 4,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );

    submit_and_wait(&engine, queue, list, fence, 1, &pod);

    let counts = unsafe { core::slice::from_raw_parts(uav_buf.out_cpu_ptr as *const u32, 4) };
    assert_eq!(counts, &[2, 2, 2, 2], "indirect dispatch count clamp failed");

    let px = unsafe { core::slice::from_raw_parts(rb_tex_buf.out_cpu_ptr as *const u8, 16) };
    assert_eq!(&px[0..4], &[0, 255, 0, 255], "expected green from Draw #0, not red Draw #1");

    // Round 2: DrawIndexed indirect (count_buf == 0)
    let mut reset_alloc = UnixResetCommandAllocatorArgs { alloc };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::ResetCommandAllocator, &mut reset_alloc) },
        STATUS_SUCCESS
    );
    let mut reset_list = UnixResetCommandListArgs {
        list,
        alloc,
        initial_pso: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::ResetCommandList, &mut reset_list) },
        STATUS_SUCCESS
    );

    let mut pod2 = Vec::new();
    push_cmd(
        &mut pod2,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_heap.out_cpu_start,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_heap.out_cpu_start, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle {
            handle: gfx_rs.out_rs,
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::SetPipelineState,
        &CmdSetHandle {
            handle: gfx_pso.out_pso,
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::IaSetIndexBuffer,
        &CmdIaSetIndexBuffer {
            gpu_va: ib_buf.out_gpu_va,
            size_bytes: 12,
            format: 42, // DXGI_FORMAT_R32_UINT
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::ExecuteIndirect,
        &CmdExecuteIndirect {
            cmd_sig_handle: draw_idx_sig.out_cmd_sig,
            max_count: 1,
            _pad: 0,
            arg_buf: draw_idx_args_buf.out_resource,
            arg_off: 0,
            count_buf: 0,
            count_off: 0,
        },
    );
    push_cmd_tail(
        &mut pod2,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: rt_tex.out_resource,
            resource_after: 0,
            subresource: 0,
            state_before: 0x4,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod2,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb_tex_buf.out_resource,
            src: rt_tex.out_resource,
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 4,
            height: 4,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: 16,
            footprint_format: 28,
            footprint_width: 4,
            footprint_height: 4,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );

    submit_and_wait(&engine, queue, list, fence, 2, &pod2);
    let px2 = unsafe { core::slice::from_raw_parts(rb_tex_buf.out_cpu_ptr as *const u8, 16) };
    assert_eq!(&px2[0..4], &[0, 255, 0, 255]);
}

#[test]
fn query_heap_timestamp_occlusion_and_binary_occlusion_on_gpu() {
    let engine = Mt4Engine::new();
    let (device, queue, _alloc, list, fence) = setup_device_queue(&engine);

    let mut ts_qh = UnixCreateQueryHeapArgs {
        device,
        query_type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        count: 4,
        node_mask: 0,
        _pad: 0,
        out_query_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateQueryHeap, &mut ts_qh) },
        STATUS_SUCCESS
    );

    let mut occ_qh = UnixCreateQueryHeapArgs {
        device,
        query_type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        count: 4,
        node_mask: 0,
        _pad: 0,
        out_query_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateQueryHeap, &mut occ_qh) },
        STATUS_SUCCESS
    );

    // Render target (8x8) + Depth texture (D32_FLOAT = 40)
    let mut rt_tex = UnixCreateCommittedResourceArgs {
        device,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        resource_flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        initial_state: 0,
        has_clear_value: 0,
        clear_format: 0,
        clear_depth: 0.0,
        clear_color: [0.0; 4],
        clear_stencil: 0,
        _pad: [0; 7],
        out_resource: 0,
        out_gpu_va: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut rt_tex) },
        STATUS_SUCCESS
    );

    let mut ds_tex = rt_tex;
    ds_tex.resource_flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    ds_tex.format = 40; // DXGI_FORMAT_D32_FLOAT
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut ds_tex) },
        STATUS_SUCCESS
    );

    let mut rtv_heap = UnixCreateDescriptorHeapArgs {
        device,
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 0,
        out_heap: 0,
        out_cpu_start: 0,
        out_gpu_start: 0,
        out_stride: 0,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateDescriptorHeap, &mut rtv_heap) },
        STATUS_SUCCESS
    );
    let mut dsv_heap = rtv_heap;
    dsv_heap.heap_type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateDescriptorHeap, &mut dsv_heap) },
        STATUS_SUCCESS
    );

    let mut create_rtv = UnixCreateViewArgs {
        device,
        kind: VIEW_KIND_RTV,
        format: 28,
        resource: rt_tex.out_resource,
        dest_cpu_ptr: rtv_heap.out_cpu_start,
        counter_resource: 0,
        counter_offset: 0,
        buffer_first_elem: 0,
        buffer_num_elems: 0,
        buffer_stride: 0,
        buffer_flags: 0,
        cbv_size_bytes: 0,
        view_dimension: 4,
        shader_4_comp_mapping: 0,
        tex_most_detailed_mip: 0,
        tex_mip_levels: 1,
        tex_first_array_slice: 0,
        tex_array_size: 1,
        tex_plane_slice: 0,
        resource_min_lod_clamp: 0.0,
        sampler_filter: 0,
        sampler_addr: [0; 3],
        sampler_mip_lod_bias: 0.0,
        sampler_max_aniso: 1,
        sampler_cmp_func: 0,
        sampler_min_lod: 0.0,
        sampler_max_lod: 0.0,
        sampler_border_color: [0.0; 4],
        dsv_flags: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut create_rtv) },
        STATUS_SUCCESS
    );

    let mut create_dsv = create_rtv;
    create_dsv.kind = VIEW_KIND_DSV;
    create_dsv.format = 40;
    create_dsv.resource = ds_tex.out_resource;
    create_dsv.dest_cpu_ptr = dsv_heap.out_cpu_start;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut create_dsv) },
        STATUS_SUCCESS
    );

    // Graphics PSO with depth test LESS (z = 0.2 passes against clear 0.5, z = 0.8 fails against clear 0.5)
    let gfx_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 1,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let mut gfx_rs = UnixCreateRootSignatureArgs {
        device,
        blob_ptr: gfx_rs_blob.as_ptr(),
        blob_len: gfx_rs_blob.len() as u32,
        node_mask: 0,
        out_rs: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateRootSignature, &mut gfx_rs) },
        STATUS_SUCCESS
    );

    let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct DepthZ { float z; };
struct VsOut { float4 pos [[position]]; };
vertex VsOut vs_depth(uint vid [[vertex_id]], constant DepthZ &dz [[buffer(0)]]) {
    VsOut o;
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(pos, dz.z, 1.0);
    return o;
}
fragment float4 fs_white() {
    return float4(1.0);
}
"#;
    let vs_blob = encode_mt4m("vs_depth", msl);
    let ps_blob = encode_mt4m("fs_white", msl);
    let mut gfx_pso = UnixCreateGraphicsPipelineStateArgs {
        device,
        root_signature: gfx_rs.out_rs,
        vs_ptr: vs_blob.as_ptr(),
        vs_len: vs_blob.len() as u32,
        _pad_vs: 0,
        ps_ptr: ps_blob.as_ptr(),
        ps_len: ps_blob.len() as u32,
        _pad_ps: 0,
        input_elements_ptr: core::ptr::null(),
        num_input_elements: 0,
        primitive_topology_type: 3,
        num_render_targets: 1,
        dsv_format: 40,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        sample_count: 1,
        sample_quality: 0,
        sample_mask: u32::MAX,
        cull_mode: 1,
        fill_mode: 3,
        front_counter_clockwise: 0,
        depth_clip_enable: 1,
        depth_enable: 1,
        depth_write_mask: 1,
        depth_func: 2, // LESS
        stencil_enable: 0,
        stencil_read_mask: 0xff,
        stencil_write_mask: 0xff,
        has_stream_output: 0,
        _pad_st: [0; 1],
        front_stencil_fail_op: 1,
        front_stencil_depth_fail_op: 1,
        front_stencil_pass_op: 1,
        front_stencil_func: 8,
        back_stencil_fail_op: 1,
        back_stencil_depth_fail_op: 1,
        back_stencil_pass_op: 1,
        back_stencil_func: 8,
        blend_enable: [0; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        render_target_write_mask: [0x0f; 8],
        so_entries_ptr: core::ptr::null(),
        num_so_entries: 0,
        so_num_strides: 0,
        so_strides: [0; 4],
        so_rasterized_stream: 0,
        ib_strip_cut_value: 0,
        out_pso: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateGraphicsPipelineState, &mut gfx_pso) },
        STATUS_SUCCESS
    );

    let mut readback = UnixCreateCommittedResourceArgs {
        device,
        heap_type: D3D12_HEAP_TYPE_READBACK,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        resource_flags: 0,
        alignment: 0,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        initial_state: 0,
        has_clear_value: 0,
        clear_format: 0,
        clear_depth: 0.0,
        clear_color: [0.0; 4],
        clear_stencil: 0,
        _pad: [0; 7],
        out_resource: 0,
        out_gpu_va: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut readback) },
        STATUS_SUCCESS
    );

    let mut pod = Vec::new();
    // Timestamp 0 before render pass
    push_cmd(
        &mut pod,
        CmdOp::EndQuery,
        &CmdQueryOp {
            query_heap: ts_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_heap.out_cpu_start,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ClearDepthStencilView,
        &CmdClearDepthStencilView {
            dsv_handle: dsv_heap.out_cpu_start,
            flags: 1, // DEPTH
            stencil: 0,
            _pad: [0; 3],
            depth: 0.5,
            rect_count: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 1,
            rtv_handles: [rtv_heap.out_cpu_start, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: dsv_heap.out_cpu_start,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle {
            handle: gfx_rs.out_rs,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle {
            handle: gfx_pso.out_pso,
        },
    );

    // Slot 0: OCCLUSION passing (z = 0.2 < 0.5 -> 64 pixels)
    push_cmd(
        &mut pod,
        CmdOp::BeginQuery,
        &CmdQueryOp {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 1,
            dest_offset: 0,
            _pad: 0,
        },
        &[0.2f32.to_bits()],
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
    push_cmd(
        &mut pod,
        CmdOp::EndQuery,
        &CmdQueryOp {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
    );

    // Slot 1: OCCLUSION failing (z = 0.8 > 0.2 -> 0 pixels)
    push_cmd(
        &mut pod,
        CmdOp::BeginQuery,
        &CmdQueryOp {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 1,
            dest_offset: 0,
            _pad: 0,
        },
        &[0.8f32.to_bits()],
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
    push_cmd(
        &mut pod,
        CmdOp::EndQuery,
        &CmdQueryOp {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
    );

    // Slot 2: BINARY_OCCLUSION passing (z = 0.1 < 0.2 -> 1)
    push_cmd(
        &mut pod,
        CmdOp::BeginQuery,
        &CmdQueryOp {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 1,
            dest_offset: 0,
            _pad: 0,
        },
        &[0.1f32.to_bits()],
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
    push_cmd(
        &mut pod,
        CmdOp::EndQuery,
        &CmdQueryOp {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
    );

    // Timestamp 1 inside render pass
    push_cmd(
        &mut pod,
        CmdOp::EndQuery,
        &CmdQueryOp {
            query_heap: ts_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        },
    );

    // Resolve occlusion slots 0..3 at offset 0, and timestamp slots 0..2 at offset 64
    push_cmd(
        &mut pod,
        CmdOp::ResolveQueryData,
        &CmdResolveQueryData {
            query_heap: occ_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            count: 3,
            _pad: 0,
            dst_resource: readback.out_resource,
            aligned_dst_offset: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ResolveQueryData,
        &CmdResolveQueryData {
            query_heap: ts_qh.out_query_heap,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            count: 2,
            _pad: 0,
            dst_resource: readback.out_resource,
            aligned_dst_offset: 64,
        },
    );

    submit_and_wait(&engine, queue, list, fence, 1, &pod);

    let vals = unsafe { core::slice::from_raw_parts(readback.out_cpu_ptr as *const u64, 16) };
    // Occlusion slots at [0..3], Timestamps at [8..10]
    assert_eq!(vals[0], 64, "expected 64 visible samples on 8x8 RT, got {}", vals[0]);
    assert_eq!(vals[1], 0, "expected 0 visible samples when occluded, got {}", vals[1]);
    assert_eq!(vals[2], 1, "expected binary occlusion == 1, got {}", vals[2]);
    assert!(vals[8] > 0 && vals[9] >= vals[8], "expected monotonic GPU timestamps: {:?}", &vals[8..10]);
}
