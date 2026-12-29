use core::ffi::c_void;
use core::mem::size_of;
use std::sync::{Arc, Barrier, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use mt4_core::{
    parse_serialized_root_signature, serialize_v1_rts0, Mt4Engine,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    E_INVALIDARG, STATUS_SUCCESS, VIEW_KIND_CBV, VIEW_KIND_RTV, VIEW_KIND_SRV,
};
use mt4_ir::{compile_command_stream, CompiledPass, LoadAction, ResourceLayoutLookup, StoreAction};
use mt4_shader::{
    encode_mt4m, RootDescriptorRange, RootDescriptorType, RootParameter, RootSignatureLayout,
    StaticSamplerDesc,
};
use mt4_wire::*;

static ENV_LOCK: RwLock<()> = RwLock::new(());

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

#[test]
fn end_to_end_unix_op_compute_copy_render_readback() {
    let _env_guard = ENV_LOCK.read().unwrap();
    let engine = Mt4Engine::new();

    // 0. Init & QueryAdapterInfo
    let mut init = UnixInitArgs {
        abi_version: MT4_WIRE_ABI_VERSION,
        out_metal4_supported: 0,
        out_adapter_name: [0; 128],
        out_vram_bytes: 0,
        out_luid_low: 0,
        out_luid_high: 0,
    };
    assert_eq!(unsafe { call_op(&engine, Mt4UnixOp::Init, &mut init) }, STATUS_SUCCESS);
    assert_eq!(init.out_metal4_supported, 1);

    let mut info = UnixQueryAdapterInfoArgs {
        adapter_index: 0,
        _pad: 0,
        out_name_utf8: [0; 128],
        out_luid_low: 0,
        out_luid_high: 0,
        out_vram_bytes: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::QueryAdapterInfo, &mut info) },
        STATUS_SUCCESS
    );
    assert!(info.out_vram_bytes > 0);

    // 1. Device, Queue, Allocator, List, Fence
    let mut dev_args = UnixCreateDeviceArgs {
        adapter_index: 0,
        min_feature_level: 0xc000,
        out_device: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateDevice, &mut dev_args) },
        STATUS_SUCCESS
    );
    let device = dev_args.out_device;
    assert_ne!(device, 0);

    let mut q_args = UnixCreateCommandQueueArgs {
        device,
        queue_type: 0,
        priority: 0,
        flags: 0,
        node_mask: 0,
        out_queue: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandQueue, &mut q_args) },
        STATUS_SUCCESS
    );
    let queue = q_args.out_queue;

    let mut alloc_args = UnixCreateCommandAllocatorArgs {
        device,
        list_type: 0,
        _pad: 0,
        out_alloc: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandAllocator, &mut alloc_args) },
        STATUS_SUCCESS
    );
    let alloc = alloc_args.out_alloc;

    let mut list_args = UnixCreateCommandListArgs {
        device,
        node_mask: 0,
        list_type: 0,
        alloc,
        initial_pso: 0,
        out_list: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandList, &mut list_args) },
        STATUS_SUCCESS
    );
    let list = list_args.out_list;

    let mut fence_args = UnixCreateFenceArgs {
        device,
        initial_value: 0,
        flags: 0,
        _pad: 0,
        out_fence: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateFence, &mut fence_args) },
        STATUS_SUCCESS
    );
    let fence = fence_args.out_fence;

    // 2. Resources: DEFAULT GPU buffer, UPLOAD VB, READBACK buffer, src_tex, rt_tex
    let mut default_buf = UnixCreateCommittedResourceArgs {
        device,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        resource_flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        alignment: 0,
        width: 64,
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
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut default_buf) },
        STATUS_SUCCESS
    );
    assert_eq!(default_buf.out_cpu_ptr, 0);

    // Verify Map on HEAP_TYPE_DEFAULT returns E_INVALIDARG!
    let mut map_default = UnixMapResourceArgs {
        resource: default_buf.out_resource,
        subresource: 0,
        _pad: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::MapResource, &mut map_default) },
        E_INVALIDARG
    );

    #[rustfmt::skip]
    let quad_verts: [f32; 24] = [
        -1.0,  1.0, 0.0, 0.0,
        -1.0, -1.0, 0.0, 1.0,
         1.0, -1.0, 1.0, 1.0,
        -1.0,  1.0, 0.0, 0.0,
         1.0, -1.0, 1.0, 1.0,
         1.0,  1.0, 1.0, 0.0,
    ];
    let mut vb_res = default_buf;
    vb_res.heap_type = D3D12_HEAP_TYPE_UPLOAD;
    vb_res.resource_flags = 0;
    vb_res.width = core::mem::size_of_val(&quad_verts) as u64;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut vb_res) },
        STATUS_SUCCESS
    );
    let mut map_vb = UnixMapResourceArgs {
        resource: vb_res.out_resource,
        subresource: 0,
        _pad: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::MapResource, &mut map_vb) },
        STATUS_SUCCESS
    );
    assert_ne!(map_vb.out_cpu_ptr, 0);
    unsafe {
        core::ptr::copy_nonoverlapping(
            quad_verts.as_ptr() as *const u8,
            map_vb.out_cpu_ptr as *mut u8,
            core::mem::size_of_val(&quad_verts),
        );
    }

    let mut readback_res = default_buf;
    readback_res.heap_type = D3D12_HEAP_TYPE_READBACK;
    readback_res.resource_flags = 0;
    readback_res.width = 1024; // ample room for 256-byte aligned pitch if needed (4*4*4 = 64 or pitch=256)
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut readback_res) },
        STATUS_SUCCESS
    );

    let mut src_tex = default_buf;
    src_tex.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    src_tex.resource_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    src_tex.width = 4;
    src_tex.height = 4;
    src_tex.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut src_tex) },
        STATUS_SUCCESS
    );

    let mut rt_tex = src_tex;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut rt_tex) },
        STATUS_SUCCESS
    );

    // 3. Descriptor heaps + SRV/RTV views
    let mut srv_heap = UnixCreateDescriptorHeapArgs {
        device,
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
        out_heap: 0,
        out_cpu_start: 0,
        out_gpu_start: 0,
        out_stride: 0,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateDescriptorHeap, &mut srv_heap) },
        STATUS_SUCCESS
    );
    assert_ne!(srv_heap.out_gpu_start, 0);

    let mut rtv_heap = srv_heap;
    rtv_heap.heap_type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtv_heap.flags = 0;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateDescriptorHeap, &mut rtv_heap) },
        STATUS_SUCCESS
    );
    assert_eq!(rtv_heap.out_gpu_start, 0);

    let mut create_srv = UnixCreateViewArgs {
        device,
        kind: VIEW_KIND_SRV,
        format: 28,
        resource: src_tex.out_resource,
        dest_cpu_ptr: srv_heap.out_cpu_start,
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
        unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut create_srv) },
        STATUS_SUCCESS
    );

    let mut create_rtv = create_srv;
    create_rtv.kind = VIEW_KIND_RTV;
    create_rtv.resource = rt_tex.out_resource;
    create_rtv.dest_cpu_ptr = rtv_heap.out_cpu_start;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut create_rtv) },
        STATUS_SUCCESS
    );

    // 4. Root signatures (Compute UAV u0; Graphics SRV table t0)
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
    let mut cs_rs_args = UnixCreateRootSignatureArgs {
        device,
        blob_ptr: cs_rs_blob.as_ptr(),
        blob_len: cs_rs_blob.len() as u32,
        node_mask: 0,
        out_rs: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateRootSignature, &mut cs_rs_args) },
        STATUS_SUCCESS
    );

    let gfx_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::DescriptorTable {
            ranges: vec![RootDescriptorRange {
                range_type: RootDescriptorType::Srv,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                offset_in_descriptors_from_table_start: 0,
                flags: 0,
            }],
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let mut gfx_rs_args = UnixCreateRootSignatureArgs {
        device,
        blob_ptr: gfx_rs_blob.as_ptr(),
        blob_len: gfx_rs_blob.len() as u32,
        node_mask: 0,
        out_rs: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateRootSignature, &mut gfx_rs_args) },
        STATUS_SUCCESS
    );

    // 5. Compute & Graphics PSOs using MT4M blobs
    let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void fill_rgba(
    device uint *out_pixels [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 4 || gid.y >= 4) return;
    uint r = 0x10u + gid.x * 0x20u;
    uint g = 0x20u + gid.y * 0x20u;
    uint b = 0x40u;
    uint a = 0xFFu;
    out_pixels[gid.y * 4 + gid.x] = r | (g << 8) | (b << 16) | (a << 24);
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
fragment float4 fs_copy_tint(VsOut in [[stage_in]], texture2d<float> src_tex [[texture(0)]]) {
    uint2 coord = clamp(uint2(in.uv * 4.0), uint2(0), uint2(3));
    float4 c = src_tex.read(coord);
    return float4(c.r, c.g, min(1.0, c.b + 64.0 / 255.0), c.a);
}
"#;
    let cs_blob = encode_mt4m("fill_rgba", msl);
    let vs_blob = encode_mt4m("vs_quad", msl);
    let ps_blob = encode_mt4m("fs_copy_tint", msl);

    let mut cs_pso_args = UnixCreateComputePipelineStateArgs {
        device,
        root_signature: cs_rs_args.out_rs,
        cs_ptr: cs_blob.as_ptr(),
        cs_len: cs_blob.len() as u32,
        node_mask: 0,
        out_pso: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateComputePipelineState, &mut cs_pso_args) },
        STATUS_SUCCESS
    );

    let input_elems = [
        InputElementWire {
            semantic_name: [0; 64],
            semantic_index: 0,
            format: 16, // DXGI_FORMAT_R32G32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        InputElementWire {
            semantic_name: [0; 64],
            semantic_index: 0,
            format: 16, // DXGI_FORMAT_R32G32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let mut gfx_pso_args = UnixCreateGraphicsPipelineStateArgs {
        device,
        root_signature: gfx_rs_args.out_rs,
        vs_ptr: vs_blob.as_ptr(),
        vs_len: vs_blob.len() as u32,
        _pad_vs: 0,
        ps_ptr: ps_blob.as_ptr(),
        ps_len: ps_blob.len() as u32,
        _pad_ps: 0,
        input_elements_ptr: input_elems.as_ptr(),
        num_input_elements: input_elems.len() as u32,
        primitive_topology_type: 3, // TRIANGLE
        num_render_targets: 1,
        dsv_format: 0,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        sample_count: 1,
        sample_quality: 0,
        sample_mask: u32::MAX,
        cull_mode: 1, // NONE
        fill_mode: 3, // SOLID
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
        unsafe { call_op(&engine, Mt4UnixOp::CreateGraphicsPipelineState, &mut gfx_pso_args) },
        STATUS_SUCCESS
    );

    // 6. Record POD wire stream: Compute -> Barrier -> CopyBufferToTexture -> Barrier -> Render -> Barrier -> CopyTextureToBuffer
    let mut pod = Vec::new();
    push_cmd(&mut pod, CmdOp::SetComputeRootSignature, &CmdSetHandle { handle: cs_rs_args.out_rs });
    push_cmd(&mut pod, CmdOp::SetPipelineState, &CmdSetHandle { handle: cs_pso_args.out_pso });
    push_cmd(
        &mut pod,
        CmdOp::SetComputeRootCbvSrvUav,
        &CmdSetRootCbvSrvUav {
            root_param: 0,
            kind: 2,
            gpu_va: default_buf.out_gpu_va,
        },
    );
    push_cmd(&mut pod, CmdOp::Dispatch, &CmdDispatch { x: 4, y: 4, z: 1, _pad: 0 });
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: default_buf.out_resource,
            resource_after: 0,
            subresource: 0,
            state_before: 0x8,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: src_tex.out_resource,
            src: default_buf.out_resource,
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
            resource: src_tex.out_resource,
            resource_after: 0,
            subresource: 0,
            state_before: 0x400,
            state_after: 0x80,
            _pad: 0,
        }],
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
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_heap.out_cpu_start,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(&mut pod, CmdOp::SetGraphicsRootSignature, &CmdSetHandle { handle: gfx_rs_args.out_rs });
    push_cmd(&mut pod, CmdOp::SetPipelineState, &CmdSetHandle { handle: gfx_pso_args.out_pso });
    push_cmd(
        &mut pod,
        CmdOp::SetDescriptorHeaps,
        &CmdSetDescriptorHeaps {
            count: 1,
            _pad: 0,
            handles: [srv_heap.out_heap, 0],
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetGraphicsRootDescriptorTable,
        &CmdSetRootDescriptorTable {
            root_param: 0,
            _pad: 0,
            base_gpu_ptr: srv_heap.out_gpu_start,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::IaSetPrimitiveTopology,
        &CmdIaSetPrimitiveTopology {
            topology: 4, // TRIANGLESTRIP=5, TRIANGLELIST=4
            _pad: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::IaSetVertexBuffers,
        &CmdIaSetVertexBuffers {
            start_slot: 0,
            num_views: 1,
        },
        &[VertexBufferViewWire {
            gpu_va: vb_res.out_gpu_va,
            size_bytes: core::mem::size_of_val(&quad_verts) as u32,
            stride_bytes: 16,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 6,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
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
            dst: readback_res.out_resource,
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
        unsafe { call_op(&engine, Mt4UnixOp::CloseCommandList, &mut close_args) },
        STATUS_SUCCESS
    );

    let mut exec_args = UnixExecuteCommandListsArgs {
        queue,
        lists_ptr: &list,
        count: 1,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::ExecuteCommandLists, &mut exec_args) },
        STATUS_SUCCESS
    );

    let mut sig_args = UnixQueueSignalWaitArgs {
        queue,
        fence,
        value: 1,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::QueueSignal, &mut sig_args) },
        STATUS_SUCCESS
    );

    let mut wait_args = UnixWaitForFenceArgs {
        fence,
        value: 1,
        timeout_ms: 5_000,
        out_timed_out: 1,
        _pad: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::WaitForFence, &mut wait_args) },
        STATUS_SUCCESS
    );
    assert_eq!(wait_args.out_timed_out, 0);

    let mut val_args = UnixFenceGetCompletedValueArgs {
        fence,
        out_value: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::FenceGetCompletedValue, &mut val_args) },
        STATUS_SUCCESS
    );
    assert_eq!(val_args.out_value, 1);

    let mut map_rb = UnixMapResourceArgs {
        resource: readback_res.out_resource,
        subresource: 0,
        _pad: 0,
        out_cpu_ptr: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::MapResource, &mut map_rb) },
        STATUS_SUCCESS
    );
    let pixels = unsafe { core::slice::from_raw_parts(map_rb.out_cpu_ptr as *const u8, 64) };
    for y in 0..4u32 {
        for x in 0..4u32 {
            let idx = ((y * 4 + x) * 4) as usize;
            let r = pixels[idx];
            let g = pixels[idx + 1];
            let b = pixels[idx + 2];
            let a = pixels[idx + 3];
            let exp_r = (0x10 + x * 0x20) as u8;
            let exp_g = (0x20 + y * 0x20) as u8;
            let exp_b = (0x40 + 64) as u8;
            assert!(
                r.abs_diff(exp_r) <= 1
                    && g.abs_diff(exp_g) <= 1
                    && b.abs_diff(exp_b) <= 1
                    && a == 255,
                "pixel ({x},{y}) mismatch: got [{r},{g},{b},{a}], expected [{exp_r},{exp_g},{exp_b},255]"
            );
        }
    }

    // Reset allocator cleanly after GPU completed
    let mut reset_alloc = UnixResetCommandAllocatorArgs { alloc };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::ResetCommandAllocator, &mut reset_alloc) },
        STATUS_SUCCESS
    );

    // Destroy objects cleanly
    for (h, kind) in [
        (readback_res.out_resource, Mt4ObjectKind::Resource),
        (vb_res.out_resource, Mt4ObjectKind::Resource),
        (default_buf.out_resource, Mt4ObjectKind::Resource),
        (src_tex.out_resource, Mt4ObjectKind::Resource),
        (rt_tex.out_resource, Mt4ObjectKind::Resource),
        (srv_heap.out_heap, Mt4ObjectKind::DescriptorHeap),
        (rtv_heap.out_heap, Mt4ObjectKind::DescriptorHeap),
        (cs_pso_args.out_pso, Mt4ObjectKind::PipelineState),
        (gfx_pso_args.out_pso, Mt4ObjectKind::PipelineState),
        (cs_rs_args.out_rs, Mt4ObjectKind::RootSignature),
        (gfx_rs_args.out_rs, Mt4ObjectKind::RootSignature),
        (list, Mt4ObjectKind::CommandList),
        (alloc, Mt4ObjectKind::CommandAllocator),
        (fence, Mt4ObjectKind::Fence),
        (queue, Mt4ObjectKind::CommandQueue),
        (device, Mt4ObjectKind::Device),
    ] {
        let mut d = UnixDestroyObjectArgs {
            handle: h,
            kind: kind as u32,
            _pad: 0,
        };
        assert_eq!(
            unsafe { call_op(&engine, Mt4UnixOp::DestroyObject, &mut d) },
            STATUS_SUCCESS
        );
    }
}

#[test]
fn reset_and_close_while_in_flight_does_not_corrupt_gpu_output() {
    let _env_guard = ENV_LOCK.read().unwrap();
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc_a = engine.create_command_allocator(dev, 0).unwrap();
    let alloc_b = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine
        .create_command_list(dev, 0, alloc_a, Handle::null())
        .unwrap();
    let gate_fence = engine.create_fence(dev, 0, 0).unwrap();
    let done_fence = engine.create_fence(dev, 0, 0).unwrap();

    let count = 256u64;
    let byte_len = count * 4;
    let make_buf = |heap_type: u32, flags: u32| {
        let args = UnixCreateCommittedResourceArgs {
            device: dev.raw(),
            heap_type,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: flags,
            alignment: 0,
            width: byte_len,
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
        engine.create_committed_resource(&args).unwrap()
    };

    let (buf_a, va_a, _) = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let (buf_b, va_b, _) = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let (rb_a, _, cpu_a) = make_buf(D3D12_HEAP_TYPE_READBACK, 0);
    let (rb_b, _, cpu_b) = make_buf(D3D12_HEAP_TYPE_READBACK, 0);

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![
            RootParameter::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 1,
                visibility: 0,
            },
            RootParameter::Descriptor {
                kind: RootDescriptorType::Uav,
                shader_register: 0,
                register_space: 0,
                flags: 0,
                visibility: 0,
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();

    let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct FillVal { uint val; };
kernel void fill_const(
    constant FillVal &c [[buffer(0)]],
    device uint *out_buf [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    out_buf[id] = c.val;
}
"#;
    let cs_blob = encode_mt4m("fill_const", msl);
    let pso = engine
        .create_compute_pipeline_state(
            dev,
            rs,
            &cs_blob,
            &UnixCreateComputePipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
                cs_ptr: cs_blob.as_ptr(),
                cs_len: cs_blob.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();

    let record_fill = |val: u32, dst_h: u64, dst_va: u64, rb_h: u64| -> Vec<u8> {
        let mut pod = Vec::new();
        push_cmd(&mut pod, CmdOp::SetComputeRootSignature, &CmdSetHandle { handle: rs.raw() });
        push_cmd(&mut pod, CmdOp::SetPipelineState, &CmdSetHandle { handle: pso.raw() });
        push_cmd_tail(
            &mut pod,
            CmdOp::SetComputeRoot32BitConstants,
            &CmdSetRoot32BitConstants {
                root_param: 0,
                num_32bit: 1,
                dest_offset: 0,
                _pad: 0,
            },
            &[val],
        );
        push_cmd(
            &mut pod,
            CmdOp::SetComputeRootCbvSrvUav,
            &CmdSetRootCbvSrvUav {
                root_param: 1,
                kind: 2,
                gpu_va: dst_va,
            },
        );
        push_cmd(
            &mut pod,
            CmdOp::Dispatch,
            &CmdDispatch {
                x: count as u32,
                y: 1,
                z: 1,
                _pad: 0,
            },
        );
        push_cmd_tail(
            &mut pod,
            CmdOp::ResourceBarrier,
            &CmdResourceBarrier { count: 1, _pad: 0 },
            &[LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: dst_h,
                resource_after: 0,
                subresource: 0,
                state_before: 0x8,
                state_after: 0x800,
                _pad: 0,
            }],
        );
        push_cmd(
            &mut pod,
            CmdOp::CopyBufferRegion,
            &CmdCopyBufferRegion {
                dst: rb_h,
                dst_off: 0,
                src: dst_h,
                src_off: 0,
                num_bytes: byte_len,
            },
        );
        pod
    };

    // Gate the queue on gate_fence == 1 so list A is guaranteed in-flight while we Reset + Close with B!
    engine.queue_wait(queue, gate_fence, 1).unwrap();

    let pod_a = record_fill(0xAAAA_1111, buf_a.raw(), va_a, rb_a.raw());
    engine.close_command_list(list, &[&pod_a]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();

    // Immediately Reset + Close + Execute with B while A has NOT yet executed on GPU!
    engine
        .reset_command_list(list, alloc_b, Handle::null())
        .unwrap();
    assert_eq!(
        engine.tables().lists.get(list).unwrap().pool_len(),
        1,
        "in-flight command buffer A must be retained in pool"
    );

    let pod_b = record_fill(0xBBBB_2222, buf_b.raw(), va_b, rb_b.raw());
    engine.close_command_list(list, &[&pod_b]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, done_fence, 1).unwrap();

    // Now unblock A -> B on the GPU!
    engine.fence_signal_cpu(gate_fence, 1).unwrap();
    assert!(engine.wait_for_fence(done_fence, 1, 5_000).unwrap());

    let slice_a = unsafe { core::slice::from_raw_parts(cpu_a as *const u32, count as usize) };
    let slice_b = unsafe { core::slice::from_raw_parts(cpu_b as *const u32, count as usize) };
    assert!(slice_a.iter().all(|&v| v == 0xAAAA_1111));
    assert!(slice_b.iter().all(|&v| v == 0xBBBB_2222));
}

#[test]
fn swapchain_offscreen_backbuffers_and_bounds_checks() {
    let _env_guard = ENV_LOCK.read().unwrap();
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();

    // Reject buffer_count == 0 or > 4
    assert!(matches!(
        engine.create_swap_chain_for_hwnd(queue, 0, 64, 64, 28, 0),
        Err(e) if e.to_status() == E_INVALIDARG
    ));
    assert!(matches!(
        engine.create_swap_chain_for_hwnd(queue, 0, 64, 64, 28, 5),
        Err(e) if e.to_status() == E_INVALIDARG
    ));

    let (sc, bufs) = engine
        .create_swap_chain_for_hwnd(queue, 0, 8, 8, 28, 3)
        .unwrap();
    assert_ne!(bufs[0], 0);
    assert_ne!(bufs[1], 0);
    assert_ne!(bufs[2], 0);
    assert_eq!(bufs[3], 0);

    assert_eq!(engine.swap_chain_get_current_back_buffer_index(sc).unwrap(), 0);
    engine.swap_chain_present(sc, 1, 0).unwrap();
    assert_eq!(engine.swap_chain_get_current_back_buffer_index(sc).unwrap(), 1);
    engine.swap_chain_present(sc, 1, 0).unwrap();
    assert_eq!(engine.swap_chain_get_current_back_buffer_index(sc).unwrap(), 2);
    engine.swap_chain_present(sc, 1, 0).unwrap();
    assert_eq!(engine.swap_chain_get_current_back_buffer_index(sc).unwrap(), 0);

    // Clear backbuffer 0 via D3D12 command list and read back to prove offscreen backbuffers work on GPU.
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine.create_command_list(dev, 0, alloc, Handle::null()).unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();
    let (_, rtv_cpu, _, _) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0)
        .unwrap();
    engine
        .create_view(&UnixCreateViewArgs {
            device: dev.raw(),
            kind: VIEW_KIND_RTV,
            format: 28,
            resource: bufs[0],
            dest_cpu_ptr: rtv_cpu,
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
        })
        .unwrap();

    let (rb, _, rb_cpu) = engine
        .create_committed_resource(&UnixCreateCommittedResourceArgs {
            device: dev.raw(),
            heap_type: D3D12_HEAP_TYPE_READBACK,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: 0,
            alignment: 0,
            width: 8 * 8 * 4,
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
        })
        .unwrap();

    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_cpu,
            color: [0.25, 0.5, 0.75, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: bufs[0],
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
            dst: rb.raw(),
            src: bufs[0],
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
            dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: 32,
            footprint_format: 28,
            footprint_width: 8,
            footprint_height: 8,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );
    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let px = unsafe { core::slice::from_raw_parts(rb_cpu as *const u8, 4) };
    assert!(px[0].abs_diff(64) <= 1);
    assert!(px[1].abs_diff(128) <= 1);
    assert!(px[2].abs_diff(191) <= 1);
    assert_eq!(px[3], 255);

    // ResizeBuffers rejects 0 or > 4, succeeds on 2
    assert!(matches!(
        engine.swap_chain_resize_buffers(sc, 0, 16, 16, 28),
        Err(e) if e.to_status() == E_INVALIDARG
    ));
    assert!(matches!(
        engine.swap_chain_resize_buffers(sc, 5, 16, 16, 28),
        Err(e) if e.to_status() == E_INVALIDARG
    ));
    let resized = engine.swap_chain_resize_buffers(sc, 2, 16, 16, 28).unwrap();
    assert_ne!(resized[0], 0);
    assert_ne!(resized[1], 0);
    assert_eq!(resized[2], 0);
    assert_eq!(engine.swap_chain_get_current_back_buffer_index(sc).unwrap(), 0);
}

#[test]
fn root_signature_parser_and_handle_generation_safety() {
    let layout = RootSignatureLayout {
        params: vec![
            RootParameter::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: 0,
            },
            RootParameter::Descriptor {
                kind: RootDescriptorType::Cbv,
                shader_register: 1,
                register_space: 0,
                flags: 0,
                visibility: 1,
            },
            RootParameter::DescriptorTable {
                ranges: vec![RootDescriptorRange {
                    range_type: RootDescriptorType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 0,
                    offset_in_descriptors_from_table_start: 0,
                    flags: 0,
                }],
                visibility: 5,
            },
        ],
        static_samplers: vec![StaticSamplerDesc {
            filter: 0x15,
            addr_u: 1,
            addr_v: 1,
            addr_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            min_lod: 0.0,
            max_lod: 1000.0,
            shader_register: 0,
            register_space: 0,
            shader_visibility: 5,
        }],
        flags: 1,
    };
    let bytes = serialize_v1_rts0(&layout);
    let parsed = parse_serialized_root_signature(&bytes).unwrap();
    assert_eq!(parsed, layout);

    // HandleTable generation invalidates stale handles across slot reuse
    let table = mt4_core::handle_table::HandleTable::<ResourceTag, u32>::new();
    let h1 = table.insert(10);
    assert_eq!(table.get(h1), Some(10));
    assert_eq!(table.remove(h1), Some(10));
    let h2 = table.insert(20);
    assert_eq!(h1.slot_index(), h2.slot_index());
    assert_ne!(h1.generation(), h2.generation());
    assert_eq!(table.get(h1), None);
    assert_eq!(table.get(h2), Some(20));
}

#[test]
fn phase2_integrated_end_to_end_cache_tbdr_bindless_multiqueue_residency() {
    let _env_guard = ENV_LOCK.write().unwrap();

    struct EnvReset(std::path::PathBuf);
    impl Drop for EnvReset {
        fn drop(&mut self) {
            std::env::remove_var("MT4_PSO_CACHE_DIR");
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let cache_dir = std::env::temp_dir().join(format!("mt4_phase2_int_{nonce}"));
    std::env::set_var("MT4_PSO_CACHE_DIR", &cache_dir);
    let _cleanup = EnvReset(cache_dir.clone());

    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let dev_state = engine.get_device(dev).unwrap();
    assert_eq!(dev_state.pso_cache.loaded_archive_count(), 0);

    // Two distinct CommandQueues on the same DeviceState
    let queue_a = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let queue_b = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let gate_fence = engine.create_fence(dev, 0, 0).unwrap();
    let fence_a = engine.create_fence(dev, 0, 0).unwrap();
    let fence_b = engine.create_fence(dev, 0, 0).unwrap();

    let make_buf = |heap_type: u32, flags: u32, width: u64| {
        engine
            .create_committed_resource(&UnixCreateCommittedResourceArgs {
                device: dev.raw(),
                heap_type,
                heap_flags: 0,
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                resource_flags: flags,
                alignment: 0,
                width,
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
            })
            .unwrap()
    };

    let make_tex = |flags: u32, w: u64, h: u32| {
        engine
            .create_committed_resource(&UnixCreateCommittedResourceArgs {
                device: dev.raw(),
                heap_type: D3D12_HEAP_TYPE_DEFAULT,
                heap_flags: 0,
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                resource_flags: flags,
                alignment: 0,
                width: w,
                height: h,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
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
            })
            .unwrap()
    };

    // 1. CopyDescriptorsSimple into shader-visible bindless heap + lookup_rtv_resource check
    let (_, cpu_srv_start, _, stride) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0)
        .unwrap();
    let (_, gpu_srv_cpu_start, gpu_srv_gpu_start, _) = engine
        .create_descriptor_heap(
            dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        )
        .unwrap();
    let (_, rtv_cpu_start, _, rtv_stride) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 8, 0)
        .unwrap();

    let (src_upload, src_upload_va, src_upload_cpu) = make_buf(D3D12_HEAP_TYPE_UPLOAD, 0, 256);
    unsafe {
        let p = src_upload_cpu as *mut [u8; 4];
        for i in 0..16 {
            *p.add(i) = [40, 80, 120, 255];
        }
    }
    let (src_tex, _, _) = make_tex(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 4, 4);
    let (rt_transient, _, _) = make_tex(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 4, 4);
    let (rt_final, _, _) = make_tex(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 4, 4);
    let (rb_final, _, rb_final_cpu) = make_buf(D3D12_HEAP_TYPE_READBACK, 0, 256);

    let base_view_args = UnixCreateViewArgs {
        device: dev.raw(),
        kind: VIEW_KIND_SRV,
        format: 28,
        resource: src_tex.raw(),
        dest_cpu_ptr: cpu_srv_start,
        counter_resource: 0,
        counter_offset: 0,
        buffer_first_elem: 0,
        buffer_num_elems: 0,
        buffer_stride: 0,
        buffer_flags: 0,
        cbv_size_bytes: 0,
        view_dimension: 4, // TEXTURE2D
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
    // cpu_srv[0] = SRV(src_tex), cpu_srv[1] = CBV(src_upload)
    engine.create_view(&base_view_args).unwrap();
    let mut cbv_args = base_view_args;
    cbv_args.kind = VIEW_KIND_CBV;
    cbv_args.resource = src_upload.raw();
    cbv_args.dest_cpu_ptr = cpu_srv_start + stride as u64;
    cbv_args.buffer_first_elem = 0;
    cbv_args.cbv_size_bytes = 256;
    engine.create_view(&cbv_args).unwrap();

    // Copy CPU [0..2] -> shader-visible GPU [3..5] via UnixOp::CopyDescriptorsSimple
    engine
        .copy_descriptors_simple(&UnixCopyDescriptorsSimpleArgs {
            device: dev.raw(),
            num: 2,
            _pad: 0,
            dst_cpu: gpu_srv_cpu_start + 3 * stride as u64,
            src_cpu: cpu_srv_start,
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            _pad2: 0,
        })
        .unwrap();

    // Verify 24-byte IRDescriptorTableEntry records in shader-visible GPU heap memory
    assert_eq!(stride, 24);
    let (gpu_heap_state, _) = dev_state.resolve_cpu_heap(gpu_srv_cpu_start).unwrap();
    assert!(gpu_heap_state.is_shader_visible());
    assert_ne!(gpu_heap_state.read_raw_record(3).unwrap().texture_view_id, 0);
    assert_eq!(
        gpu_heap_state.read_raw_record(4).unwrap().gpu_va,
        src_upload_va
    );
    assert_eq!(gpu_heap_state.read_raw_record(4).unwrap().metadata, 256);

    // Create RTVs: rtv_transient (slot 0), rtv_transient_alias (slot 1), rtv_final (slot 2)
    let rtv_transient = rtv_cpu_start;
    let rtv_transient_alias = rtv_cpu_start + rtv_stride as u64;
    let rtv_final = rtv_cpu_start + 2 * rtv_stride as u64;
    for (dst, res_h) in [
        (rtv_transient, rt_transient.raw()),
        (rtv_transient_alias, rt_transient.raw()),
        (rtv_final, rt_final.raw()),
    ] {
        let mut rtv_a = base_view_args;
        rtv_a.kind = VIEW_KIND_RTV;
        rtv_a.resource = res_h;
        rtv_a.dest_cpu_ptr = dst;
        engine.create_view(&rtv_a).unwrap();
    }

    // Verify ResourceLayoutLookup::lookup_rtv_resource returns exact Handle<ResourceTag>
    assert_eq!(
        dev_state.lookup_rtv_resource(rtv_transient),
        Some((rt_transient.raw(), 0))
    );
    assert_eq!(
        dev_state.lookup_rtv_resource(rtv_transient_alias),
        Some((rt_transient.raw(), 0))
    );
    assert_eq!(
        dev_state.lookup_rtv_resource(rtv_final),
        Some((rt_final.raw(), 0))
    );

    // 2. Root signatures & PSOs (3-param DirectMsl compute using [[buffer(2)]] + DescriptorTable gfx)
    let cs_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![
            RootParameter::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 2,
                visibility: 0,
            },
            RootParameter::Descriptor {
                kind: RootDescriptorType::Uav,
                shader_register: 0,
                register_space: 0,
                flags: 0,
                visibility: 0,
            },
            RootParameter::Descriptor {
                kind: RootDescriptorType::Srv,
                shader_register: 0,
                register_space: 0,
                flags: 0,
                visibility: 0,
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let cs_rs = engine.create_root_signature(dev, &cs_rs_blob).unwrap();

    // Graphics root signature uses APPEND offset (u32::MAX) to exercise slot_plan ranges
    let gfx_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![
            RootParameter::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: 0,
            },
            RootParameter::DescriptorTable {
                ranges: vec![RootDescriptorRange {
                    range_type: RootDescriptorType::Srv,
                    num_descriptors: 1,
                    base_shader_register: 0,
                    register_space: 0,
                    offset_in_descriptors_from_table_start: u32::MAX,
                    flags: 0,
                }],
                visibility: 0,
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let gfx_rs = engine.create_root_signature(dev, &gfx_rs_blob).unwrap();

    let msl = r#"
#include <metal_stdlib>
using namespace metal;

struct Params { uint seed; uint offset; };
kernel void mix_uav(
    constant Params &p [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    device const uint *src [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    dst[id] = p.seed + p.offset + id + src[0];
}

struct VsOut { float4 pos [[position]]; float2 uv; };
vertex VsOut vs_full(uint vid [[vertex_id]]) {
    VsOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(0.5, 0.5);
    return o;
}

struct Tint { float4 rgba; };
fragment float4 fs_tint(constant Tint &t [[buffer(0)]], texture2d<float> tex [[texture(0)]]) {
    float4 c = tex.read(uint2(0, 0));
    return float4(c.rgb * t.rgba.rgb, 1.0);
}
"#;
    let cs_blob = encode_mt4m("mix_uav", msl);
    let vs_blob = encode_mt4m("vs_full", msl);
    let ps_blob = encode_mt4m("fs_tint", msl);

    let cs_pso = engine
        .create_compute_pipeline_state(
            dev,
            cs_rs,
            &cs_blob,
            &UnixCreateComputePipelineStateArgs {
                device: dev.raw(),
                root_signature: cs_rs.raw(),
                cs_ptr: cs_blob.as_ptr(),
                cs_len: cs_blob.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();

    let gfx_pso = engine
        .create_graphics_pipeline_state(
            dev,
            gfx_rs,
            &vs_blob,
            Some(&ps_blob),
            &[],
            &UnixCreateGraphicsPipelineStateArgs {
                device: dev.raw(),
                root_signature: gfx_rs.raw(),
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
            },
        )
        .unwrap();

    // 3. Verify TBDR clear folding + StoreAction::DontCare via lookup_rtv_resource on GPU
    let tbdr_alloc = engine.create_command_allocator(dev, 0).unwrap();
    let tbdr_list = engine
        .create_command_list(dev, 0, tbdr_alloc, Handle::null())
        .unwrap();

    let mut tbdr_pod = Vec::new();
    // Copy src_upload -> src_tex
    push_cmd(
        &mut tbdr_pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: src_tex.raw(),
            src: src_upload.raw(),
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
        &mut tbdr_pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: src_tex.raw(),
            resource_after: 0,
            subresource: 0,
            state_before: 0x400,
            state_after: 0x80,
            _pad: 0,
        }],
    );

    // Render Pass 0: ClearRenderTargetView(rtv_transient) BEFORE OmSetRenderTargets + Draw
    // -> should fold LoadAction::Clear AND infer StoreAction::DontCare (because Pass 2 overwrites rt_transient via rtv_transient_alias)!
    push_cmd(
        &mut tbdr_pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_transient,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_transient, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle { handle: gfx_rs.raw() },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: gfx_pso.raw() },
    );
    let tint_half = [
        0.5f32.to_bits(),
        0.5f32.to_bits(),
        0.5f32.to_bits(),
        1.0f32.to_bits(),
    ];
    push_cmd_tail(
        &mut tbdr_pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &tint_half,
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::SetGraphicsRootDescriptorTable,
        &CmdSetRootDescriptorTable {
            root_param: 1,
            _pad: 0,
            base_gpu_ptr: gpu_srv_gpu_start + 3 * stride as u64,
        },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Render Pass 1: Draw into rt_final using bindless-copied SRV in gpu_srv[3]
    push_cmd(
        &mut tbdr_pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_final,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_final, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    let tint_full = [
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    push_cmd_tail(
        &mut tbdr_pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &tint_full,
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Render Pass 2: Overwrite rt_transient via aliased RTV (makes Pass 0 StoreAction::DontCare!)
    push_cmd(
        &mut tbdr_pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_transient_alias,
            color: [1.0, 1.0, 1.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_transient_alias, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Readback rt_final
    push_cmd_tail(
        &mut tbdr_pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: rt_final.raw(),
            resource_after: 0,
            subresource: 0,
            state_before: 0x4,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut tbdr_pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb_final.raw(),
            src: rt_final.raw(),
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

    // Verify IR compiler directly with DeviceState ResourceLayoutLookup
    let compiled = compile_command_stream(&[&tbdr_pod], dev_state.as_ref()).unwrap();
    let render_passes: Vec<_> = compiled
        .iter()
        .filter_map(|p| match p {
            CompiledPass::Render(rp) => Some(rp),
            _ => None,
        })
        .collect();
    assert_eq!(render_passes.len(), 3, "clears must fold into the 3 draw passes");
    assert_eq!(render_passes[0].color_attachments[0].load_action, LoadAction::Clear);
    assert_eq!(
        render_passes[0].color_attachments[0].store_action,
        StoreAction::DontCare,
        "aliased overwrite in Pass 2 must infer StoreAction::DontCare on Pass 0 via lookup_rtv_resource"
    );
    assert_eq!(render_passes[1].color_attachments[0].load_action, LoadAction::Clear);
    assert_eq!(render_passes[1].color_attachments[0].store_action, StoreAction::Store);
    assert_eq!(render_passes[2].color_attachments[0].load_action, LoadAction::Clear);
    assert_eq!(render_passes[2].color_attachments[0].store_action, StoreAction::Store);

    engine.close_command_list(tbdr_list, &[&tbdr_pod]).unwrap();
    engine.execute_command_lists(queue_a, &[tbdr_list]).unwrap();
    engine.queue_signal(queue_a, fence_a, 1).unwrap();
    assert!(engine.wait_for_fence(fence_a, 1, 5_000).unwrap());

    let final_px = unsafe { core::slice::from_raw_parts(rb_final_cpu as *const u8, 4) };
    assert_eq!(final_px, &[40, 80, 120, 255]);

    // 4. Multi-threaded Close() across 4 threads + multi-queue ExecuteCommandLists + Residency deferral
    const WORKERS: usize = 4;
    let (in_u32, in_u32_va, in_u32_cpu) = make_buf(D3D12_HEAP_TYPE_UPLOAD, 0, 64);
    unsafe { *(in_u32_cpu as *mut u32) = 100 };

    let mut worker_allocs = Vec::with_capacity(WORKERS);
    let mut worker_lists = Vec::with_capacity(WORKERS);
    let mut worker_uavs = Vec::with_capacity(WORKERS);
    let mut worker_rbs = Vec::with_capacity(WORKERS);
    for _ in 0..WORKERS {
        let a = engine.create_command_allocator(dev, 0).unwrap();
        let l = engine.create_command_list(dev, 0, a, Handle::null()).unwrap();
        let (u, u_va, _) = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            64,
        );
        let (rb, _, rb_cpu) = make_buf(D3D12_HEAP_TYPE_READBACK, 0, 64);
        worker_allocs.push(a);
        worker_lists.push(l);
        worker_uavs.push((u, u_va));
        worker_rbs.push((rb, rb_cpu));
    }

    let barrier = Arc::new(Barrier::new(WORKERS));
    std::thread::scope(|s| {
        for wid in 0..WORKERS {
            let b = barrier.clone();
            let eng = &engine;
            let list = worker_lists[wid];
            let (uav_h, uav_va) = worker_uavs[wid];
            let (rb_h, _) = worker_rbs[wid];
            let cs_rs_raw = cs_rs.raw();
            let cs_pso_raw = cs_pso.raw();
            let in_va = in_u32_va;
            s.spawn(move || {
                let mut pod = Vec::new();
                push_cmd(
                    &mut pod,
                    CmdOp::SetComputeRootSignature,
                    &CmdSetHandle { handle: cs_rs_raw },
                );
                push_cmd(
                    &mut pod,
                    CmdOp::SetPipelineState,
                    &CmdSetHandle { handle: cs_pso_raw },
                );
                push_cmd_tail(
                    &mut pod,
                    CmdOp::SetComputeRoot32BitConstants,
                    &CmdSetRoot32BitConstants {
                        root_param: 0,
                        num_32bit: 2,
                        dest_offset: 0,
                        _pad: 0,
                    },
                    &[(wid as u32) * 10, 5],
                );
                push_cmd(
                    &mut pod,
                    CmdOp::SetComputeRootCbvSrvUav,
                    &CmdSetRootCbvSrvUav {
                        root_param: 1,
                        kind: 2,
                        gpu_va: uav_va,
                    },
                );
                push_cmd(
                    &mut pod,
                    CmdOp::SetComputeRootCbvSrvUav,
                    &CmdSetRootCbvSrvUav {
                        root_param: 2,
                        kind: 1,
                        gpu_va: in_va,
                    },
                );
                push_cmd(
                    &mut pod,
                    CmdOp::Dispatch,
                    &CmdDispatch {
                        x: 16,
                        y: 1,
                        z: 1,
                        _pad: 0,
                    },
                );
                push_cmd_tail(
                    &mut pod,
                    CmdOp::ResourceBarrier,
                    &CmdResourceBarrier { count: 1, _pad: 0 },
                    &[LegacyBarrierWire {
                        kind: 0,
                        flags: 0,
                        resource: uav_h.raw(),
                        resource_after: 0,
                        subresource: 0,
                        state_before: 0x8,
                        state_after: 0x800,
                        _pad: 0,
                    }],
                );
                push_cmd(
                    &mut pod,
                    CmdOp::CopyBufferRegion,
                    &CmdCopyBufferRegion {
                        dst: rb_h.raw(),
                        dst_off: 0,
                        src: uav_h.raw(),
                        src_off: 0,
                        num_bytes: 64,
                    },
                );
                b.wait();
                eng.close_command_list(list, &[&pod]).unwrap();
            });
        }
    });

    // Gate queue_b so we can verify multi-queue MTLResidencySet deferred removal
    engine.queue_wait(queue_b, gate_fence, 1).unwrap();
    engine
        .execute_command_lists(queue_a, &worker_lists[0..2])
        .unwrap();
    engine
        .execute_command_lists(queue_b, &worker_lists[2..4])
        .unwrap();
    engine.queue_signal(queue_a, fence_a, 2).unwrap();
    engine.queue_signal(queue_b, fence_b, 1).unwrap();

    // Wait for queue_a while queue_b is still gated on gate_fence
    assert!(engine.wait_for_fence(fence_a, 2, 5_000).unwrap());

    // Destroy a temporary resource while queue_b is still in flight -> must stay resident!
    let (temp_res, _, _) = make_buf(D3D12_HEAP_TYPE_DEFAULT, 0, 1024);
    let temp_raw = dev_state
        .tables
        .resources
        .get(temp_res)
        .unwrap()
        .allocation_raw();
    assert!(dev_state.residency.is_resident(temp_raw));
    engine
        .destroy_object(temp_res.raw(), Mt4ObjectKind::Resource as u32)
        .unwrap();
    dev_state.collect_retired();
    assert!(
        dev_state.residency.is_resident(temp_raw),
        "allocation retired while queue_b in-flight must remain resident"
    );

    // Unblock queue_b -> wait -> collect_retired removes temp_res from MTLResidencySet
    engine.fence_signal_cpu(gate_fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence_b, 1, 5_000).unwrap());
    dev_state.collect_retired();
    assert!(!dev_state.residency.is_resident(temp_raw));

    for (wid, &(_, rb_cpu)) in worker_rbs.iter().enumerate().take(WORKERS) {
        let got = unsafe { core::slice::from_raw_parts(rb_cpu as *const u32, 16) };
        for i in 0..16u32 {
            let expected = (wid as u32) * 10 + 5 + i + 100;
            assert_eq!(got[i as usize], expected);
        }
    }

    // 5. Flush PSO shard to MT4_PSO_CACHE_DIR, reload fresh DeviceState, and execute reloaded PSO
    dev_state.pso_cache.flush_shard().unwrap();
    assert!(cache_dir.join("shard_000000.mt4archive").exists());

    let engine2 = Mt4Engine::new();
    let dev2 = engine2.create_device().unwrap();
    let dev2_state = engine2.get_device(dev2).unwrap();
    assert_eq!(dev2_state.pso_cache.loaded_archive_count(), 1);

    let q2 = engine2.create_command_queue(dev2, 0, 0, 0).unwrap();
    let alloc2 = engine2.create_command_allocator(dev2, 0).unwrap();
    let list2 = engine2
        .create_command_list(dev2, 0, alloc2, Handle::null())
        .unwrap();
    let fence2 = engine2.create_fence(dev2, 0, 0).unwrap();
    let cs_rs2 = engine2.create_root_signature(dev2, &cs_rs_blob).unwrap();
    let cs_pso2 = engine2
        .create_compute_pipeline_state(
            dev2,
            cs_rs2,
            &cs_blob,
            &UnixCreateComputePipelineStateArgs {
                device: dev2.raw(),
                root_signature: cs_rs2.raw(),
                cs_ptr: cs_blob.as_ptr(),
                cs_len: cs_blob.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();
    let (in2, in2_va, in2_cpu) = engine2
        .create_committed_resource(&UnixCreateCommittedResourceArgs {
            device: dev2.raw(),
            heap_type: D3D12_HEAP_TYPE_UPLOAD,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: 0,
            alignment: 0,
            width: 64,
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
        })
        .unwrap();
    unsafe { *(in2_cpu as *mut u32) = 77 };
    let (rb2, _, rb2_cpu) = engine2
        .create_committed_resource(&UnixCreateCommittedResourceArgs {
            device: dev2.raw(),
            heap_type: D3D12_HEAP_TYPE_CUSTOM,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            alignment: 0,
            width: 64,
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
        })
        .unwrap();
    let rb2_va = engine2.tables().resources.get(rb2).unwrap().gpu_va();
    let mut pod2 = Vec::new();
    push_cmd(
        &mut pod2,
        CmdOp::SetComputeRootSignature,
        &CmdSetHandle { handle: cs_rs2.raw() },
    );
    push_cmd(
        &mut pod2,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: cs_pso2.raw() },
    );
    push_cmd_tail(
        &mut pod2,
        CmdOp::SetComputeRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 2,
            dest_offset: 0,
            _pad: 0,
        },
        &[1000u32, 20],
    );
    push_cmd(
        &mut pod2,
        CmdOp::SetComputeRootCbvSrvUav,
        &CmdSetRootCbvSrvUav {
            root_param: 1,
            kind: 2,
            gpu_va: rb2_va,
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::SetComputeRootCbvSrvUav,
        &CmdSetRootCbvSrvUav {
            root_param: 2,
            kind: 1,
            gpu_va: in2_va,
        },
    );
    push_cmd(
        &mut pod2,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 8,
            y: 1,
            z: 1,
            _pad: 0,
        },
    );
    engine2.close_command_list(list2, &[&pod2]).unwrap();
    engine2.execute_command_lists(q2, &[list2]).unwrap();
    engine2.queue_signal(q2, fence2, 1).unwrap();
    assert!(engine2.wait_for_fence(fence2, 1, 5_000).unwrap());

    let got2 = unsafe { core::slice::from_raw_parts(rb2_cpu as *const u32, 8) };
    for i in 0..8u32 {
        assert_eq!(got2[i as usize], 1000 + 20 + i + 77);
    }
    let _ = (in_u32, rb2, in2);
}

#[test]
fn phase2_dxil_via_engine_uses_ir_top_level_arg_buffer_at_buffer2() {
    let _env_guard = ENV_LOCK.write().unwrap();

    struct IrEnvReset(Option<std::path::PathBuf>);
    impl Drop for IrEnvReset {
        fn drop(&mut self) {
            std::env::remove_var("MT4_IRCONVERTER_PATH");
            if let Some(dir) = self.0.take() {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    let mut extracted_dir = None;
    let irconv_path = if let Some(p) = std::env::var_os("MT4_IRCONVERTER_PATH") {
        let pb = std::path::PathBuf::from(p);
        if pb.exists() {
            Some(pb)
        } else {
            None
        }
    } else if let Some(zip_env) = std::env::var_os("MT4_D3DMETAL_ZIP") {
        let zip_path = std::path::PathBuf::from(zip_env);
        if zip_path.exists() {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!("mt4_core_irconv_{nonce}"));
            std::fs::create_dir_all(&dir).unwrap();
            let ok = std::process::Command::new("unzip")
                .arg("-q")
                .arg("-o")
                .arg(&zip_path)
                .arg("D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib")
                .arg("D3DMetal.framework/Versions/A/Resources/libdxilconv.dylib")
                .arg("-d")
                .arg(&dir)
                .status()
                .is_ok_and(|s| s.success());
            let pb = dir.join("D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib");
            extracted_dir = Some(dir);
            if ok && pb.exists() {
                Some(pb)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let Some(irconv_path) = irconv_path else {
        eprintln!("skipping live DXIL engine test: libmetalirconverter.dylib unavailable");
        return;
    };

    std::env::set_var("MT4_IRCONVERTER_PATH", &irconv_path);
    let _reset = IrEnvReset(extracted_dir);

    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let q = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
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
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();

    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    let pso = engine
        .create_compute_pipeline_state(
            dev,
            rs,
            dxil,
            &UnixCreateComputePipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
                cs_ptr: dxil.as_ptr(),
                cs_len: dxil.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();
    assert!(engine.get_device(dev).unwrap().is_ir_pipeline(pso.raw()));

    let (rb, rb_va, rb_cpu) = engine
        .create_committed_resource(&UnixCreateCommittedResourceArgs {
            device: dev.raw(),
            heap_type: D3D12_HEAP_TYPE_CUSTOM,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            alignment: 0,
            width: 64,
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
        })
        .unwrap();

    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::SetComputeRootSignature,
        &CmdSetHandle { handle: rs.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: pso.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetComputeRootCbvSrvUav,
        &CmdSetRootCbvSrvUav {
            root_param: 0,
            kind: 2,
            gpu_va: rb_va,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 4,
            y: 1,
            z: 1,
            _pad: 0,
        },
    );

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(q, &[list]).unwrap();
    engine.queue_signal(q, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let out = unsafe { core::slice::from_raw_parts(rb_cpu as *const u32, 4) };
    for i in 0..4u32 {
        assert_eq!(out[i as usize], 0x1234_5678u32 + i);
    }
    let _ = rb;
}

#[test]
fn query_allocation_info_protects_back_to_back_placed_1280x720_render_targets() {
    use mt4_core::{
        ResourceState, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    use mt4_wire::{
        CmdClearRenderTargetView, CmdCopyTextureRegion, CmdResourceBarrier,
        LegacyBarrierWire, UnixCreateHeapArgs, UnixCreatePlacedResourceArgs,
        UnixGetResourceAllocationInfoArgs,
    };

    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let q = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();
    let dev_state = engine.get_device(dev).unwrap();

    let qargs = UnixGetResourceAllocationInfoArgs {
        device: dev.raw(),
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        resource_flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        alignment: 0,
        width: 1280,
        height: 720,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        _pad: 0,
        out_size_in_bytes: 0,
        out_alignment: 0,
    };
    let (size, align) = ResourceState::query_allocation_info(&dev_state.hal, &qargs);
    let naive = 1280u64 * 720u64 * 4u64;
    assert!(size >= naive && size < u64::MAX, "size={size}, naive={naive}");
    assert!(align >= 65536, "align={align}");
    eprintln!(
        "GetResourceAllocationInfo(1280x720 RGBA8 RT): size={size} (naive={naive}, delta={:+}), align={align}",
        size as i64 - naive as i64
    );

    let heap = engine
        .create_heap(&UnixCreateHeapArgs {
            device: dev.raw(),
            size_in_bytes: size * 2,
            alignment: align,
            heap_type: D3D12_HEAP_TYPE_DEFAULT,
            heap_flags: 0x84, // ALLOW_ONLY_RT_DS_TEXTURES (DENY_BUFFERS | DENY_NON_RT_DS)
            cpu_page_property: 0,
            memory_pool: 0,
            out_heap: 0,
        })
        .unwrap();

    let mk_rt = |off: u64| {
        engine
            .create_placed_resource(&UnixCreatePlacedResourceArgs {
                device: dev.raw(),
                heap: heap.raw(),
                heap_offset: off,
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                resource_flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                alignment: 0,
                width: 1280,
                height: 720,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                initial_state: 0x4, // RENDER_TARGET
                has_clear_value: 0,
                clear_format: 0,
                clear_depth: 0.0,
                clear_color: [0.0; 4],
                clear_stencil: 0,
                _pad: [0; 7],
                out_resource: 0,
                out_gpu_va: 0,
                out_cpu_ptr: 0,
            })
            .unwrap()
            .0
    };
    let rt0 = mk_rt(0);
    let rt1 = mk_rt(size);

    let (rtv_heap, rtv_cpu, _, rtv_inc) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, 0)
        .unwrap();
    let rtv0 = rtv_cpu;
    let rtv1 = rtv_cpu + rtv_inc as u64;
    let mk_rtv = |res: u64, dst: u64| UnixCreateViewArgs {
        device: dev.raw(),
        kind: VIEW_KIND_RTV,
        format: 28,
        resource: res,
        dest_cpu_ptr: dst,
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
    engine.create_view(&mk_rtv(rt0.raw(), rtv0)).unwrap();
    engine.create_view(&mk_rtv(rt1.raw(), rtv1)).unwrap();

    let bpr = 1280u32 * 4u32;
    let (rb, _, rb_cpu) = engine
        .create_committed_resource(&UnixCreateCommittedResourceArgs {
            device: dev.raw(),
            heap_type: D3D12_HEAP_TYPE_READBACK,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: 0,
            alignment: 0,
            width: (bpr as u64) * 720,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            initial_state: 0x400, // COPY_DEST
            has_clear_value: 0,
            clear_format: 0,
            clear_depth: 0.0,
            clear_color: [0.0; 4],
            clear_stencil: 0,
            _pad: [0; 7],
            out_resource: 0,
            out_gpu_va: 0,
            out_cpu_ptr: 0,
        })
        .unwrap();

    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv0,
            color: [0.25, 0.50, 0.75, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv1,
            color: [1.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: rt0.raw(),
            resource_after: 0,
            subresource: u32::MAX,
            state_before: 0x4,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb.raw(),
            src: rt0.raw(),
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 1280,
            height: 720,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: bpr,
            footprint_format: 28,
            footprint_width: 1280,
            footprint_height: 720,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(q, &[list]).unwrap();
    engine.queue_signal(q, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let px = unsafe { core::slice::from_raw_parts(rb_cpu as *const u8, (bpr as usize) * 720) };
    for y in 0..720usize {
        for x in 0..1280usize {
            let off = y * bpr as usize + x * 4;
            let (r, g, b, a) = (px[off], px[off + 1], px[off + 2], px[off + 3]);
            assert!(
                (55..=75).contains(&r)
                    && (118..=138).contains(&g)
                    && (180..=202).contains(&b)
                    && a == 255,
                "placed RT0 corruption at ({x},{y}): RGBA=({r},{g},{b},{a})"
            );
        }
    }
    let _ = rtv_heap;
}
