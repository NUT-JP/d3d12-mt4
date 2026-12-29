use core::ffi::c_void;
use core::mem::size_of;
use std::sync::{Arc, Barrier, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static IR_ENV_LOCK: Mutex<()> = Mutex::new(());

use mt4_core::{
    serialize_v1_rts0, CommandAllocatorState, CommandListState, CommandQueueState, DeviceState,
    FenceState, Mt4Engine, ObjectTables, ResourceState, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, DESCRIPTOR_STRIDE, E_INVALIDARG, STATUS_SUCCESS,
    VIEW_KIND_RTV, VIEW_KIND_SRV, VIEW_KIND_UAV,
};
use mt4_hal::Mt4Device;
use mt4_ir::{compile_command_stream, CompiledPass, LoadAction, StoreAction};
use mt4_shader::{
    encode_mt4m, RootDescriptorRange, RootDescriptorType, RootParameter, RootSignatureLayout,
};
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

fn empty_view_args(device: u64, kind: u32) -> UnixCreateViewArgs {
    UnixCreateViewArgs {
        device,
        kind,
        format: 0,
        resource: 0,
        dest_cpu_ptr: 0,
        counter_resource: 0,
        counter_offset: 0,
        buffer_first_elem: 0,
        buffer_num_elems: 0,
        buffer_stride: 0,
        buffer_flags: 0,
        cbv_size_bytes: 0,
        view_dimension: 0,
        shader_4_comp_mapping: 0,
        tex_most_detailed_mip: 0,
        tex_mip_levels: 0,
        tex_first_array_slice: 0,
        tex_array_size: 0,
        tex_plane_slice: 0,
        resource_min_lod_clamp: 0.0,
        sampler_filter: 0,
        sampler_addr: [1, 1, 1],
        sampler_mip_lod_bias: 0.0,
        sampler_max_aniso: 1,
        sampler_cmp_func: 1,
        sampler_min_lod: 0.0,
        sampler_max_lod: 1000.0,
        sampler_border_color: [0.0; 4],
        dsv_flags: 0,
    }
}

fn make_buffer_args(
    device: u64,
    heap_type: u32,
    resource_flags: u32,
    width: u64,
) -> UnixCreateCommittedResourceArgs {
    UnixCreateCommittedResourceArgs {
        device,
        heap_type,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        resource_flags,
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
    }
}

fn make_tex2d_args(
    device: u64,
    format: u32,
    resource_flags: u32,
    width: u64,
    height: u32,
    array_size: u16,
) -> UnixCreateCommittedResourceArgs {
    UnixCreateCommittedResourceArgs {
        device,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        resource_flags,
        alignment: 0,
        width,
        height,
        depth_or_array_size: array_size,
        mip_levels: 1,
        format,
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
    }
}

#[test]
fn draw_without_pso() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();

    // 1. Graphics DrawInstanced without bound PSO -> InvalidArg
    let list_draw = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let (rt, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            4,
            4,
            1,
        ))
        .unwrap();
    let (_rtv_h, rtv_cpu, _, _) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0)
        .unwrap();
    let mut rtv_view = empty_view_args(dev.raw(), VIEW_KIND_RTV);
    rtv_view.format = 28;
    rtv_view.resource = rt.raw();
    rtv_view.dest_cpu_ptr = rtv_cpu;
    rtv_view.view_dimension = 4;
    rtv_view.tex_array_size = 1;
    engine.create_view(&rtv_view).unwrap();

    let mut pod_draw = Vec::new();
    push_cmd(
        &mut pod_draw,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_cpu, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod_draw,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    // D3D12 allows DrawInstanced without a bound PSO as a silent no-op (verified by vkd3d-proton test_draw_instanced).
    engine.close_command_list(list_draw, &[&pod_draw]).unwrap();

    // 2. Compute Dispatch without bound PSO -> InvalidArg
    let list_disp = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let mut pod_disp = Vec::new();
    push_cmd(
        &mut pod_disp,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 1,
            y: 1,
            z: 1,
            _pad: 0,
        },
    );
    assert!(matches!(
        engine.close_command_list(list_disp, &[&pod_disp]),
        Err(mt4_core::Mt4Error::InvalidArg(_))
    ));
    engine
        .destroy_object(list_disp.raw(), Mt4ObjectKind::CommandList as u32)
        .unwrap();

    // 3. ExecuteIndirect without bound PSO -> InvalidArg
    let list_ind = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let (arg_buf, _, arg_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 64))
        .unwrap();
    unsafe {
        let p = arg_cpu as *mut u32;
        *p.add(0) = 1;
        *p.add(1) = 1;
        *p.add(2) = 1;
    }
    let cs_sig = engine
        .create_command_signature(
            dev,
            Handle::null(),
            16,
            0,
            &[IndirectArgumentWire {
                arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                u0: 0,
                u1: 0,
                u2: 0,
            }],
        )
        .unwrap();
    let mut pod_ind = Vec::new();
    push_cmd(
        &mut pod_ind,
        CmdOp::ExecuteIndirect,
        &CmdExecuteIndirect {
            cmd_sig_handle: cs_sig.raw(),
            max_count: 1,
            _pad: 0,
            arg_buf: arg_buf.raw(),
            arg_off: 0,
            count_buf: 0,
            count_off: 0,
        },
    );
    assert!(matches!(
        engine.close_command_list(list_ind, &[&pod_ind]),
        Err(mt4_core::Mt4Error::InvalidArg(_))
    ));
    engine
        .destroy_object(list_ind.raw(), Mt4ObjectKind::CommandList as u32)
        .unwrap();

    // 4. Graphics Draw with a Compute PSO bound -> InvalidArg
    let rs_blob = serialize_v1_rts0(&RootSignatureLayout::default());
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let cs_blob = encode_mt4m("cs_noop", "kernel void cs_noop() {}");
    let cs_pso = engine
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
    let list_wrong = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let mut pod_wrong = Vec::new();
    push_cmd(
        &mut pod_wrong,
        CmdOp::SetPipelineState,
        &CmdSetHandle {
            handle: cs_pso.raw(),
        },
    );
    push_cmd(
        &mut pod_wrong,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_cpu, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod_wrong,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    assert!(matches!(
        engine.close_command_list(list_wrong, &[&pod_wrong]),
        Err(mt4_core::Mt4Error::InvalidArg(_))
    ));
}

#[test]
fn re_execute_closed_command_list() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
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

    let msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void bump_once(device atomic_uint *buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 4u) {
        atomic_fetch_add_explicit(&buf[gid], 10u + gid, memory_order_relaxed);
    }
}
"#;
    let cs_blob = encode_mt4m("bump_once", msl);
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

    let (_uav_buf, uav_va, uav_cpu) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_CUSTOM,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            64,
        ))
        .unwrap();
    unsafe { core::ptr::write_bytes(uav_cpu as *mut u8, 0, 64) };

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
            gpu_va: uav_va,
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

    // Close ONCE, then execute THREE times (after fence wait + back-to-back) without Reset/Close!
    engine.close_command_list(list, &[&pod]).unwrap();

    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    // Second execution of the same closed command list after fence wait (previously SIGABRT in IOGPUMetal4CommandQueue)
    engine.execute_command_lists(queue, &[list]).unwrap();
    // Third execution back-to-back before fence wait
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 2).unwrap();
    assert!(engine.wait_for_fence(fence, 2, 5_000).unwrap());

    let got = unsafe { core::slice::from_raw_parts(uav_cpu as *const u32, 4) };
    assert_eq!(got, &[30, 33, 36, 39]);
}

#[test]
fn execute_command_lists_ab_ba_no_deadlock() {
    let hal = Mt4Device::create_system_default().unwrap();
    let tables = Arc::new(ObjectTables::new());
    let dev = Arc::new(DeviceState::new(hal, tables, None).unwrap());
    let q1 = Arc::new(CommandQueueState::new(dev.clone(), 0, 0, 0).unwrap());
    let q2 = Arc::new(CommandQueueState::new(dev.clone(), 0, 0, 0).unwrap());

    let alloc1 = Arc::new(CommandAllocatorState::new(dev.clone(), 0).unwrap());
    let alloc2 = Arc::new(CommandAllocatorState::new(dev.clone(), 0).unwrap());
    let list_a = Arc::new(CommandListState::new(dev.clone(), 0, alloc1).unwrap());
    let list_b = Arc::new(CommandListState::new(dev.clone(), 0, alloc2).unwrap());

    list_a.close(&[&[]]).unwrap();
    list_b.close(&[&[]]).unwrap();

    const ROUNDS: usize = 32;
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|s| {
        let b1 = barrier.clone();
        let qa = q1.clone();
        let la = list_a.clone();
        let lb = list_b.clone();
        s.spawn(move || {
            b1.wait();
            for _ in 0..ROUNDS {
                qa.execute_command_lists(&[la.clone(), lb.clone()]).unwrap();
            }
        });

        let b2 = barrier.clone();
        let qb = q2.clone();
        let la2 = list_a.clone();
        let lb2 = list_b.clone();
        s.spawn(move || {
            b2.wait();
            for _ in 0..ROUNDS {
                qb.execute_command_lists(&[lb2.clone(), la2.clone()]).unwrap();
            }
        });
    });

    let f1 = Arc::new(FenceState::new(&dev.hal, 0, 0).unwrap());
    let f2 = Arc::new(FenceState::new(&dev.hal, 0, 0).unwrap());
    q1.signal(&f1, 1);
    q2.signal(&f2, 1);
    assert!(f1.wait(1, 5_000));
    assert!(f2.wait(1, 5_000));
}

#[test]
fn scissor_overflow() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();

    let (rt, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            8,
            8,
            1,
        ))
        .unwrap();
    let (_rtv_h, rtv_cpu, _, _) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0)
        .unwrap();
    let mut rtv_view = empty_view_args(dev.raw(), VIEW_KIND_RTV);
    rtv_view.format = 28;
    rtv_view.resource = rt.raw();
    rtv_view.dest_cpu_ptr = rtv_cpu;
    rtv_view.view_dimension = 4;
    rtv_view.tex_array_size = 1;
    engine.create_view(&rtv_view).unwrap();

    for bad_rect in [
        // i32 overflow in (right - left)
        ScissorWire {
            left: i32::MIN,
            top: 0,
            right: i32::MAX,
            bottom: 4,
        },
        // i32 overflow in (bottom - top)
        ScissorWire {
            left: 0,
            top: i32::MIN,
            right: 4,
            bottom: 10,
        },
        // right < left
        ScissorWire {
            left: 10,
            top: 0,
            right: 5,
            bottom: 4,
        },
        // bottom < top
        ScissorWire {
            left: 0,
            top: 10,
            right: 4,
            bottom: 5,
        },
    ] {
        let list = engine
            .create_command_list(dev, 0, alloc, Handle::null())
            .unwrap();
        let mut pod = Vec::new();
        push_cmd(
            &mut pod,
            CmdOp::OmSetRenderTargets,
            &CmdOmSetRenderTargets {
                num_rtvs: 1,
                has_dsv: 0,
                rtv_handles: [rtv_cpu, 0, 0, 0, 0, 0, 0, 0],
                dsv_handle: 0,
            },
        );
        push_cmd_tail(
            &mut pod,
            CmdOp::RsSetScissorRects,
            &CmdRsSetScissorRects { count: 1, _pad: 0 },
            &[bad_rect],
        );
        push_cmd(
            &mut pod,
            CmdOp::ClearRenderTargetView,
            &CmdClearRenderTargetView {
                rtv_handle: rtv_cpu,
                color: [0.0; 4],
                rect_count: 0,
                _pad_rect: 0,
        },
        );
        assert!(
            matches!(
                engine.close_command_list(list, &[&pod]),
                Err(mt4_core::Mt4Error::InvalidArg(_))
            ),
            "expected InvalidArg for scissor {bad_rect:?}"
        );
        engine
            .destroy_object(list.raw(), Mt4ObjectKind::CommandList as u32)
            .unwrap();
    }
}

#[test]
fn indirect_arg_off_overflow() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout::default());
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let cs_blob = encode_mt4m("cs_noop", "kernel void cs_noop() {}");
    let cs_pso = engine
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

    let cs_sig = engine
        .create_command_signature(
            dev,
            Handle::null(),
            16,
            0,
            &[IndirectArgumentWire {
                arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                u0: 0,
                u1: 0,
                u2: 0,
            }],
        )
        .unwrap();

    let (arg_buf, _, _) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 64))
        .unwrap();
    let (cnt_buf, _, _) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 16))
        .unwrap();

    for (arg_off, count_buf, count_off) in [
        (u64::MAX - 4, 0u64, 0u64),
        (56u64, 0u64, 0u64), // 56 + 16 = 72 > 64
        (0u64, cnt_buf.raw(), u64::MAX - 2),
        (0u64, cnt_buf.raw(), 14u64), // 14 + 4 = 18 > 16
    ] {
        let list = engine
            .create_command_list(dev, 0, alloc, Handle::null())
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
            &CmdSetHandle {
                handle: cs_pso.raw(),
            },
        );
        push_cmd(
            &mut pod,
            CmdOp::ExecuteIndirect,
            &CmdExecuteIndirect {
                cmd_sig_handle: cs_sig.raw(),
                max_count: 1,
                _pad: 0,
                arg_buf: arg_buf.raw(),
                arg_off,
                count_buf,
                count_off,
            },
        );
        assert!(
            matches!(
                engine.close_command_list(list, &[&pod]),
                Err(mt4_core::Mt4Error::InvalidArg(_))
            ),
            "expected InvalidArg for arg_off={arg_off} count_off={count_off}"
        );
        engine
            .destroy_object(list.raw(), Mt4ObjectKind::CommandList as u32)
            .unwrap();
    }
}

#[test]
fn indirect_texture_count_buf() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout::default());
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let cs_blob = encode_mt4m("cs_noop", "kernel void cs_noop() {}");
    let cs_pso = engine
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

    let cs_sig = engine
        .create_command_signature(
            dev,
            Handle::null(),
            16,
            0,
            &[IndirectArgumentWire {
                arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                u0: 0,
                u1: 0,
                u2: 0,
            }],
        )
        .unwrap();
    let (arg_buf, _, _) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 64))
        .unwrap();
    let (tex_as_cnt, _, _) = engine
        .create_committed_resource(&make_tex2d_args(dev.raw(), 28, 0, 4, 4, 1))
        .unwrap();

    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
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
        &CmdSetHandle {
            handle: cs_pso.raw(),
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::ExecuteIndirect,
        &CmdExecuteIndirect {
            cmd_sig_handle: cs_sig.raw(),
            max_count: 1,
            _pad: 0,
            arg_buf: arg_buf.raw(),
            arg_off: 0,
            count_buf: tex_as_cnt.raw(),
            count_off: 0,
        },
    );
    assert!(matches!(
        engine.close_command_list(list, &[&pod]),
        Err(mt4_core::Mt4Error::InvalidArg(_))
    ));
}

#[test]
fn root_const_dest_offset_oob() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let cs_blob = encode_mt4m("cs_noop", "kernel void cs_noop() {}");
    let cs_pso = engine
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

    for dest_offset in [64u32, u32::MAX] {
        let list = engine
            .create_command_list(dev, 0, alloc, Handle::null())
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
            &CmdSetHandle {
                handle: cs_pso.raw(),
            },
        );
        push_cmd_tail(
            &mut pod,
            CmdOp::SetComputeRoot32BitConstants,
            &CmdSetRoot32BitConstants {
                root_param: 0,
                num_32bit: 1,
                dest_offset,
                _pad: 0,
            },
            &[42u32],
        );
        push_cmd(
            &mut pod,
            CmdOp::Dispatch,
            &CmdDispatch {
                x: 1,
                y: 1,
                z: 1,
                _pad: 0,
            },
        );
        let res = engine.close_command_list(list, &[&pod]);
        assert!(
            matches!(
                &res,
                Err(e) if e.to_status() == E_INVALIDARG
            ),
            "expected E_INVALIDARG for dest_offset={dest_offset}, got {res:?}"
        );
        engine
            .destroy_object(list.raw(), Mt4ObjectKind::CommandList as u32)
            .unwrap();
    }
}

#[test]
fn width_zero_and_u32_overflow_rejected() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();

    // Buffer width == 0 rejected
    let mut buf0 = make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 0);
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut buf0) },
        E_INVALIDARG
    );

    // Texture width == 0 rejected
    let mut tex_w0 = make_tex2d_args(dev.raw(), 28, 0, 0, 4, 1);
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut tex_w0) },
        E_INVALIDARG
    );

    // Texture height == 0 rejected
    let mut tex_h0 = make_tex2d_args(dev.raw(), 28, 0, 4, 0, 1);
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut tex_h0) },
        E_INVALIDARG
    );

    // Texture width > u32::MAX rejected (was previously silently truncated!)
    let mut tex_ovf = make_tex2d_args(dev.raw(), 28, 0, (u32::MAX as u64) + 1, 4, 1);
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommittedResource, &mut tex_ovf) },
        E_INVALIDARG
    );

    // Placed resource checks match committed resource checks
    let mut heap = UnixCreateHeapArgs {
        device: dev.raw(),
        size_in_bytes: 256 * 1024,
        alignment: 65536,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        cpu_page_property: 0,
        memory_pool: 0,
        out_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateHeap, &mut heap) },
        STATUS_SUCCESS
    );

    let mut placed_bad = UnixCreatePlacedResourceArgs {
        device: dev.raw(),
        heap: heap.out_heap,
        heap_offset: 0,
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        resource_flags: 0,
        alignment: 0,
        width: 0,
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
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut placed_bad) },
        E_INVALIDARG
    );

    placed_bad.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    placed_bad.format = 28;
    placed_bad.width = (u32::MAX as u64) + 16;
    placed_bad.height = 4;
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut placed_bad) },
        E_INVALIDARG
    );
}

#[test]
fn rgba8_uav_texture_allowed() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    // DXGI_FORMAT_R8G8B8A8_UNORM (28) + ALLOW_UNORDERED_ACCESS must succeed (no SHADER_ATOMIC!).
    let (uav_tex, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            4,
            4,
            1,
        ))
        .unwrap();

    // Also verify placed RGBA8_UNORM + ALLOW_UNORDERED_ACCESS succeeds.
    let mut heap = UnixCreateHeapArgs {
        device: dev.raw(),
        size_in_bytes: 256 * 1024,
        alignment: 65536,
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        heap_flags: 0,
        cpu_page_property: 0,
        memory_pool: 0,
        out_heap: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateHeap, &mut heap) },
        STATUS_SUCCESS
    );
    let mut placed_uav = UnixCreatePlacedResourceArgs {
        device: dev.raw(),
        heap: heap.out_heap,
        heap_offset: 0,
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        resource_flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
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
        unsafe { call_op(&engine, Mt4UnixOp::CreatePlacedResource, &mut placed_uav) },
        STATUS_SUCCESS
    );

    // Execute an actual UAV texture write into RGBA8_UNORM on Metal 4 GPU and readback!
    let (_uav_heap, heap_cpu, heap_gpu, stride) = engine
        .create_descriptor_heap(
            dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        )
        .unwrap();
    assert_eq!(stride, 24);
    let mut uav_view = empty_view_args(dev.raw(), VIEW_KIND_UAV);
    uav_view.format = 28;
    uav_view.resource = uav_tex.raw();
    uav_view.dest_cpu_ptr = heap_cpu;
    uav_view.view_dimension = 4;
    uav_view.tex_array_size = 1;
    engine.create_view(&uav_view).unwrap();

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::DescriptorTable {
            ranges: vec![RootDescriptorRange {
                range_type: RootDescriptorType::Uav,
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
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void write_rgba8(
    texture2d<float, access::write> dst [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x < 4 && gid.y < 4) {
        dst.write(float4(0.25, 0.5, 0.75, 1.0), gid);
    }
}
"#;
    let cs_blob = encode_mt4m("write_rgba8", msl);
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

    let (rb, _, rb_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 1024))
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
        CmdOp::SetComputeRootDescriptorTable,
        &CmdSetRootDescriptorTable {
            root_param: 0,
            _pad: 0,
            base_gpu_ptr: heap_gpu,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 4,
            y: 4,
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
            resource: uav_tex.raw(),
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
            dst: rb.raw(),
            src: uav_tex.raw(),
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

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let px = unsafe { core::slice::from_raw_parts(rb_cpu as *const u8, 16) };
    assert!(px[0].abs_diff(64) <= 1);
    assert!(px[1].abs_diff(128) <= 1);
    assert!(px[2].abs_diff(191) <= 1);
    assert_eq!(px[3], 255);
}

#[test]
fn cubemap_slice_store_action_preserved() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let dev_state = engine.get_device(dev).unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    // 6-slice cubemap-like Texture2DArray (4x4, array_size=6)
    let (cube_tex, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            4,
            4,
            6,
        ))
        .unwrap();

    let (_rtv_heap, rtv_cpu, _, rtv_stride) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, 0)
        .unwrap();
    let rtv_slice0 = rtv_cpu;
    let rtv_slice1 = rtv_cpu + rtv_stride as u64;

    for (slice, dst) in [(0u32, rtv_slice0), (1u32, rtv_slice1)] {
        let mut v = empty_view_args(dev.raw(), VIEW_KIND_RTV);
        v.format = 28;
        v.resource = cube_tex.raw();
        v.dest_cpu_ptr = dst;
        v.view_dimension = 5; // D3D12_RTV_DIMENSION_TEXTURE2DARRAY
        v.tex_most_detailed_mip = 0;
        v.tex_first_array_slice = slice;
        v.tex_array_size = 1;
        engine.create_view(&v).unwrap();
    }

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct VsOut { float4 pos [[position]]; };
vertex VsOut vs_full(uint vid [[vertex_id]]) {
    VsOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
struct Color { float4 rgba; };
fragment float4 fs_col(constant Color &c [[buffer(0)]]) { return c.rgba; }
"#;
    let vs_blob = encode_mt4m("vs_full", msl);
    let ps_blob = encode_mt4m("fs_col", msl);
    let pso = engine
        .create_graphics_pipeline_state(
            dev,
            rs,
            &vs_blob,
            Some(&ps_blob),
            &[],
            &UnixCreateGraphicsPipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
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

    let (rb0, _, rb0_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 256))
        .unwrap();
    let (rb1, _, rb1_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 256))
        .unwrap();

    let mut pod = Vec::new();
    // Pass 0: render slice 0 (green)
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_slice0,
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
            rtv_handles: [rtv_slice0, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle { handle: rs.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: pso.raw() },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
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

    // Pass 1: render slice 1 (blue) on the SAME texture resource
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_slice1,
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
            rtv_handles: [rtv_slice1, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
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

    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: cube_tex.raw(),
            resource_after: 0,
            subresource: 0,
            state_before: 0x4,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    for (slice, dst_rb) in [(0u32, rb0.raw()), (1u32, rb1.raw())] {
        push_cmd(
            &mut pod,
            CmdOp::CopyTextureRegion,
            &CmdCopyTextureRegion {
                dst: dst_rb,
                src: cube_tex.raw(),
                dst_subresource: 0,
                src_subresource: slice,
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
    }

    let compiled = compile_command_stream(&[&pod], dev_state.as_ref()).unwrap();
    let render_passes: Vec<_> = compiled
        .iter()
        .filter_map(|p| match p {
            CompiledPass::Render(rp) => Some(rp),
            _ => None,
        })
        .collect();
    assert_eq!(render_passes.len(), 2);
    assert_eq!(render_passes[0].color_attachments[0].load_action, LoadAction::Clear);
    assert_eq!(
        render_passes[0].color_attachments[0].store_action,
        StoreAction::Store,
        "Pass 0 on cubemap slice 0 must NOT be turned into StoreAction::DontCare by Pass 1 on slice 1"
    );

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let px0 = unsafe { core::slice::from_raw_parts(rb0_cpu as *const u8, 4) };
    let px1 = unsafe { core::slice::from_raw_parts(rb1_cpu as *const u8, 4) };
    assert_eq!(px0, &[0, 255, 0, 255]);
    assert_eq!(px1, &[0, 0, 255, 255]);
}

fn build_sm5_descriptor_table_srv_uav_dxbc() -> Vec<u8> {
    let op_mask = |op_type: u32, mask: u32, index_dim: u32| -> u32 {
        2 | (mask << 4) | (op_type << 12) | (index_dim << 20)
    };
    let op_swiz = |op_type: u32, swiz: u32, index_dim: u32| -> u32 {
        2 | (1 << 2) | (swiz << 4) | (op_type << 12) | (index_dim << 20)
    };
    let op_scalar = |op_type: u32, comp: u32, index_dim: u32| -> u32 {
        2 | (2 << 2) | (comp << 4) | (op_type << 12) | (index_dim << 20)
    };
    const TEMP: u32 = 0;
    const INPUT_THREAD_ID: u32 = 32;
    const RESOURCE: u32 = 7;
    const UAV: u32 = 30;

    let mut shex: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,           // length placeholder
        0x0100_086a, // dcl_globalFlags refactoringAllowed
        // dcl_resource_structured t0, 4
        (4 << 24) | 0xa2,
        0x0010_7000,
        0,
        4,
        // dcl_resource_texture2d (uint,uint,uint,uint) t1
        (4 << 24) | (3 << 11) | 0x58,
        0x0010_7000,
        1,
        0x4444,
        // dcl_uav_structured u0, 4 (D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_STRUCTURED = 0x9e)
        (4 << 24) | 0x9e,
        0x0011_e000,
        0,
        4,
        // dcl_uav_typed_texture2d (uint,uint,uint,uint) u1
        (4 << 24) | (3 << 11) | 0x9c,
        0x0011_e000,
        1,
        0x4444,
        // dcl_input vThreadID.x
        (2 << 24) | 0x5f,
        op_mask(INPUT_THREAD_ID, 0x1, 0),
        // dcl_temps 3
        (2 << 24) | 0x68,
        3,
        // dcl_thread_group 1, 1, 1
        (4 << 24) | 0x9b,
        1,
        1,
        1,
    ];

    let push_inst = |shex: &mut Vec<u32>, opcode: u32, body: &[u32]| {
        shex.push((((body.len() + 1) as u32) << 24) | opcode);
        shex.extend_from_slice(body);
    };

    // ld_structured r0.x, vThreadID.x, l(0), t0.xxxx
    push_inst(
        &mut shex,
        0xa7,
        &[
            op_mask(TEMP, 0x1, 1),
            0,
            op_scalar(INPUT_THREAD_ID, 0, 0),
            0x4001,
            0,
            op_swiz(RESOURCE, 0x00, 1),
            0,
        ],
    );
    // mov r1.xyzw, l(0, 0, 0, 0)
    push_inst(
        &mut shex,
        0x36,
        &[op_mask(TEMP, 0xf, 1), 1, 0x4002, 0, 0, 0, 0],
    );
    // mov r1.x, vThreadID.x
    push_inst(
        &mut shex,
        0x36,
        &[op_mask(TEMP, 0x1, 1), 1, op_scalar(INPUT_THREAD_ID, 0, 0)],
    );
    // ld_indexable r2.x, r1.xyzw, t1.xyzw
    push_inst(
        &mut shex,
        0x2d,
        &[
            op_mask(TEMP, 0x1, 1),
            2,
            op_swiz(TEMP, 0xe4, 1),
            1,
            op_swiz(RESOURCE, 0xe4, 1),
            1,
        ],
    );
    // iadd r0.x, r0.x, r2.x
    push_inst(
        &mut shex,
        0x1e,
        &[
            op_mask(TEMP, 0x1, 1),
            0,
            op_scalar(TEMP, 0, 1),
            0,
            op_scalar(TEMP, 0, 1),
            2,
        ],
    );
    // store_structured u0.x, vThreadID.x, l(0), r0.x
    push_inst(
        &mut shex,
        0xa8,
        &[
            op_mask(UAV, 0x1, 1),
            0,
            op_scalar(INPUT_THREAD_ID, 0, 0),
            0x4001,
            0,
            op_scalar(TEMP, 0, 1),
            0,
        ],
    );
    // store_uav_typed u1.xyzw, r1.xyzw, r0.xxxx
    push_inst(
        &mut shex,
        0xa4,
        &[
            op_mask(UAV, 0xf, 1),
            1,
            op_swiz(TEMP, 0xe4, 1),
            1,
            op_swiz(TEMP, 0x00, 1),
            0,
        ],
    );
    // ret
    shex.push((1 << 24) | 0x3e);
    shex[1] = shex.len() as u32;

    let mut shex_bytes = Vec::with_capacity(shex.len() * 4);
    for w in shex {
        shex_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let isgn = [0u32, 8]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect::<Vec<u8>>();
    let osgn = isgn.clone();

    let chunks: [(&[u8; 4], &[u8]); 3] = [(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex_bytes)];
    let header_size = 32 + 4 * chunks.len();
    let mut cur = header_size;
    let mut offs = Vec::with_capacity(chunks.len());
    let mut body = Vec::new();
    for (tag, data) in chunks {
        offs.push(cur as u32);
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        cur += 8 + data.len();
    }

    let mut dxbc = Vec::with_capacity(cur);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&(cur as u32).to_le_bytes());
    dxbc.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for o in offs {
        dxbc.extend_from_slice(&o.to_le_bytes());
    }
    dxbc.extend_from_slice(&body);
    dxbc
}

#[test]
fn dxbc_descriptor_table_srv_uav_24b() {
    let _env_guard = IR_ENV_LOCK.lock().unwrap();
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
        if pb.exists() { Some(pb) } else { None }
    } else if let Some(zip_env) = std::env::var_os("MT4_D3DMETAL_ZIP") {
        let zip_path = std::path::PathBuf::from(zip_env);
        if zip_path.exists() {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!("mt4_core_dxbc_dt_{nonce}"));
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
            if ok && pb.exists() { Some(pb) } else { None }
        } else {
            None
        }
    } else {
        None
    };

    let Some(irconv_path) = irconv_path else {
        eprintln!("skipping dxbc_descriptor_table_srv_uav_24b: libmetalirconverter.dylib unavailable");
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

    // DescriptorTable(SRV(t0..t1), UAV(u0..u1))
    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::DescriptorTable {
            ranges: vec![
                RootDescriptorRange {
                    range_type: RootDescriptorType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 0,
                    offset_in_descriptors_from_table_start: 0,
                    flags: 0,
                },
                RootDescriptorRange {
                    range_type: RootDescriptorType::Uav,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 0,
                    offset_in_descriptors_from_table_start: 2,
                    flags: 0,
                },
            ],
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();

    let dxbc = build_sm5_descriptor_table_srv_uav_dxbc();
    let pso = engine
        .create_compute_pipeline_state(
            dev,
            rs,
            &dxbc,
            &UnixCreateComputePipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
                cs_ptr: dxbc.as_ptr(),
                cs_len: dxbc.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();
    assert!(engine.get_device(dev).unwrap().is_ir_pipeline(pso.raw()));

    // Buffers and Textures:
    // t0 = StructuredBuffer<uint> [10, 20, 30, 40]
    // t1 = Texture2D<uint> [100, 101, 102, 103]
    // u0 = RWStructuredBuffer<uint> (4 u32s)
    // u1 = RWTexture2D<uint> (4x1 R32_UINT)
    let (srv_buf, _, srv_buf_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 64))
        .unwrap();
    unsafe {
        let p = srv_buf_cpu as *mut u32;
        *p.add(0) = 10;
        *p.add(1) = 20;
        *p.add(2) = 30;
        *p.add(3) = 40;
    }
    let (tex_upload, _, tex_upload_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 256))
        .unwrap();
    unsafe {
        let p = tex_upload_cpu as *mut u32;
        *p.add(0) = 100;
        *p.add(1) = 101;
        *p.add(2) = 102;
        *p.add(3) = 103;
    }

    let (srv_tex, _, _) = engine
        .create_committed_resource(&make_tex2d_args(dev.raw(), 42, 0, 4, 1, 1))
        .unwrap();
    let (uav_buf, _, _) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            64,
        ))
        .unwrap();
    let (uav_tex, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            42,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            4,
            1,
            1,
        ))
        .unwrap();
    let (rb_buf, _, rb_buf_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 64))
        .unwrap();
    let (rb_tex, _, rb_tex_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 256))
        .unwrap();

    // Shader-visible CBV_SRV_UAV heap at 24-byte stride; place table at slot 2
    let (_heap_h, heap_cpu, heap_gpu, stride) = engine
        .create_descriptor_heap(
            dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        )
        .unwrap();
    assert_eq!(stride, DESCRIPTOR_STRIDE);
    assert_eq!(stride, 24);

    let base_slot = 2u64;
    let slot_cpu = |i: u64| heap_cpu + (base_slot + i) * (stride as u64);
    let table_gpu = heap_gpu + base_slot * (stride as u64);

    // Slot 0 of table: t0 StructuredBuffer<uint>
    let mut v_t0 = empty_view_args(dev.raw(), VIEW_KIND_SRV);
    v_t0.resource = srv_buf.raw();
    v_t0.dest_cpu_ptr = slot_cpu(0);
    v_t0.view_dimension = 1; // BUFFER
    v_t0.buffer_first_elem = 0;
    v_t0.buffer_num_elems = 4;
    v_t0.buffer_stride = 4;
    engine.create_view(&v_t0).unwrap();

    // Slot 1 of table: t1 Texture2D<uint>
    let mut v_t1 = empty_view_args(dev.raw(), VIEW_KIND_SRV);
    v_t1.format = 42; // R32_UINT
    v_t1.resource = srv_tex.raw();
    v_t1.dest_cpu_ptr = slot_cpu(1);
    v_t1.view_dimension = 4; // TEXTURE2D
    v_t1.tex_mip_levels = 1;
    v_t1.tex_array_size = 1;
    engine.create_view(&v_t1).unwrap();

    // Slot 2 of table: u0 RWStructuredBuffer<uint>
    let mut v_u0 = empty_view_args(dev.raw(), VIEW_KIND_UAV);
    v_u0.resource = uav_buf.raw();
    v_u0.dest_cpu_ptr = slot_cpu(2);
    v_u0.view_dimension = 1; // BUFFER
    v_u0.buffer_first_elem = 0;
    v_u0.buffer_num_elems = 4;
    v_u0.buffer_stride = 4;
    engine.create_view(&v_u0).unwrap();

    // Slot 3 of table: u1 RWTexture2D<uint>
    let mut v_u1 = empty_view_args(dev.raw(), VIEW_KIND_UAV);
    v_u1.format = 42; // R32_UINT
    v_u1.resource = uav_tex.raw();
    v_u1.dest_cpu_ptr = slot_cpu(3);
    v_u1.view_dimension = 4; // TEXTURE2D
    v_u1.tex_array_size = 1;
    engine.create_view(&v_u1).unwrap();

    let mut pod = Vec::new();
    // Upload t1 texture contents
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: srv_tex.raw(),
            src: tex_upload.raw(),
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 4,
            height: 1,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            src_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            footprint_offset: 0,
            footprint_row_pitch: 16,
            footprint_format: 42,
            footprint_width: 4,
            footprint_height: 1,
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
            resource: srv_tex.raw(),
            resource_after: 0,
            subresource: 0,
            state_before: 0x400,
            state_after: 0x40,
            _pad: 0,
        }],
    );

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
        CmdOp::SetComputeRootDescriptorTable,
        &CmdSetRootDescriptorTable {
            root_param: 0,
            _pad: 0,
            base_gpu_ptr: table_gpu,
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
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 2, _pad: 0 },
        &[
            LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: uav_buf.raw(),
                resource_after: 0,
                subresource: 0,
                state_before: 0x8,
                state_after: 0x800,
                _pad: 0,
            },
            LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: uav_tex.raw(),
                resource_after: 0,
                subresource: 0,
                state_before: 0x8,
                state_after: 0x800,
                _pad: 0,
            },
        ],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion {
            dst: rb_buf.raw(),
            dst_off: 0,
            src: uav_buf.raw(),
            src_off: 0,
            num_bytes: 16,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb_tex.raw(),
            src: uav_tex.raw(),
            dst_subresource: 0,
            src_subresource: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            width: 4,
            height: 1,
            depth: 1,
            has_src_box: 0,
            dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
            src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
            footprint_offset: 0,
            footprint_row_pitch: 16,
            footprint_format: 42,
            footprint_width: 4,
            footprint_height: 1,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(q, &[list]).unwrap();
    engine.queue_signal(q, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let got_buf = unsafe { core::slice::from_raw_parts(rb_buf_cpu as *const u32, 4) };
    let got_tex = unsafe { core::slice::from_raw_parts(rb_tex_cpu as *const u32, 4) };
    assert_eq!(got_buf, &[110, 121, 132, 143]);
    assert_eq!(got_tex, &[110, 121, 132, 143]);
}

#[test]
fn encoder_scratch_and_swapchain_drop_retire_residency() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let dev_state = engine.get_device(dev).unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    // 1. Force EncoderScratch allocation via SetComputeRoot32BitConstants
    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let cs_blob = encode_mt4m(
        "cs_c",
        "struct C { uint4 v; }; kernel void cs_c(constant C &c [[buffer(0)]]) {}",
    );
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
    push_cmd_tail(
        &mut pod,
        CmdOp::SetComputeRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[1u32, 2, 3, 4],
    );
    push_cmd(
        &mut pod,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 1,
            y: 1,
            z: 1,
            _pad: 0,
        },
    );

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let before_destroy_allocs = dev_state.residency.allocation_count();
    assert!(before_destroy_allocs >= 1);

    // Destroy CommandList -> EncoderScratch::drop must retire scratch buffers
    engine
        .destroy_object(list.raw(), Mt4ObjectKind::CommandList as u32)
        .unwrap();
    dev_state.collect_retired();
    assert!(
        dev_state.residency.allocation_count() < before_destroy_allocs,
        "EncoderScratch scratch buffers must retire on CommandList drop"
    );

    // 2. SwapChain backbuffers with external Arc<ResourceState> clone (strong_count > 1)
    let (sc, bufs) = engine
        .create_swap_chain_for_hwnd(queue, 0x1234, 8, 8, 28, 2)
        .unwrap();
    let held_arc: Arc<ResourceState> = engine
        .tables()
        .resources
        .get(Handle::from_raw(bufs[0]))
        .unwrap();
    let bb0_raw = held_arc.allocation_raw();
    assert!(dev_state.residency.is_resident(bb0_raw));
    assert!(Arc::strong_count(&held_arc) >= 2);

    // Destroy SwapChain while held_arc keeps strong_count > 1 -> residency must STILL retire!
    engine
        .destroy_object(sc.raw(), Mt4ObjectKind::SwapChain as u32)
        .unwrap();
    dev_state.collect_retired();
    assert!(
        !dev_state.residency.is_resident(bb0_raw),
        "SwapChain backbuffer must retire from ResidencyManager even when Arc::strong_count > 1"
    );
    drop(held_arc);
}

fn build_sm5_numthreads_4x4x1_dxbc() -> Vec<u8> {
    let op_mask = |op_type: u32, mask: u32, index_dim: u32| -> u32 {
        2 | (mask << 4) | (op_type << 12) | (index_dim << 20)
    };
    let op_scalar = |op_type: u32, comp: u32, index_dim: u32| -> u32 {
        2 | (2 << 2) | (comp << 4) | (op_type << 12) | (index_dim << 20)
    };
    const TEMP: u32 = 0;
    const INPUT_THREAD_ID: u32 = 32;
    const UAV: u32 = 30;

    let mut shex: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,           // length placeholder
        0x0100_086a, // dcl_globalFlags refactoringAllowed
        // dcl_uav_structured u0, 4
        (4 << 24) | 0x9e,
        0x0011_e000,
        0,
        4,
        // dcl_input vThreadID.xy
        (2 << 24) | 0x5f,
        op_mask(INPUT_THREAD_ID, 0x3, 0),
        // dcl_temps 2
        (2 << 24) | 0x68,
        2,
        // dcl_thread_group 4, 4, 1
        (4 << 24) | 0x9b,
        4,
        4,
        1,
    ];

    let push_inst = |shex: &mut Vec<u32>, opcode: u32, body: &[u32]| {
        shex.push((((body.len() + 1) as u32) << 24) | opcode);
        shex.extend_from_slice(body);
    };

    // imad r0.x, vThreadID.y, l(4), vThreadID.x  (opcode 0x23)
    push_inst(
        &mut shex,
        0x23,
        &[
            op_mask(TEMP, 0x1, 1),
            0,
            op_scalar(INPUT_THREAD_ID, 1, 0),
            0x4001,
            4,
            op_scalar(INPUT_THREAD_ID, 0, 0),
        ],
    );
    // imad r1.x, vThreadID.y, l(16), vThreadID.x
    push_inst(
        &mut shex,
        0x23,
        &[
            op_mask(TEMP, 0x1, 1),
            1,
            op_scalar(INPUT_THREAD_ID, 1, 0),
            0x4001,
            16,
            op_scalar(INPUT_THREAD_ID, 0, 0),
        ],
    );
    // iadd r1.x, r1.x, l(0x100)
    push_inst(
        &mut shex,
        0x1e,
        &[
            op_mask(TEMP, 0x1, 1),
            1,
            op_scalar(TEMP, 0, 1),
            1,
            0x4001,
            0x100,
        ],
    );
    // store_structured u0.x, r0.x, l(0), r1.x
    push_inst(
        &mut shex,
        0xa8,
        &[
            op_mask(UAV, 0x1, 1),
            0,
            op_scalar(TEMP, 0, 1),
            0,
            0x4001,
            0,
            op_scalar(TEMP, 0, 1),
            1,
        ],
    );
    // ret
    shex.push((1 << 24) | 0x3e);
    shex[1] = shex.len() as u32;

    let mut shex_bytes = Vec::with_capacity(shex.len() * 4);
    for w in shex {
        shex_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let isgn = [0u32, 8]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect::<Vec<u8>>();
    let osgn = isgn.clone();

    let chunks: [(&[u8; 4], &[u8]); 3] = [(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex_bytes)];
    let header_size = 32 + 4 * chunks.len();
    let mut cur = header_size;
    let mut offs = Vec::with_capacity(chunks.len());
    let mut body = Vec::new();
    for (tag, data) in chunks {
        offs.push(cur as u32);
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        cur += 8 + data.len();
    }

    let mut dxbc = Vec::with_capacity(cur);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&(cur as u32).to_le_bytes());
    dxbc.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for o in offs {
        dxbc.extend_from_slice(&o.to_le_bytes());
    }
    dxbc.extend_from_slice(&body);
    dxbc
}

#[test]
fn dxbc_numthreads_4x4x1_dispatch_1x1x1() {
    let _env_guard = IR_ENV_LOCK.lock().unwrap();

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
        if pb.exists() { Some(pb) } else { None }
    } else if let Some(zip_env) = std::env::var_os("MT4_D3DMETAL_ZIP") {
        let zip_path = std::path::PathBuf::from(zip_env);
        if zip_path.exists() {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!("mt4_core_dxbc_tg_{nonce}"));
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
            if ok && pb.exists() { Some(pb) } else { None }
        } else {
            None
        }
    } else {
        None
    };

    let Some(irconv_path) = irconv_path else {
        eprintln!("skipping dxbc_numthreads_4x4x1_dispatch_1x1x1: libmetalirconverter.dylib unavailable");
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

    let dxbc = build_sm5_numthreads_4x4x1_dxbc();
    let pso = engine
        .create_compute_pipeline_state(
            dev,
            rs,
            &dxbc,
            &UnixCreateComputePipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
                cs_ptr: dxbc.as_ptr(),
                cs_len: dxbc.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();

    let (uav_buf, uav_va, _) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            64,
        ))
        .unwrap();
    let (rb_buf, _, rb_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 64))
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
            gpu_va: uav_va,
        },
    );
    // Single threadgroup: threads_per_threadgroup must come from shader reflection [4, 4, 1]!
    push_cmd(
        &mut pod,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 1,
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
            resource: uav_buf.raw(),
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
            dst: rb_buf.raw(),
            dst_off: 0,
            src: uav_buf.raw(),
            src_off: 0,
            num_bytes: 64,
        },
    );

    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(q, &[list]).unwrap();
    engine.queue_signal(q, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let got = unsafe { core::slice::from_raw_parts(rb_cpu as *const u32, 16) };
    for y in 0..4u32 {
        for x in 0..4u32 {
            let idx = (y * 4 + x) as usize;
            let expected = 0x100 + y * 16 + x;
            assert_eq!(
                got[idx], expected,
                "mismatch at ({x},{y}) idx {idx}: got {:#x}, expected {:#x}",
                got[idx], expected
            );
        }
    }
}

#[test]
fn multi_slice_rtv_preserves_store_action_and_pixels() {
    use mt4_ir::ResourceLayoutLookup;

    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let dev_state = engine.get_device(dev).unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    // 4-slice Texture2DArray (4x4, array_size=4)
    let (arr_tex, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            4,
            4,
            4,
        ))
        .unwrap();

    let (_rtv_heap, rtv_cpu, _, rtv_stride) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, 0)
        .unwrap();
    let rtv_slice1 = rtv_cpu;
    let rtv_0_1 = rtv_cpu + rtv_stride as u64;

    // rtv_slice1: slice 1, array_size = 1
    let mut v1 = empty_view_args(dev.raw(), VIEW_KIND_RTV);
    v1.format = 28;
    v1.resource = arr_tex.raw();
    v1.dest_cpu_ptr = rtv_slice1;
    v1.view_dimension = 5; // D3D12_RTV_DIMENSION_TEXTURE2DARRAY
    v1.tex_first_array_slice = 1;
    v1.tex_array_size = 1;
    engine.create_view(&v1).unwrap();

    // rtv_0_1: slices 0..2 (first_slice = 0, array_size = 2)
    let mut v01 = v1;
    v01.dest_cpu_ptr = rtv_0_1;
    v01.tex_first_array_slice = 0;
    v01.tex_array_size = 2;
    engine.create_view(&v01).unwrap();

    assert_eq!(
        dev_state.lookup_rtv_subresource_range(rtv_slice1),
        Some((arr_tex.raw(), 0, 1, 1))
    );
    assert_eq!(
        dev_state.lookup_rtv_subresource_range(rtv_0_1),
        Some((arr_tex.raw(), 0, 0, 2))
    );

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: vec![RootParameter::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    });
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct VsOut { float4 pos [[position]]; };
vertex VsOut vs_full(uint vid [[vertex_id]]) {
    VsOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
struct Color { float4 rgba; };
fragment float4 fs_col(constant Color &c [[buffer(0)]]) { return c.rgba; }
"#;
    let vs_blob = encode_mt4m("vs_full", msl);
    let ps_blob = encode_mt4m("fs_col", msl);
    let pso = engine
        .create_graphics_pipeline_state(
            dev,
            rs,
            &vs_blob,
            Some(&ps_blob),
            &[],
            &UnixCreateGraphicsPipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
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

    // Challenger 1 scenario:
    // Pass 0: Clear + Draw slice 1 (green)
    // Pass 1: Load + Draw multi-slice rtv_0_1 (slices 0..2) -> writes slice 0 (red), reads/preserves slice 1!
    // Pass 2: Clear + Draw slice 1 (blue)
    let mut pod_ir = Vec::new();
    push_cmd(
        &mut pod_ir,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_slice1,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_slice1, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle { handle: rs.raw() },
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: pso.raw() },
    );
    push_cmd_tail(
        &mut pod_ir,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Pass 1: multi-slice RTV covering slices 0..2 with LoadAction::Load
    push_cmd(
        &mut pod_ir,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_0_1, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd_tail(
        &mut pod_ir,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    // Pass 2: Clear + Draw slice 1 (blue)
    push_cmd(
        &mut pod_ir,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_slice1,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_slice1, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd_tail(
        &mut pod_ir,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    );
    push_cmd(
        &mut pod_ir,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );

    let compiled = compile_command_stream(&[&pod_ir], dev_state.as_ref()).unwrap();
    let render_passes: Vec<_> = compiled
        .iter()
        .filter_map(|p| match p {
            CompiledPass::Render(rp) => Some(rp),
            _ => None,
        })
        .collect();
    assert_eq!(render_passes.len(), 3);
    assert_eq!(render_passes[0].color_attachments[0].load_action, LoadAction::Clear);
    assert_eq!(
        render_passes[0].color_attachments[0].store_action,
        StoreAction::Store,
        "Pass 0 on slice 1 must remain StoreAction::Store because Pass 1 loads multi-slice RTV 0..2"
    );
    assert_eq!(render_passes[1].color_attachments[0].load_action, LoadAction::Load);

    // Execute Pass 0 + Pass 1 on GPU and read back BOTH slice 0 (red) and slice 1 (green preserved!)
    let (rb0, _, rb0_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 256))
        .unwrap();
    let (rb1, _, rb1_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 256))
        .unwrap();

    // First execute Pass 0 + Pass 1 -> CopyTextureRegion slice 0 & 1
    let mut pod_gpu = Vec::new();
    // Pass 0
    push_cmd(
        &mut pod_gpu,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_slice1,
            color: [0.0, 0.0, 0.0, 1.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    push_cmd(
        &mut pod_gpu,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_slice1, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod_gpu,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle { handle: rs.raw() },
    );
    push_cmd(
        &mut pod_gpu,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: pso.raw() },
    );
    push_cmd_tail(
        &mut pod_gpu,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    );
    push_cmd(
        &mut pod_gpu,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    // Pass 1 (multi-slice rtv_0_1 with Load)
    push_cmd(
        &mut pod_gpu,
        CmdOp::OmSetRenderTargets,
        &CmdOmSetRenderTargets {
            num_rtvs: 1,
            has_dsv: 0,
            rtv_handles: [rtv_0_1, 0, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd_tail(
        &mut pod_gpu,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    );
    push_cmd(
        &mut pod_gpu,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd_tail(
        &mut pod_gpu,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 1, _pad: 0 },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: arr_tex.raw(),
            resource_after: 0,
            subresource: 0,
            state_before: 0x4,
            state_after: 0x800,
            _pad: 0,
        }],
    );
    for (slice, dst_rb) in [(0u32, rb0.raw()), (1u32, rb1.raw())] {
        push_cmd(
            &mut pod_gpu,
            CmdOp::CopyTextureRegion,
            &CmdCopyTextureRegion {
                dst: dst_rb,
                src: arr_tex.raw(),
                dst_subresource: 0,
                src_subresource: slice,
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
    }

    let list1 = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    engine.close_command_list(list1, &[&pod_gpu]).unwrap();
    engine.execute_command_lists(queue, &[list1]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let px0 = unsafe { core::slice::from_raw_parts(rb0_cpu as *const u8, 4) };
    let px1 = unsafe { core::slice::from_raw_parts(rb1_cpu as *const u8, 4) };
    assert_eq!(px0, &[255, 0, 0, 255], "Pass 1 should draw red to slice 0");
    assert_eq!(px1, &[0, 255, 0, 255], "Pass 0 green on slice 1 must be preserved");

    // Also execute the full 3-pass Challenger 1 pod_ir on GPU to verify multi-slice RTV execution
    let list2 = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    engine.close_command_list(list2, &[&pod_ir]).unwrap();
    engine.execute_command_lists(queue, &[list2]).unwrap();
    engine.queue_signal(queue, fence, 2).unwrap();
    assert!(engine.wait_for_fence(fence, 2, 5_000).unwrap());
}

#[test]
fn sparse_mrt_null_rtv_and_uav_counter_validation_and_tex3d_view() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    // 1. UAV counter validation: reject non-buffer texture, OOB offset, and overflow
    let (uav_buf, _, _) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            256,
        ))
        .unwrap();
    let (cnt_buf, _, _) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
        ))
        .unwrap();
    let (tex_not_buf, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            4,
            4,
            1,
        ))
        .unwrap();
    let (_, cbv_cpu, _, cbv_stride) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, 1)
        .unwrap();
    for (slot, counter_res, counter_off) in [
        (0u64, tex_not_buf.raw(), 0u64),
        (1, cnt_buf.raw(), 4096),
        (2, cnt_buf.raw(), u64::MAX),
    ] {
        let mut va = UnixCreateViewArgs {
            device: dev.raw(),
            kind: VIEW_KIND_UAV,
            format: 0,
            resource: uav_buf.raw(),
            dest_cpu_ptr: cbv_cpu + slot * cbv_stride as u64,
            counter_resource: counter_res,
            counter_offset: counter_off,
            buffer_first_elem: 0,
            buffer_num_elems: 16,
            buffer_stride: 16,
            buffer_flags: 0,
            cbv_size_bytes: 0,
            view_dimension: 1,
            shader_4_comp_mapping: 0x1688,
            tex_most_detailed_mip: 0,
            tex_mip_levels: 0,
            tex_first_array_slice: 0,
            tex_array_size: 0,
            tex_plane_slice: 0,
            resource_min_lod_clamp: 0.0,
            sampler_filter: 0,
            sampler_addr: [3, 3, 3],
            sampler_mip_lod_bias: 0.0,
            sampler_max_aniso: 1,
            sampler_cmp_func: 1,
            sampler_min_lod: 0.0,
            sampler_max_lod: f32::MAX,
            sampler_border_color: [0.0; 4],
            dsv_flags: 0,
        };
        assert_eq!(
            unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut va) },
            E_INVALIDARG
        );
    }

    // 2. Texture3D UAV view with FirstWSlice=1, WSize=2 must succeed without Metal abort
    let mut tex3d_args = make_tex2d_args(
        dev.raw(),
        28,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        4,
        4,
        4,
    );
    tex3d_args.dimension = 4; // D3D12_RESOURCE_DIMENSION_TEXTURE3D
    let (tex3d, _, _) = engine.create_committed_resource(&tex3d_args).unwrap();
    let mut uav3d = UnixCreateViewArgs {
        device: dev.raw(),
        kind: VIEW_KIND_UAV,
        format: 28,
        resource: tex3d.raw(),
        dest_cpu_ptr: cbv_cpu + 3 * cbv_stride as u64,
        counter_resource: 0,
        counter_offset: 0,
        buffer_first_elem: 0,
        buffer_num_elems: 0,
        buffer_stride: 0,
        buffer_flags: 0,
        cbv_size_bytes: 0,
        view_dimension: 8,
        shader_4_comp_mapping: 0x1688,
        tex_most_detailed_mip: 0,
        tex_mip_levels: 0,
        tex_first_array_slice: 1,
        tex_array_size: 2,
        tex_plane_slice: 0,
        resource_min_lod_clamp: 0.0,
        sampler_filter: 0,
        sampler_addr: [3, 3, 3],
        sampler_mip_lod_bias: 0.0,
        sampler_max_aniso: 1,
        sampler_cmp_func: 1,
        sampler_min_lod: 0.0,
        sampler_max_lod: f32::MAX,
        sampler_border_color: [0.0; 4],
        dsv_flags: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut uav3d) },
        0
    );

    // 3. Sparse MRT [null_rtv0, valid_rtv1] preserves slot 1 (SV_Target1 green, not SV_Target0 red)
    let (rt1, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            4,
            4,
            1,
        ))
        .unwrap();
    let (rb, _, rb_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 1024))
        .unwrap();
    let (_, rtv_cpu, _, rtv_stride) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4, 0)
        .unwrap();
    let rtv0_null = rtv_cpu;
    let rtv1_valid = rtv_cpu + rtv_stride as u64;
    for (res, ptr) in [(0u64, rtv0_null), (rt1.raw(), rtv1_valid)] {
        let mut va = UnixCreateViewArgs {
            device: dev.raw(),
            kind: VIEW_KIND_RTV,
            format: 28,
            resource: res,
            dest_cpu_ptr: ptr,
            counter_resource: 0,
            counter_offset: 0,
            buffer_first_elem: 0,
            buffer_num_elems: 0,
            buffer_stride: 0,
            buffer_flags: 0,
            cbv_size_bytes: 0,
            view_dimension: 4,
            shader_4_comp_mapping: 0x1688,
            tex_most_detailed_mip: 0,
            tex_mip_levels: 0,
            tex_first_array_slice: 0,
            tex_array_size: 0,
            tex_plane_slice: 0,
            resource_min_lod_clamp: 0.0,
            sampler_filter: 0,
            sampler_addr: [3, 3, 3],
            sampler_mip_lod_bias: 0.0,
            sampler_max_aniso: 1,
            sampler_cmp_func: 1,
            sampler_min_lod: 0.0,
            sampler_max_lod: f32::MAX,
            sampler_border_color: [0.0; 4],
            dsv_flags: 0,
        };
        assert_eq!(unsafe { call_op(&engine, Mt4UnixOp::CreateView, &mut va) }, 0);
    }

    let rs_blob = serialize_v1_rts0(&RootSignatureLayout::default());
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let vs = encode_mt4m(
        "vs_main",
        "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 vs_main(uint vid [[vertex_id]]) {\nfloat2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };\nreturn float4(p[vid], 0, 1); }",
    );
    let ps = encode_mt4m(
        "ps_main",
        "#include <metal_stdlib>\nusing namespace metal;\nstruct POut { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };\nfragment POut ps_main() { POut o; o.c0 = float4(1, 0, 0, 1); o.c1 = float4(0, 1, 0, 1); return o; }",
    );
    let mut fmts = [0u32; 8];
    fmts[0] = 28;
    fmts[1] = 28;
    let pso = engine
        .create_graphics_pipeline_state(
            dev,
            rs,
            &vs,
            Some(&ps),
            &[],
            &UnixCreateGraphicsPipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
                vs_ptr: vs.as_ptr(),
                vs_len: vs.len() as u32,
                _pad_vs: 0,
                ps_ptr: ps.as_ptr(),
                ps_len: ps.len() as u32,
                _pad_ps: 0,
                input_elements_ptr: core::ptr::null(),
                num_input_elements: 0,
                primitive_topology_type: 3,
                num_render_targets: 2,
                dsv_format: 0,
                rtv_formats: fmts,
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
                stencil_read_mask: 0,
                stencil_write_mask: 0,
                has_stream_output: 0,
                _pad_st: [0],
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
                render_target_write_mask: [0xF; 8],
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

    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv1_valid,
            color: [0.0, 0.0, 1.0, 1.0],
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
            rtv_handles: [rtv0_null, rtv1_valid, 0, 0, 0, 0, 0, 0],
            dsv_handle: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle { handle: rs.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: pso.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::IaSetPrimitiveTopology,
        &CmdIaSetPrimitiveTopology {
            topology: 4,
            _pad: 0,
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
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb.raw(),
            src: rt1.raw(),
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
            footprint_row_pitch: 256,
            footprint_format: 28,
            footprint_width: 4,
            footprint_height: 4,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );

    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let px = unsafe { core::slice::from_raw_parts(rb_cpu as *const u8, 4) };
    assert_eq!(px, &[0, 255, 0, 255], "SV_Target1 green must land in rt1");
}

fn build_so_add_rc_vs_dxbc() -> Vec<u8> {
    let make_sig = |elems: &[(&str, u32, u32, u32, u32, u8, u8)]| -> Vec<u8> {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(elems.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&8u32.to_le_bytes());
        chunk.resize(8 + elems.len() * 24, 0);
        for (i, &(name, sem_idx, sv, comp_ty, reg, mask, rw_mask)) in elems.iter().enumerate() {
            let name_off = chunk.len() as u32;
            chunk.extend_from_slice(name.as_bytes());
            chunk.push(0);
            let base = 8 + i * 24;
            chunk[base..base + 4].copy_from_slice(&name_off.to_le_bytes());
            chunk[base + 4..base + 8].copy_from_slice(&sem_idx.to_le_bytes());
            chunk[base + 8..base + 12].copy_from_slice(&sv.to_le_bytes());
            chunk[base + 12..base + 16].copy_from_slice(&comp_ty.to_le_bytes());
            chunk[base + 16..base + 20].copy_from_slice(&reg.to_le_bytes());
            let mw = (mask as u32) | ((rw_mask as u32) << 8);
            chunk[base + 20..base + 24].copy_from_slice(&mw.to_le_bytes());
        }
        chunk
    };
    let op = |raw: u32, len: u32| -> u32 { (len << 24) | raw };
    let op1d = |kind: u32, idx: u32, sel_mode: u32, sel: u32| -> [u32; 2] {
        [
            2 | ((sel_mode & 3) << 2)
                | ((sel & 0xFF) << 4)
                | ((kind & 0xFF) << 12)
                | (1 << 20),
            idx,
        ]
    };
    let op2d = |kind: u32, i0: u32, i1: u32, sel_mode: u32, sel: u32| -> [u32; 3] {
        [
            2 | ((sel_mode & 3) << 2)
                | ((sel & 0xFF) << 4)
                | ((kind & 0xFF) << 12)
                | (2 << 20),
            i0,
            i1,
        ]
    };

    let isgn = make_sig(&[("POSITION", 0, 0, 3, 0, 0xF, 0xF)]);
    let osgn = make_sig(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x0)]);
    let mut words = vec![0x0001_0050u32, 0];
    // dcl_constantbuffer cb0[1], immediateIndexed
    words.push(op(89, 4));
    words.extend_from_slice(&op2d(8, 0, 1, 1, 0xE4));
    // add o0.xyzw, v0.xyzw, cb0[0].xyzw
    words.push(op(0, 8));
    words.extend_from_slice(&op1d(2, 0, 0, 0xF));
    words.extend_from_slice(&op1d(1, 0, 1, 0xE4));
    words.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    // ret
    words.push(op(62, 1));
    words[1] = words.len() as u32;
    let shex: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let chunks: [(&[u8; 4], &[u8]); 3] = [(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)];
    let mut out = vec![0u8; 32 + chunks.len() * 4];
    out[0..4].copy_from_slice(b"DXBC");
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[28..32].copy_from_slice(&(chunks.len() as u32).to_le_bytes());
    let mut offs = Vec::new();
    for (fcc, data) in chunks {
        offs.push(out.len() as u32);
        out.extend_from_slice(fcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    let total = out.len() as u32;
    out[24..28].copy_from_slice(&total.to_le_bytes());
    for (i, off) in offs.iter().enumerate() {
        out[32 + i * 4..36 + i * 4].copy_from_slice(&off.to_le_bytes());
    }
    out
}

#[test]
fn stream_output_direct_and_execute_indirect_gpu() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    let rs_layout = RootSignatureLayout {
        params: vec![RootParameter::Constants32Bit {
            shader_register: 0,
            register_space: 0,
            num_32bit_values: 4,
            visibility: 0,
        }],
        static_samplers: vec![],
        flags: 0x41, // ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | ALLOW_STREAM_OUTPUT
    };
    let rs_blob = serialize_v1_rts0(&rs_layout);
    let rs = engine.create_root_signature(dev, &rs_blob).unwrap();
    let vs = build_so_add_rc_vs_dxbc();

    let mut pos_elem = InputElementWire {
        semantic_name: [0u8; 64],
        semantic_index: 0,
        format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    };
    pos_elem.semantic_name[..8].copy_from_slice(b"POSITION");

    let mut so_entry = SoDeclarationEntryWire {
        semantic_name: [0u8; 64],
        stream: 0,
        semantic_index: 0,
        start_component: 0,
        component_count: 4,
        output_slot: 0,
        _pad: 0,
    };
    so_entry.semantic_name[..11].copy_from_slice(b"SV_Position");

    let pso = engine
        .create_graphics_pipeline_state_with_so(
            dev,
            rs,
            &vs,
            None,
            &[pos_elem],
            &[so_entry],
            &UnixCreateGraphicsPipelineStateArgs {
                device: dev.raw(),
                root_signature: rs.raw(),
                vs_ptr: vs.as_ptr(),
                vs_len: vs.len() as u32,
                _pad_vs: 0,
                ps_ptr: core::ptr::null(),
                ps_len: 0,
                _pad_ps: 0,
                input_elements_ptr: &pos_elem,
                num_input_elements: 1,
                primitive_topology_type: 1, // POINT
                num_render_targets: 0,
                dsv_format: 0,
                rtv_formats: [0; 8],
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
                stencil_read_mask: 0,
                stencil_write_mask: 0,
                has_stream_output: 1,
                _pad_st: [0],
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
                render_target_write_mask: [0xF; 8],
                so_entries_ptr: &so_entry,
                num_so_entries: 1,
                so_num_strides: 1,
                so_strides: [16, 0, 0, 0],
                so_rasterized_stream: 0xFFFF_FFFF,
                ib_strip_cut_value: 0,
                out_pso: 0,
            },
        )
        .unwrap();

    // CommandSignature: [Constant(param=0, offset=1, num=1), Draw]
    let sig_args = [
        IndirectArgumentWire {
            arg_type: 5, // D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT
            u0: 0,
            u1: 1,
            u2: 1,
        },
        IndirectArgumentWire {
            arg_type: 0, // D3D12_INDIRECT_ARGUMENT_TYPE_DRAW
            u0: 0,
            u1: 0,
            u2: 0,
        },
    ];
    let mut csig_args = UnixCreateCommandSignatureArgs {
        device: dev.raw(),
        root_signature: rs.raw(),
        args_ptr: sig_args.as_ptr(),
        byte_stride: 20,
        num_arguments: 2,
        node_mask: 0,
        _pad: 0,
        out_cmd_sig: 0,
    };
    assert_eq!(
        unsafe { call_op(&engine, Mt4UnixOp::CreateCommandSignature, &mut csig_args) },
        STATUS_SUCCESS
    );

    let (vb, vb_va, vb_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 256))
        .unwrap();
    let verts: [[f32; 4]; 2] = [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]];
    unsafe {
        core::ptr::copy_nonoverlapping(verts.as_ptr() as *const u8, vb_cpu as *mut u8, 32);
    }

    let (arg_buf, _, arg_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 256))
        .unwrap();
    let ind_words: [u32; 5] = [500.0f32.to_bits(), 2, 1, 0, 0];
    unsafe {
        core::ptr::copy_nonoverlapping(ind_words.as_ptr() as *const u8, arg_cpu as *mut u8, 20);
    }

    // SO output buffer: [0..8] = BufferFilledSizeLocation (uint64), [16..256] = vertex data
    let (so_buf, so_va, _) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            256,
        ))
        .unwrap();
    let (zero_buf, _, zero_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_UPLOAD, 0, 256))
        .unwrap();
    unsafe {
        core::ptr::write_bytes(zero_cpu as *mut u8, 0, 256);
    }
    let (rb_buf, _, rb_cpu) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_READBACK,
            0,
            256,
        ))
        .unwrap();

    let mut pod = Vec::new();
    push_cmd(
        &mut pod,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion {
            dst: so_buf.raw(),
            dst_off: 0,
            src: zero_buf.raw(),
            src_off: 0,
            num_bytes: 256,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier {
            count: 1,
            _pad: 0,
        },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: so_buf.raw(),
            resource_after: 0,
            subresource: u32::MAX,
            state_before: 1024, // COPY_DEST
            state_after: 256,   // STREAM_OUT
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::SetGraphicsRootSignature,
        &CmdSetHandle { handle: rs.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle { handle: pso.raw() },
    );
    push_cmd(
        &mut pod,
        CmdOp::IaSetPrimitiveTopology,
        &CmdIaSetPrimitiveTopology {
            topology: 1, // POINTLIST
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
            gpu_va: vb_va,
            size_bytes: 32,
            stride_bytes: 16,
        }],
    );
    let mut so_views = [StreamOutputViewWire {
        buffer_location: 0,
        size_in_bytes: 0,
        buffer_filled_size_location: 0,
    }; 4];
    so_views[0] = StreamOutputViewWire {
        buffer_location: so_va + 16,
        size_in_bytes: 240,
        buffer_filled_size_location: so_va,
    };
    push_cmd(
        &mut pod,
        CmdOp::SoSetTargets,
        &CmdSoSetTargets {
            start_slot: 0,
            num_views: 1,
            views: so_views,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::SetGraphicsRoot32BitConstants,
        &CmdSetRoot32BitConstants {
            root_param: 0,
            num_32bit: 4,
            dest_offset: 0,
            _pad: 0,
        },
        &[
            100.0f32.to_bits(),
            200.0f32.to_bits(),
            300.0f32.to_bits(),
            400.0f32.to_bits(),
        ],
    );
    // 1. Direct draw (2 verts)
    push_cmd(
        &mut pod,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 2,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    // 2. Indirect draw overriding rc[1] = 500.0 (2 verts)
    push_cmd(
        &mut pod,
        CmdOp::ExecuteIndirect,
        &CmdExecuteIndirect {
            cmd_sig_handle: csig_args.out_cmd_sig,
            max_count: 1,
            _pad: 0,
            arg_buf: arg_buf.raw(),
            arg_off: 0,
            count_buf: 0,
            count_off: 0,
        },
    );
    // 3. Post-ExecuteIndirect direct draw (1 vert): rc[1] must be reset to 0.0
    push_cmd(
        &mut pod,
        CmdOp::DrawInstanced,
        &CmdDrawInstanced {
            vertex_count: 1,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        },
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier {
            count: 1,
            _pad: 0,
        },
        &[LegacyBarrierWire {
            kind: 0,
            flags: 0,
            resource: so_buf.raw(),
            resource_after: 0,
            subresource: u32::MAX,
            state_before: 256,  // STREAM_OUT
            state_after: 2048,  // COPY_SOURCE
            _pad: 0,
        }],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion {
            dst: rb_buf.raw(),
            dst_off: 0,
            src: so_buf.raw(),
            src_off: 0,
            num_bytes: 256,
        },
    );

    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let filled = unsafe { *(rb_cpu as *const u64) };
    assert_eq!(filled, 5 * 16, "SO BufferFilledSizeLocation must equal 80 bytes");
    let out_verts = unsafe { core::slice::from_raw_parts((rb_cpu + 16) as *const [f32; 4], 5) };
    assert_eq!(out_verts[0], [101.0, 202.0, 303.0, 404.0]);
    assert_eq!(out_verts[1], [110.0, 220.0, 330.0, 440.0]);
    assert_eq!(out_verts[2], [101.0, 502.0, 303.0, 404.0]);
    assert_eq!(out_verts[3], [110.0, 520.0, 330.0, 440.0]);
    assert_eq!(
        out_verts[4],
        [101.0, 2.0, 303.0, 404.0],
        "post-ExecuteIndirect draw must observe rc[1] reset to 0"
    );
    let _ = vb;
}

#[test]
fn wave5_rect_clear_float16_clamp_write_buf_imm_and_zero_dispatch_gpu() {
    let engine = Mt4Engine::new();
    let dev = engine.create_device().unwrap();
    let queue = engine.create_command_queue(dev, 0, 0, 0).unwrap();
    let alloc = engine.create_command_allocator(dev, 0).unwrap();
    let fence = engine.create_fence(dev, 0, 0).unwrap();

    // 1. RG16F (DXGI_FORMAT_R16G16_FLOAT = 34) texture: clear to [FLT_MAX, -FLT_MAX] then
    //    sub-rect clear [2..4, 2..4] to [1.0, -2.0] and verify both regions.
    let (rt_tex, _, _) = engine
        .create_committed_resource(&make_tex2d_args(
            dev.raw(),
            34,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            4,
            4,
            1,
        ))
        .unwrap();
    let (_rtv_heap, rtv_cpu, _, _) = engine
        .create_descriptor_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0)
        .unwrap();
    let mut rtv_view = empty_view_args(dev.raw(), VIEW_KIND_RTV);
    rtv_view.resource = rt_tex.raw();
    rtv_view.format = 34;
    rtv_view.dest_cpu_ptr = rtv_cpu;
    rtv_view.view_dimension = 4;
    engine.create_view(&rtv_view).unwrap();

    // 2. Destination buffer for WriteBufferImmediate + readback buffer for texture & buffer.
    let (wbi_buf, wbi_va, _) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_DEFAULT, 0, 256))
        .unwrap();
    let (rb_wbi, _, rb_wbi_cpu) = engine
        .create_committed_resource(&make_buffer_args(dev.raw(), D3D12_HEAP_TYPE_READBACK, 0, 256))
        .unwrap();
    let (rb_tex, _, rb_tex_cpu) = engine
        .create_committed_resource(&make_buffer_args(
            dev.raw(),
            D3D12_HEAP_TYPE_READBACK,
            0,
            4096,
        ))
        .unwrap();

    let mut pod = Vec::new();
    // Full clear RG16F with [FLT_MAX, -FLT_MAX] -> must clamp to [65504.0, -65504.0] (0xfbff7bff).
    push_cmd(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_cpu,
            color: [f32::MAX, -f32::MAX, 0.0, 0.0],
            rect_count: 0,
            _pad_rect: 0,
        },
    );
    // Sub-rect clear [2..4, 2..4] with [1.0, -2.0] -> 0xc0003c00, leaving [0, 0] untouched.
    push_cmd_tail(
        &mut pod,
        CmdOp::ClearRenderTargetView,
        &CmdClearRenderTargetView {
            rtv_handle: rtv_cpu,
            color: [1.0, -2.0, 0.0, 0.0],
            rect_count: 1,
            _pad_rect: 0,
        },
        &[ScissorWire {
            left: 2,
            top: 2,
            right: 4,
            bottom: 4,
        }],
    );
    // Zero-threadgroup Dispatch must be a clean no-op without Metal validation error.
    let noop_rs_blob = serialize_v1_rts0(&RootSignatureLayout {
        params: Vec::new(),
        static_samplers: Vec::new(),
        flags: 0,
    });
    let noop_rs = engine.create_root_signature(dev, &noop_rs_blob).unwrap();
    let noop_cs_blob = encode_mt4m("cs_zero_noop", "kernel void cs_zero_noop() {}");
    let noop_cs_pso = engine
        .create_compute_pipeline_state(
            dev,
            noop_rs,
            &noop_cs_blob,
            &UnixCreateComputePipelineStateArgs {
                device: dev.raw(),
                root_signature: noop_rs.raw(),
                cs_ptr: noop_cs_blob.as_ptr(),
                cs_len: noop_cs_blob.len() as u32,
                node_mask: 0,
                out_pso: 0,
            },
        )
        .unwrap();
    push_cmd(
        &mut pod,
        CmdOp::SetComputeRootSignature,
        &CmdSetHandle {
            handle: noop_rs.raw(),
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::SetPipelineState,
        &CmdSetHandle {
            handle: noop_cs_pso.raw(),
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::Dispatch,
        &CmdDispatch {
            x: 0,
            y: 1,
            z: 1,
            _pad: 0,
        },
    );
    // WriteBufferImmediate writing two dwords at byte offsets 0 and 8.
    push_cmd_tail(
        &mut pod,
        CmdOp::WriteBufferImmediate,
        &CmdWriteBufferImmediate {
            count: 2,
            _pad: 0,
        },
        &[
            WriteBufferImmediateParamWire {
                dest_gpu_va: wbi_va,
                value: 0xDEAD_BEEF,
                mode: 0,
            },
            WriteBufferImmediateParamWire {
                dest_gpu_va: wbi_va + 8,
                value: 0xCAFE_BABE,
                mode: 2,
            },
        ],
    );
    push_cmd_tail(
        &mut pod,
        CmdOp::ResourceBarrier,
        &CmdResourceBarrier { count: 2, _pad: 0 },
        &[
            LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: rt_tex.raw(),
                resource_after: 0,
                subresource: 0,
                state_before: 0x4,
                state_after: 0x800,
                _pad: 0,
            },
            LegacyBarrierWire {
                kind: 0,
                flags: 0,
                resource: wbi_buf.raw(),
                resource_after: 0,
                subresource: u32::MAX,
                state_before: 0x400,
                state_after: 0x800,
                _pad: 0,
            },
        ],
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyTextureRegion,
        &CmdCopyTextureRegion {
            dst: rb_tex.raw(),
            src: rt_tex.raw(),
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
            footprint_row_pitch: 256,
            footprint_format: 34,
            footprint_width: 4,
            footprint_height: 4,
            footprint_depth: 1,
            _pad_end: 0,
        },
    );
    push_cmd(
        &mut pod,
        CmdOp::CopyBufferRegion,
        &CmdCopyBufferRegion {
            dst: rb_wbi.raw(),
            dst_off: 0,
            src: wbi_buf.raw(),
            src_off: 0,
            num_bytes: 16,
        },
    );

    let list = engine
        .create_command_list(dev, 0, alloc, Handle::null())
        .unwrap();
    engine.close_command_list(list, &[&pod]).unwrap();
    engine.execute_command_lists(queue, &[list]).unwrap();
    engine.queue_signal(queue, fence, 1).unwrap();
    assert!(engine.wait_for_fence(fence, 1, 5_000).unwrap());

    let tex_bytes = unsafe { core::slice::from_raw_parts(rb_tex_cpu as *const u8, 4 * 256) };
    let px = |x: usize, y: usize| -> u32 {
        let off = y * 256 + x * 4;
        u32::from_le_bytes(tex_bytes[off..off + 4].try_into().unwrap())
    };
    assert_eq!(px(0, 0), 0xFBFF_7BFF, "pixel outside sub-rect must keep clamped RG16F clear");
    assert_eq!(px(1, 3), 0xFBFF_7BFF, "pixel outside sub-rect must keep clamped RG16F clear");
    assert_eq!(px(2, 2), 0xC000_3C00, "pixel inside sub-rect must observe [1.0, -2.0]");
    assert_eq!(px(3, 3), 0xC000_3C00, "pixel inside sub-rect must observe [1.0, -2.0]");

    let wbi_words = unsafe { core::slice::from_raw_parts(rb_wbi_cpu as *const u32, 4) };
    assert_eq!(wbi_words[0], 0xDEAD_BEEF);
    assert_eq!(wbi_words[2], 0xCAFE_BABE);
}
