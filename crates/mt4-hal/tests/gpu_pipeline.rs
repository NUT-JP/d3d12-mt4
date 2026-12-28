use std::time::{SystemTime, UNIX_EPOCH};

use mt4_hal::*;

fn assert_send_sync<T: Send + Sync>() {}
fn assert_send<T: Send>() {}

#[test]
fn hal_thread_safety_traits() {
    assert_send_sync::<Mt4Device>();
    assert_send_sync::<Mt4CommandQueue>();
    assert_send_sync::<Mt4Compiler>();
    assert_send_sync::<Mt4Archive>();
    assert_send_sync::<Mt4PipelineDataSetSerializer>();
    assert_send_sync::<Mt4Buffer>();
    assert_send_sync::<Mt4Texture>();
    assert_send_sync::<Mt4SamplerState>();
    assert_send_sync::<Mt4DepthStencilState>();
    assert_send_sync::<Mt4RenderPipeline>();
    assert_send_sync::<Mt4ComputePipeline>();
    assert_send_sync::<Mt4SharedEvent>();
    assert_send_sync::<Mt4Fence>();
    assert_send_sync::<Mt4ResidencySet>();
    assert_send_sync::<Mt4CounterHeap>();

    assert_send::<Mt4CommandAllocator>();
    assert_send::<Mt4CommandBuffer>();
    assert_send::<Mt4ArgumentTable>();
}

#[test]
fn gpu_compute_copy_render_readback_roundtrip() {
    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let queue = dev.new_command_queue(Some("test_q")).expect("queue");
    let mut alloc = dev.new_command_allocator(Some("test_alloc")).expect("alloc");
    let mut cmd_buf = dev.new_command_buffer().expect("cmd_buf");
    let event = dev.new_shared_event().expect("shared_event");
    let compiler = dev.new_compiler(None, Some("test_compiler")).expect("compiler");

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
    // Little-endian RGBA8Unorm: byte0=R, byte1=G, byte2=B, byte3=A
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

fragment float4 fs_copy_tint(
    VsOut in [[stage_in]],
    texture2d<float> src_tex [[texture(0)]])
{
    uint2 coord = clamp(uint2(in.uv * 4.0), uint2(0), uint2(3));
    float4 c = src_tex.read(coord);
    // Add +0.25 (~64/255) to blue channel to prove fragment shader ran on copied texture.
    return float4(c.r, c.g, min(1.0, c.b + 64.0 / 255.0), c.a);
}
"#;

    let lib = compiler
        .new_library_with_source(msl, Some("pipeline_test"))
        .expect("compile MSL library");
    let compute_pso = compiler
        .new_compute_pipeline(&lib, "fill_rgba", &[])
        .expect("compute PSO");

    let render_pso = compiler
        .new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &lib,
                vertex_function: "vs_quad",
                fragment_library: Some(&lib),
                fragment_function: Some("fs_copy_tint"),
                color_attachments: vec![RenderColorAttachmentDesc {
                    pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                    ..Default::default()
                }],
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
                label: Some("quad_pso"),
            },
            &[],
        )
        .expect("render PSO");

    // 4x4 RGBA8 = 64 bytes
    let gpu_buf = dev
        .new_buffer(64, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)
        .expect("gpu_buf");
    let readback_buf = dev
        .new_buffer(64, Mt4ResourceOptions::STORAGE_MODE_SHARED)
        .expect("readback_buf");

    // Fullscreen quad (2 triangles = 6 vertices), each vertex = [x, y, u, v] (16 bytes)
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
    let vb = dev
        .new_buffer_with_bytes(vb_bytes, Mt4ResourceOptions::STORAGE_MODE_SHARED)
        .expect("vb");

    let src_tex = dev
        .new_texture(&TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width: 4,
            height: 4,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::SHADER_READ | Mt4TextureUsage::RENDER_TARGET,
            ..Default::default()
        })
        .expect("src_tex");

    let rt_tex = dev
        .new_texture(&TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width: 4,
            height: 4,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::RENDER_TARGET | Mt4TextureUsage::SHADER_READ,
            ..Default::default()
        })
        .expect("rt_tex");

    let res_set = dev
        .new_residency_set(8, Some("test_res_set"))
        .expect("residency set");
    res_set.add_allocations(&[&gpu_buf, &readback_buf, &vb, &src_tex, &rt_tex]);
    res_set.commit();
    assert!(res_set.allocation_count() >= 5);
    queue.add_residency_set(&res_set);

    let mut arg_table = dev
        .new_argument_table(&ArgumentTableDescriptor {
            max_buffer_bind_count: 31,
            max_texture_bind_count: 128,
            max_sampler_state_bind_count: 16,
            initialize_bindings: true,
            support_attribute_strides: true,
            label: Some("test_args".to_string()),
        })
        .expect("argument table");
    arg_table.set_address(gpu_buf.gpu_address(), 0);
    arg_table.set_address_with_stride(vb.gpu_address(), 16, 16);
    arg_table.set_texture(&src_tex, 0);

    cmd_buf.begin(&mut alloc);
    cmd_buf.use_residency_set(&res_set);

    // Pass 1: Compute write -> Intra-encoder barrier -> Blit copy buffer to src_tex
    {
        let mut comp = cmd_buf.compute_encoder().expect("compute encoder 1");
        comp.set_pipeline_state(&compute_pso);
        comp.set_argument_table(Some(&arg_table));
        comp.dispatch_threads(
            Mt4Size { width: 4, height: 4, depth: 1 },
            Mt4Size { width: 4, height: 4, depth: 1 },
        );
        assert!(comp.stages().0 & Mt4Stages::DISPATCH.0 != 0);
        comp.barrier_after_encoder_stages(
            Mt4Stages::DISPATCH,
            Mt4Stages::BLIT,
            Mt4VisibilityOptions::DEVICE,
        );
        comp.copy_buffer_to_texture(
            &gpu_buf,
            0,
            16,
            64,
            Mt4Size { width: 4, height: 4, depth: 1 },
            &src_tex,
            0,
            0,
            Mt4Origin { x: 0, y: 0, z: 0 },
        );
        comp.end();
    }

    // Pass 2: Render pass reads src_tex -> writes rt_tex
    {
        let rp = RenderPassDesc {
            color_attachments: vec![ColorAttachmentPassDesc {
                texture: Some(&rt_tex),
                level: 0,
                slice: 0,
                depth_plane: 0,
                load_action: Mt4LoadAction::Clear,
                store_action: Mt4StoreAction::Store,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            render_target_width: 4,
            render_target_height: 4,
            ..Default::default()
        };
        let mut ren = cmd_buf.render_encoder(&rp).expect("render encoder");
        ren.barrier_after_queue_stages(
            Mt4Stages::BLIT,
            Mt4Stages::FRAGMENT,
            Mt4VisibilityOptions::DEVICE,
        );
        ren.set_pipeline_state(&render_pso);
        ren.set_viewport(Mt4Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 4.0,
            height: 4.0,
            z_near: 0.0,
            z_far: 1.0,
        });
        ren.set_scissor_rect(Mt4ScissorRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        });
        ren.set_argument_table(
            Some(&arg_table),
            Mt4RenderStages::VERTEX | Mt4RenderStages::FRAGMENT,
        );
        ren.draw_primitives(Mt4PrimitiveType::Triangle, 0, 6, 1, 0);
        // Deliberately test implicit Drop calling endEncoding here!
    }

    // Pass 3: Compute/Blit encoder copies rt_tex -> readback_buf
    {
        let mut comp = cmd_buf.compute_encoder().expect("compute encoder 2");
        comp.barrier_after_queue_stages(
            Mt4Stages::FRAGMENT,
            Mt4Stages::BLIT,
            Mt4VisibilityOptions::DEVICE,
        );
        comp.copy_texture_to_buffer(
            &rt_tex,
            0,
            0,
            Mt4Origin { x: 0, y: 0, z: 0 },
            Mt4Size { width: 4, height: 4, depth: 1 },
            &readback_buf,
            0,
            16,
            64,
        );
        comp.end();
    }

    cmd_buf.end();
    queue.commit(&[&cmd_buf]);
    queue.signal_event(&event, 1);
    assert!(
        event.wait_until_signaled(1, 5_000),
        "GPU work timed out waiting on MTLSharedEvent"
    );

    let pixels = unsafe { readback_buf.as_slice().expect("shared readback ptr") };
    assert_eq!(pixels.len(), 64);

    for y in 0..4u32 {
        for x in 0..4u32 {
            let idx = ((y * 4 + x) * 4) as usize;
            let r = pixels[idx];
            let g = pixels[idx + 1];
            let b = pixels[idx + 2];
            let a = pixels[idx + 3];
            let exp_r = (0x10 + x * 0x20) as u8;
            let exp_g = (0x20 + y * 0x20) as u8;
            let exp_b = (0x40 + 64) as u8; // 0x80
            assert!(
                r.abs_diff(exp_r) <= 1
                    && g.abs_diff(exp_g) <= 1
                    && b.abs_diff(exp_b) <= 1
                    && a == 255,
                "pixel ({x},{y}) mismatch: got [{r},{g},{b},{a}], expected [{exp_r},{exp_g},{exp_b},255]"
            );
        }
    }

    queue.remove_residency_set(&res_set);
    alloc.reset();
}

#[test]
fn gpu_archive_serializer_and_counter_heap() {
    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let serializer = dev
        .new_pipeline_data_set_serializer(Mt4SerializerConfig::CAPTURE_BINARIES)
        .expect("serializer");
    let compiler = dev
        .new_compiler(Some(&serializer), Some("archive_compiler"))
        .expect("compiler");

    let msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void noop_add(device uint *buf [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    buf[id] += 1u;
}
"#;
    let lib = compiler
        .new_library_with_source(msl, Some("archive_lib"))
        .expect("lib");
    let _pso = compiler
        .new_compute_pipeline(&lib, "noop_add", &[])
        .expect("compute pso");

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let archive_path = std::env::temp_dir().join(format!("mt4_test_{nonce}.mt4archive"));
    serializer
        .flush_to_file(&archive_path)
        .expect("flush archive");
    assert!(archive_path.exists());

    let archive = dev
        .new_archive_with_file(&archive_path)
        .expect("open archive");
    let compiler2 = dev.new_compiler(None, Some("lookup_compiler")).expect("compiler2");
    let _pso2 = compiler2
        .new_compute_pipeline(&lib, "noop_add", &[&archive])
        .expect("lookup archive pipeline");

    let _ = std::fs::remove_file(&archive_path);

    // CounterHeap timestamp sanity
    let entry_size = dev.size_of_counter_heap_entry(Mt4CounterHeapType::Timestamp);
    assert!(entry_size >= 8);
    let counter_heap = dev
        .new_counter_heap(Mt4CounterHeapType::Timestamp, 4)
        .expect("counter heap");
    let queue = dev.new_command_queue(None).expect("queue");
    let mut alloc = dev.new_command_allocator(None).expect("alloc");
    let mut cb = dev.new_command_buffer().expect("cb");
    let ev = dev.new_shared_event().expect("event");

    let fill_buf = dev
        .new_buffer(64, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)
        .unwrap();
    let res_set = dev.new_residency_set(2, None).unwrap();
    res_set.add_allocations(&[&fill_buf]);
    res_set.commit();
    queue.add_residency_set(&res_set);

    cb.begin(&mut alloc);
    cb.use_residency_set(&res_set);
    cb.write_timestamp(&counter_heap, 0);
    let mut comp = cb.compute_encoder().expect("comp");
    comp.fill_buffer(&fill_buf, 0, 64, 0xAA).expect("fill_buffer");
    // Out-of-bounds buffer ops and counter heap ranges must fail cleanly without Metal abort.
    assert!(comp.fill_buffer(&fill_buf, 8, 64, 0xBB).is_err());
    assert!(comp.copy_buffer_to_buffer(&fill_buf, 0, &fill_buf, 8, 64).is_err());
    comp.end();
    assert!(cb
        .resolve_counter_heap(&counter_heap, 0..2, &fill_buf, 1024, None, None)
        .is_err());
    assert!(cb
        .resolve_counter_heap(&counter_heap, 0..10, &fill_buf, 0, None, None)
        .is_err());
    assert!(fill_buf
        .new_texture_buffer(
            Mt4PixelFormat::RGBA8_UNORM,
            4,
            u64::MAX - 15,
            64,
            Mt4TextureUsage::SHADER_READ,
        )
        .is_err());
    let tex9 = dev
        .new_texture(&TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width: 4,
            height: 4,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::RENDER_TARGET,
            ..Default::default()
        })
        .unwrap();
    let nine_colors = (0..9)
        .map(|_| ColorAttachmentPassDesc {
            texture: Some(&tex9),
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: Mt4LoadAction::Load,
            store_action: Mt4StoreAction::Store,
            clear_color: [0.0; 4],
        })
        .collect();
    assert!(cb
        .render_encoder(&RenderPassDesc {
            color_attachments: nine_colors,
            render_target_width: 4,
            render_target_height: 4,
            ..Default::default()
        })
        .is_err());
    cb.write_timestamp(&counter_heap, 1);
    cb.end();
    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000));
    queue.remove_residency_set(&res_set);

    let timestamps = counter_heap.resolve_range_u64(0, 2);
    assert_eq!(timestamps.len(), 2);
    assert!(counter_heap.resolve_range_u64(0, 10).is_empty());
}

#[test]
fn large_batch_residency_and_command_buffer_commit_no_retain_leak() {
    extern "C" {
        fn CFGetRetainCount(cf: *const core::ffi::c_void) -> isize;
    }

    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let queue = dev.new_command_queue(Some("batch_q")).expect("queue");
    let event = dev.new_shared_event().expect("shared_event");

    // 1. Allocate 128 buffers (> 64 stack_buf threshold) and add/remove in a single batch.
    let buffers: Vec<Mt4Buffer> = (0..128)
        .map(|_| {
            dev.new_buffer(256, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)
                .expect("buffer")
        })
        .collect();
    let initial_rcs: Vec<isize> = buffers
        .iter()
        .map(|b| unsafe { CFGetRetainCount(b.raw()) })
        .collect();

    {
        let res_set = dev
            .new_residency_set(128, Some("large_batch_res_set"))
            .expect("residency set");
        let refs: Vec<&dyn Mt4Allocation> = buffers.iter().map(|b| b as &dyn Mt4Allocation).collect();
        res_set.add_allocations(&refs);
        res_set.commit();
        assert_eq!(res_set.allocation_count(), 128);

        res_set.remove_allocations(&refs);
        res_set.commit();
        assert_eq!(res_set.allocation_count(), 0);
    }

    for (i, (buf, &init_rc)) in buffers.iter().zip(&initial_rcs).enumerate() {
        let rc = unsafe { CFGetRetainCount(buf.raw()) };
        assert_eq!(
            rc, init_rc,
            "buffer {i} retain count leaked across >64 residency batch: init={init_rc}, after={rc}"
        );
    }

    // 2. Test use_residency_sets (Metal limits a command buffer to at most 32 residency sets).
    let sets: Vec<Mt4ResidencySet> = (0..16)
        .map(|i| {
            let rs = dev.new_residency_set(1, None).expect("res_set");
            rs.add_allocations(&[&buffers[i]]);
            rs.commit();
            rs
        })
        .collect();
    let set_rcs: Vec<isize> = sets
        .iter()
        .map(|s| unsafe { CFGetRetainCount(s.raw()) })
        .collect();

    // 3. Allocate, record, and commit > 64 (80) command buffers in a single queue.commit batch.
    let mut allocs: Vec<Mt4CommandAllocator> = (0..80)
        .map(|_| dev.new_command_allocator(None).expect("alloc"))
        .collect();
    let mut cmd_bufs: Vec<Mt4CommandBuffer> = (0..80)
        .map(|_| dev.new_command_buffer().expect("cmd_buf"))
        .collect();
    let cb_initial_rcs: Vec<isize> = cmd_bufs
        .iter()
        .map(|cb| unsafe { CFGetRetainCount(cb.raw()) })
        .collect();

    let set_refs: Vec<&Mt4ResidencySet> = sets.iter().collect();
    for (i, (cb, alloc)) in cmd_bufs.iter_mut().zip(allocs.iter_mut()).enumerate() {
        cb.begin(alloc);
        if i == 0 {
            cb.use_residency_sets(&set_refs);
        }
        cb.end();
    }

    {
        let cb_refs: Vec<&Mt4CommandBuffer> = cmd_bufs.iter().collect();
        queue.commit(&cb_refs);
    }
    queue.signal_event(&event, 1);
    assert!(
        event.wait_until_signaled(1, 5_000),
        "80 command buffers commit timed out"
    );

    for (i, (cb, &init_rc)) in cmd_bufs.iter().zip(&cb_initial_rcs).enumerate() {
        let mut rc = unsafe { CFGetRetainCount(cb.raw()) };
        if rc != init_rc {
            for _ in 0..100 {
                std::thread::sleep(std::time::Duration::from_millis(5));
                rc = unsafe { CFGetRetainCount(cb.raw()) };
                if rc == init_rc {
                    break;
                }
            }
        }
        assert_eq!(
            rc, init_rc,
            "cmd_buf {i} retain count leaked across >64 commit batch: init={init_rc}, after={rc}"
        );
    }

    // Drop command buffers before checking residency set retain counts in case CB holds references.
    drop(cmd_bufs);
    for (i, (set, &init_rc)) in sets.iter().zip(&set_rcs).enumerate() {
        let rc = unsafe { CFGetRetainCount(set.raw()) };
        assert_eq!(
            rc, init_rc,
            "residency set {i} retain count leaked across use_residency_sets batch: init={init_rc}, after={rc}"
        );
    }
}

#[test]
fn pipeline_vertex_descriptor_and_color_store_bounds_checks() {
    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let compiler = dev.new_compiler(None, Some("bounds_compiler")).expect("compiler");

    let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct VsOut { float4 pos [[position]]; };
vertex VsOut vs_min(uint vid [[vertex_id]]) {
    VsOut o;
    o.pos = float4(0.0, 0.0, 0.0, 1.0);
    return o;
}
fragment float4 fs_min() { return float4(1.0); }
"#;
    let lib = compiler
        .new_library_with_source(msl, Some("bounds_lib"))
        .expect("lib");

    // 1. > 31 vertex attributes -> HalError::InvalidArgument
    let too_many_attrs = vec![
        VertexAttributeDesc {
            format: Mt4VertexFormat::Float4,
            offset: 0,
            buffer_index: 0,
        };
        32
    ];
    let err = compiler
        .new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &lib,
                vertex_function: "vs_min",
                fragment_library: Some(&lib),
                fragment_function: Some("fs_min"),
                color_attachments: vec![RenderColorAttachmentDesc {
                    pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                    ..Default::default()
                }],
                raster_sample_count: 1,
                rasterization_enabled: true,
                input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
                vertex_attributes: too_many_attrs,
                vertex_layouts: vec![],
                label: None,
            },
            &[],
        )
        .err()
        .expect("expected InvalidArgument for 32 vertex attributes");
    assert!(matches!(err, HalError::InvalidArgument(_)), "unexpected err: {err:?}");

    // 2. attribute.buffer_index >= 31 -> HalError::InvalidArgument
    let err = compiler
        .new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &lib,
                vertex_function: "vs_min",
                fragment_library: Some(&lib),
                fragment_function: Some("fs_min"),
                color_attachments: vec![RenderColorAttachmentDesc {
                    pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                    ..Default::default()
                }],
                raster_sample_count: 1,
                rasterization_enabled: true,
                input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
                vertex_attributes: vec![VertexAttributeDesc {
                    format: Mt4VertexFormat::Float4,
                    offset: 0,
                    buffer_index: 31,
                }],
                vertex_layouts: vec![],
                label: None,
            },
            &[],
        )
        .err()
        .expect("expected InvalidArgument for attr buffer_index == 31");
    assert!(matches!(err, HalError::InvalidArgument(_)), "unexpected err: {err:?}");

    // 3. layout.buffer_index >= 31 -> HalError::InvalidArgument
    let err = compiler
        .new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &lib,
                vertex_function: "vs_min",
                fragment_library: Some(&lib),
                fragment_function: Some("fs_min"),
                color_attachments: vec![RenderColorAttachmentDesc {
                    pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                    ..Default::default()
                }],
                raster_sample_count: 1,
                rasterization_enabled: true,
                input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
                vertex_attributes: vec![],
                vertex_layouts: vec![VertexBufferLayoutDesc {
                    buffer_index: 31,
                    stride: 16,
                    step_function: Mt4VertexStepFunction::PerVertex,
                    step_rate: 1,
                }],
                label: None,
            },
            &[],
        )
        .err()
        .expect("expected InvalidArgument for layout buffer_index == 31");
    assert!(matches!(err, HalError::InvalidArgument(_)), "unexpected err: {err:?}");

    // 4. Direct FFI guard in mt4_bridge.m returns NULL with error message instead of NSRangeException
    unsafe {
        let c_vs = std::ffi::CString::new("vs_min").unwrap();
        let bad_attr = mt4_sys::Mt4VertexAttributeDesc {
            format: Mt4VertexFormat::Float4 as u32,
            offset: 0,
            buffer_index: 31,
        };
        let raw_desc = mt4_sys::Mt4RenderPipelineDesc {
            vertex_library: lib.raw(),
            vertex_function_name: c_vs.as_ptr(),
            fragment_library: core::ptr::null_mut(),
            fragment_function_name: core::ptr::null(),
            color_attachments: [mt4_sys::Mt4RenderColorAttachmentDesc::default(); 8],
            color_attachment_count: 0,
            raster_sample_count: 1,
            rasterization_enabled: false,
            input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle as u32,
            vertex_attributes: &bad_attr,
            vertex_attribute_count: 1,
            vertex_layouts: core::ptr::null(),
            vertex_layout_count: 0,
            label: core::ptr::null(),
        };
        let mut err_buf = [0 as core::ffi::c_char; 256];
        let ptr = mt4_sys::mt4_compiler_new_render_pipeline(
            compiler.raw(),
            &raw_desc,
            core::ptr::null(),
            0,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        );
        assert!(ptr.is_null(), "expected NULL from guarded FFI call");
        let msg = std::ffi::CStr::from_ptr(err_buf.as_ptr()).to_string_lossy();
        assert!(msg.contains("buffer_index"), "unexpected err msg: {msg}");
    }

    // 5. Render encoder set_color_store_action with out-of-range index (>= 8) does not abort
    let rt = dev
        .new_texture(&TextureDescriptor {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width: 4,
            height: 4,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::RENDER_TARGET,
            ..Default::default()
        })
        .expect("rt");
    let mut alloc = dev.new_command_allocator(None).expect("alloc");
    let mut cb = dev.new_command_buffer().expect("cb");
    cb.begin(&mut alloc);
    let rp = RenderPassDesc {
        color_attachments: vec![ColorAttachmentPassDesc {
            texture: Some(&rt),
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: Mt4LoadAction::Clear,
            store_action: Mt4StoreAction::Store,
            clear_color: [0.0; 4],
        }],
        render_target_width: 4,
        render_target_height: 4,
        ..Default::default()
    };
    {
        let mut enc = cb.render_encoder(&rp).expect("render encoder");
        enc.set_color_store_action(Mt4StoreAction::Store, 8);
        unsafe {
            mt4_sys::mt4_render_encoder_set_color_store_action(
                core::ptr::null_mut(),
                Mt4StoreAction::Store as u32,
                8,
            );
        }
        enc.end();
    }
    cb.end();
}
