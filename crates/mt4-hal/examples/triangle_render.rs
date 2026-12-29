use std::env;
use std::fs;

use mt4_hal::{
    ArgumentTableDescriptor, ColorAttachmentPassDesc, HalError, Mt4Device, Mt4LoadAction,
    Mt4Origin, Mt4PixelFormat, Mt4PrimitiveTopologyClass, Mt4PrimitiveType, Mt4RenderStages,
    Mt4ResourceOptions, Mt4ScissorRect, Mt4Size, Mt4Stages, Mt4StorageMode, Mt4StoreAction,
    Mt4TextureType, Mt4TextureUsage, Mt4VertexFormat, Mt4VertexStepFunction, Mt4Viewport,
    Mt4VisibilityOptions, RenderColorAttachmentDesc, RenderPassDesc, RenderPipelineDescriptor,
    TextureDescriptor, VertexAttributeDesc, VertexBufferLayoutDesc,
};

const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float2 pos [[attribute(0)]];
    float3 color [[attribute(1)]];
};

struct VertexOut {
    float4 position [[position]];
    float3 color;
};

vertex VertexOut tri_vs(VertexIn in [[stage_in]]) {
    VertexOut out;
    out.position = float4(in.pos, 0.0f, 1.0f);
    out.color = in.color;
    return out;
}

fragment float4 tri_ps(VertexOut in [[stage_in]]) {
    return float4(in.color, 1.0f);
}
"#;

#[repr(C)]
#[derive(Copy, Clone)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 3],
}

fn main() -> Result<(), HalError> {
    let mut ppm_path: Option<String> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--ppm" {
            ppm_path = args.next();
        }
    }

    let dev = Mt4Device::create_system_default()?;
    println!("Metal 4 device: {}", dev.name());

    let queue = dev.new_command_queue(Some("triangle_queue"))?;
    let compiler = dev.new_compiler(None, Some("triangle_compiler"))?;
    let lib = compiler.new_library_with_source(MSL_SOURCE, Some("triangle_lib"))?;

    let pso = compiler.new_render_pipeline(
        &RenderPipelineDescriptor {
            vertex_library: &lib,
            vertex_function: "tri_vs",
            fragment_library: Some(&lib),
            fragment_function: Some("tri_ps"),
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
                    buffer_index: 0,
                },
                VertexAttributeDesc {
                    format: Mt4VertexFormat::Float3,
                    offset: 8,
                    buffer_index: 0,
                },
            ],
            vertex_layouts: vec![VertexBufferLayoutDesc {
                buffer_index: 0,
                stride: core::mem::size_of::<Vertex>() as u32,
                step_function: Mt4VertexStepFunction::PerVertex,
                step_rate: 1,
            }],
            label: Some("triangle_pso"),
        },
        &[],
    )?;

    const WIDTH: u32 = 256;
    const HEIGHT: u32 = 256;
    let vertices = [
        Vertex {
            pos: [0.0, 0.75],
            color: [1.0, 0.0, 0.0],
        },
        Vertex {
            pos: [-0.75, -0.75],
            color: [0.0, 1.0, 0.0],
        },
        Vertex {
            pos: [0.75, -0.75],
            color: [0.0, 0.0, 1.0],
        },
    ];
    let vb_bytes = core::mem::size_of_val(&vertices) as u64;
    let mut vb = dev.new_buffer(vb_bytes, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
    unsafe {
        let dst = vb.as_mut_slice().expect("shared vertex buffer");
        let src = core::slice::from_raw_parts(vertices.as_ptr() as *const u8, vb_bytes as usize);
        dst.copy_from_slice(src);
    }

    let rt = dev.new_texture(&TextureDescriptor {
        texture_type: Mt4TextureType::D2,
        pixel_format: Mt4PixelFormat::RGBA8_UNORM,
        width: WIDTH,
        height: HEIGHT,
        depth: 1,
        mipmap_level_count: 1,
        sample_count: 1,
        array_length: 1,
        storage_mode: Mt4StorageMode::Private,
        usage: Mt4TextureUsage::RENDER_TARGET | Mt4TextureUsage::SHADER_READ,
    })?;

    let row_bytes = WIDTH * 4;
    let readback_len = (row_bytes * HEIGHT) as u64;
    let readback = dev.new_buffer(readback_len, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;

    let residency = dev.new_residency_set(8, Some("triangle_residency"))?;
    residency.add_allocations(&[&vb, &rt, &readback]);
    residency.commit();
    queue.add_residency_set(&residency);

    let mut alloc = dev.new_command_allocator(Some("triangle_alloc"))?;
    let mut cb = dev.new_command_buffer()?;
    let mut table = dev.new_argument_table(&ArgumentTableDescriptor {
        max_buffer_bind_count: 4,
        ..Default::default()
    })?;
    table.set_address_with_stride(vb.gpu_address(), core::mem::size_of::<Vertex>() as u32, 0);

    let pass_desc = RenderPassDesc {
        color_attachments: vec![ColorAttachmentPassDesc {
            texture: Some(&rt),
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: Mt4LoadAction::Clear,
            store_action: Mt4StoreAction::Store,
            clear_color: [16.0 / 255.0, 24.0 / 255.0, 36.0 / 255.0, 1.0],
        }],
        depth_attachment: None,
        stencil_attachment: None,
        render_target_width: WIDTH,
        render_target_height: HEIGHT,
        render_target_array_length: 0,
        default_raster_sample_count: 0,
        visibility_result_buffer: None,
        visibility_result_type: mt4_hal::Mt4VisibilityResultType::Accumulate,
        support_color_attachment_mapping: false,
    };

    cb.begin(&mut alloc);
    {
        let mut enc = cb.render_encoder(&pass_desc)?;
        enc.set_pipeline_state(&pso);
        enc.set_argument_table(Some(&table), Mt4RenderStages::VERTEX);
        enc.set_viewport(Mt4Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: WIDTH as f64,
            height: HEIGHT as f64,
            z_near: 0.0,
            z_far: 1.0,
        });
        enc.set_scissor_rect(Mt4ScissorRect {
            x: 0,
            y: 0,
            width: WIDTH as u64,
            height: HEIGHT as u64,
        });
        enc.draw_primitives(Mt4PrimitiveType::Triangle, 0, 3, 1, 0);
        enc.end();
    }
    {
        let mut blit = cb.compute_encoder()?;
        blit.barrier_after_queue_stages(
            Mt4Stages::FRAGMENT,
            Mt4Stages::BLIT,
            Mt4VisibilityOptions::DEVICE,
        );
        blit.copy_texture_to_buffer(
            &rt,
            0,
            0,
            Mt4Origin { x: 0, y: 0, z: 0 },
            Mt4Size {
                width: WIDTH as u64,
                height: HEIGHT as u64,
                depth: 1,
            },
            &readback,
            0,
            row_bytes,
            readback_len as u32,
        );
        blit.end();
    }
    cb.end();

    let ev = dev.new_shared_event()?;
    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "GPU render timed out");

    let pixels = unsafe { readback.as_slice().expect("readback slice") };
    let sample = |x: u32, y: u32| -> [u8; 4] {
        let off = ((y * WIDTH + x) * 4) as usize;
        [
            pixels[off],
            pixels[off + 1],
            pixels[off + 2],
            pixels[off + 3],
        ]
    };

    let bg = sample(4, 4);
    assert!(
        bg[0].abs_diff(16) <= 1 && bg[1].abs_diff(24) <= 1 && bg[2].abs_diff(36) <= 1 && bg[3] == 255,
        "unexpected background pixel: {bg:?}"
    );

    let centroid_ndc = [
        (vertices[0].pos[0] + vertices[1].pos[0] + vertices[2].pos[0]) / 3.0,
        (vertices[0].pos[1] + vertices[1].pos[1] + vertices[2].pos[1]) / 3.0,
    ];
    let centroid_x = (((centroid_ndc[0] * 0.5) + 0.5) * WIDTH as f32).floor() as u32;
    let centroid_y = (((0.5 - (centroid_ndc[1] * 0.5)) * HEIGHT as f32).floor()) as u32;
    let expected_channel = |ch: usize| -> u8 {
        let avg = (vertices[0].color[ch] + vertices[1].color[ch] + vertices[2].color[ch]) / 3.0;
        (avg * 255.0).round() as u8
    };
    let center = sample(centroid_x, centroid_y);
    assert!(
        center[0].abs_diff(expected_channel(0)) <= 4
            && center[1].abs_diff(expected_channel(1)) <= 4
            && center[2].abs_diff(expected_channel(2)) <= 4
            && center[3] == 255,
        "unexpected triangle centroid pixel: {center:?}"
    );

    if let Some(path) = ppm_path {
        let mut ppm = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
        ppm.reserve((WIDTH * HEIGHT * 3) as usize);
        for chunk in pixels.chunks_exact(4) {
            ppm.extend_from_slice(&chunk[..3]);
        }
        fs::write(&path, &ppm)
            .map_err(|e| HalError::InvalidArgument(format!("failed to write {path}: {e}")))?;
        println!("Wrote PPM screenshot to {path}");
    }

    println!(
        "Verified {WIDTH}x{HEIGHT} Metal 4 triangle render: bg={bg:?}, centroid={center:?}"
    );
    Ok(())
}
