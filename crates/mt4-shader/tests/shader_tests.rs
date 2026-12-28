use core::sync::atomic::{AtomicU64, Ordering};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

use mt4_hal::*;
use mt4_shader::{
    encode_mt4a, encode_mt4m, is_dxil_container, CompositeTranslator, DirectMslTranslator,
    MetalIrConverterTranslator, RootDescriptorType, RootParameter, RootSignatureLayout,
    ShaderBytecode, ShaderError, ShaderTranslator, StageInAttribute, VertexInputDesc,
    IR_STAGE_IN_ATTRIBUTE_START_INDEX,
};

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn locate_or_extract_d3dmetal() -> Option<(PathBuf, Option<TempDirGuard>)> {
    if let Some(p) = std::env::var_os("MT4_IRCONVERTER_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some((pb, None));
        }
    }

    let zip_path = PathBuf::from(std::env::var_os("MT4_D3DMETAL_ZIP")?);
    if !zip_path.exists() {
        return None;
    }

    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("mt4_shader_irconv_{pid}_{seq}_{nonce}"));
    std::fs::create_dir_all(&dir).ok()?;
    let guard = TempDirGuard(dir.clone());

    let status = Command::new("unzip")
        .arg("-q")
        .arg("-o")
        .arg(&zip_path)
        .arg("D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib")
        .arg("D3DMetal.framework/Versions/A/Resources/libdxilconv.dylib")
        .arg("-d")
        .arg(&dir)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }

    let irconv = dir.join("D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib");
    if irconv.exists() {
        Some((irconv, Some(guard)))
    } else {
        None
    }
}

fn build_minimal_sm5_cs_dxbc_with_threads(x: u32, y: u32, z: u32) -> Vec<u8> {
    let mut shex_words: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,           // total_dwords placeholder
        0x0100_086a, // dcl_globalFlags refactoringAllowed
        0x0400_009b,
        x,
        y,
        z,           // dcl_thread_group x, y, z
        0x0100_003e, // ret
    ];
    shex_words[1] = shex_words.len() as u32;

    let mut shex = Vec::with_capacity(shex_words.len() * 4);
    for w in shex_words {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    let isgn = [0u32, 8]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect::<Vec<u8>>();
    let osgn = isgn.clone();

    let chunks: [(&[u8; 4], &[u8]); 3] = [(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)];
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

fn build_minimal_sm5_cs_dxbc() -> Vec<u8> {
    build_minimal_sm5_cs_dxbc_with_threads(1, 1, 1)
}

#[test]
fn mt4m_and_mt4a_roundtrip_and_hash() {
    let tr = DirectMslTranslator::default();
    let rs = RootSignatureLayout::default();

    let msl = "kernel void cs_main(device uint *b [[buffer(0)]]) { b[0] = 1; }";
    let blob_m = encode_mt4m("cs_main", msl);
    let out_m = tr.translate_blob(&blob_m, &rs).expect("MT4M");
    assert_eq!(out_m.entry_point, "cs_main");
    assert_eq!(out_m.msl_source.as_deref(), Some(msl));
    assert!(out_m.metallib.is_empty());

    // Deterministic hash
    let out_m2 = tr.translate_blob(&blob_m, &rs).expect("MT4M 2");
    assert_eq!(out_m.content_hash, out_m2.content_hash);

    // Different entry changes hash
    let blob_m_other = encode_mt4m("other_main", msl);
    let out_m_other = tr.translate_blob(&blob_m_other, &rs).unwrap();
    assert_ne!(out_m.content_hash, out_m_other.content_hash);

    let fake_air = b"MTLB\x01\x00\x00\x00test_air_payload";
    let blob_a = encode_mt4a("vs_main", fake_air);
    let out_a = tr.translate_blob(&blob_a, &rs).expect("MT4A");
    assert_eq!(out_a.entry_point, "vs_main");
    assert!(out_a.msl_source.is_none());
    assert_eq!(out_a.metallib, fake_air);
}

#[test]
fn rejects_corrupt_tagged_blobs_and_dxil() {
    let tr = DirectMslTranslator::default();
    let rs = RootSignatureLayout::default();

    // Too short
    assert!(matches!(
        DirectMslTranslator::parse_tagged_blob(b"MT4M"),
        Err(ShaderError::InvalidBlob(_))
    ));
    // Zero entry length
    assert!(matches!(
        DirectMslTranslator::parse_tagged_blob(b"MT4M\x00\x00\x00\x00abc"),
        Err(ShaderError::InvalidBlob(_))
    ));
    // Out-of-bounds entry length
    assert!(matches!(
        DirectMslTranslator::parse_tagged_blob(b"MT4M\xff\x00\x00\x00abc"),
        Err(ShaderError::InvalidBlob(_))
    ));
    // DXBC / DXIL rejected cleanly in DirectMslTranslator
    assert!(matches!(
        tr.translate(ShaderBytecode::Dxil(b"DXBC"), &rs),
        Err(ShaderError::UnsupportedBytecode(_))
    ));
    assert!(matches!(
        tr.translate(ShaderBytecode::Dxbc(b"DXBC"), &rs),
        Err(ShaderError::UnsupportedBytecode(_))
    ));
}

#[test]
fn missing_irconverter_library_returns_clear_error_without_crash() {
    let missing = Path::new("/nonexistent/mt4/libmetalirconverter.dylib");
    let err = MetalIrConverterTranslator::new(missing, None).unwrap_err();
    assert!(
        matches!(err, ShaderError::LibraryUnavailable(_)),
        "expected LibraryUnavailable, got {err:?}"
    );

    // CompositeTranslator without ir_converter handles MT4M/MT4A, pure-Rust DXBC (SM4/5),
    // AND pure-Rust DXIL (SM6+) with zero LLVM and zero Apple binaries.
    let comp = CompositeTranslator::new(DirectMslTranslator::default(), None);
    assert!(!comp.has_ir_converter());
    let rs = RootSignatureLayout::default();

    let mt4m = encode_mt4m("main0", "kernel void main0() {}");
    assert!(comp.translate_blob(&mt4m, &rs).is_ok());

    let dxil = include_bytes!("fixtures/cs_u0.dxil");
    assert!(is_dxil_container(dxil));
    let dxil_rs = RootSignatureLayout {
        params: vec![RootParameter::Descriptor {
            kind: RootDescriptorType::Uav,
            shader_register: 0,
            register_space: 0,
            flags: 0,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let dxil_pure = comp
        .translate_blob(dxil, &dxil_rs)
        .expect("pure-Rust mt4-dxil should translate SM6 DXIL without irconverter");
    assert!(dxil_pure.msl_source.is_some());
    assert!(dxil_pure.metallib.is_empty());
    assert_eq!(dxil_pure.threads_per_threadgroup, [4, 1, 1]);

    // Missing root UAV binding still produces a clean TranslationFailed error without crash.
    assert!(matches!(
        comp.translate_blob(dxil, &rs),
        Err(ShaderError::TranslationFailed(_))
    ));

    let sm5 = build_minimal_sm5_cs_dxbc();
    assert!(!is_dxil_container(&sm5));
    let sm5_pure = comp
        .translate_blob(&sm5, &rs)
        .expect("pure-Rust mt4-dxbc should translate SM5 DXBC without irconverter");
    assert!(sm5_pure.msl_source.is_some());
    assert!(sm5_pure.metallib.is_empty());
    assert_eq!(sm5_pure.threads_per_threadgroup, [1, 1, 1]);
}

#[test]
fn pure_rust_dxil_sm6_compute_runs_on_metal4_gpu_without_irconverter() {
    let comp = CompositeTranslator::new(DirectMslTranslator::default(), None);
    assert!(!comp.has_ir_converter());

    let dxil = include_bytes!("fixtures/cs_u0.dxil");
    let root_sig = RootSignatureLayout {
        params: vec![RootParameter::Descriptor {
            kind: RootDescriptorType::Uav,
            shader_register: 0,
            register_space: 0,
            flags: 0,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };

    let translated = comp
        .translate_blob(dxil, &root_sig)
        .expect("pure-Rust DXIL -> MSL 4 translation");
    let msl = translated.msl_source.as_deref().expect("MSL source");
    assert!(translated.metallib.is_empty());
    assert_eq!(translated.threads_per_threadgroup, [4, 1, 1]);

    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let compiler = dev.new_compiler(None, Some("pure_dxil_gpu_test")).unwrap();
    let lib = compiler
        .new_library_with_source(msl, Some(&translated.entry_point))
        .unwrap_or_else(|e| panic!("MTL4 compile failed: {e}\n--- MSL ---\n{msl}"));
    let pso = compiler
        .new_compute_pipeline(&lib, &translated.entry_point, &[])
        .expect("new_compute_pipeline from pure-Rust mt4-dxil");

    let out_buf = dev
        .new_buffer(16, Mt4ResourceOptions::STORAGE_MODE_SHARED)
        .unwrap();
    let top_ab = dev
        .new_buffer_with_bytes(
            &out_buf.gpu_address().to_le_bytes(),
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )
        .unwrap();

    let res_set = dev.new_residency_set(4, Some("pure_dxil_rs")).unwrap();
    res_set.add_allocations(&[&out_buf, &top_ab]);
    res_set.commit();

    let queue = dev.new_command_queue(Some("pure_dxil_q")).unwrap();
    queue.add_residency_set(&res_set);
    let mut alloc = dev.new_command_allocator(None).unwrap();
    let mut cb = dev.new_command_buffer().unwrap();
    let ev = dev.new_shared_event().unwrap();

    let mut arg_table = dev
        .new_argument_table(&ArgumentTableDescriptor {
            max_buffer_bind_count: 31,
            max_texture_bind_count: 16,
            max_sampler_state_bind_count: 16,
            initialize_bindings: true,
            support_attribute_strides: false,
            label: None,
        })
        .unwrap();
    arg_table.set_address(top_ab.gpu_address(), 2);

    cb.begin(&mut alloc);
    cb.use_residency_set(&res_set);
    {
        let mut enc = cb.compute_encoder().unwrap();
        enc.set_pipeline_state(&pso);
        enc.set_argument_table(Some(&arg_table));
        enc.dispatch_threadgroups(
            Mt4Size {
                width: 1,
                height: 1,
                depth: 1,
            },
            Mt4Size {
                width: 4,
                height: 1,
                depth: 1,
            },
        );
        enc.end();
    }
    cb.end();

    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "GPU timeout");

    let out_bytes = unsafe { out_buf.as_slice().unwrap() };
    for i in 0..4u32 {
        let got = u32::from_le_bytes(
            out_bytes[(i * 4) as usize..(i * 4 + 4) as usize]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            got,
            0x1234_5678u32 + i,
            "pure-Rust DXIL->MSL 4 compute output mismatch at index {i}\n--- MSL ---\n{msl}"
        );
    }

    queue.remove_residency_set(&res_set);
}

#[test]
fn pure_rust_dxbc_vs_5_0_and_ps_5_0_runs_on_metal4_gpu_without_irconverter() {
    let comp = CompositeTranslator::new(DirectMslTranslator::default(), None);
    assert!(!comp.has_ir_converter());
    let rs = RootSignatureLayout::default();
    let (vs_dxbc, ps_dxbc) = build_sm5_vs_and_ps_input_layout();

    let vs_tr = comp
        .translate_graphics_vs(&vs_dxbc, &rs, &[])
        .expect("pure-Rust translate vs_5_0");
    let ps_tr = comp
        .translate_blob(&ps_dxbc, &rs)
        .expect("pure-Rust translate ps_5_0");

    let vs_src = vs_tr.msl_source.as_deref().expect("VS MSL source");
    let ps_src = ps_tr.msl_source.as_deref().expect("PS MSL source");
    assert_eq!(
        vs_tr.stage_in_attributes,
        vec![
            StageInAttribute {
                name: "position0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX,
            },
            StageInAttribute {
                name: "texcoord0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX + 1,
            },
            StageInAttribute {
                name: "color0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX + 2,
            },
        ]
    );

    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let compiler = dev.new_compiler(None, Some("pure_dxbc_gfx_test")).unwrap();
    let vs_lib = compiler
        .new_library_with_source(vs_src, Some(&vs_tr.entry_point))
        .expect("compile pure-Rust VS MSL");
    let ps_lib = compiler
        .new_library_with_source(ps_src, Some(&ps_tr.entry_point))
        .expect("compile pure-Rust PS MSL");

    let mut attrs = vec![
        VertexAttributeDesc {
            format: Mt4VertexFormat::Invalid,
            offset: 0,
            buffer_index: 0,
        };
        (IR_STAGE_IN_ATTRIBUTE_START_INDEX + 3) as usize
    ];
    attrs[IR_STAGE_IN_ATTRIBUTE_START_INDEX as usize] = VertexAttributeDesc {
        format: Mt4VertexFormat::Float4,
        offset: 0,
        buffer_index: 16,
    };
    attrs[(IR_STAGE_IN_ATTRIBUTE_START_INDEX + 1) as usize] = VertexAttributeDesc {
        format: Mt4VertexFormat::Float2,
        offset: 16,
        buffer_index: 16,
    };
    attrs[(IR_STAGE_IN_ATTRIBUTE_START_INDEX + 2) as usize] = VertexAttributeDesc {
        format: Mt4VertexFormat::Float4,
        offset: 0,
        buffer_index: 17,
    };

    let pso = compiler
        .new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &vs_lib,
                vertex_function: &vs_tr.entry_point,
                fragment_library: Some(&ps_lib),
                fragment_function: Some(&ps_tr.entry_point),
                color_attachments: vec![RenderColorAttachmentDesc {
                    pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                    ..Default::default()
                }],
                raster_sample_count: 1,
                rasterization_enabled: true,
                input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
                vertex_attributes: attrs,
                vertex_layouts: vec![
                    VertexBufferLayoutDesc {
                        buffer_index: 16,
                        stride: 24,
                        step_function: Mt4VertexStepFunction::PerVertex,
                        step_rate: 1,
                    },
                    VertexBufferLayoutDesc {
                        buffer_index: 17,
                        stride: 16,
                        step_function: Mt4VertexStepFunction::PerVertex,
                        step_rate: 1,
                    },
                ],
                label: Some("pure_rust_dxbc_vs_ps"),
            },
            &[],
        )
        .expect("new_render_pipeline from pure-Rust mt4-dxbc");

    #[rustfmt::skip]
    let vb0_data: [f32; 18] = [
        -1.0, -1.0, 0.0, 1.0,  0.25, 0.50,
         3.0, -1.0, 0.0, 1.0,  0.25, 0.50,
        -1.0,  3.0, 0.0, 1.0,  0.25, 0.50,
    ];
    #[rustfmt::skip]
    let vb1_data: [f32; 12] = [
        0.25, 0.25, 0.75, 1.0,
        0.25, 0.25, 0.75, 1.0,
        0.25, 0.25, 0.75, 1.0,
    ];
    let vb0 = dev
        .new_buffer_with_bytes(
            unsafe {
                core::slice::from_raw_parts(
                    vb0_data.as_ptr() as *const u8,
                    core::mem::size_of_val(&vb0_data),
                )
            },
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )
        .unwrap();
    let vb1 = dev
        .new_buffer_with_bytes(
            unsafe {
                core::slice::from_raw_parts(
                    vb1_data.as_ptr() as *const u8,
                    core::mem::size_of_val(&vb1_data),
                )
            },
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )
        .unwrap();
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
        .unwrap();
    let readback = dev
        .new_buffer(64, Mt4ResourceOptions::STORAGE_MODE_SHARED)
        .unwrap();

    let res_set = dev.new_residency_set(8, Some("pure_dxbc_rs")).unwrap();
    res_set.add_allocations(&[&vb0, &vb1, &rt_tex, &readback]);
    res_set.commit();

    let queue = dev.new_command_queue(Some("pure_dxbc_q")).unwrap();
    queue.add_residency_set(&res_set);
    let mut alloc = dev.new_command_allocator(None).unwrap();
    let mut cb = dev.new_command_buffer().unwrap();
    let ev = dev.new_shared_event().unwrap();

    let mut arg_table = dev
        .new_argument_table(&ArgumentTableDescriptor {
            max_buffer_bind_count: 31,
            max_texture_bind_count: 16,
            max_sampler_state_bind_count: 16,
            initialize_bindings: true,
            support_attribute_strides: true,
            label: None,
        })
        .unwrap();
    arg_table.set_address_with_stride(vb0.gpu_address(), 24, 16);
    arg_table.set_address_with_stride(vb1.gpu_address(), 16, 17);

    cb.begin(&mut alloc);
    cb.use_residency_set(&res_set);
    {
        let rp = RenderPassDesc {
            color_attachments: vec![ColorAttachmentPassDesc {
                texture: Some(&rt_tex),
                level: 0,
                slice: 0,
                depth_plane: 0,
                load_action: Mt4LoadAction::Clear,
                store_action: Mt4StoreAction::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            render_target_width: 4,
            render_target_height: 4,
            ..Default::default()
        };
        let mut ren = cb.render_encoder(&rp).unwrap();
        ren.set_pipeline_state(&pso);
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
        ren.draw_primitives(Mt4PrimitiveType::Triangle, 0, 3, 1, 0);
        ren.end();
    }
    {
        let mut comp_enc = cb.compute_encoder().unwrap();
        comp_enc.barrier_after_queue_stages(
            Mt4Stages::FRAGMENT,
            Mt4Stages::BLIT,
            Mt4VisibilityOptions::DEVICE,
        );
        comp_enc.copy_texture_to_buffer(
            &rt_tex,
            0,
            0,
            Mt4Origin { x: 0, y: 0, z: 0 },
            Mt4Size {
                width: 4,
                height: 4,
                depth: 1,
            },
            &readback,
            0,
            16,
            64,
        );
        comp_enc.end();
    }
    cb.end();

    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "GPU timeout");

    let pixels = unsafe { readback.as_slice().unwrap() };
    for px in pixels.chunks_exact(4) {
        assert!((px[0] as i32 - 128).abs() <= 2, "R mismatch: {:?}", px);
        assert!((px[1] as i32 - 191).abs() <= 2, "G mismatch: {:?}", px);
        assert!((px[2] as i32 - 191).abs() <= 2, "B mismatch: {:?}", px);
        assert_eq!(px[3], 255, "A mismatch: {:?}", px);
    }

    queue.remove_residency_set(&res_set);
}

#[test]
fn dynamic_dxil_and_dxbc_translation_runs_on_metal4_gpu() {
    let Some((irconv_path, _guard)) = locate_or_extract_d3dmetal() else {
        eprintln!("skipping live libmetalirconverter test: set MT4_IRCONVERTER_PATH or MT4_D3DMETAL_ZIP");
        return;
    };

    let ir_tr = MetalIrConverterTranslator::new(&irconv_path, None)
        .expect("load libmetalirconverter + sibling libdxilconv");
    assert!(
        ir_tr.dxilconv_path().is_some(),
        "expected sibling libdxilconv.dylib discovery"
    );

    let comp = CompositeTranslator::new(DirectMslTranslator::default(), Some(ir_tr.clone()));
    assert!(comp.has_ir_converter());

    // 1) Translate SM5 DXBC -> DXIL -> AIR metallib directly via libdxilconv + libmetalirconverter
    let sm5_dxbc = build_minimal_sm5_cs_dxbc();
    let sm5_out = ir_tr
        .translate_blob(&sm5_dxbc, &RootSignatureLayout::default())
        .expect("SM5 DXBC -> DXIL -> AIR translation");
    assert!(sm5_out.msl_source.is_none());
    assert!(
        sm5_out.metallib.starts_with(b"MTLB"),
        "expected MTLB header from SM5 DXBC"
    );
    assert_eq!(sm5_out.threads_per_threadgroup, [1, 1, 1]);

    // 1b) Verify `[numthreads(4, 4, 1)]` is extracted from IRShaderReflectionCopyComputeInfo
    let sm5_cs_441 = build_minimal_sm5_cs_dxbc_with_threads(4, 4, 1);
    let sm5_441_out = ir_tr
        .translate_blob(&sm5_cs_441, &RootSignatureLayout::default())
        .expect("SM5 DXBC [numthreads(4,4,1)] translation");
    assert!(sm5_441_out.metallib.starts_with(b"MTLB"));
    assert_eq!(sm5_441_out.threads_per_threadgroup, [4, 4, 1]);

    // 2) Translate real SM6 DXIL compute shader (`out_buf[id.x] = 0x12345678u + id.x`) with u0 root UAV
    let dxil = include_bytes!("fixtures/cs_u0.dxil");
    let root_sig = RootSignatureLayout {
        params: vec![RootParameter::Descriptor {
            kind: RootDescriptorType::Uav,
            shader_register: 0,
            register_space: 0,
            flags: 0,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };

    let translated = ir_tr
        .translate_blob(dxil, &root_sig)
        .expect("DXIL -> AIR translation");
    assert_eq!(translated.entry_point, "cs_main");
    assert!(translated.msl_source.is_none());
    assert!(
        translated.metallib.starts_with(b"MTLB"),
        "expected MTLB header"
    );

    // Verify invalid DXIL produces TranslationFailed cleanly without crash
    assert!(matches!(
        ir_tr.translate(ShaderBytecode::Dxil(b"NOT_VALID_DXIL_BYTES"), &root_sig),
        Err(ShaderError::TranslationFailed(_))
    ));

    // 3) Load translated AIR metallib on real M5 Max Metal 4 GPU and verify execution output!
    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let lib = dev
        .new_library_with_data(&translated.metallib)
        .expect("new_library_with_data from translated AIR");
    let compiler = dev.new_compiler(None, Some("dxil_gpu_test")).unwrap();
    let pso = compiler
        .new_compute_pipeline(&lib, &translated.entry_point, &[])
        .expect("new_compute_pipeline from translated AIR");

    let out_buf = dev
        .new_buffer(16, Mt4ResourceOptions::STORAGE_MODE_SHARED)
        .unwrap();
    // Metal Shader Converter top-level global argument buffer at [[buffer(2)]] holds
    // the 64-bit GPU address of root UAV u0 at offset 0.
    let top_ab = dev
        .new_buffer_with_bytes(
            &out_buf.gpu_address().to_le_bytes(),
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )
        .unwrap();

    let res_set = dev.new_residency_set(4, Some("dxil_test_rs")).unwrap();
    res_set.add_allocations(&[&out_buf, &top_ab]);
    res_set.commit();

    let queue = dev.new_command_queue(Some("dxil_test_q")).unwrap();
    queue.add_residency_set(&res_set);
    let mut alloc = dev.new_command_allocator(None).unwrap();
    let mut cb = dev.new_command_buffer().unwrap();
    let ev = dev.new_shared_event().unwrap();

    let mut arg_table = dev
        .new_argument_table(&ArgumentTableDescriptor {
            max_buffer_bind_count: 31,
            max_texture_bind_count: 16,
            max_sampler_state_bind_count: 16,
            initialize_bindings: true,
            support_attribute_strides: false,
            label: None,
        })
        .unwrap();
    arg_table.set_address(top_ab.gpu_address(), 2);

    cb.begin(&mut alloc);
    cb.use_residency_set(&res_set);
    {
        let mut enc = cb.compute_encoder().unwrap();
        enc.set_pipeline_state(&pso);
        enc.set_argument_table(Some(&arg_table));
        enc.dispatch_threadgroups(
            Mt4Size {
                width: 1,
                height: 1,
                depth: 1,
            },
            Mt4Size {
                width: 4,
                height: 1,
                depth: 1,
            },
        );
        enc.end();
    }
    cb.end();

    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "GPU timeout");

    let out_bytes = unsafe { out_buf.as_slice().unwrap() };
    for i in 0..4u32 {
        let got = u32::from_le_bytes(
            out_bytes[(i * 4) as usize..(i * 4 + 4) as usize]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            got,
            0x1234_5678u32 + i,
            "DXIL->AIR compute output mismatch at index {i}"
        );
    }

    queue.remove_residency_set(&res_set);
}

fn make_sm5_signature_chunk(elements: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let count = elements.len() as u32;
    let str_offset_base = 8u32 + count * 24;
    let mut strings = Vec::new();
    let mut entries = Vec::new();
    for &(name, sem_idx, sys_val, comp_type, reg, mask, rw_mask) in elements {
        let name_off = str_offset_base + strings.len() as u32;
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
        entries.extend_from_slice(&name_off.to_le_bytes());
        entries.extend_from_slice(&sem_idx.to_le_bytes());
        entries.extend_from_slice(&sys_val.to_le_bytes());
        entries.extend_from_slice(&comp_type.to_le_bytes());
        entries.extend_from_slice(&reg.to_le_bytes());
        entries.push(mask);
        entries.push(rw_mask);
        entries.extend_from_slice(&[0u8; 2]);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&entries);
    out.extend_from_slice(&strings);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

fn wrap_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let hdr_sz = 32 + 4 * chunks.len();
    let mut cur = hdr_sz;
    let mut offs = Vec::with_capacity(chunks.len());
    let mut body = Vec::new();
    for &(tag, data) in chunks {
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

#[inline]
const fn sm5_op(opcode: u32, len: u32) -> u32 {
    (len << 24) | opcode
}

#[inline]
const fn sm5_op1d(reg_type: u32, reg_idx: u32, sel_mode: u32, mask_or_swz: u32) -> [u32; 2] {
    let tok = 2u32
        | ((sel_mode & 3) << 2)
        | ((mask_or_swz & 0xFF) << 4)
        | ((reg_type & 0xFF) << 12)
        | (1 << 20);
    [tok, reg_idx]
}

fn build_sm5_vs_and_ps_input_layout() -> (Vec<u8>, Vec<u8>) {
    // vs_5_0: inputs v0=POSITION0(xyzw), v1=TEXCOORD0(xy), v2=COLOR0(xyzw)
    let isgn_vs = make_sm5_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0xF, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x3),
        ("COLOR", 0, 0, 3, 2, 0xF, 0xF),
    ]);
    let osgn_vs = make_sm5_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 3, 1, 0x3, 0xC),
        ("COLOR", 0, 0, 3, 2, 0xF, 0x0),
    ]);
    let mut vs_words = vec![
        0x0001_0050, // vs_5_0
        0,
        0x0100_086a, // dcl_globalFlags refactoringAllowed
    ];
    vs_words.push(sm5_op(0x5f, 3));
    vs_words.extend_from_slice(&sm5_op1d(1, 0, 0, 0xF));
    vs_words.push(sm5_op(0x5f, 3));
    vs_words.extend_from_slice(&sm5_op1d(1, 1, 0, 0x3));
    vs_words.push(sm5_op(0x5f, 3));
    vs_words.extend_from_slice(&sm5_op1d(1, 2, 0, 0xF));
    vs_words.push(sm5_op(0x67, 4));
    vs_words.extend_from_slice(&sm5_op1d(2, 0, 0, 0xF));
    vs_words.push(1); // SV_Position
    vs_words.push(sm5_op(0x65, 3));
    vs_words.extend_from_slice(&sm5_op1d(2, 1, 0, 0x3));
    vs_words.push(sm5_op(0x65, 3));
    vs_words.extend_from_slice(&sm5_op1d(2, 2, 0, 0xF));
    // mov o0.xyzw, v0.xyzw; mov o1.xy, v1.xy; mov o2.xyzw, v2.xyzw
    vs_words.push(sm5_op(0x36, 5));
    vs_words.extend_from_slice(&sm5_op1d(2, 0, 0, 0xF));
    vs_words.extend_from_slice(&sm5_op1d(1, 0, 1, 0xE4));
    vs_words.push(sm5_op(0x36, 5));
    vs_words.extend_from_slice(&sm5_op1d(2, 1, 0, 0x3));
    vs_words.extend_from_slice(&sm5_op1d(1, 1, 1, 0xE4));
    vs_words.push(sm5_op(0x36, 5));
    vs_words.extend_from_slice(&sm5_op1d(2, 2, 0, 0xF));
    vs_words.extend_from_slice(&sm5_op1d(1, 2, 1, 0xE4));
    vs_words.push(sm5_op(0x3e, 1)); // ret
    vs_words[1] = vs_words.len() as u32;
    let shex_vs: Vec<u8> = vs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vs_dxbc = wrap_dxbc(&[(b"ISGN", &isgn_vs), (b"OSGN", &osgn_vs), (b"SHEX", &shex_vs)]);

    // ps_5_0: outputs o0.xy = v2.xy + v1.xy, o0.zw = v2.zw
    let isgn_ps = make_sm5_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x3),
        ("COLOR", 0, 0, 3, 2, 0xF, 0xF),
    ]);
    let osgn_ps = make_sm5_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF, 0x0)]);
    let mut ps_words = vec![
        0x0000_0050, // ps_5_0
        0,
        0x0100_086a,
    ];
    ps_words.push(sm5_op(0x62, 3) | (2 << 11)); // dcl_input_ps linear v1.xy
    ps_words.extend_from_slice(&sm5_op1d(1, 1, 0, 0x3));
    ps_words.push(sm5_op(0x62, 3) | (2 << 11)); // dcl_input_ps linear v2.xyzw
    ps_words.extend_from_slice(&sm5_op1d(1, 2, 0, 0xF));
    ps_words.push(sm5_op(0x65, 3)); // dcl_output o0.xyzw
    ps_words.extend_from_slice(&sm5_op1d(2, 0, 0, 0xF));
    // add o0.xy, v2.xyzw, v1.xyzw
    ps_words.push(sm5_op(0x00, 7));
    ps_words.extend_from_slice(&sm5_op1d(2, 0, 0, 0x3));
    ps_words.extend_from_slice(&sm5_op1d(1, 2, 1, 0xE4));
    ps_words.extend_from_slice(&sm5_op1d(1, 1, 1, 0xE4));
    // mov o0.zw, v2.xyzw
    ps_words.push(sm5_op(0x36, 5));
    ps_words.extend_from_slice(&sm5_op1d(2, 0, 0, 0xC));
    ps_words.extend_from_slice(&sm5_op1d(1, 2, 1, 0xE4));
    ps_words.push(sm5_op(0x3e, 1));
    ps_words[1] = ps_words.len() as u32;
    let shex_ps: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_dxbc = wrap_dxbc(&[(b"ISGN", &isgn_ps), (b"OSGN", &osgn_ps), (b"SHEX", &shex_ps)]);

    (vs_dxbc, ps_dxbc)
}

#[test]
fn dxbc_vs_5_0_and_ps_5_0_with_input_layout_runs_on_metal4_gpu() {
    let Some((irconv_path, _guard)) = locate_or_extract_d3dmetal() else {
        eprintln!("skipping live libmetalirconverter graphics test: set MT4_IRCONVERTER_PATH or MT4_D3DMETAL_ZIP");
        return;
    };

    let ir_tr = MetalIrConverterTranslator::new(&irconv_path, None)
        .expect("load libmetalirconverter + libdxilconv");
    let rs = RootSignatureLayout::default();
    let (vs_dxbc, ps_dxbc) = build_sm5_vs_and_ps_input_layout();

    let inputs = vec![
        VertexInputDesc {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            format: 2, // R32G32B32A32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        VertexInputDesc {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            format: 16, // R32G32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        VertexInputDesc {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            format: 2, // R32G32B32A32_FLOAT
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let vs_tr = ir_tr
        .translate_graphics_vs(&vs_dxbc, &rs, &inputs)
        .expect("translate vs_5_0");
    let ps_tr = ir_tr.translate_blob(&ps_dxbc, &rs).expect("translate ps_5_0");

    assert!(vs_tr.metallib.starts_with(b"MTLB"));
    assert!(ps_tr.metallib.starts_with(b"MTLB"));
    assert_eq!(
        vs_tr.stage_in_attributes,
        vec![
            StageInAttribute {
                name: "position0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX,
            },
            StageInAttribute {
                name: "texcoord0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX + 1,
            },
            StageInAttribute {
                name: "color0".to_string(),
                attribute_index: IR_STAGE_IN_ATTRIBUTE_START_INDEX + 2,
            },
        ]
    );

    let dev = Mt4Device::create_system_default().expect("Metal 4 device");
    let vs_lib = dev.new_library_with_data(&vs_tr.metallib).expect("vs lib");
    let ps_lib = dev.new_library_with_data(&ps_tr.metallib).expect("ps lib");
    let compiler = dev.new_compiler(None, Some("dxbc_gfx_test")).unwrap();

    let mut attrs = vec![
        VertexAttributeDesc {
            format: Mt4VertexFormat::Invalid,
            offset: 0,
            buffer_index: 0,
        };
        (IR_STAGE_IN_ATTRIBUTE_START_INDEX + 3) as usize
    ];
    attrs[IR_STAGE_IN_ATTRIBUTE_START_INDEX as usize] = VertexAttributeDesc {
        format: Mt4VertexFormat::Float4,
        offset: 0,
        buffer_index: 16,
    };
    attrs[(IR_STAGE_IN_ATTRIBUTE_START_INDEX + 1) as usize] = VertexAttributeDesc {
        format: Mt4VertexFormat::Float2,
        offset: 16,
        buffer_index: 16,
    };
    attrs[(IR_STAGE_IN_ATTRIBUTE_START_INDEX + 2) as usize] = VertexAttributeDesc {
        format: Mt4VertexFormat::Float4,
        offset: 0,
        buffer_index: 17,
    };

    let pso = compiler
        .new_render_pipeline(
            &RenderPipelineDescriptor {
                vertex_library: &vs_lib,
                vertex_function: &vs_tr.entry_point,
                fragment_library: Some(&ps_lib),
                fragment_function: Some(&ps_tr.entry_point),
                color_attachments: vec![RenderColorAttachmentDesc {
                    pixel_format: Mt4PixelFormat::RGBA8_UNORM,
                    ..Default::default()
                }],
                raster_sample_count: 1,
                rasterization_enabled: true,
                input_primitive_topology: Mt4PrimitiveTopologyClass::Triangle,
                vertex_attributes: attrs,
                vertex_layouts: vec![
                    VertexBufferLayoutDesc {
                        buffer_index: 16,
                        stride: 24,
                        step_function: Mt4VertexStepFunction::PerVertex,
                        step_rate: 1,
                    },
                    VertexBufferLayoutDesc {
                        buffer_index: 17,
                        stride: 16,
                        step_function: Mt4VertexStepFunction::PerVertex,
                        step_rate: 1,
                    },
                ],
                label: Some("dxbc_vs_ps_input_layout"),
            },
            &[],
        )
        .expect("new_render_pipeline with DXBC vs_5_0 + ps_5_0 + InputLayout");

    // Slot 0 (buffer 16, stride 24): POSITION(f32x4) + TEXCOORD(0.25, 0.50)
    #[rustfmt::skip]
    let vb0_data: [f32; 18] = [
        -1.0, -1.0, 0.0, 1.0,  0.25, 0.50,
         3.0, -1.0, 0.0, 1.0,  0.25, 0.50,
        -1.0,  3.0, 0.0, 1.0,  0.25, 0.50,
    ];
    // Slot 1 (buffer 17, stride 16): COLOR(0.25, 0.25, 0.75, 1.0)
    #[rustfmt::skip]
    let vb1_data: [f32; 12] = [
        0.25, 0.25, 0.75, 1.0,
        0.25, 0.25, 0.75, 1.0,
        0.25, 0.25, 0.75, 1.0,
    ];

    let vb0 = dev
        .new_buffer_with_bytes(
            unsafe {
                core::slice::from_raw_parts(
                    vb0_data.as_ptr() as *const u8,
                    core::mem::size_of_val(&vb0_data),
                )
            },
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )
        .unwrap();
    let vb1 = dev
        .new_buffer_with_bytes(
            unsafe {
                core::slice::from_raw_parts(
                    vb1_data.as_ptr() as *const u8,
                    core::mem::size_of_val(&vb1_data),
                )
            },
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )
        .unwrap();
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
        .unwrap();
    let readback = dev
        .new_buffer(64, Mt4ResourceOptions::STORAGE_MODE_SHARED)
        .unwrap();

    let res_set = dev.new_residency_set(8, Some("dxbc_gfx_rs")).unwrap();
    res_set.add_allocations(&[&vb0, &vb1, &rt_tex, &readback]);
    res_set.commit();

    let queue = dev.new_command_queue(Some("dxbc_gfx_q")).unwrap();
    queue.add_residency_set(&res_set);
    let mut alloc = dev.new_command_allocator(None).unwrap();
    let mut cb = dev.new_command_buffer().unwrap();
    let ev = dev.new_shared_event().unwrap();

    let mut arg_table = dev
        .new_argument_table(&ArgumentTableDescriptor {
            max_buffer_bind_count: 31,
            max_texture_bind_count: 16,
            max_sampler_state_bind_count: 16,
            initialize_bindings: true,
            support_attribute_strides: true,
            label: None,
        })
        .unwrap();
    arg_table.set_address_with_stride(vb0.gpu_address(), 24, 16);
    arg_table.set_address_with_stride(vb1.gpu_address(), 16, 17);

    cb.begin(&mut alloc);
    cb.use_residency_set(&res_set);
    {
        let rp = RenderPassDesc {
            color_attachments: vec![ColorAttachmentPassDesc {
                texture: Some(&rt_tex),
                level: 0,
                slice: 0,
                depth_plane: 0,
                load_action: Mt4LoadAction::Clear,
                store_action: Mt4StoreAction::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            render_target_width: 4,
            render_target_height: 4,
            ..Default::default()
        };
        let mut ren = cb.render_encoder(&rp).unwrap();
        ren.set_pipeline_state(&pso);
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
        ren.draw_primitives(Mt4PrimitiveType::Triangle, 0, 3, 1, 0);
        ren.end();
    }
    {
        let mut comp = cb.compute_encoder().unwrap();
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
            Mt4Size {
                width: 4,
                height: 4,
                depth: 1,
            },
            &readback,
            0,
            16,
            64,
        );
        comp.end();
    }
    cb.end();

    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "GPU timeout");

    let pixels = unsafe { readback.as_slice().unwrap() };
    // Expected: R = 0.25 + 0.25 = 0.50 (128), G = 0.25 + 0.50 = 0.75 (191), B = 0.75 (191), A = 1.0 (255)
    for px in pixels.chunks_exact(4) {
        assert!((px[0] as i32 - 128).abs() <= 2, "R mismatch: {:?}", px);
        assert!((px[1] as i32 - 191).abs() <= 2, "G mismatch: {:?}", px);
        assert!((px[2] as i32 - 191).abs() <= 2, "B mismatch: {:?}", px);
        assert_eq!(px[3], 255, "A mismatch: {:?}", px);
    }

    queue.remove_residency_set(&res_set);
}
