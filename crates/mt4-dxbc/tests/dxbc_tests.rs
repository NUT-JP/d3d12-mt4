//! Clean-room unit and malformed-input resilience tests for `mt4-dxbc`.

use mt4_dxbc::{
    disassemble_dxbc, reflect_dxbc, translate_dxbc_standalone, translate_dxbc_to_msl,
    DescRangeBinding, DescType, DxbcError, MslArgumentSpace, RootBindingPlan, RootParamBinding,
    ShaderStage, StaticSamplerBinding, STAGE_IN_ATTRIBUTE_START_INDEX,
};

fn wrap_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut out = vec![0u8; header_size];
    out[0..4].copy_from_slice(b"DXBC");
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[28..32].copy_from_slice(&(chunks.len() as u32).to_le_bytes());

    let mut offsets = Vec::with_capacity(chunks.len());
    for (fourcc, data) in chunks {
        offsets.push(out.len() as u32);
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    let total = out.len() as u32;
    out[24..28].copy_from_slice(&total.to_le_bytes());
    for (i, off) in offsets.iter().enumerate() {
        out[32 + i * 4..36 + i * 4].copy_from_slice(&off.to_le_bytes());
    }
    out
}

fn make_sig_chunk(elems: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    chunk.extend_from_slice(&8u32.to_le_bytes());
    let table_end = 8 + elems.len() * 24;
    chunk.resize(table_end, 0);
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
        let mask_word = (mask as u32) | ((rw_mask as u32) << 8);
        chunk[base + 20..base + 24].copy_from_slice(&mask_word.to_le_bytes());
    }
    chunk
}

const fn op(raw: u32, len: u32) -> u32 {
    (len << 24) | raw
}

const fn op0d(kind: u32, num_comps: u32, sel_mode: u32, sel: u32) -> u32 {
    (num_comps & 3) | ((sel_mode & 3) << 2) | ((sel & 0xFF) << 4) | ((kind & 0xFF) << 12)
}

const fn op1d(kind: u32, idx: u32, sel_mode: u32, sel: u32) -> [u32; 2] {
    let tok = 2 | ((sel_mode & 3) << 2) | ((sel & 0xFF) << 4) | ((kind & 0xFF) << 12) | (1 << 20);
    [tok, idx]
}

const fn op2d(kind: u32, i0: u32, i1: u32, sel_mode: u32, sel: u32) -> [u32; 3] {
    let tok = 2 | ((sel_mode & 3) << 2) | ((sel & 0xFF) << 4) | ((kind & 0xFF) << 12) | (2 << 20);
    [tok, i0, i1]
}

#[test]
fn rejects_malformed_and_dxil_containers_without_panic() {
    let plan = RootBindingPlan::default();
    assert!(matches!(
        translate_dxbc_to_msl(b"", &plan),
        Err(DxbcError::InvalidContainer(_))
    ));
    assert!(matches!(
        translate_dxbc_to_msl(b"NOT_DXBC_AT_ALL_0123456789abcdef", &plan),
        Err(DxbcError::InvalidContainer(_))
    ));

    // DXBC containing DXIL only -> DxilNotSupported
    let dxil = wrap_dxbc(&[(b"DXIL", &[0u8; 16])]);
    assert_eq!(
        translate_dxbc_to_msl(&dxil, &plan),
        Err(DxbcError::DxilNotSupported)
    );

    // Truncated SHEX stream -> DecodeError, no panic
    let trunc_shex = wrap_dxbc(&[(b"SHEX", &[0x50, 0x00, 0x05, 0x00, 99, 0, 0, 0])]);
    assert!(matches!(
        translate_dxbc_to_msl(&trunc_shex, &plan),
        Err(DxbcError::DecodeError(_))
    ));

    // Malformed `add` with only 1 operand -> EmitError, no panic
    let words: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        5,
        op(0, 3), // add with only 1 operand
        op1d(0, 0, 0, 1)[0],
        op1d(0, 0, 0, 1)[1],
    ];
    let shex: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let blob = wrap_dxbc(&[(b"SHEX", &shex)]);
    assert!(matches!(
        translate_dxbc_to_msl(&blob, &plan),
        Err(DxbcError::EmitError(_))
    ));
}

#[test]
fn translates_compute_root_constants_and_raw_uav_store_and_atomic() {
    let mut words = vec![
        0x0005_0050,
        0,
        op(155, 4),
        8,
        1,
        1,
        op(104, 2),
        1,
    ];
    words.push(op(89, 4));
    words.extend_from_slice(&op2d(8, 0, 1, 1, 0xE4));
    words.push(op(157, 3));
    words.extend_from_slice(&op1d(30, 0, 0, 0));
    words.push(op(95, 2));
    words.push(op0d(32, 2, 0, 0x1));
    words.push(op(30, 7));
    words.extend_from_slice(&op1d(0, 0, 0, 0x1));
    words.extend_from_slice(&op2d(8, 0, 0, 2, 0));
    words.push(op0d(32, 2, 2, 0));
    words.push(op(166, 7));
    words.extend_from_slice(&op1d(30, 0, 0, 0x1));
    words.push(op0d(4, 1, 0, 0));
    words.push(0);
    words.extend_from_slice(&op1d(0, 0, 2, 0));
    words.push(op(173, 7));
    words.extend_from_slice(&op1d(30, 0, 0, 0));
    words.push(op0d(4, 1, 0, 0));
    words.push(4);
    words.push(op0d(4, 1, 0, 0));
    words.push(1);
    words.push(op(62, 1));
    words[1] = words.len() as u32;

    let shex: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let blob = wrap_dxbc(&[(b"SHEX", &shex)]);

    let plan = RootBindingPlan {
        params: vec![
            RootParamBinding::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: 0,
            },
            RootParamBinding::Descriptor {
                kind: DescType::Uav,
                shader_register: 0,
                register_space: 0,
                visibility: 0,
            },
        ],
        static_samplers: Vec::new(),
    };

    let tr = translate_dxbc_to_msl(&blob, &plan).expect("translate cs_5_0");
    assert_eq!(tr.stage, ShaderStage::Compute);
    assert_eq!(tr.entry_point, "main_cs");
    assert_eq!(tr.threads_per_threadgroup, [8, 1, 1]);
    assert!(tr.msl_source.contains("[[buffer(2)]]"));
    assert!(tr.msl_source.contains("uint p0[4];"));
    assert!(tr.msl_source.contains("uint64_t p1;"));
    assert!(tr.msl_source.contains("root_args->p0[0]"));
    assert!(tr.msl_source.contains("atomic_fetch_add_explicit"));
    assert!(!tr.msl_source.contains("goto"));
}

#[test]
fn translates_vertex_instance_id_and_descriptor_table_offset_append() {
    let isgn = make_sig_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0xF, 0xF),
        ("SV_InstanceID", 0, 8, 1, 1, 0x1, 0x1),
    ]);
    let osgn = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 1, 1, 0x1, 0x0),
    ]);
    let mut words = vec![
        0x0001_0050, // vs_5_0
        0,
    ];
    // mov o0.xyzw, v0.xyzw
    words.push(op(54, 5));
    words.extend_from_slice(&op1d(2, 0, 0, 0xF));
    words.extend_from_slice(&op1d(1, 0, 1, 0xE4));
    // mov o1.x, v1.x
    words.push(op(54, 5));
    words.extend_from_slice(&op1d(2, 1, 0, 0x1));
    words.extend_from_slice(&op1d(1, 1, 2, 0));
    words.push(op(62, 1));
    words[1] = words.len() as u32;

    let shex: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let blob = wrap_dxbc(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);

    let plan = RootBindingPlan {
        params: vec![RootParamBinding::DescriptorTable {
            ranges: vec![
                DescRangeBinding {
                    kind: DescType::Cbv,
                    num_descriptors: 2,
                    base_register: 0,
                    register_space: 0,
                    offset_in_descriptors: 0,
                },
                DescRangeBinding {
                    kind: DescType::Srv,
                    num_descriptors: 4,
                    base_register: 0,
                    register_space: 0,
                    offset_in_descriptors: u32::MAX, // OFFSET_APPEND -> 2
                },
            ],
            visibility: 1,
        }],
        static_samplers: vec![StaticSamplerBinding {
            shader_register: 0,
            register_space: 0,
            visibility: 0,
        }],
    };

    let tr = translate_dxbc_to_msl(&blob, &plan).expect("translate vs_5_0");
    assert_eq!(tr.stage, ShaderStage::Vertex);
    assert_eq!(tr.stage_in_attributes.len(), 1);
    assert_eq!(tr.stage_in_attributes[0].name, "position0");
    assert_eq!(
        tr.stage_in_attributes[0].attribute_index,
        STAGE_IN_ATTRIBUTE_START_INDEX
    );
    assert!(tr.msl_source.contains("(v_iid - v_base_inst)"));
    assert!(tr.msl_source.contains("[[attribute(11)]]"));
    assert!(tr.msl_source.contains("[[user(s_texcoord_0)]] [[flat]]"));
    assert!(tr.msl_source.contains("mt4_static_s0 [[sampler(0)]]"));
}

#[test]
fn vs_input_named_sv_position_is_stage_in_and_visibility_splits_same_register() {
    // VS input named "SV_Position" (sys_val = 0) must still bind as a vertex buffer stage-in attribute,
    // and b0 with visibility=VERTEX vs visibility=PIXEL must route to separate root params.
    let isgn_vs = make_sig_chunk(&[
        ("SV_Position", 0, 0, 3, 0, 0xF, 0xF),
        ("SV_VertexID", 0, 6, 1, 1, 0x1, 0x1),
    ]);
    let osgn_vs = make_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x0)]);
    let mut vs_words = vec![0x0001_0050, 0];
    vs_words.push(op(89, 4));
    vs_words.extend_from_slice(&op2d(8, 0, 1, 1, 0xE4));
    // add o0.xyzw, v0.xyzw, cb0[0].xyzw
    vs_words.push(op(0, 8));
    vs_words.extend_from_slice(&op1d(2, 0, 0, 0xF));
    vs_words.extend_from_slice(&op1d(1, 0, 1, 0xE4));
    vs_words.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    vs_words.push(op(62, 1));
    vs_words[1] = vs_words.len() as u32;
    let shex_vs: Vec<u8> = vs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vs_blob = wrap_dxbc(&[(b"ISGN", &isgn_vs), (b"OSGN", &osgn_vs), (b"SHEX", &shex_vs)]);

    let isgn_ps = make_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x0)]);
    let osgn_ps = make_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF, 0x0)]);
    let mut ps_words = vec![0x0000_0050, 0];
    ps_words.push(op(89, 4));
    ps_words.extend_from_slice(&op2d(8, 0, 1, 1, 0xE4));
    // mov o0.xyzw, cb0[0].xyzw
    ps_words.push(op(54, 6));
    ps_words.extend_from_slice(&op1d(2, 0, 0, 0xF));
    ps_words.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    ps_words.push(op(62, 1));
    ps_words[1] = ps_words.len() as u32;
    let shex_ps: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_blob = wrap_dxbc(&[(b"ISGN", &isgn_ps), (b"OSGN", &osgn_ps), (b"SHEX", &shex_ps)]);

    let plan = RootBindingPlan {
        params: vec![
            RootParamBinding::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: 1, // VERTEX
            },
            RootParamBinding::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: 5, // PIXEL
            },
        ],
        static_samplers: Vec::new(),
    };

    let vs = translate_dxbc_to_msl(&vs_blob, &plan).expect("translate VS");
    assert_eq!(vs.stage_in_attributes.len(), 1);
    assert_eq!(vs.stage_in_attributes[0].name, "sv_position0");
    assert_eq!(
        vs.stage_in_attributes[0].attribute_index,
        STAGE_IN_ATTRIBUTE_START_INDEX
    );
    assert!(vs.msl_source.contains("(v_vid - v_base_vert)"));
    assert!(vs.msl_source.contains("root_args->p0[0]"));
    assert!(!vs.msl_source.contains("root_args->p1[0]"));

    let ps = translate_dxbc_to_msl(&ps_blob, &plan).expect("translate PS");
    assert!(ps.msl_source.contains("root_args->p1[0]"));
    assert!(!ps.msl_source.contains("root_args->p0[0]"));
    assert!(ps.msl_source.contains("[[color(0)]]"));
}

#[test]
fn malformed_tgsm_and_undeclared_registers_and_stage_violations_return_err() {
    let plan = RootBindingPlan::default();

    // IndexableTemp dst with 0D index -> Err (no panic)
    let bad_x: Vec<u32> = vec![
        0x0005_0050,
        5,
        op(54, 3), // mov x_bad, l(0)
        op0d(3, 2, 0, 1),
        op0d(4, 1, 0, 0),
    ];
    let blob = wrap_dxbc(&[(b"SHEX", &bad_x.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())]);
    assert!(translate_dxbc_to_msl(&blob, &plan).is_err());

    // Undeclared temp r5 (dcl_temps 1) -> Err
    let mut bad_r: Vec<u32> = vec![0x0005_0050, 0, op(104, 2), 1];
    bad_r.push(op(54, 5));
    bad_r.extend_from_slice(&op1d(0, 5, 0, 1));
    bad_r.push(op0d(4, 1, 0, 0));
    bad_r.push(0);
    bad_r.push(op(62, 1));
    bad_r[1] = bad_r.len() as u32;
    let blob_r = wrap_dxbc(&[(b"SHEX", &bad_r.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())]);
    assert!(translate_dxbc_to_msl(&blob_r, &plan).is_err());

    // discard in compute shader -> Err
    let mut bad_disc: Vec<u32> = vec![0x0005_0050, 0];
    bad_disc.push(op(13, 3));
    bad_disc.push(op0d(4, 1, 0, 0));
    bad_disc.push(1);
    bad_disc.push(op(62, 1));
    bad_disc[1] = bad_disc.len() as u32;
    let blob_d = wrap_dxbc(&[(b"SHEX", &bad_disc.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())]);
    assert!(translate_dxbc_to_msl(&blob_d, &plan).is_err());

    // Duplicate SV_Target0 in PS -> Err
    let osgn_dup = make_sig_chunk(&[
        ("SV_Target", 0, 64, 3, 0, 0xF, 0x0),
        ("SV_Target", 0, 64, 3, 1, 0xF, 0x0),
    ]);
    let ps_min: Vec<u32> = vec![0x0000_0050, 3, op(62, 1)];
    let blob_dup = wrap_dxbc(&[
        (b"OSGN", &osgn_dup),
        (b"SHEX", &ps_min.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()),
    ]);
    assert!(translate_dxbc_to_msl(&blob_dup, &plan).is_err());

    // Zero-length Constants32Bit must emit no Mt4RootArgs field so p1 stays at offset 0
    let mut zero_cb: Vec<u32> = vec![0x0005_0050, 0, op(157, 3)];
    zero_cb.extend_from_slice(&op1d(30, 0, 0, 0));
    zero_cb.push(op(62, 1));
    zero_cb[1] = zero_cb.len() as u32;
    let blob_z = wrap_dxbc(&[(b"SHEX", &zero_cb.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())]);
    let plan_z = RootBindingPlan {
        params: vec![
            RootParamBinding::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 0,
                visibility: 0,
            },
            RootParamBinding::Descriptor {
                kind: DescType::Uav,
                shader_register: 0,
                register_space: 0,
                visibility: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let tr_z = translate_dxbc_to_msl(&blob_z, &plan_z).expect("translate zero-const plan");
    assert!(!tr_z.msl_source.contains("uint p0["));
    assert!(tr_z.msl_source.contains("uint64_t p1;"));
}

#[cfg(target_os = "macos")]
fn assert_metal31_compiles(name: &str, msl: &str) {
    use std::process::Command;
    let dir = std::env::temp_dir().join("mt4_dxbc_standalone_test");
    let _ = std::fs::create_dir_all(&dir);
    let src = dir.join(format!("{name}.metal"));
    let air = dir.join(format!("{name}.air"));
    std::fs::write(&src, msl).expect("write temp metal");
    let out = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.1",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Werror",
            "-c",
        ])
        .arg(&src)
        .arg("-o")
        .arg(&air)
        .output()
        .expect("run xcrun metal");
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&air);
    assert!(
        out.status.success(),
        "xcrun metal failed for {name}:\nstdout: {}\nstderr: {}\n--- MSL ---\n{msl}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn reflect_disasm_and_standalone_cs_vs_ps_compile() {
    // 1. Compute shader: cb0 + raw UAV u0 + atomic_iadd + store_raw
    let mut cs: Vec<u32> = vec![
        0x0005_0050,
        0,
        op(155, 4),
        8,
        1,
        1,
        op(104, 2),
        1,
    ];
    // dcl_constantbuffer cb0[2]
    cs.push(op(89, 4));
    cs.extend_from_slice(&op2d(8, 0, 2, 0, 0));
    // dcl_uav_raw u0 (globally coherent bit 16)
    cs.push(op(157 | (1 << 16), 3));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    // mov r0.x, vThreadID.x
    cs.push(op(54, 4));
    cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cs.push(op0d(32, 2, 2, 0));
    // add r0.y, r0.x, cb0[0].x
    cs.push(op(0, 8));
    cs.extend_from_slice(&op1d(0, 0, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    cs.extend_from_slice(&op2d(8, 0, 0, 2, 0));
    // atomic_iadd u0, l(0), r0.y
    cs.push(op(173, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(0, 0, 2, 1));
    // store_raw u0.x, l(4), r0.y
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    cs.extend_from_slice(&op1d(0, 0, 2, 1));
    cs.push(op(62, 1));
    cs[1] = cs.len() as u32;
    let cs_blob = wrap_dxbc(&[(
        b"SHEX",
        &cs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )]);

    let cs_refl = reflect_dxbc(&cs_blob).expect("reflect CS");
    assert_eq!(cs_refl.stage, ShaderStage::Compute);
    assert_eq!(cs_refl.shader_model, (5, 0));
    assert_eq!(cs_refl.threads_per_threadgroup, [8, 1, 1]);
    assert_eq!(cs_refl.cbuffers.len(), 1);
    assert_eq!(cs_refl.cbuffers[0].size_vec4, 2);
    assert_eq!(cs_refl.uavs.len(), 1);
    assert!(cs_refl.uavs[0].globally_coherent);

    let cs_asm = disassemble_dxbc(&cs_blob).expect("disasm CS");
    assert!(cs_asm.contains("// cs_5_0"));
    assert!(cs_asm.contains("dcl_constantbuffer b0[2]"));
    assert!(cs_asm.contains("dcl_uav_RawBuffer_glc"));
    assert!(cs_asm.contains("atomic_iadd"));
    assert!(cs_asm.contains("store_raw"));

    let cs_st = translate_dxbc_standalone(&cs_blob).expect("standalone CS");
    assert_eq!(cs_st.bindings.len(), 2);
    assert_eq!(cs_st.bindings[0].kind, DescType::Cbv);
    assert_eq!(cs_st.bindings[0].msl_space, MslArgumentSpace::Buffer);
    assert_eq!(cs_st.bindings[0].msl_index, 0);
    assert_eq!(cs_st.bindings[1].kind, DescType::Uav);
    assert_eq!(cs_st.bindings[1].msl_space, MslArgumentSpace::Buffer);
    assert_eq!(cs_st.bindings[1].msl_index, 1);
    assert!(!cs_st.translation.msl_source.contains("Mt4RootArgs"));
    assert!(!cs_st.translation.msl_source.contains("Mt4BufDescEntry"));
    #[cfg(target_os = "macos")]
    assert_metal31_compiles("dxbc_cs_standalone", &cs_st.translation.msl_source);

    // 2. Vertex shader: cb0 + POSITION0 + COLOR0 -> SV_Position + COLOR0
    let isgn_vs = make_sig_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
    ]);
    let osgn_vs = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
    ]);
    let mut vs: Vec<u32> = vec![0x0001_0050, 0];
    vs.push(op(89, 4));
    vs.extend_from_slice(&op2d(8, 0, 4, 0, 0));
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 0, 0, 0xF));
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 1, 0, 0xF));
    vs.push(op(103, 4));
    vs.extend_from_slice(&op1d(2, 0, 0, 0xF));
    vs.push(1);
    vs.push(op(101, 3));
    vs.extend_from_slice(&op1d(2, 1, 0, 0xF));
    // add o0, v0, cb0[0]
    vs.push(op(0, 8));
    vs.extend_from_slice(&op1d(2, 0, 0, 0xF));
    vs.extend_from_slice(&op1d(1, 0, 1, 0xE4));
    vs.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    // mov o1, v1
    vs.push(op(54, 5));
    vs.extend_from_slice(&op1d(2, 1, 0, 0xF));
    vs.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    vs.push(op(62, 1));
    vs[1] = vs.len() as u32;
    let vs_blob = wrap_dxbc(&[
        (b"ISGN", &isgn_vs),
        (b"OSGN", &osgn_vs),
        (
            b"SHEX",
            &vs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
        ),
    ]);
    let vs_st = translate_dxbc_standalone(&vs_blob).expect("standalone VS");
    assert_eq!(vs_st.translation.stage_in_attributes[0].attribute_index, 0);
    assert_eq!(vs_st.translation.stage_in_attributes[1].attribute_index, 1);
    assert!(vs_st.translation.msl_source.contains("[[attribute(0)]]"));
    assert!(vs_st.translation.msl_source.contains("[[attribute(1)]]"));
    assert!(vs_st.translation.msl_source.contains("[[buffer(0)]]"));
    #[cfg(target_os = "macos")]
    assert_metal31_compiles("dxbc_vs_standalone", &vs_st.translation.msl_source);

    // 3. Pixel shader: cb0 + Texture2D t0 (sample) + Texture2D t1 (sample_c depth) + s0 + s1
    let isgn_ps = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x0),
    ]);
    let osgn_ps = make_sig_chunk(&[("SV_Target", 0, 64, 3, 0, 0xF, 0x0)]);
    let mut ps: Vec<u32> = vec![0x0000_0050, 0, op(104, 2), 2];
    // dcl_constantbuffer cb0[1]
    ps.push(op(89, 4));
    ps.extend_from_slice(&op2d(8, 0, 1, 0, 0));
    // dcl_resource_texture2d (float) t0
    ps.push(op(88 | (3 << 11), 4));
    ps.extend_from_slice(&op1d(7, 0, 0, 0));
    ps.push(0x5555);
    // dcl_resource_texture2d (float) t1
    ps.push(op(88 | (3 << 11), 4));
    ps.extend_from_slice(&op1d(7, 1, 0, 0));
    ps.push(0x5555);
    // dcl_sampler s0 (default)
    ps.push(op(90, 3));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    // dcl_sampler s1 (comparison = 1)
    ps.push(op(90 | (1 << 11), 3));
    ps.extend_from_slice(&op1d(6, 1, 0, 0));
    // dcl_input_ps linear v1.xy
    ps.push(op(98 | (2 << 11), 3));
    ps.extend_from_slice(&op1d(1, 1, 0, 0x3));
    // dcl_output o0.xyzw
    ps.push(op(101, 3));
    ps.extend_from_slice(&op1d(2, 0, 0, 0xF));
    // sample r0, v1, t0, s0
    ps.push(op(69, 9));
    ps.extend_from_slice(&op1d(0, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    // sample_c r1.x, v1, t1, s1, l(0.5)
    ps.push(op(70, 11));
    ps.extend_from_slice(&op1d(0, 1, 0, 0x1));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 1, 0, 0));
    ps.push(op0d(4, 1, 0, 0));
    ps.push(0.5f32.to_bits());
    // mul r0, r0, cb0[0]
    ps.push(op(56, 8));
    ps.extend_from_slice(&op1d(0, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    ps.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    // mul o0, r0, r1.xxxx
    ps.push(op(56, 7));
    ps.extend_from_slice(&op1d(2, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(0, 1, 2, 0));
    ps.push(op(62, 1));
    ps[1] = ps.len() as u32;
    let ps_blob = wrap_dxbc(&[
        (b"ISGN", &isgn_ps),
        (b"OSGN", &osgn_ps),
        (
            b"SHEX",
            &ps.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
        ),
    ]);

    let ps_refl = reflect_dxbc(&ps_blob).expect("reflect PS");
    assert_eq!(ps_refl.samplers.len(), 2);
    assert!(!ps_refl.samplers[0].comparison);
    assert!(ps_refl.samplers[1].comparison);

    let ps_st = translate_dxbc_standalone(&ps_blob).expect("standalone PS");
    assert!(ps_st.translation.msl_source.contains("depth2d<float, access::sample> srv_s0_t1 [[texture(1)]]"));
    assert!(ps_st.translation.msl_source.contains("texture2d<float, access::sample> srv_s0_t0 [[texture(0)]]"));
    assert!(ps_st.translation.msl_source.contains("sampler samp_s0_s0 [[sampler(0)]]"));
    assert!(ps_st.translation.msl_source.contains("sampler samp_s0_s1 [[sampler(1)]]"));
    assert_eq!(ps_st.bindings.len(), 5);
    #[cfg(target_os = "macos")]
    assert_metal31_compiles("dxbc_ps_standalone", &ps_st.translation.msl_source);

    // Reject UAV counter in standalone mode
    let mut cnt_cs: Vec<u32> = vec![0x0005_0050, 0, op(104, 2), 1, op(157, 3)];
    cnt_cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cnt_cs.push(op(178, 5));
    cnt_cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cnt_cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cnt_cs.push(op(62, 1));
    cnt_cs[1] = cnt_cs.len() as u32;
    let cnt_blob = wrap_dxbc(&[(
        b"SHEX",
        &cnt_cs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )]);
    assert!(translate_dxbc_standalone(&cnt_blob).is_err());
    assert!(reflect_dxbc(&cnt_blob).expect("reflect counter CS").uavs[0].has_counter);
}

#[test]
fn xorshift64_fuzz_no_panic_2000_cases() {
    use mt4_dxbc::DxbcContainer;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn fill(&mut self, buf: &mut [u8]) {
            for b in buf.iter_mut() {
                *b = (self.next() & 0xFF) as u8;
            }
        }
    }

    let mut rng = XorShift64(0xD3D1_2B0C_5AFE_C0DE);
    let plan = RootBindingPlan::default();
    let seed_cs = wrap_dxbc(&[(
        b"SHEX",
        &[0x0005_0050u32, 4, 104 | (2 << 24), 1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )]);

    for i in 0..2_500usize {
        let input: Vec<u8> = match i % 5 {
            // Completely arbitrary bytes
            0 => {
                let len = (rng.next() as usize) % 256;
                let mut v = vec![0u8; len];
                rng.fill(&mut v);
                v
            }
            // DXBC magic with randomized/truncated chunk table
            1 => {
                let len = 32 + ((rng.next() as usize) % 192);
                let mut v = vec![0u8; len];
                rng.fill(&mut v);
                v[0..4].copy_from_slice(b"DXBC");
                let num_chunks = (rng.next() % 12) as u32;
                v[28..32].copy_from_slice(&num_chunks.to_le_bytes());
                v
            }
            // Valid DXBC container wrapping random SM4/5 word stream
            2 => {
                let words = 2 + ((rng.next() as usize) % 48);
                let mut shex = vec![0u32; words];
                shex[0] = match rng.next() % 3 {
                    0 => 0x0005_0050, // cs_5_0
                    1 => 0x0001_0050, // vs_5_0
                    _ => 0x0000_0050, // ps_5_0
                };
                shex[1] = words as u32;
                for w in &mut shex[2..] {
                    *w = (rng.next() & 0xFFFF_FFFF) as u32;
                }
                let bytes: Vec<u8> = shex.iter().flat_map(|w| w.to_le_bytes()).collect();
                wrap_dxbc(&[(b"SHEX", &bytes)])
            }
            // Mutated seed DXBC container
            3 => {
                let mut v = seed_cs.clone();
                let flips = 1 + ((rng.next() as usize) % 6);
                for _ in 0..flips {
                    let idx = (rng.next() as usize) % v.len();
                    v[idx] ^= (rng.next() & 0xFF) as u8;
                }
                v
            }
            // Truncations of seed + random ISGN/OSGN
            _ => {
                let mut v = wrap_dxbc(&[(b"ISGN", &[0, 0, 0, 0]), (b"OSGN", &[0, 0, 0, 0]), (b"SHEX", &[0x50, 0, 5, 0, 2, 0, 0, 0])]);
                let mutators = (rng.next() as usize) % 8;
                for _ in 0..mutators {
                    let idx = (rng.next() as usize) % v.len();
                    v[idx] = (rng.next() & 0xFF) as u8;
                }
                let keep = (rng.next() as usize) % (v.len() + 1);
                v.truncate(keep);
                v
            }
        };

        let _ = DxbcContainer::parse(&input);
        let _ = disassemble_dxbc(&input);
        let _ = reflect_dxbc(&input);
        let _ = translate_dxbc_to_msl(&input, &plan);
        let _ = translate_dxbc_standalone(&input);
        let _ = mt4_dxbc::translate_dxbc_to_wgsl(&input);
    }
}

fn assert_wgsl_valid(name: &str, wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|err| {
        panic!(
            "naga WGSL parse failed for {name}:\n{}\n--- WGSL ---\n{wgsl}",
            err.emit_to_string(wgsl)
        )
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).unwrap_or_else(|err| {
        panic!(
            "naga WGSL validation failed for {name}:\n{}\n--- WGSL ---\n{wgsl}",
            err.emit_to_string(wgsl)
        )
    });
}

#[test]
fn translates_sm5_cs_branching_atomics_srv_tgsm_to_valid_wgsl() {
    let mut cs: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,
        op(155, 4), // dcl_thread_group 8, 1, 1
        8,
        1,
        1,
        op(104, 2), // dcl_temps 2
        2,
    ];
    // dcl_constantbuffer cb0[2]
    cs.push(op(89, 4));
    cs.extend_from_slice(&op2d(8, 0, 2, 0, 0));
    // dcl_resource_raw t0
    cs.push(op(161, 3));
    cs.extend_from_slice(&op1d(7, 0, 0, 0));
    // dcl_uav_raw u0 (globally coherent)
    cs.push(op(157 | (1 << 16), 3));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    // dcl_tgsm_raw g0, 64
    cs.push(op(159, 4));
    cs.extend_from_slice(&op1d(32, 0, 0, 0));
    cs.push(64);
    // mov r0.x, vThreadID.x
    cs.push(op(54, 4));
    cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cs.push(op0d(32, 2, 2, 0));
    // store_raw g0.x, l(0), r0.x
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(32, 0, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    // sync_g_t (controls = 0x1)
    cs.push(op(190 | (1 << 11), 1));
    // ld_raw r1.x, l(0), t0.xxxx
    cs.push(op(165, 7));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(7, 0, 2, 0));
    // ult r0.y, r0.x, cb0[0].x
    cs.push(op(79, 8));
    cs.extend_from_slice(&op1d(0, 0, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    cs.extend_from_slice(&op2d(8, 0, 0, 2, 0));
    // if_nz r0.y
    cs.push(op(31 | (1 << 18), 3));
    cs.extend_from_slice(&op1d(0, 0, 2, 1));
    //   iadd r1.x, r1.x, cb0[0].y
    cs.push(op(30, 8));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    cs.extend_from_slice(&op2d(8, 0, 0, 2, 1));
    //   atomic_iadd u0, l(0), r1.x
    cs.push(op(173, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    //   atomic_iadd u0, l(4), r0.x (second atomic in same block tests unique temp names)
    cs.push(op(173, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    //   store_raw u0.x, l(8), r1.x
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(8);
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    // else
    cs.push(op(18, 1));
    //   store_raw u0.x, l(0), l(0)
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    // endif
    cs.push(op(21, 1));
    // ret
    cs.push(op(62, 1));
    cs[1] = cs.len() as u32;

    let blob = wrap_dxbc(&[(
        b"SHEX",
        &cs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )]);
    let tr = mt4_dxbc::translate_dxbc_to_wgsl(&blob).expect("translate cs_5_0 to WGSL");
    assert_eq!(tr.stage, ShaderStage::Compute);
    assert_eq!(tr.entry_point, "main_cs");
    assert_eq!(tr.threads_per_threadgroup, [8, 1, 1]);
    assert_eq!(tr.bindings.len(), 3);
    assert!(tr.wgsl_source.contains("var<workgroup> tgsm0:"));
    assert!(tr.wgsl_source.contains("workgroupBarrier();"));
    assert!(tr.wgsl_source.contains("array<atomic<u32>>"));
    assert_wgsl_valid("dxbc_cs_branching_atomics_tgsm", &tr.wgsl_source);
}

#[test]
fn translates_sm5_vs_and_ps_to_valid_wgsl() {
    // Vertex shader with cb0, dp4, float position/color, and uint varying (@interpolate(flat))
    let isgn_vs = make_sig_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 1, 2, 0x1, 0x0),
    ]);
    let osgn_vs = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 1, 2, 0x1, 0x0),
    ]);
    let mut vs: Vec<u32> = vec![0x0001_0050, 0];
    vs.push(op(89, 4));
    vs.extend_from_slice(&op2d(8, 0, 4, 0, 0));
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 0, 0, 0xF));
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 1, 0, 0xF));
    vs.push(op(95, 3));
    vs.extend_from_slice(&op1d(1, 2, 0, 0x1));
    vs.push(op(103, 4));
    vs.extend_from_slice(&op1d(2, 0, 0, 0xF));
    vs.push(1);
    vs.push(op(101, 3));
    vs.extend_from_slice(&op1d(2, 1, 0, 0xF));
    vs.push(op(101, 3));
    vs.extend_from_slice(&op1d(2, 2, 0, 0x1));
    for row in 0..4u32 {
        vs.push(op(17, 8));
        vs.extend_from_slice(&op1d(2, 0, 0, 1 << row));
        vs.extend_from_slice(&op1d(1, 0, 1, 0xE4));
        vs.extend_from_slice(&op2d(8, 0, row, 1, 0xE4));
    }
    vs.push(op(54, 5));
    vs.extend_from_slice(&op1d(2, 1, 0, 0xF));
    vs.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    vs.push(op(54, 5));
    vs.extend_from_slice(&op1d(2, 2, 0, 0x1));
    vs.extend_from_slice(&op1d(1, 2, 2, 0));
    vs.push(op(62, 1));
    vs[1] = vs.len() as u32;
    let vs_blob = wrap_dxbc(&[
        (b"ISGN", &isgn_vs),
        (b"OSGN", &osgn_vs),
        (
            b"SHEX",
            &vs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
        ),
    ]);
    let vs_tr = mt4_dxbc::translate_dxbc_to_wgsl(&vs_blob).expect("translate vs_5_0 to WGSL");
    assert_eq!(vs_tr.stage, ShaderStage::Vertex);
    assert!(vs_tr.wgsl_source.contains("@builtin(position)"));
    assert!(vs_tr.wgsl_source.contains("@interpolate(flat)"));
    assert_wgsl_valid("dxbc_vs_transform", &vs_tr.wgsl_source);

    // Pixel shader with cb0 + two sample calls in one block + depth sample_c
    let isgn_ps = make_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x0),
    ]);
    let osgn_ps = make_sig_chunk(&[("SV_Target", 0, 64, 3, 0, 0xF, 0x0)]);
    let mut ps: Vec<u32> = vec![0x0000_0050, 0, op(104, 2), 2];
    ps.push(op(89, 4));
    ps.extend_from_slice(&op2d(8, 0, 1, 0, 0));
    ps.push(op(88 | (3 << 11), 4));
    ps.extend_from_slice(&op1d(7, 0, 0, 0));
    ps.push(0x5555);
    ps.push(op(88 | (3 << 11), 4));
    ps.extend_from_slice(&op1d(7, 1, 0, 0));
    ps.push(0x5555);
    ps.push(op(90, 3));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    ps.push(op(90 | (1 << 11), 3));
    ps.extend_from_slice(&op1d(6, 1, 0, 0));
    ps.push(op(98 | (2 << 11), 3));
    ps.extend_from_slice(&op1d(1, 1, 0, 0x3));
    ps.push(op(101, 3));
    ps.extend_from_slice(&op1d(2, 0, 0, 0xF));
    // sample r0, v1, t0, s0
    ps.push(op(69, 9));
    ps.extend_from_slice(&op1d(0, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    // sample r1, v1, t0, s0 (second sample tests unique lexical temp names)
    ps.push(op(69, 9));
    ps.extend_from_slice(&op1d(0, 1, 0, 0xF));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 0, 0, 0));
    // sample_c r1.x, v1, t1, s1, l(0.5)
    ps.push(op(70, 11));
    ps.extend_from_slice(&op1d(0, 1, 0, 0x1));
    ps.extend_from_slice(&op1d(1, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(7, 1, 1, 0xE4));
    ps.extend_from_slice(&op1d(6, 1, 0, 0));
    ps.push(op0d(4, 1, 0, 0));
    ps.push(0.5f32.to_bits());
    // mul r0, r0, cb0[0]
    ps.push(op(56, 8));
    ps.extend_from_slice(&op1d(0, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    ps.extend_from_slice(&op2d(8, 0, 0, 1, 0xE4));
    // mul o0, r0, r1.xxxx
    ps.push(op(56, 7));
    ps.extend_from_slice(&op1d(2, 0, 0, 0xF));
    ps.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    ps.extend_from_slice(&op1d(0, 1, 2, 0));
    ps.push(op(62, 1));
    ps[1] = ps.len() as u32;
    let ps_blob = wrap_dxbc(&[
        (b"ISGN", &isgn_ps),
        (b"OSGN", &osgn_ps),
        (
            b"SHEX",
            &ps.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
        ),
    ]);
    let ps_tr = mt4_dxbc::translate_dxbc_to_wgsl(&ps_blob).expect("translate ps_5_0 to WGSL");
    assert_eq!(ps_tr.stage, ShaderStage::Pixel);
    assert!(ps_tr.wgsl_source.contains("texture_depth_2d"));
    assert!(ps_tr.wgsl_source.contains("sampler_comparison"));
    assert_wgsl_valid("dxbc_ps_albedo_shadow", &ps_tr.wgsl_source);
}

#[test]
fn translates_sm5_bitfield_and_alu_ops_to_valid_wgsl() {
    let mut cs: Vec<u32> = vec![
        0x0005_0050,
        0,
        op(155, 4),
        1,
        1,
        1,
        op(104, 2),
        2,
    ];
    // dcl_uav_raw u0
    cs.push(op(157, 3));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    // mov r0.x, vThreadID.x
    cs.push(op(54, 4));
    cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cs.push(op0d(32, 2, 2, 0));
    // ubfe r0.y, l(4), l(2), r0.x
    cs.push(op(87, 9));
    cs.extend_from_slice(&op1d(0, 0, 0, 2));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    cs.push(op0d(4, 1, 0, 0));
    cs.push(2);
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    // ibfe r0.z, l(4), l(2), r0.x
    cs.push(op(81, 9));
    cs.extend_from_slice(&op1d(0, 0, 0, 4));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    cs.push(op0d(4, 1, 0, 0));
    cs.push(2);
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    // bfi r0.w, l(4), l(4), r0.y, r0.z
    cs.push(op(140, 11));
    cs.extend_from_slice(&op1d(0, 0, 0, 8));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    cs.push(op0d(4, 1, 0, 0));
    cs.push(4);
    cs.extend_from_slice(&op1d(0, 0, 2, 1));
    cs.extend_from_slice(&op1d(0, 0, 2, 2));
    // countbits r1.x, r0.w
    cs.push(op(134, 5));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.extend_from_slice(&op1d(0, 0, 2, 3));
    // bfrev r1.y, r0.w
    cs.push(op(141, 5));
    cs.extend_from_slice(&op1d(0, 1, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 3));
    // utof r1.z, r1.x
    cs.push(op(86, 5));
    cs.extend_from_slice(&op1d(0, 1, 0, 4));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    // sincos r1.x, r1.y, r1.z
    cs.push(op(77, 7));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.extend_from_slice(&op1d(0, 1, 0, 2));
    cs.extend_from_slice(&op1d(0, 1, 2, 2));
    // ftoi r1.x, r1.x
    cs.push(op(27, 5));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    // ftou r1.y, r1.y
    cs.push(op(28, 5));
    cs.extend_from_slice(&op1d(0, 1, 0, 2));
    cs.extend_from_slice(&op1d(0, 1, 2, 1));
    // ishr r1.z, r1.x, l(1)
    cs.push(op(42, 7));
    cs.extend_from_slice(&op1d(0, 1, 0, 4));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(1);
    // udiv r1.w, r1.y, l(3)
    cs.push(op(78, 7));
    cs.extend_from_slice(&op1d(0, 1, 0, 8));
    cs.extend_from_slice(&op1d(0, 1, 2, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(3);
    // store_raw u0.x, l(0), r1.w
    cs.push(op(166, 7));
    cs.extend_from_slice(&op1d(30, 0, 0, 1));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(0, 1, 2, 3));
    cs.push(op(62, 1));
    cs[1] = cs.len() as u32;

    let blob = wrap_dxbc(&[(
        b"SHEX",
        &cs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )]);
    let tr = mt4_dxbc::translate_dxbc_to_wgsl(&blob).expect("translate bitfield/ALU CS to WGSL");
    assert_wgsl_valid("dxbc_cs_bitfield_alu", &tr.wgsl_source);
}

#[test]
fn wgsl_cs_resinfo_bufinfo_swapc_f16_and_uav_ld_valid() {
    let op = |code: u32, len: u32| code | (len << 24);
    let op0d = |kind: u32, num: u32, sel: u32, idx_dim: u32| {
        num | (sel << 2) | (kind << 12) | (idx_dim << 20)
    };
    let op1d = |kind: u32, reg: u32, sel_mode: u32, mask_or_lane: u32| {
        let header = if sel_mode == 0 {
            2 | (mask_or_lane << 4) | (kind << 12) | (1 << 20)
        } else if sel_mode == 1 {
            2 | (1 << 2) | (mask_or_lane << 4) | (kind << 12) | (1 << 20)
        } else {
            2 | (2 << 2) | (mask_or_lane << 4) | (kind << 12) | (1 << 20)
        };
        [header, reg]
    };

    let mut cs = vec![
        0x0005_0050, // cs_5_0
        0,
        // dcl_thread_group 8, 1, 1
        op(155, 4),
        8,
        1,
        1,
        // dcl_temps 2
        op(104, 2),
        2,
        // dcl_resource_texture2d t0 (float)
        op(88, 4) | (3 << 11),
    ];
    cs.extend_from_slice(&op1d(7, 0, 0, 0));
    cs.push(0x5555);
    // dcl_resource_structured t1, 16
    cs.push(op(161, 4));
    cs.extend_from_slice(&op1d(7, 1, 0, 0));
    cs.push(16);
    // dcl_uav_typed_texture2d u0 (uint)
    cs.push(op(156, 4) | (3 << 11));
    cs.extend_from_slice(&op1d(30, 0, 0, 0));
    cs.push(0x4444);
    // resinfo_uint r0.xyzw, l(0), t0.xyzw
    cs.push(op(61, 7) | (2 << 11));
    cs.extend_from_slice(&op1d(0, 0, 0, 0xF));
    cs.push(op0d(4, 1, 0, 0));
    cs.push(0);
    cs.extend_from_slice(&op1d(7, 0, 1, 0xE4));
    // bufinfo r1.x, t1.xxxx
    cs.push(op(121, 5));
    cs.extend_from_slice(&op1d(0, 1, 0, 1));
    cs.extend_from_slice(&op1d(7, 1, 1, 0));
    // ld_uav_typed r1.xyzw, l(0,0,0,0), u0.xyzw
    cs.push(op(163, 10));
    cs.extend_from_slice(&op1d(0, 1, 0, 0xF));
    cs.push(op0d(4, 2, 0, 0));
    cs.push(0);
    cs.push(0);
    cs.push(0);
    cs.push(0);
    cs.extend_from_slice(&op1d(30, 0, 1, 0xE4));
    // f16tof32 r0.x, r1.x
    cs.push(op(131, 5));
    cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    // f32tof16 r0.y, r0.x
    cs.push(op(130, 5));
    cs.extend_from_slice(&op1d(0, 0, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 0));
    // swapc r0.x, r0.y, r0.z, r0.w, r1.x
    cs.push(op(142, 11));
    cs.extend_from_slice(&op1d(0, 0, 0, 1));
    cs.extend_from_slice(&op1d(0, 0, 0, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 2));
    cs.extend_from_slice(&op1d(0, 0, 2, 3));
    cs.extend_from_slice(&op1d(0, 1, 2, 0));
    // store_uav_typed u0.xyzw, l(0,0,0,0), r0.xyzw
    cs.push(op(164, 10));
    cs.extend_from_slice(&op1d(30, 0, 0, 0xF));
    cs.push(op0d(4, 2, 0, 0));
    cs.push(0);
    cs.push(0);
    cs.push(0);
    cs.push(0);
    cs.extend_from_slice(&op1d(0, 0, 1, 0xE4));
    cs.push(op(62, 1));
    cs[1] = cs.len() as u32;

    let blob = wrap_dxbc(&[(
        b"SHEX",
        &cs.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )]);
    let tr = mt4_dxbc::translate_dxbc_to_wgsl(&blob).expect("translate resinfo/bufinfo/swapc/uav_ld WGSL");
    assert!(tr.wgsl_source.contains("texture_storage_2d<rgba32uint, read_write>"));
    assert!(tr.wgsl_source.contains("arrayLength(&t1)"));
    assert!(tr.wgsl_source.contains("unpack2x16float"));
    assert!(tr.wgsl_source.contains("pack2x16float"));
    assert_wgsl_valid("dxbc_cs_resinfo_bufinfo_swapc_f16_uav_ld", &tr.wgsl_source);
}
