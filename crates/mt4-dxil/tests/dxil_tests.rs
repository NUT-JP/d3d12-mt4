//! Unit and live Metal 4 GPU tests for `mt4-dxil` (pure-Rust, zero-LLVM DXIL -> MSL 4).

use mt4_dxil::{
    format_dxil_ir, reflect_dxil, translate_dxil_standalone, translate_dxil_to_msl,
    DescRangeBinding, DescType, DxilError, MslArgumentSpace, RootBindingPlan, RootParamBinding,
    ShaderStage,
};

#[test]
fn translates_real_sm6_cs_u0_dxil_to_valid_msl4() {
    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    let plan = RootBindingPlan {
        params: vec![RootParamBinding::Descriptor {
            kind: DescType::Uav,
            shader_register: 0,
            register_space: 0,
            visibility: 0,
        }],
        static_samplers: Vec::new(),
    };

    let tr = translate_dxil_to_msl(dxil, &plan).expect("translate cs_u0.dxil");
    assert_eq!(tr.stage, ShaderStage::Compute);
    assert_eq!(tr.entry_point, "main_cs");
    assert_eq!(tr.threads_per_threadgroup, [4, 1, 1]);
    assert!(tr.msl_source.contains("kernel void main_cs("));
    assert!(tr.msl_source.contains("root_args->p0"));
    assert!(tr.msl_source.contains("v_tid.x"));
}

#[test]
fn translates_real_sm6_cs_u0_with_descriptor_table_binding() {
    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    let plan = RootBindingPlan {
        params: vec![RootParamBinding::DescriptorTable {
            ranges: vec![DescRangeBinding {
                kind: DescType::Uav,
                num_descriptors: 4,
                base_register: 0,
                register_space: 0,
                offset_in_descriptors: 2,
            }],
            visibility: 0,
        }],
        static_samplers: Vec::new(),
    };

    let tr = translate_dxil_to_msl(dxil, &plan).expect("translate cs_u0.dxil with table");
    assert!(tr.msl_source.contains("Mt4BufDescEntry"));
    assert!(tr.msl_source.contains("[2u]"));
}

#[test]
fn rejects_corrupt_and_truncated_dxil_without_panic() {
    let plan = RootBindingPlan::default();
    assert!(matches!(
        translate_dxil_to_msl(b"", &plan),
        Err(DxilError::InvalidContainer(_))
    ));
    assert!(matches!(
        translate_dxil_to_msl(b"DXBC\x00\x00\x00\x00", &plan),
        Err(DxilError::InvalidContainer(_))
    ));
    assert!(matches!(
        translate_dxil_to_msl(b"BC\xc0\xde\xff\xff\xff\xff", &plan),
        Err(DxilError::BitstreamError(_) | DxilError::IrDecodeError(_))
    ));

    // Truncated prefixes of a real DXIL blob must return Err, never panic.
    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    for cut in [0, 4, 24, 32, 64, 128, 512, 1024, dxil.len() - 1] {
        assert!(
            translate_dxil_to_msl(&dxil[..cut], &plan).is_err(),
            "expected error for truncated len {cut}"
        );
    }
}

struct MiniBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bit_in_byte: u8,
}

impl MiniBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bit_in_byte: 0,
        }
    }

    fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width {
            self.cur |= (((val >> i) & 1) as u8) << self.bit_in_byte;
            self.bit_in_byte += 1;
            if self.bit_in_byte == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bit_in_byte = 0;
            }
        }
    }

    fn write_vbr(&mut self, mut val: u64, width: u32) {
        let vb = width - 1;
        let mask = (1u64 << vb) - 1;
        let cont = 1u64 << vb;
        loop {
            let chunk = val & mask;
            val >>= vb;
            if val == 0 {
                self.write_bits(chunk, width);
                break;
            }
            self.write_bits(chunk | cont, width);
        }
    }

    fn align32(&mut self) {
        while self.bit_in_byte != 0 || (self.bytes.len() & 3) != 0 {
            self.write_bits(0, 1);
        }
    }

    fn enter_subblock(&mut self, block_id: u32, aw: u32, outer_aw: u32) -> (usize, usize) {
        self.write_bits(1, outer_aw);
        self.write_vbr(block_id as u64, 8);
        self.write_vbr(aw as u64, 4);
        self.align32();
        let off = self.bytes.len();
        self.write_bits(0, 32);
        (off, self.bytes.len() * 8 + self.bit_in_byte as usize)
    }

    fn end_subblock(&mut self, off: usize, start_bit: usize, aw: u32) {
        self.write_bits(0, aw);
        self.align32();
        let bit_pos = self.bytes.len() * 8 + self.bit_in_byte as usize;
        let words = ((bit_pos - start_bit) / 32) as u32;
        self.bytes[off..off + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn finish(mut self) -> Vec<u8> {
        self.align32();
        self.bytes
    }
}

#[test]
fn rejects_zero_bit_array_literal_bitstream_bomb_without_oom() {
    let mut bw = MiniBitWriter::new();
    bw.write_bits(u32::from_le_bytes(*b"BC\xc0\xde") as u64, 32);
    let mod_p = bw.enter_subblock(8, 4, 2);
    // DEFINE_ABBREV: [Literal(1), Array(Literal(0))]
    bw.write_bits(2, 4);
    bw.write_vbr(3, 5);
    bw.write_bits(1, 1);
    bw.write_vbr(1, 8);
    bw.write_bits(0, 1);
    bw.write_bits(3, 3);
    bw.write_bits(1, 1);
    bw.write_vbr(0, 8);
    for _ in 0..8 {
        bw.write_bits(4, 4);
        bw.write_vbr(1_048_576, 6);
    }
    bw.end_subblock(mod_p.0, mod_p.1, 4);
    let bc = bw.finish();
    let res = translate_dxil_to_msl(&bc, &RootBindingPlan::default());
    assert!(matches!(res, Err(DxilError::BitstreamError(_))));
}

#[test]
fn preamble_bitfield_and_f32tof16_helpers_handle_width32_and_inf() {
    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    let tr = translate_dxil_to_msl(
        dxil,
        &RootBindingPlan {
            params: vec![RootParamBinding::Descriptor {
                kind: DescType::Uav,
                shader_register: 0,
                register_space: 0,
                visibility: 0,
            }],
            static_samplers: Vec::new(),
        },
    )
    .expect("translate cs_u0.dxil");
    assert!(tr.msl_source.contains("if (w >= 32u) return v >> o;"));
    assert!(tr.msl_source.contains("uint mask = (w >= 32u) ? (0xFFFFFFFFu << o)"));
    assert!(tr.msl_source.contains("if (exp == 0xFFu) return sign | ((mant != 0u) ? 0x7E00u : 0x7C00u);"));
    assert!(tr.msl_source.contains("if (exp > 142u) return sign | 0x7BFFu;"));
}

#[cfg(target_os = "macos")]
fn assert_metal31_compiles(name: &str, msl: &str) {
    use std::process::Command;
    let dir = std::env::temp_dir().join("mt4_dxil_standalone_test");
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
fn reflect_ir_and_standalone_cs_u0_dxil_compile() {
    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");

    let refl = reflect_dxil(dxil).expect("reflect cs_u0.dxil");
    assert_eq!(refl.stage, ShaderStage::Compute);
    assert_eq!(refl.shader_model, (6, 0));
    assert_eq!(refl.threads_per_threadgroup, [4, 1, 1]);
    assert_eq!(refl.uavs.len(), 1);
    assert_eq!(refl.uavs[0].lower_bound, 0);
    assert_eq!(refl.uavs[0].space, 0);
    assert!(refl.instruction_count > 0);
    assert!(refl.basic_block_count >= 1);

    let ir = format_dxil_ir(dxil).expect("format_dxil_ir cs_u0.dxil");
    assert!(ir.contains("; Shader Model: Compute 6.0"));
    assert!(ir.contains("define void @"));
    assert!(ir.contains("bb0:"));
    assert!(ir.contains("dx.op.createHandle"));
    assert!(ir.contains("dx.op.threadId"));

    let st = translate_dxil_standalone(dxil).expect("standalone cs_u0.dxil");
    assert_eq!(st.bindings.len(), 1);
    assert_eq!(st.bindings[0].kind, DescType::Uav);
    assert_eq!(st.bindings[0].msl_space, MslArgumentSpace::Buffer);
    assert_eq!(st.bindings[0].msl_index, 0);
    assert!(!st.translation.msl_source.contains("Mt4RootArgs"));
    assert!(!st.translation.msl_source.contains("Mt4BufDescEntry"));
    assert!(st.translation.msl_source.contains("device uchar* uav_s0_u0 [[buffer(0)]]"));
    #[cfg(target_os = "macos")]
    assert_metal31_compiles("dxil_cs_u0_standalone", &st.translation.msl_source);
}

#[test]
fn xorshift64_fuzz_no_panic_2000_cases() {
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

    let seed = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    let mut rng = XorShift64(0xD3D1_2D11_9988_7766);
    let plan = RootBindingPlan::default();

    for i in 0..2_500usize {
        let input: Vec<u8> = match i % 4 {
            // Completely arbitrary bytes
            0 => {
                let len = (rng.next() as usize) % 256;
                let mut v = vec![0u8; len];
                rng.fill(&mut v);
                v
            }
            // Raw LLVM bitcode header with random bitstream payload
            1 => {
                let len = 4 + ((rng.next() as usize) % 192);
                let mut v = vec![0u8; len];
                rng.fill(&mut v);
                v[0..4].copy_from_slice(b"BC\xC0\xDE");
                v
            }
            // Single- to multi-byte mutations of real SM6.0 cs_u0.dxil fixture
            2 => {
                let mut v = seed.to_vec();
                let flips = 1 + ((rng.next() as usize) % 8);
                for _ in 0..flips {
                    let idx = (rng.next() as usize) % v.len();
                    v[idx] ^= (rng.next() & 0xFF) as u8;
                }
                v
            }
            // Random truncations of real DXIL fixture (occasionally mutated)
            _ => {
                let mut v = seed.to_vec();
                let keep = (rng.next() as usize) % (v.len() + 1);
                v.truncate(keep);
                if !v.is_empty() && (rng.next() & 1) == 0 {
                    let idx = (rng.next() as usize) % v.len();
                    v[idx] = (rng.next() & 0xFF) as u8;
                }
                v
            }
        };

        let _ = reflect_dxil(&input);
        let _ = format_dxil_ir(&input);
        let _ = translate_dxil_to_msl(&input, &plan);
        let _ = translate_dxil_standalone(&input);
        let _ = mt4_dxil::translate_dxil_to_wgsl(&input);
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
fn translates_real_sm6_cs_u0_dxil_to_valid_wgsl() {
    let dxil = include_bytes!("../../mt4-shader/tests/fixtures/cs_u0.dxil");
    let tr = mt4_dxil::translate_dxil_to_wgsl(dxil).expect("translate cs_u0.dxil to WGSL");
    assert_eq!(tr.stage, ShaderStage::Compute);
    assert_eq!(tr.entry_point, "main_cs");
    assert_eq!(tr.threads_per_threadgroup, [4, 1, 1]);
    assert_eq!(tr.bindings.len(), 1);
    assert!(tr.wgsl_source.contains("@group(0) @binding(0)"));
    assert_wgsl_valid("dxil_cs_u0", &tr.wgsl_source);
}

#[test]
fn translates_synthetic_dxil_multiblock_cs_vs_ps_to_valid_wgsl() {
    use mt4_dxil::dxil::{
        DxilCompType, DxilInterpMode, DxilProgram, DxilResource, DxilResourceClass,
        DxilResourceShape, DxilSemanticKind, DxilSigElement,
    };
    use mt4_dxil::ir::{
        BasicBlock, ConstVal, FunctionBody, FunctionDecl, Inst, InstKind, LlvmModule, LlvmType,
    };
    use std::collections::HashMap;

    // Shared type IDs:
    // 0: void, 1: i32, 2: f32, 3: i1, 4: resret_u32 (4xi32 + i32), 5: resret_f32 (4xf32 + i32), 6: handle_ty, 7: v4u32
    let make_types = || {
        vec![
            LlvmType::Void,
            LlvmType::Int(32),
            LlvmType::Float,
            LlvmType::Int(1),
            LlvmType::Struct {
                name: Some("dx.types.ResRet.i32".into()),
                fields: vec![1, 1, 1, 1, 1],
            },
            LlvmType::Struct {
                name: Some("dx.types.ResRet.f32".into()),
                fields: vec![2, 2, 2, 2, 1],
            },
            LlvmType::Struct {
                name: Some("dx.types.Handle".into()),
                fields: vec![],
            },
            LlvmType::Vector { len: 4, elem: 1 },
        ]
    };
    let make_fns = || {
        vec![
            FunctionDecl {
                value_id: 900,
                name: "dx.op.createHandle".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 901,
                name: "dx.op.threadId.i32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 902,
                name: "dx.op.cbufferLoadLegacy.i32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 903,
                name: "dx.op.rawBufferLoad.i32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 904,
                name: "dx.op.rawBufferStore.i32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 905,
                name: "dx.op.atomicBinOp.i32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 906,
                name: "dx.op.pack4x8".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 907,
                name: "dx.op.unpack4x8".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 908,
                name: "dx.op.loadInput.f32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 909,
                name: "dx.op.storeOutput.f32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 910,
                name: "dx.op.sample.f32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 911,
                name: "dx.op.sampleCmp.f32".into(),
                fn_ty: 0,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 912,
                name: "dx.op.cbufferLoadLegacy.f32".into(),
                fn_ty: 0,
                is_proto: true,
            },
        ]
    };

    // 1. Multi-block Compute shader: CondBr + Phi loop + cb0 + t0 + u0 (atomic + store) + pack4x8/unpack4x8
    {
        let mut lc = HashMap::new();
        let mut vt = HashMap::new();
        let mut put_i = |id: usize, v: u64| {
            lc.insert(id, ConstVal::Int(1, v));
            vt.insert(id, 1);
        };
        put_i(100, 57); // createHandle
        put_i(101, 2); // CBV
        put_i(102, 0); // SRV
        put_i(103, 1); // UAV
        put_i(104, 0); // range 0 / idx 0 / zero
        put_i(105, 93); // threadId
        put_i(106, 59); // cbufferLoadLegacy
        put_i(107, 139); // rawBufferLoad
        put_i(108, 140); // rawBufferStore
        put_i(109, 78); // atomicBinOp
        put_i(110, 4); // count / align
        put_i(111, 1); // mask=1 / one / UClamp
        put_i(112, 220); // pack4x8
        put_i(113, 219); // unpack4x8
        put_i(114, 0xF); // mask 0xF

        let insts_bb0 = vec![
            Inst {
                value_id: Some(1),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 101, 104, 104, 104],
                },
            },
            Inst {
                value_id: Some(2),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 102, 104, 104, 104],
                },
            },
            Inst {
                value_id: Some(3),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 103, 104, 104, 104],
                },
            },
            Inst {
                value_id: Some(4),
                ty: 1,
                kind: InstKind::Call {
                    callee: 901,
                    args: vec![105, 104],
                },
            },
            Inst {
                value_id: Some(5),
                ty: 4,
                kind: InstKind::Call {
                    callee: 902,
                    args: vec![106, 1, 104],
                },
            },
            Inst {
                value_id: Some(6),
                ty: 1,
                kind: InstKind::ExtractVal {
                    agg: 5,
                    indices: vec![0],
                },
            },
            Inst {
                value_id: Some(7),
                ty: 4,
                kind: InstKind::Call {
                    callee: 903,
                    args: vec![107, 2, 104, 104, 111, 110],
                },
            },
            Inst {
                value_id: Some(8),
                ty: 1,
                kind: InstKind::ExtractVal {
                    agg: 7,
                    indices: vec![0],
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Br { target: 1 },
            },
        ];
        vt.insert(4, 1);
        vt.insert(5, 4);
        vt.insert(6, 1);
        vt.insert(7, 4);
        vt.insert(8, 1);
        vt.insert(10, 1);
        vt.insert(11, 1);
        vt.insert(12, 3);
        vt.insert(13, 1);
        vt.insert(14, 1);
        vt.insert(15, 7);
        vt.insert(16, 1);
        vt.insert(17, 1);
        vt.insert(18, 4);
        vt.insert(19, 1);

        let insts_bb1 = vec![
            Inst {
                value_id: Some(10),
                ty: 1,
                kind: InstKind::Phi {
                    incoming: vec![(104, 0), (11, 1)],
                },
            },
            Inst {
                value_id: Some(11),
                ty: 1,
                kind: InstKind::BinOp {
                    op: 0,
                    lhs: 10,
                    rhs: 111,
                    fast_math_flags: 0,
                },
            },
            Inst {
                value_id: Some(12),
                ty: 3,
                kind: InstKind::Cmp {
                    pred: 36, // ULT
                    lhs: 11,
                    rhs: 110,
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::CondBr {
                    cond: 12,
                    true_bb: 1,
                    false_bb: 2,
                },
            },
        ];

        let insts_bb2 = vec![
            Inst {
                value_id: Some(13),
                ty: 1,
                kind: InstKind::BinOp {
                    op: 0,
                    lhs: 6,
                    rhs: 8,
                    fast_math_flags: 0,
                },
            },
            Inst {
                value_id: Some(14),
                ty: 1,
                kind: InstKind::Call {
                    callee: 906,
                    args: vec![112, 111, 13, 4, 11, 104],
                },
            },
            Inst {
                value_id: Some(15),
                ty: 7,
                kind: InstKind::Call {
                    callee: 907,
                    args: vec![113, 111, 14],
                },
            },
            Inst {
                value_id: Some(16),
                ty: 1,
                kind: InstKind::ExtractElem { vec: 15, idx: 104 },
            },
            Inst {
                value_id: Some(17),
                ty: 1,
                kind: InstKind::Call {
                    callee: 905,
                    args: vec![109, 3, 104, 104, 104, 104, 16],
                },
            },
            Inst {
                value_id: Some(18),
                ty: 4,
                kind: InstKind::Call {
                    callee: 903,
                    args: vec![107, 3, 104, 104, 111, 110], // load from atomic UAV u0 -> atomicLoad
                },
            },
            Inst {
                value_id: Some(19),
                ty: 1,
                kind: InstKind::ExtractVal {
                    agg: 18,
                    indices: vec![0],
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Call {
                    callee: 904,
                    args: vec![108, 3, 110, 104, 19, 17, 17, 17, 111, 110],
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Ret { val: None },
            },
        ];

        let module = LlvmModule {
            types: make_types(),
            globals: vec![],
            functions: make_fns(),
            global_consts: HashMap::new(),
            value_types: HashMap::new(),
            value_names: HashMap::new(),
            metadata: vec![],
            named_metadata: HashMap::new(),
            bodies: vec![FunctionBody {
                decl_idx: 0,
                param_value_ids: vec![],
                local_consts: lc,
                value_types: vt,
                blocks: vec![
                    BasicBlock {
                        instructions: insts_bb0,
                    },
                    BasicBlock {
                        instructions: insts_bb1,
                    },
                    BasicBlock {
                        instructions: insts_bb2,
                    },
                ],
            }],
            num_module_values: 200,
        };
        let prog = DxilProgram {
            module: &module,
            stage: ShaderStage::Compute,
            shader_model: (6, 6),
            entry_name: "main".into(),
            entry_body_idx: 0,
            threads_per_threadgroup: [8, 1, 1],
            inputs: vec![],
            outputs: vec![],
            cbvs: vec![DxilResource {
                class: DxilResourceClass::Cbv,
                record_id: 0,
                name: "cb0".into(),
                space: 0,
                lower_bound: 0,
                range_size: 1,
                shape: DxilResourceShape::CBuffer,
                comp_type: DxilCompType::Invalid,
                struct_stride: 0,
                cb_size_bytes: 64,
                sample_count: 0,
                globally_coherent: false,
                has_counter: false,
                is_comparison_sampler: false,
            }],
            srvs: vec![DxilResource {
                class: DxilResourceClass::Srv,
                record_id: 0,
                name: "t0".into(),
                space: 0,
                lower_bound: 0,
                range_size: 1,
                shape: DxilResourceShape::RawBuffer,
                comp_type: DxilCompType::U32,
                struct_stride: 0,
                cb_size_bytes: 0,
                sample_count: 0,
                globally_coherent: false,
                has_counter: false,
                is_comparison_sampler: false,
            }],
            uavs: vec![DxilResource {
                class: DxilResourceClass::Uav,
                record_id: 0,
                name: "u0".into(),
                space: 0,
                lower_bound: 0,
                range_size: 1,
                shape: DxilResourceShape::RawBuffer,
                comp_type: DxilCompType::U32,
                struct_stride: 0,
                cb_size_bytes: 0,
                sample_count: 0,
                globally_coherent: false,
                has_counter: false,
                is_comparison_sampler: false,
            }],
            samplers: vec![],
        };
        let tr = mt4_dxil::emit_wgsl(&prog).expect("emit multi-block DXIL CS WGSL");
        assert!(tr.wgsl_source.contains("array<atomic<u32>>"));
        assert!(tr.wgsl_source.contains("atomicLoad("));
        assert!(tr.wgsl_source.contains("atomicStore("));
        assert_wgsl_valid("dxil_multiblock_cs_pack_atomic", &tr.wgsl_source);
    }

    // 2. Vertex shader: LoadInput + cbufferLoadLegacy + StoreOutput (@builtin(position) & @location(0))
    {
        let mut lc = HashMap::new();
        let mut vt = HashMap::new();
        let mut put_i = |id: usize, v: u64| {
            lc.insert(id, ConstVal::Int(1, v));
            vt.insert(id, 1);
        };
        put_i(100, 57);
        put_i(101, 2);
        put_i(102, 0);
        put_i(103, 1);
        put_i(104, 2);
        put_i(105, 3);
        put_i(106, 4);
        put_i(107, 5);
        put_i(108, 59);
        let insts = vec![
            Inst {
                value_id: Some(1),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 101, 102, 102, 102],
                },
            },
            Inst {
                value_id: Some(2),
                ty: 5,
                kind: InstKind::Call {
                    callee: 912,
                    args: vec![108, 1, 102],
                },
            },
            Inst {
                value_id: Some(3),
                ty: 2,
                kind: InstKind::ExtractVal {
                    agg: 2,
                    indices: vec![0],
                },
            },
            Inst {
                value_id: Some(4),
                ty: 2,
                kind: InstKind::Call {
                    callee: 908,
                    args: vec![106, 102, 102, 102],
                },
            },
            Inst {
                value_id: Some(5),
                ty: 2,
                kind: InstKind::BinOp {
                    op: 0,
                    lhs: 3,
                    rhs: 4,
                    fast_math_flags: 0,
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Call {
                    callee: 909,
                    args: vec![107, 102, 102, 102, 5],
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Call {
                    callee: 909,
                    args: vec![107, 103, 102, 102, 4],
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Ret { val: None },
            },
        ];
        vt.insert(2, 5);
        vt.insert(3, 2);
        vt.insert(4, 2);
        vt.insert(5, 2);
        let module = LlvmModule {
            types: make_types(),
            globals: vec![],
            functions: make_fns(),
            global_consts: HashMap::new(),
            value_types: HashMap::new(),
            value_names: HashMap::new(),
            metadata: vec![],
            named_metadata: HashMap::new(),
            bodies: vec![FunctionBody {
                decl_idx: 0,
                param_value_ids: vec![],
                local_consts: lc,
                value_types: vt,
                blocks: vec![BasicBlock {
                    instructions: insts,
                }],
            }],
            num_module_values: 200,
        };
        let prog = DxilProgram {
            module: &module,
            stage: ShaderStage::Vertex,
            shader_model: (6, 0),
            entry_name: "main".into(),
            entry_body_idx: 0,
            threads_per_threadgroup: [0, 0, 0],
            inputs: vec![DxilSigElement {
                sig_id: 0,
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                comp_type: DxilCompType::F32,
                semantic_kind: DxilSemanticKind::Arbitrary,
                interp_mode: DxilInterpMode::Undefined,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![
                DxilSigElement {
                    sig_id: 0,
                    semantic_name: "SV_Position".into(),
                    semantic_index: 0,
                    comp_type: DxilCompType::F32,
                    semantic_kind: DxilSemanticKind::Position,
                    interp_mode: DxilInterpMode::Undefined,
                    rows: 1,
                    cols: 4,
                    start_row: 0,
                    start_col: 0,
                },
                DxilSigElement {
                    sig_id: 1,
                    semantic_name: "COLOR".into(),
                    semantic_index: 0,
                    comp_type: DxilCompType::F32,
                    semantic_kind: DxilSemanticKind::Arbitrary,
                    interp_mode: DxilInterpMode::Linear,
                    rows: 1,
                    cols: 4,
                    start_row: 1,
                    start_col: 0,
                },
            ],
            cbvs: vec![DxilResource {
                class: DxilResourceClass::Cbv,
                record_id: 0,
                name: "cb0".into(),
                space: 0,
                lower_bound: 0,
                range_size: 1,
                shape: DxilResourceShape::CBuffer,
                comp_type: DxilCompType::Invalid,
                struct_stride: 0,
                cb_size_bytes: 64,
                sample_count: 0,
                globally_coherent: false,
                has_counter: false,
                is_comparison_sampler: false,
            }],
            srvs: vec![],
            uavs: vec![],
            samplers: vec![],
        };
        let tr = mt4_dxil::emit_wgsl(&prog).expect("emit DXIL VS WGSL");
        assert!(tr.wgsl_source.contains("@builtin(position)"));
        assert_wgsl_valid("dxil_vs_transform", &tr.wgsl_source);
    }

    // 3. Pixel shader: LoadInput + Texture2D t0 sample + Texture2D t1 sampleCmp depth + StoreOutput
    {
        let mut lc = HashMap::new();
        let mut vt = HashMap::new();
        let mut put_i = |id: usize, v: u64| {
            lc.insert(id, ConstVal::Int(1, v));
            vt.insert(id, 1);
        };
        put_i(100, 57); // createHandle
        put_i(101, 0); // SRV / zero
        put_i(102, 1); // reg/id 1
        put_i(103, 3); // Sampler
        put_i(104, 4); // loadInput
        put_i(105, 5); // storeOutput
        put_i(106, 60); // sample
        put_i(107, 64); // sampleCmp
        lc.insert(108, ConstVal::FloatBits(2, 0.5f32.to_bits() as u64));
        vt.insert(108, 2);
        let insts = vec![
            Inst {
                value_id: Some(1),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 101, 101, 101, 101], // t0
                },
            },
            Inst {
                value_id: Some(2),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 101, 102, 102, 101], // t1 (depth)
                },
            },
            Inst {
                value_id: Some(3),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 103, 101, 101, 101], // s0
                },
            },
            Inst {
                value_id: Some(4),
                ty: 6,
                kind: InstKind::Call {
                    callee: 900,
                    args: vec![100, 103, 102, 102, 101], // s1 (cmp)
                },
            },
            Inst {
                value_id: Some(5),
                ty: 2,
                kind: InstKind::Call {
                    callee: 908,
                    args: vec![104, 101, 101, 101],
                },
            },
            Inst {
                value_id: Some(6),
                ty: 5,
                kind: InstKind::Call {
                    callee: 910,
                    args: vec![106, 1, 3, 5, 5, 108, 108, 101, 101, 101],
                },
            },
            Inst {
                value_id: Some(7),
                ty: 5,
                kind: InstKind::Call {
                    callee: 911,
                    args: vec![107, 2, 4, 5, 5, 108, 108, 101, 101, 101, 108],
                },
            },
            Inst {
                value_id: Some(8),
                ty: 2,
                kind: InstKind::ExtractVal {
                    agg: 6,
                    indices: vec![0],
                },
            },
            Inst {
                value_id: Some(9),
                ty: 2,
                kind: InstKind::ExtractVal {
                    agg: 7,
                    indices: vec![0],
                },
            },
            Inst {
                value_id: Some(10),
                ty: 2,
                kind: InstKind::BinOp {
                    op: 2,
                    lhs: 8,
                    rhs: 9,
                    fast_math_flags: 0,
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Call {
                    callee: 909,
                    args: vec![105, 101, 101, 101, 10],
                },
            },
            Inst {
                value_id: None,
                ty: 0,
                kind: InstKind::Ret { val: None },
            },
        ];
        for id in [5, 8, 9, 10] {
            vt.insert(id, 2);
        }
        vt.insert(6, 5);
        vt.insert(7, 5);
        let module = LlvmModule {
            types: make_types(),
            globals: vec![],
            functions: make_fns(),
            global_consts: HashMap::new(),
            value_types: HashMap::new(),
            value_names: HashMap::new(),
            metadata: vec![],
            named_metadata: HashMap::new(),
            bodies: vec![FunctionBody {
                decl_idx: 0,
                param_value_ids: vec![],
                local_consts: lc,
                value_types: vt,
                blocks: vec![BasicBlock {
                    instructions: insts,
                }],
            }],
            num_module_values: 200,
        };
        let prog = DxilProgram {
            module: &module,
            stage: ShaderStage::Pixel,
            shader_model: (6, 0),
            entry_name: "main".into(),
            entry_body_idx: 0,
            threads_per_threadgroup: [0, 0, 0],
            inputs: vec![DxilSigElement {
                sig_id: 0,
                semantic_name: "TEXCOORD".into(),
                semantic_index: 0,
                comp_type: DxilCompType::F32,
                semantic_kind: DxilSemanticKind::Arbitrary,
                interp_mode: DxilInterpMode::Linear,
                rows: 1,
                cols: 2,
                start_row: 0,
                start_col: 0,
            }],
            outputs: vec![DxilSigElement {
                sig_id: 0,
                semantic_name: "SV_Target".into(),
                semantic_index: 0,
                comp_type: DxilCompType::F32,
                semantic_kind: DxilSemanticKind::Target,
                interp_mode: DxilInterpMode::Undefined,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
            }],
            cbvs: vec![],
            srvs: vec![
                DxilResource {
                    class: DxilResourceClass::Srv,
                    record_id: 0,
                    name: "t0".into(),
                    space: 0,
                    lower_bound: 0,
                    range_size: 1,
                    shape: DxilResourceShape::Texture2D,
                    comp_type: DxilCompType::F32,
                    struct_stride: 0,
                    cb_size_bytes: 0,
                    sample_count: 0,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: false,
                },
                DxilResource {
                    class: DxilResourceClass::Srv,
                    record_id: 1,
                    name: "t1".into(),
                    space: 0,
                    lower_bound: 1,
                    range_size: 1,
                    shape: DxilResourceShape::Texture2D,
                    comp_type: DxilCompType::F32,
                    struct_stride: 0,
                    cb_size_bytes: 0,
                    sample_count: 0,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: false,
                },
            ],
            uavs: vec![],
            samplers: vec![
                DxilResource {
                    class: DxilResourceClass::Sampler,
                    record_id: 0,
                    name: "s0".into(),
                    space: 0,
                    lower_bound: 0,
                    range_size: 1,
                    shape: DxilResourceShape::Sampler,
                    comp_type: DxilCompType::Invalid,
                    struct_stride: 0,
                    cb_size_bytes: 0,
                    sample_count: 0,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: false,
                },
                DxilResource {
                    class: DxilResourceClass::Sampler,
                    record_id: 1,
                    name: "s1".into(),
                    space: 0,
                    lower_bound: 1,
                    range_size: 1,
                    shape: DxilResourceShape::Sampler,
                    comp_type: DxilCompType::Invalid,
                    struct_stride: 0,
                    cb_size_bytes: 0,
                    sample_count: 0,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: true,
                },
            ],
        };
        let tr = mt4_dxil::emit_wgsl(&prog).expect("emit DXIL PS WGSL");
        assert!(tr.wgsl_source.contains("texture_depth_2d"));
        assert!(tr.wgsl_source.contains("sampler_comparison"));
        assert_wgsl_valid("dxil_ps_sample_shadow", &tr.wgsl_source);
    }
}

#[test]
fn dxil_wgsl_subgroups_and_uav_texture_load() {
    use mt4_dxil::dxil::{DxilCompType, DxilProgram, DxilResource, DxilResourceClass, DxilResourceShape};
    use mt4_dxil::ir::{BasicBlock, ConstVal, FunctionBody, FunctionDecl, Inst, InstKind, LlvmModule, LlvmType};
    use std::collections::HashMap;

    let mut types = Vec::new();
    let void_ty = types.len();
    types.push(LlvmType::Void);
    let i32_ty = types.len();
    types.push(LlvmType::Int(32));
    let i1_ty = types.len();
    types.push(LlvmType::Int(1));
    let i8_ty = types.len();
    types.push(LlvmType::Int(8));
    let handle_ty = types.len();
    types.push(LlvmType::Struct {
        name: Some("dx.types.Handle".into()),
        fields: vec![i8_ty],
    });
    let res_ret_ty = types.len();
    types.push(LlvmType::Struct {
        name: Some("dx.types.ResRet.i32".into()),
        fields: vec![i32_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    });
    let fn_ty = types.len();
    types.push(LlvmType::Function {
        ret: void_ty,
        params: vec![],
        is_vararg: false,
    });

    let mut global_consts = HashMap::new();
    global_consts.insert(1, ConstVal::Int(i32_ty, 57)); // createHandle
    global_consts.insert(2, ConstVal::Int(i32_ty, 66)); // textureLoad
    global_consts.insert(3, ConstVal::Int(i32_ty, 67)); // textureStore
    global_consts.insert(4, ConstVal::Int(i32_ty, 111)); // waveGetLaneIndex
    global_consts.insert(5, ConstVal::Int(i32_ty, 119)); // waveActiveOp
    global_consts.insert(6, ConstVal::Int(i8_ty, 1)); // UAV class
    global_consts.insert(7, ConstVal::Int(i32_ty, 0)); // reg 0 / coord / sum
    global_consts.insert(8, ConstVal::Int(i1_ty, 0)); // non-uniform false
    global_consts.insert(9, ConstVal::Int(i32_ty, 1)); // unsigned=1

    let functions = vec![
        FunctionDecl { value_id: 20, name: "dx.op.createHandle".into(), fn_ty, is_proto: true },
        FunctionDecl { value_id: 21, name: "dx.op.textureLoad.i32".into(), fn_ty, is_proto: true },
        FunctionDecl { value_id: 22, name: "dx.op.textureStore.i32".into(), fn_ty, is_proto: true },
        FunctionDecl { value_id: 23, name: "dx.op.waveGetLaneIndex.i32".into(), fn_ty, is_proto: true },
        FunctionDecl { value_id: 24, name: "dx.op.waveActiveOp.i32".into(), fn_ty, is_proto: true },
    ];

    let mut value_types = HashMap::new();
    value_types.insert(30, handle_ty);
    value_types.insert(31, res_ret_ty);
    value_types.insert(32, i32_ty);
    value_types.insert(33, i32_ty);
    value_types.insert(34, i32_ty);

    let m = LlvmModule {
        types,
        globals: vec![],
        functions,
        global_consts,
        value_types: HashMap::new(),
        value_names: HashMap::new(),
        metadata: vec![],
        named_metadata: HashMap::new(),
        bodies: vec![FunctionBody {
            decl_idx: 0,
            param_value_ids: vec![],
            local_consts: HashMap::new(),
            value_types,
            blocks: vec![BasicBlock {
                instructions: vec![
                    Inst { value_id: Some(30), ty: handle_ty, kind: InstKind::Call { callee: 20, args: vec![1, 6, 7, 7, 8] } },
                    Inst { value_id: Some(31), ty: res_ret_ty, kind: InstKind::Call { callee: 21, args: vec![2, 30, 7, 7, 7, 7] } },
                    Inst { value_id: Some(32), ty: i32_ty, kind: InstKind::ExtractVal { agg: 31, indices: vec![0] } },
                    Inst { value_id: Some(33), ty: i32_ty, kind: InstKind::Call { callee: 23, args: vec![4] } },
                    Inst { value_id: Some(34), ty: i32_ty, kind: InstKind::Call { callee: 24, args: vec![5, 33, 7, 9] } },
                    Inst { value_id: None, ty: void_ty, kind: InstKind::Call { callee: 22, args: vec![3, 30, 7, 7, 7, 34, 32, 7, 7] } },
                    Inst { value_id: None, ty: void_ty, kind: InstKind::Ret { val: None } },
                ],
            }],
        }],
        num_module_values: 100,
    };

    let prog = DxilProgram {
        module: &m,
        stage: ShaderStage::Compute,
        shader_model: (6, 0),
        entry_name: "main".into(),
        entry_body_idx: 0,
        threads_per_threadgroup: [32, 1, 1],
        inputs: vec![],
        outputs: vec![],
        cbvs: vec![],
        srvs: vec![],
        uavs: vec![DxilResource {
            class: DxilResourceClass::Uav,
            record_id: 0,
            name: "u0".into(),
            space: 0,
            lower_bound: 0,
            range_size: 1,
            shape: DxilResourceShape::Texture2D,
            comp_type: DxilCompType::U32,
            struct_stride: 0,
            cb_size_bytes: 0,
            sample_count: 0,
            globally_coherent: false,
            has_counter: false,
            is_comparison_sampler: false,
        }],
        samplers: vec![],
    };

    let tr = mt4_dxil::emit_wgsl(&prog).expect("emit DXIL subgroups + RW storage tex WGSL");
    assert!(tr.wgsl_source.contains("enable subgroups;"));
    assert!(tr.wgsl_source.contains("texture_storage_2d<rgba32uint, read_write>"));
    assert!(tr.wgsl_source.contains("subgroupAdd("));
    assert!(tr.wgsl_source.contains("@builtin(subgroup_invocation_id)"));
    assert!(tr.wgsl_source.contains("textureLoad(u0, vec2<i32>("));
}

#[test]
fn dxil_sm66_create_handle_from_heap_bindless_and_standalone_err() {
    use mt4_dxil::dxil::DxilProgram;
    use mt4_dxil::ir::{BasicBlock, ConstVal, FunctionBody, FunctionDecl, Inst, InstKind, LlvmModule, LlvmType};
    use std::collections::HashMap;

    let mut types = Vec::new();
    let void_ty = types.len();
    types.push(LlvmType::Void);
    let i32_ty = types.len();
    types.push(LlvmType::Int(32));
    let i1_ty = types.len();
    types.push(LlvmType::Int(1));
    let i8_ty = types.len();
    types.push(LlvmType::Int(8));
    let handle_ty = types.len();
    types.push(LlvmType::Struct {
        name: Some("dx.types.Handle".into()),
        fields: vec![i8_ty],
    });
    let props_ty = types.len();
    types.push(LlvmType::Struct {
        name: Some("dx.types.ResourceProperties".into()),
        fields: vec![i32_ty, i32_ty],
    });
    let fn_ty = types.len();
    types.push(LlvmType::Function {
        ret: void_ty,
        params: vec![],
        is_vararg: false,
    });

    let mut global_consts = HashMap::new();
    global_consts.insert(1, ConstVal::Int(i32_ty, 218)); // createHandleFromHeap
    global_consts.insert(2, ConstVal::Int(i32_ty, 216)); // annotateHandle
    global_consts.insert(3, ConstVal::Int(i32_ty, 140)); // rawBufferStore
    global_consts.insert(4, ConstVal::Int(i32_ty, 3)); // heap index 3
    global_consts.insert(5, ConstVal::Int(i1_ty, 0)); // resource heap (not sampler)
    global_consts.insert(6, ConstVal::Int(i32_ty, 11 | (1 << 12))); // RawBuffer | UAV
    global_consts.insert(7, ConstVal::Int(i32_ty, 0));
    global_consts.insert(8, ConstVal::Aggregate(props_ty, vec![6, 7]));
    global_consts.insert(9, ConstVal::Int(i32_ty, 0));
    global_consts.insert(10, ConstVal::Int(i32_ty, 42));
    global_consts.insert(11, ConstVal::Int(i8_ty, 1));
    global_consts.insert(12, ConstVal::Int(i32_ty, 4));

    let functions = vec![
        FunctionDecl { value_id: 20, name: "dx.op.createHandleFromHeap".into(), fn_ty, is_proto: true },
        FunctionDecl { value_id: 21, name: "dx.op.annotateHandle".into(), fn_ty, is_proto: true },
        FunctionDecl { value_id: 22, name: "dx.op.rawBufferStore.i32".into(), fn_ty, is_proto: true },
    ];

    let mut value_types = HashMap::new();
    value_types.insert(30, handle_ty);
    value_types.insert(31, handle_ty);

    let m = LlvmModule {
        types,
        globals: vec![],
        functions,
        global_consts,
        value_types: HashMap::new(),
        value_names: HashMap::new(),
        metadata: vec![],
        named_metadata: HashMap::new(),
        bodies: vec![FunctionBody {
            decl_idx: 0,
            param_value_ids: vec![],
            local_consts: HashMap::new(),
            value_types,
            blocks: vec![BasicBlock {
                instructions: vec![
                    Inst { value_id: Some(30), ty: handle_ty, kind: InstKind::Call { callee: 20, args: vec![1, 4, 5, 5] } },
                    Inst { value_id: Some(31), ty: handle_ty, kind: InstKind::Call { callee: 21, args: vec![2, 30, 8] } },
                    Inst { value_id: None, ty: void_ty, kind: InstKind::Call { callee: 22, args: vec![3, 31, 9, 9, 10, 9, 9, 9, 11, 12] } },
                    Inst { value_id: None, ty: void_ty, kind: InstKind::Ret { val: None } },
                ],
            }],
        }],
        num_module_values: 100,
    };

    let prog = DxilProgram {
        module: &m,
        stage: ShaderStage::Compute,
        shader_model: (6, 6),
        entry_name: "main".into(),
        entry_body_idx: 0,
        threads_per_threadgroup: [1, 1, 1],
        inputs: vec![],
        outputs: vec![],
        cbvs: vec![],
        srvs: vec![],
        uavs: vec![],
        samplers: vec![],
    };

    let tr = mt4_dxil::msl::emit_msl(&prog, &RootBindingPlan::default(), None, None)
        .expect("bindless SM6.6 createHandleFromHeap MSL");
    assert!(tr.msl_source.contains("_mt4_res_heap [[buffer(0)]]"));
    assert!(
        tr.msl_source.contains("_mt4_res_heap[") && tr.msl_source.contains("3"),
        "missing direct heap lookup in:\n{}",
        tr.msl_source
    );

    let err = mt4_dxil::msl::emit_msl_standalone(&prog, None).unwrap_err();
    assert!(err.to_string().contains("mt4-bindless"));
    let werr = mt4_dxil::emit_wgsl(&prog).unwrap_err();
    assert!(werr.to_string().contains("mt4-bindless"));
}
