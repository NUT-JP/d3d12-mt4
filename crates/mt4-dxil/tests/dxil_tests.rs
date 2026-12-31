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
    }
}
