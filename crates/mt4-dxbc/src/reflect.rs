//! Pure-Rust DXBC reflection, root-binding inference, and SM4/5 disassembly.

use core::fmt::Write as _;
use std::collections::HashSet;

use crate::container::{DxbcContainer, ShaderStage, SigElement};
use crate::sm5::{
    Opcode, Operand, OperandIndex, OperandModifier, OperandType, ResourceDim, ReturnType,
    Selection, Sm5Program,
};
use crate::{DescRangeBinding, DescType, DxbcError, RootBindingPlan, RootParamBinding};

/// Reflected constant-buffer declaration extracted from DXBC SM4/5 bytecode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxbcCbufferInfo {
    pub id: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub space: u32,
    pub size_vec4: u32,
}

/// Reflected SRV or UAV declaration extracted from DXBC SM4/5 bytecode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxbcResourceInfo {
    pub id: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub space: u32,
    pub dim: ResourceDim,
    pub return_type: ReturnType,
    pub byte_stride: u32,
    pub is_uav: bool,
    pub globally_coherent: bool,
    pub has_counter: bool,
}

/// Reflected sampler declaration extracted from DXBC SM4/5 bytecode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxbcSamplerInfo {
    pub id: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub space: u32,
    pub comparison: bool,
}

/// Structured reflection summary for a DXBC SM4.0/5.0/5.1 shader blob.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxbcReflection {
    pub stage: ShaderStage,
    pub shader_model: (u32, u32),
    pub threads_per_threadgroup: [u32; 3],
    pub temp_count: u32,
    pub tgsm_count: usize,
    pub instruction_count: usize,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub cbuffers: Vec<DxbcCbufferInfo>,
    pub srvs: Vec<DxbcResourceInfo>,
    pub uavs: Vec<DxbcResourceInfo>,
    pub samplers: Vec<DxbcSamplerInfo>,
}

/// Parses a DXBC container and returns structured reflection metadata.
pub fn reflect_dxbc(bytes: &[u8]) -> Result<DxbcReflection, DxbcError> {
    let container = DxbcContainer::parse(bytes)?;
    let prog = Sm5Program::decode(container.shader_words())?;

    let mut cmp_samplers: HashSet<u32> = HashSet::new();
    let mut counter_uavs: HashSet<u32> = HashSet::new();
    for ins in &prog.instructions {
        match ins.opcode {
            Opcode::SampleC | Opcode::SampleCLz => {
                if let Some(op) = ins.operands.get(3) {
                    if let Some(id) = op.indices.first().and_then(OperandIndex::as_imm) {
                        cmp_samplers.insert(id);
                    }
                }
            }
            Opcode::Gather4C => {
                if let Some(op) = ins.operands.get(3) {
                    if let Some(id) = op.indices.first().and_then(OperandIndex::as_imm) {
                        cmp_samplers.insert(id);
                    }
                }
            }
            Opcode::Gather4PoC => {
                if let Some(op) = ins.operands.get(4) {
                    if let Some(id) = op.indices.first().and_then(OperandIndex::as_imm) {
                        cmp_samplers.insert(id);
                    }
                }
            }
            Opcode::ImmAtomicAlloc | Opcode::ImmAtomicConsume => {
                if let Some(op) = ins.operands.get(1) {
                    if let Some(id) = op.indices.first().and_then(OperandIndex::as_imm) {
                        counter_uavs.insert(id);
                    }
                }
            }
            _ => {}
        }
    }

    let cbuffers = prog
        .cbuffers
        .iter()
        .map(|cb| DxbcCbufferInfo {
            id: cb.id,
            lower_bound: cb.lower_bound,
            upper_bound: cb.upper_bound,
            space: cb.space,
            size_vec4: cb.size_vec4s,
        })
        .collect();

    let srvs = prog
        .srvs
        .iter()
        .map(|r| DxbcResourceInfo {
            id: r.id,
            lower_bound: r.lower_bound,
            upper_bound: r.upper_bound,
            space: r.space,
            dim: r.dim,
            return_type: r.return_type,
            byte_stride: r.byte_stride,
            is_uav: false,
            globally_coherent: false,
            has_counter: false,
        })
        .collect();

    let uavs = prog
        .uavs
        .iter()
        .map(|r| DxbcResourceInfo {
            id: r.id,
            lower_bound: r.lower_bound,
            upper_bound: r.upper_bound,
            space: r.space,
            dim: r.dim,
            return_type: r.return_type,
            byte_stride: r.byte_stride,
            is_uav: true,
            globally_coherent: r.globally_coherent,
            has_counter: counter_uavs.contains(&r.id),
        })
        .collect();

    let samplers = prog
        .samplers
        .iter()
        .map(|s| DxbcSamplerInfo {
            id: s.id,
            lower_bound: s.lower_bound,
            upper_bound: s.upper_bound,
            space: s.space,
            comparison: s.is_comparison || cmp_samplers.contains(&s.id),
        })
        .collect();

    Ok(DxbcReflection {
        stage: prog.stage,
        shader_model: (u32::from(prog.major_version), u32::from(prog.minor_version)),
        threads_per_threadgroup: prog.thread_group,
        temp_count: prog.temp_count,
        tgsm_count: prog.tgsms.len(),
        instruction_count: prog.instructions.len(),
        inputs: container.inputs,
        outputs: container.outputs,
        cbuffers,
        srvs,
        uavs,
        samplers,
    })
}

fn push_binding(
    bounded: &mut Vec<DescRangeBinding>,
    unbounded: &mut Vec<DescRangeBinding>,
    off: &mut u32,
    kind: DescType,
    lower: u32,
    upper: u32,
    space: u32,
) {
    if upper == u32::MAX {
        unbounded.push(DescRangeBinding {
            kind,
            num_descriptors: u32::MAX,
            base_register: lower,
            register_space: space,
            offset_in_descriptors: 0,
        });
    } else {
        let count = upper.saturating_sub(lower).saturating_add(1);
        bounded.push(DescRangeBinding {
            kind,
            num_descriptors: count,
            base_register: lower,
            register_space: space,
            offset_in_descriptors: *off,
        });
        *off = off.saturating_add(count);
    }
}

/// Infers a minimal [`RootBindingPlan`] covering every resource declared in `prog`.
pub fn infer_root_binding_plan(prog: &Sm5Program) -> RootBindingPlan {
    let mut cbv_srv_uav_ranges = Vec::new();
    let mut unbounded_tables = Vec::new();
    let mut off = 0u32;

    for cb in &prog.cbuffers {
        push_binding(
            &mut cbv_srv_uav_ranges,
            &mut unbounded_tables,
            &mut off,
            DescType::Cbv,
            cb.lower_bound,
            cb.upper_bound,
            cb.space,
        );
    }
    for srv in &prog.srvs {
        push_binding(
            &mut cbv_srv_uav_ranges,
            &mut unbounded_tables,
            &mut off,
            DescType::Srv,
            srv.lower_bound,
            srv.upper_bound,
            srv.space,
        );
    }
    for uav in &prog.uavs {
        push_binding(
            &mut cbv_srv_uav_ranges,
            &mut unbounded_tables,
            &mut off,
            DescType::Uav,
            uav.lower_bound,
            uav.upper_bound,
            uav.space,
        );
    }

    let mut sampler_ranges = Vec::new();
    let mut soff = 0u32;
    for s in &prog.samplers {
        push_binding(
            &mut sampler_ranges,
            &mut unbounded_tables,
            &mut soff,
            DescType::Sampler,
            s.lower_bound,
            s.upper_bound,
            s.space,
        );
    }

    let mut params = Vec::new();
    if !cbv_srv_uav_ranges.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: cbv_srv_uav_ranges,
            visibility: 0,
        });
    }
    if !sampler_ranges.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: sampler_ranges,
            visibility: 0,
        });
    }
    for range in unbounded_tables {
        params.push(RootParamBinding::DescriptorTable {
            ranges: vec![range],
            visibility: 0,
        });
    }

    RootBindingPlan {
        params,
        static_samplers: Vec::new(),
    }
}

fn stage_prefix(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Pixel => "ps",
        ShaderStage::Vertex => "vs",
        ShaderStage::Geometry => "gs",
        ShaderStage::Hull => "hs",
        ShaderStage::Domain => "ds",
        ShaderStage::Compute => "cs",
        ShaderStage::Library => "lib",
        ShaderStage::Mesh => "ms",
        ShaderStage::Amplification => "as",
    }
}

fn lane_ch(idx: u8) -> char {
    match idx & 3 {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

fn format_selection(sel: Selection) -> String {
    match sel {
        Selection::None => String::new(),
        Selection::Mask(m) => {
            if m == 0 {
                return String::new();
            }
            let mut s = String::from(".");
            for i in 0..4 {
                if (m & (1 << i)) != 0 {
                    s.push(lane_ch(i));
                }
            }
            s
        }
        Selection::Swizzle(sw) => {
            format!(
                ".{}{}{}{}",
                lane_ch(sw[0]),
                lane_ch(sw[1]),
                lane_ch(sw[2]),
                lane_ch(sw[3])
            )
        }
        Selection::Select1(c) => format!(".{}", lane_ch(c)),
    }
}

fn format_index(idx: &OperandIndex) -> String {
    match idx {
        OperandIndex::Imm(v) => v.to_string(),
        OperandIndex::Rel(op) => format_operand(op),
        OperandIndex::ImmPlusRel(base, op) => format!("{base} + {}", format_operand(op)),
    }
}

fn format_range(prefix: char, lo: u32, hi: u32, space: u32) -> String {
    if lo == hi && space == 0 {
        format!("{prefix}{lo}")
    } else if lo == hi {
        format!("{prefix}{lo}, space={space}")
    } else if hi == u32::MAX {
        format!("{prefix}{lo}[], space={space}")
    } else {
        format!("{prefix}{lo}..{prefix}{hi}, space={space}")
    }
}

fn format_imm32(imm: u32) -> String {
    let f = f32::from_bits(imm);
    if imm == 0 {
        "0".to_string()
    } else if f.is_finite() && f.abs() >= 1.0e-5 && f.abs() <= 1.0e6 {
        let s = format!("{f}");
        if s.contains('.') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        format!("0x{imm:08x}")
    }
}

fn format_operand(op: &Operand) -> String {
    let base = match op.kind {
        OperandType::Temp => {
            let idx = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            format!("r{idx}{}", format_selection(op.selection))
        }
        OperandType::Input => {
            let idx = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            format!("v{idx}{}", format_selection(op.selection))
        }
        OperandType::Output => {
            let idx = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            format!("o{idx}{}", format_selection(op.selection))
        }
        OperandType::IndexableTemp => {
            let arr = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            let idx = op
                .indices
                .get(1)
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            format!("x{arr}[{idx}]{}", format_selection(op.selection))
        }
        OperandType::Immediate32 => {
            if op.num_components == 1 {
                format!("l({})", format_imm32(op.imm32[0]))
            } else {
                format!(
                    "l({}, {}, {}, {})",
                    format_imm32(op.imm32[0]),
                    format_imm32(op.imm32[1]),
                    format_imm32(op.imm32[2]),
                    format_imm32(op.imm32[3])
                )
            }
        }
        OperandType::Immediate64 => "l64(...)".to_string(),
        OperandType::ConstantBuffer => {
            let id = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            if op.indices.len() >= 3 {
                format!(
                    "cb{id}[{}][{}]{}",
                    format_index(&op.indices[1]),
                    format_index(&op.indices[2]),
                    format_selection(op.selection)
                )
            } else {
                let idx = op
                    .indices
                    .get(1)
                    .map(format_index)
                    .unwrap_or_else(|| "0".into());
                format!("cb{id}[{idx}]{}", format_selection(op.selection))
            }
        }
        OperandType::ImmediateConstantBuffer => {
            let idx = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            format!("icb[{idx}]{}", format_selection(op.selection))
        }
        OperandType::Sampler => {
            let id = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            if op.indices.len() >= 2 {
                format!("s{id}[{}]", format_index(&op.indices[1]))
            } else {
                format!("s{id}")
            }
        }
        OperandType::Resource => {
            let id = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            let sel = format_selection(op.selection);
            if op.indices.len() >= 2 {
                format!("t{id}[{}]{sel}", format_index(&op.indices[1]))
            } else {
                format!("t{id}{sel}")
            }
        }
        OperandType::UnorderedAccessView => {
            let id = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            let sel = format_selection(op.selection);
            if op.indices.len() >= 2 {
                format!("u{id}[{}]{sel}", format_index(&op.indices[1]))
            } else {
                format!("u{id}{sel}")
            }
        }
        OperandType::ThreadGroupSharedMemory => {
            let id = op
                .indices
                .first()
                .map(format_index)
                .unwrap_or_else(|| "0".into());
            format!("g{id}{}", format_selection(op.selection))
        }
        OperandType::Null => "null".to_string(),
        OperandType::Rasterizer => "rasterizer".to_string(),
        OperandType::OutputDepth => "oDepth".to_string(),
        OperandType::OutputDepthGreaterEqual => "oDepthGE".to_string(),
        OperandType::OutputDepthLessEqual => "oDepthLE".to_string(),
        OperandType::OutputCoverageMask => "oMask".to_string(),
        OperandType::OutputStencilRef => "oStencilRef".to_string(),
        OperandType::InputThreadId => {
            format!("vThreadID{}", format_selection(op.selection))
        }
        OperandType::InputThreadGroupId => {
            format!("vThreadGroupID{}", format_selection(op.selection))
        }
        OperandType::InputThreadIdInGroup => {
            format!("vThreadIDInGroup{}", format_selection(op.selection))
        }
        OperandType::InputThreadIdInGroupFlattened => "vThreadIDInGroupFlattened".to_string(),
        OperandType::InputPrimitiveId => "vPrim".to_string(),
        OperandType::InputCoverageMask => "vCoverage".to_string(),
        other => format!("{other:?}"),
    };

    match op.modifier {
        OperandModifier::None => base,
        OperandModifier::Neg => format!("-{base}"),
        OperandModifier::Abs => format!("|{base}|"),
        OperandModifier::AbsNeg => format!("-|{base}|"),
    }
}

fn opcode_mnemonic(op: Opcode) -> &'static str {
    match op {
        Opcode::Add => "add",
        Opcode::And => "and",
        Opcode::Break => "break",
        Opcode::BreakC => "breakc",
        Opcode::Call => "call",
        Opcode::CallC => "callc",
        Opcode::Case => "case",
        Opcode::Continue => "continue",
        Opcode::ContinueC => "continuec",
        Opcode::Default => "default",
        Opcode::DerivRtx => "deriv_rtx",
        Opcode::DerivRty => "deriv_rty",
        Opcode::DerivRtxCoarse => "deriv_rtx_coarse",
        Opcode::DerivRtxFine => "deriv_rtx_fine",
        Opcode::DerivRtyCoarse => "deriv_rty_coarse",
        Opcode::DerivRtyFine => "deriv_rty_fine",
        Opcode::Discard => "discard",
        Opcode::Div => "div",
        Opcode::Dp2 => "dp2",
        Opcode::Dp3 => "dp3",
        Opcode::Dp4 => "dp4",
        Opcode::Else => "else",
        Opcode::EndIf => "endif",
        Opcode::EndLoop => "endloop",
        Opcode::EndSwitch => "endswitch",
        Opcode::Eq => "eq",
        Opcode::Exp => "exp",
        Opcode::Frc => "frc",
        Opcode::FtoI => "ftoi",
        Opcode::FtoU => "ftou",
        Opcode::Ge => "ge",
        Opcode::IAdd => "iadd",
        Opcode::If => "if",
        Opcode::IEq => "ieq",
        Opcode::IGe => "ige",
        Opcode::ILt => "ilt",
        Opcode::IMad => "imad",
        Opcode::IMax => "imax",
        Opcode::IMin => "imin",
        Opcode::IMul => "imul",
        Opcode::INe => "ine",
        Opcode::INeg => "ineg",
        Opcode::IShl => "ishl",
        Opcode::IShr => "ishr",
        Opcode::ItoF => "itof",
        Opcode::Label => "label",
        Opcode::Ld => "ld",
        Opcode::LdMs => "ld_ms",
        Opcode::Log => "log",
        Opcode::Loop => "loop",
        Opcode::Lt => "lt",
        Opcode::Mad => "mad",
        Opcode::Min => "min",
        Opcode::Max => "max",
        Opcode::Mov => "mov",
        Opcode::MovC => "movc",
        Opcode::Mul => "mul",
        Opcode::Ne => "ne",
        Opcode::Nop => "nop",
        Opcode::Not => "not",
        Opcode::Or => "or",
        Opcode::ResInfo => "resinfo",
        Opcode::Ret => "ret",
        Opcode::RetC => "retc",
        Opcode::RoundNe => "round_ne",
        Opcode::RoundNi => "round_ni",
        Opcode::RoundPi => "round_pi",
        Opcode::RoundZ => "round_z",
        Opcode::Rsq => "rsq",
        Opcode::Sample => "sample",
        Opcode::SampleC => "sample_c",
        Opcode::SampleCLz => "sample_c_lz",
        Opcode::SampleL => "sample_l",
        Opcode::SampleD => "sample_d",
        Opcode::SampleB => "sample_b",
        Opcode::Sqrt => "sqrt",
        Opcode::Switch => "switch",
        Opcode::SinCos => "sincos",
        Opcode::UDiv => "udiv",
        Opcode::ULt => "ult",
        Opcode::UGe => "uge",
        Opcode::UMul => "umul",
        Opcode::UMad => "umad",
        Opcode::UMax => "umax",
        Opcode::UMin => "umin",
        Opcode::UShr => "ushr",
        Opcode::UtoF => "utof",
        Opcode::Xor => "xor",
        Opcode::Gather4 => "gather4",
        Opcode::Gather4C => "gather4_c",
        Opcode::Gather4Po => "gather4_po",
        Opcode::Gather4PoC => "gather4_po_c",
        Opcode::BufInfo => "bufinfo",
        Opcode::Rcp => "rcp",
        Opcode::F32ToF16 => "f32tof16",
        Opcode::F16ToF32 => "f16tof32",
        Opcode::UAddC => "uaddc",
        Opcode::USubB => "usubb",
        Opcode::CountBits => "countbits",
        Opcode::FirstBitHi => "firstbit_hi",
        Opcode::FirstBitLo => "firstbit_lo",
        Opcode::FirstBitShi => "firstbit_shi",
        Opcode::UBfe => "ubfe",
        Opcode::IBfe => "ibfe",
        Opcode::Bfi => "bfi",
        Opcode::BfRev => "bfrev",
        Opcode::SwapC => "swapc",
        Opcode::LdUavTyped => "ld_uav_typed",
        Opcode::StoreUavTyped => "store_uav_typed",
        Opcode::LdRaw => "ld_raw",
        Opcode::StoreRaw => "store_raw",
        Opcode::LdStructured => "ld_structured",
        Opcode::StoreStructured => "store_structured",
        Opcode::AtomicAnd => "atomic_and",
        Opcode::AtomicOr => "atomic_or",
        Opcode::AtomicXor => "atomic_xor",
        Opcode::AtomicCmpStore => "atomic_cmp_store",
        Opcode::AtomicIAdd => "atomic_iadd",
        Opcode::AtomicIMax => "atomic_imax",
        Opcode::AtomicIMin => "atomic_imin",
        Opcode::AtomicUMax => "atomic_umax",
        Opcode::AtomicUMin => "atomic_umin",
        Opcode::ImmAtomicAlloc => "imm_atomic_alloc",
        Opcode::ImmAtomicConsume => "imm_atomic_consume",
        Opcode::ImmAtomicIAdd => "imm_atomic_iadd",
        Opcode::ImmAtomicAnd => "imm_atomic_and",
        Opcode::ImmAtomicOr => "imm_atomic_or",
        Opcode::ImmAtomicXor => "imm_atomic_xor",
        Opcode::ImmAtomicExch => "imm_atomic_exch",
        Opcode::ImmAtomicCmpExch => "imm_atomic_cmp_exch",
        Opcode::ImmAtomicIMax => "imm_atomic_imax",
        Opcode::ImmAtomicIMin => "imm_atomic_imin",
        Opcode::ImmAtomicUMax => "imm_atomic_umax",
        Opcode::ImmAtomicUMin => "imm_atomic_umin",
        Opcode::Sync => "sync",
        Opcode::SamplePos => "sample_pos",
        Opcode::SampleInfo => "sample_info",
        Opcode::Lod => "lod",
        Opcode::Msad => "msad",
    }
}

/// Produces a deterministic human-readable SM4/5 disassembly listing from a DXBC container.
pub fn disassemble_dxbc(bytes: &[u8]) -> Result<String, DxbcError> {
    let container = DxbcContainer::parse(bytes)?;
    let prog = Sm5Program::decode(container.shader_words())?;
    let mut out = String::with_capacity(2048);

    let _ = writeln!(
        out,
        "// {}_{}_{}",
        stage_prefix(prog.stage),
        prog.major_version,
        prog.minor_version
    );
    if !container.inputs.is_empty() {
        out.push_str("//\n// Input signature:\n");
        for e in &container.inputs {
            let _ = writeln!(
                out,
                "//   {:<16} idx={} reg=v{} type={:?} mask=0x{:x} sv={:?}",
                e.semantic_name,
                e.semantic_index,
                e.register,
                e.component_type,
                e.mask,
                e.system_value
            );
        }
    }
    if !container.outputs.is_empty() {
        out.push_str("//\n// Output signature:\n");
        for e in &container.outputs {
            let _ = writeln!(
                out,
                "//   {:<16} idx={} reg=o{} type={:?} mask=0x{:x} sv={:?}",
                e.semantic_name,
                e.semantic_index,
                e.register,
                e.component_type,
                e.mask,
                e.system_value
            );
        }
    }
    out.push('\n');

    for cb in &prog.cbuffers {
        let _ = writeln!(
            out,
            "dcl_constantbuffer {}[{}]",
            format_range('b', cb.lower_bound, cb.upper_bound, cb.space),
            cb.size_vec4s
        );
    }
    for srv in &prog.srvs {
        let _ = writeln!(
            out,
            "dcl_resource_{:?} ({:?}) {}",
            srv.dim,
            srv.return_type,
            format_range('t', srv.lower_bound, srv.upper_bound, srv.space)
        );
    }
    for uav in &prog.uavs {
        let coh = if uav.globally_coherent { "_glc" } else { "" };
        let stride = if uav.byte_stride > 0 {
            format!(" stride={}", uav.byte_stride)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "dcl_uav_{:?}{coh} ({:?}{stride}) {}",
            uav.dim,
            uav.return_type,
            format_range('u', uav.lower_bound, uav.upper_bound, uav.space)
        );
    }
    for s in &prog.samplers {
        let mode = if s.is_comparison {
            "mode_comparison"
        } else {
            "mode_default"
        };
        let _ = writeln!(
            out,
            "dcl_sampler {} ({mode})",
            format_range('s', s.lower_bound, s.upper_bound, s.space)
        );
    }
    if prog.temp_count > 0 {
        let _ = writeln!(out, "dcl_temps {}", prog.temp_count);
    }
    for x in &prog.indexable_temps {
        let _ = writeln!(
            out,
            "dcl_indexableTemp x{}[{}], {}",
            x.index, x.vec4_count, x.num_components
        );
    }
    for tg in &prog.tgsms {
        if tg.is_structured {
            let _ = writeln!(
                out,
                "dcl_tgsm_structured g{}, stride={}, count={}",
                tg.index,
                tg.byte_stride,
                tg.byte_size.checked_div(tg.byte_stride).unwrap_or(0)
            );
        } else {
            let _ = writeln!(out, "dcl_tgsm_raw g{}, {}", tg.index, tg.byte_size);
        }
    }
    if prog.stage == ShaderStage::Compute {
        let _ = writeln!(
            out,
            "dcl_thread_group {}, {}, {}",
            prog.thread_group[0], prog.thread_group[1], prog.thread_group[2]
        );
    }
    out.push('\n');

    for (idx, ins) in prog.instructions.iter().enumerate() {
        let sat = if ins.saturate { "_sat" } else { "" };
        let test = match ins.opcode {
            Opcode::If | Opcode::BreakC | Opcode::ContinueC | Opcode::RetC | Opcode::Discard => {
                if ins.test_nonzero { "_nz" } else { "_z" }
            }
            _ => "",
        };
        let _ = write!(out, "{idx:04}: {}{test}{sat}", opcode_mnemonic(ins.opcode));
        for (oi, op) in ins.operands.iter().enumerate() {
            if oi == 0 {
                out.push(' ');
            } else {
                out.push_str(", ");
            }
            out.push_str(&format_operand(op));
        }
        if ins.sample_offset != [0, 0, 0] {
            let _ = write!(
                out,
                "  // offset({}, {}, {})",
                ins.sample_offset[0], ins.sample_offset[1], ins.sample_offset[2]
            );
        }
        out.push('\n');
    }

    Ok(out)
}
