//! Pure-Rust DXIL reflection, root-binding inference, and LLVM 3.7 / DXIL SSA IR formatting.

use core::fmt::Write as _;

use crate::dxil::{
    DxilCompType, DxilContainer, DxilProgram, DxilResource, DxilResourceClass, DxilResourceShape,
    DxilSigElement,
};
use crate::ir::{ConstVal, Inst, InstKind, LlvmModule, LlvmType};
use crate::{DescRangeBinding, DescType, DxilError, RootBindingPlan, RootParamBinding, ShaderStage};

/// Reflected resource declaration extracted from DXIL `dx.resources` metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxilResourceInfo {
    pub id: u32,
    pub class: DxilResourceClass,
    pub shape: DxilResourceShape,
    pub comp_type: DxilCompType,
    pub space: u32,
    pub lower_bound: u32,
    pub range_size: u32,
    pub struct_stride: u32,
    pub cb_size_bytes: u32,
}

/// Structured reflection summary for a DXIL shader blob (SM6.0–6.6).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxilReflection {
    pub stage: ShaderStage,
    pub shader_model: (u32, u32),
    pub entry_name: String,
    pub threads_per_threadgroup: [u32; 3],
    pub basic_block_count: usize,
    pub instruction_count: usize,
    pub inputs: Vec<DxilSigElement>,
    pub outputs: Vec<DxilSigElement>,
    pub cbvs: Vec<DxilResourceInfo>,
    pub srvs: Vec<DxilResourceInfo>,
    pub uavs: Vec<DxilResourceInfo>,
    pub samplers: Vec<DxilResourceInfo>,
}

fn res_to_info(r: &DxilResource) -> DxilResourceInfo {
    DxilResourceInfo {
        id: r.record_id,
        class: r.class,
        shape: r.shape,
        comp_type: r.comp_type,
        space: r.space,
        lower_bound: r.lower_bound,
        range_size: r.range_size,
        struct_stride: r.struct_stride,
        cb_size_bytes: r.cb_size_bytes,
    }
}

/// Parses a DXBC-wrapped or raw LLVM 3.7 DXIL blob and returns structured reflection metadata.
pub fn reflect_dxil(bytes: &[u8]) -> Result<DxilReflection, DxilError> {
    let container = DxilContainer::parse(bytes)?;
    let module = LlvmModule::parse(container.bitcode())?;
    let prog = DxilProgram::from_module(&container, &module)?;
    let body = prog.entry_body();
    let instruction_count = body.blocks.iter().map(|b| b.instructions.len()).sum();

    Ok(DxilReflection {
        stage: prog.stage,
        shader_model: prog.shader_model,
        entry_name: prog.entry_name.clone(),
        threads_per_threadgroup: prog.threads_per_threadgroup,
        basic_block_count: body.blocks.len(),
        instruction_count,
        inputs: prog.inputs.clone(),
        outputs: prog.outputs.clone(),
        cbvs: prog.cbvs.iter().map(res_to_info).collect(),
        srvs: prog.srvs.iter().map(res_to_info).collect(),
        uavs: prog.uavs.iter().map(res_to_info).collect(),
        samplers: prog.samplers.iter().map(res_to_info).collect(),
    })
}

fn push_ranges(
    bounded: &mut Vec<DescRangeBinding>,
    unbounded: &mut Vec<DescRangeBinding>,
    off: &mut u32,
    kind: DescType,
    items: &[DxilResource],
) {
    for r in items {
        if r.range_size == 0 || r.range_size == u32::MAX {
            unbounded.push(DescRangeBinding {
                kind,
                num_descriptors: u32::MAX,
                base_register: r.lower_bound,
                register_space: r.space,
                offset_in_descriptors: 0,
            });
        } else {
            bounded.push(DescRangeBinding {
                kind,
                num_descriptors: r.range_size,
                base_register: r.lower_bound,
                register_space: r.space,
                offset_in_descriptors: *off,
            });
            *off = off.saturating_add(r.range_size);
        }
    }
}

/// Infers a minimal [`RootBindingPlan`] covering every resource declared in `prog`.
pub fn infer_root_binding_plan(prog: &DxilProgram<'_>) -> RootBindingPlan {
    let mut cbv_srv_uav = Vec::new();
    let mut unbounded_tables = Vec::new();
    let mut off = 0u32;
    push_ranges(
        &mut cbv_srv_uav,
        &mut unbounded_tables,
        &mut off,
        DescType::Cbv,
        &prog.cbvs,
    );
    push_ranges(
        &mut cbv_srv_uav,
        &mut unbounded_tables,
        &mut off,
        DescType::Srv,
        &prog.srvs,
    );
    push_ranges(
        &mut cbv_srv_uav,
        &mut unbounded_tables,
        &mut off,
        DescType::Uav,
        &prog.uavs,
    );

    let mut samplers = Vec::new();
    let mut soff = 0u32;
    push_ranges(
        &mut samplers,
        &mut unbounded_tables,
        &mut soff,
        DescType::Sampler,
        &prog.samplers,
    );

    let mut params = Vec::new();
    if !cbv_srv_uav.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: cbv_srv_uav,
            visibility: 0,
        });
    }
    if !samplers.is_empty() {
        params.push(RootParamBinding::DescriptorTable {
            ranges: samplers,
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

fn dxil_op_name(op: u32) -> &'static str {
    match op {
        0 => "tempRegLoad",
        1 => "tempRegStore",
        2 => "minPrecXRegLoad",
        3 => "minPrecXRegStore",
        4 => "loadInput",
        5 => "storeOutput",
        6 => "fabs",
        7 => "saturate",
        8 => "isNaN",
        9 => "isInf",
        10 => "isFinite",
        11 => "isNormal",
        12 => "cos",
        13 => "sin",
        14 => "tan",
        15 => "acos",
        16 => "asin",
        17 => "atan",
        18 => "hcos",
        19 => "hsin",
        20 => "htan",
        21 => "exp",
        22 => "frc",
        23 => "log",
        24 => "sqrt",
        25 => "rsqrt",
        26 => "round_ne",
        27 => "round_ni",
        28 => "round_pi",
        29 => "round_z",
        30 => "bfrev",
        31 => "countbits",
        32 => "firstbitLo",
        33 => "firstbitHi",
        34 => "firstbitSHi",
        35 => "fmax",
        36 => "fmin",
        37 => "imax",
        38 => "imin",
        39 => "umax",
        40 => "umin",
        41 => "umul",
        42 => "imad",
        43 => "umad",
        46 => "fmad",
        47 => "dot2",
        48 => "dot3",
        49 => "dot4",
        50 => "ibfe",
        51 => "ubfe",
        52 => "bfi",
        57 => "createHandle",
        59 => "cbufferLoadLegacy",
        60 => "sample",
        61 => "sampleBias",
        62 => "sampleLevel",
        63 => "sampleGrad",
        64 => "sampleCmp",
        65 => "sampleCmpLevelZero",
        66 => "textureLoad",
        67 => "textureStore",
        68 => "bufferLoad",
        69 => "bufferStore",
        70 => "bufferUpdateCounter",
        71 => "checkAccessFullyMapped",
        72 => "getDimensions",
        73 => "textureGather",
        74 => "textureGatherCmp",
        78 => "atomicBinOp",
        79 => "atomicCompareExchange",
        80 => "barrier",
        82 => "discard",
        83 => "derivCoarseX",
        84 => "derivCoarseY",
        85 => "derivFineX",
        86 => "derivFineY",
        90 => "sampleIndex",
        91 => "coverage",
        93 => "threadId",
        94 => "groupId",
        95 => "threadIdInGroup",
        96 => "flattenedThreadIdInGroup",
        108 => "primitiveID",
        110 => "waveIsFirstLane",
        111 => "waveGetLaneIndex",
        112 => "waveGetLaneCount",
        113 => "waveAnyTrue",
        114 => "waveAllTrue",
        115 => "waveActiveAllEqual",
        116 => "waveActiveBallot",
        117 => "waveReadLaneAt",
        118 => "waveReadLaneFirst",
        119 => "waveActiveOp",
        120 => "waveActiveBit",
        121 => "wavePrefixOp",
        122 => "quadReadLaneAt",
        123 => "quadOp",
        124 => "bitcastI16toF16",
        125 => "bitcastF16toI16",
        126 => "bitcastI32toF32",
        127 => "bitcastF32toI32",
        139 => "rawBufferLoad",
        140 => "rawBufferStore",
        142 => "dot4AddI8Packed",
        143 => "dot4AddU8Packed",
        158 => "cbufferLoad",
        162 => "dot2AddHalf",
        _ => "op",
    }
}

fn format_type(module: &LlvmModule, ty_id: usize) -> String {
    match module.type_of(ty_id) {
        Some(LlvmType::Void) => "void".into(),
        Some(LlvmType::Half) => "half".into(),
        Some(LlvmType::Float) => "float".into(),
        Some(LlvmType::Double) => "double".into(),
        Some(LlvmType::Int(b)) => format!("i{b}"),
        Some(LlvmType::Label) => "label".into(),
        Some(LlvmType::Metadata) => "metadata".into(),
        Some(LlvmType::Opaque) => "opaque".into(),
        Some(LlvmType::Pointer {
            pointee,
            addr_space,
        }) => {
            if *addr_space == 0 {
                format!("{}*", format_type(module, *pointee))
            } else {
                format!("{} addrspace({addr_space})*", format_type(module, *pointee))
            }
        }
        Some(LlvmType::Array { len, elem }) => format!("[{len} x {}]", format_type(module, *elem)),
        Some(LlvmType::Vector { len, elem }) => format!("<{len} x {}>", format_type(module, *elem)),
        Some(LlvmType::Struct {
            name: Some(name), ..
        }) => format!("%\"{name}\""),
        Some(LlvmType::Struct { fields, .. }) => format!("struct<{}>", fields.len()),
        Some(LlvmType::Function { .. }) => "fn".into(),
        None => format!("ty#{ty_id}"),
    }
}

fn format_val(prog: &DxilProgram<'_>, vid: usize) -> String {
    let body = prog.entry_body();
    let cv = body
        .local_consts
        .get(&vid)
        .or_else(|| prog.module.global_consts.get(&vid));
    match cv {
        Some(ConstVal::Null(_)) => "zeroinitializer".into(),
        Some(ConstVal::Undef(_)) => "undef".into(),
        Some(ConstVal::Int(_, v)) => format!("{v}"),
        Some(ConstVal::FloatBits(ty, bits)) => match prog.module.type_of(*ty) {
            Some(LlvmType::Float) => format!("{}", f32::from_bits(*bits as u32)),
            Some(LlvmType::Double) => format!("{}", f64::from_bits(*bits)),
            _ => format!("0x{bits:x}"),
        },
        Some(ConstVal::Aggregate(_, elems)) => format!("{{{} elems}}", elems.len()),
        Some(ConstVal::Data(_, raw)) => format!("[{} data]", raw.len()),
        Some(ConstVal::Bytes(_, b)) => format!("c\"[{} bytes]\"", b.len()),
        _ => format!("%v{vid}"),
    }
}

fn binop_name(op: u32) -> &'static str {
    match op {
        0 => "add",
        1 => "sub",
        2 => "mul",
        3 => "udiv",
        4 => "sdiv/fdiv",
        5 => "urem",
        6 => "srem/frem",
        7 => "shl",
        8 => "lshr",
        9 => "ashr",
        10 => "and",
        11 => "or",
        12 => "xor",
        _ => "binop",
    }
}

fn cast_name(op: u32) -> &'static str {
    match op {
        0 => "trunc",
        1 => "zext",
        2 => "sext",
        3 => "fptoui",
        4 => "fptosi",
        5 => "uitofp",
        6 => "sitofp",
        7 => "fptrunc",
        8 => "fpext",
        11 => "bitcast",
        _ => "cast",
    }
}

fn format_inst(prog: &DxilProgram<'_>, inst: &Inst) -> String {
    let prefix = match inst.value_id {
        Some(vid) => format!("%v{vid} = "),
        None => String::new(),
    };
    let ty = format_type(prog.module, inst.ty);
    match &inst.kind {
        InstKind::BinOp { op, lhs, rhs, .. } => {
            format!(
                "{prefix}{} {ty} {}, {}",
                binop_name(*op),
                format_val(prog, *lhs),
                format_val(prog, *rhs)
            )
        }
        InstKind::Cast { op, src, dst_ty } => {
            format!(
                "{prefix}{} {} to {}",
                cast_name(*op),
                format_val(prog, *src),
                format_type(prog.module, *dst_ty)
            )
        }
        InstKind::Cmp { pred, lhs, rhs } => {
            format!(
                "{prefix}cmp(pred={pred}) {}, {}",
                format_val(prog, *lhs),
                format_val(prog, *rhs)
            )
        }
        InstKind::Select {
            cond,
            true_val,
            false_val,
        } => {
            format!(
                "{prefix}select {}, {}, {}",
                format_val(prog, *cond),
                format_val(prog, *true_val),
                format_val(prog, *false_val)
            )
        }
        InstKind::ExtractVal { agg, indices } => {
            let idxs: Vec<String> = indices.iter().map(|i| i.to_string()).collect();
            format!(
                "{prefix}extractvalue {}, {}",
                format_val(prog, *agg),
                idxs.join(", ")
            )
        }
        InstKind::InsertVal { agg, val, indices } => {
            let idxs: Vec<String> = indices.iter().map(|i| i.to_string()).collect();
            format!(
                "{prefix}insertvalue {}, {}, {}",
                format_val(prog, *agg),
                format_val(prog, *val),
                idxs.join(", ")
            )
        }
        InstKind::ExtractElem { vec, idx } => {
            format!(
                "{prefix}extractelement {}, {}",
                format_val(prog, *vec),
                format_val(prog, *idx)
            )
        }
        InstKind::InsertElem { vec, val, idx } => {
            format!(
                "{prefix}insertelement {}, {}, {}",
                format_val(prog, *vec),
                format_val(prog, *val),
                format_val(prog, *idx)
            )
        }
        InstKind::ShuffleVec { v0, v1, mask } => {
            format!(
                "{prefix}shufflevector {}, {}, {}",
                format_val(prog, *v0),
                format_val(prog, *v1),
                format_val(prog, *mask)
            )
        }
        InstKind::Alloca { elem_ty, count_val } => {
            format!(
                "{prefix}alloca {}, {}",
                format_type(prog.module, *elem_ty),
                format_val(prog, *count_val)
            )
        }
        InstKind::Gep { ptr, indices } => {
            let idxs: Vec<String> = indices.iter().map(|&i| format_val(prog, i)).collect();
            format!(
                "{prefix}getelementptr {}, {}",
                format_val(prog, *ptr),
                idxs.join(", ")
            )
        }
        InstKind::Load { ptr } => format!("{prefix}load {ty}, {}", format_val(prog, *ptr)),
        InstKind::Store { ptr, val } => {
            format!(
                "store {}, {}",
                format_val(prog, *val),
                format_val(prog, *ptr)
            )
        }
        InstKind::AtomicRmw { op, ptr, val } => {
            format!(
                "{prefix}atomicrmw(op={op}) {}, {}",
                format_val(prog, *ptr),
                format_val(prog, *val)
            )
        }
        InstKind::CmpXchg { ptr, cmp, new_val } => {
            format!(
                "{prefix}cmpxchg {}, {}, {}",
                format_val(prog, *ptr),
                format_val(prog, *cmp),
                format_val(prog, *new_val)
            )
        }
        InstKind::Fence => "fence".into(),
        InstKind::Phi { incoming } => {
            let parts: Vec<String> = incoming
                .iter()
                .map(|&(v, bb)| format!("[ {}, %bb{bb} ]", format_val(prog, v)))
                .collect();
            format!("{prefix}phi {ty} {}", parts.join(", "))
        }
        InstKind::Call { callee, args } => {
            let fname = prog
                .module
                .functions
                .iter()
                .find(|f| f.value_id == *callee)
                .map(|f| f.name.as_str())
                .unwrap_or("unknown");
            let formatted_args: Vec<String> = args.iter().map(|&a| format_val(prog, a)).collect();
            let op_hint = if fname.starts_with("dx.op.") {
                args.first()
                    .and_then(|&a| match prog.entry_body().local_consts.get(&a)
                        .or_else(|| prog.module.global_consts.get(&a))
                    {
                        Some(ConstVal::Int(_, v)) => Some(*v as u32),
                        _ => None,
                    })
                    .map(|op| format!(" ; dx.op.{}", dxil_op_name(op)))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            format!(
                "{prefix}call {ty} @{fname}({}){op_hint}",
                formatted_args.join(", ")
            )
        }
        InstKind::Br { target } => format!("br label %bb{target}"),
        InstKind::CondBr {
            cond,
            true_bb,
            false_bb,
        } => {
            format!(
                "br i1 {}, label %bb{true_bb}, label %bb{false_bb}",
                format_val(prog, *cond)
            )
        }
        InstKind::Switch {
            cond,
            default_bb,
            cases,
        } => {
            let cstr: Vec<String> = cases
                .iter()
                .map(|&(v, bb)| format!("{} -> %bb{bb}", format_val(prog, v)))
                .collect();
            format!(
                "switch {}, default %bb{default_bb} [ {} ]",
                format_val(prog, *cond),
                cstr.join(", ")
            )
        }
        InstKind::Ret { val: Some(v) } => format!("ret {ty} {}", format_val(prog, *v)),
        InstKind::Ret { val: None } => "ret void".into(),
        InstKind::Unreachable => "unreachable".into(),
    }
}

/// Formats a deterministic human-readable DXIL / LLVM 3.7 SSA IR dump for a DXIL blob.
pub fn format_dxil_ir(bytes: &[u8]) -> Result<String, DxilError> {
    let container = DxilContainer::parse(bytes)?;
    let module = LlvmModule::parse(container.bitcode())?;
    let prog = DxilProgram::from_module(&container, &module)?;
    let body = prog.entry_body();

    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "; Shader Model: {:?} {}.{}",
        prog.stage, prog.shader_model.0, prog.shader_model.1
    );
    let _ = writeln!(out, "; Entry Point: @{}", prog.entry_name);
    if prog.stage == ShaderStage::Compute {
        let _ = writeln!(
            out,
            "; Threadgroup: {}x{}x{}",
            prog.threads_per_threadgroup[0],
            prog.threads_per_threadgroup[1],
            prog.threads_per_threadgroup[2]
        );
    }
    if !prog.inputs.is_empty() {
        out.push_str(";\n; Input signature:\n");
        for e in &prog.inputs {
            let _ = writeln!(
                out,
                ";   #{}: {}{} ({:?}, {:?}, {}x{})",
                e.sig_id,
                e.semantic_name,
                e.semantic_index,
                e.comp_type,
                e.semantic_kind,
                e.rows,
                e.cols
            );
        }
    }
    if !prog.outputs.is_empty() {
        out.push_str(";\n; Output signature:\n");
        for e in &prog.outputs {
            let _ = writeln!(
                out,
                ";   #{}: {}{} ({:?}, {:?}, {}x{})",
                e.sig_id,
                e.semantic_name,
                e.semantic_index,
                e.comp_type,
                e.semantic_kind,
                e.rows,
                e.cols
            );
        }
    }
    let write_res = |out: &mut String, label: &str, items: &[DxilResource]| {
        for r in items {
            let bound = if r.range_size == 0 || r.range_size == u32::MAX {
                format!("reg={}[]", r.lower_bound)
            } else if r.range_size == 1 {
                format!("reg={}", r.lower_bound)
            } else {
                format!("reg={}..{}", r.lower_bound, r.lower_bound + r.range_size - 1)
            };
            let _ = writeln!(
                out,
                "; {label} id={} {bound} space={} shape={:?} comp={:?}",
                r.record_id, r.space, r.shape, r.comp_type
            );
        }
    };
    if !prog.cbvs.is_empty()
        || !prog.srvs.is_empty()
        || !prog.uavs.is_empty()
        || !prog.samplers.is_empty()
    {
        out.push_str(";\n; Resources:\n");
        write_res(&mut out, "CBV", &prog.cbvs);
        write_res(&mut out, "SRV", &prog.srvs);
        write_res(&mut out, "UAV", &prog.uavs);
        write_res(&mut out, "SMP", &prog.samplers);
    }

    if !module.globals.is_empty() {
        out.push('\n');
        for g in &module.globals {
            let kind = if g.addr_space == 3 {
                "addrspace(3) groupshared"
            } else if g.is_const {
                "constant"
            } else {
                "global"
            };
            let _ = writeln!(
                out,
                "@{} = {kind} {}",
                if g.name.is_empty() {
                    format!("g{}", g.value_id)
                } else {
                    g.name.clone()
                },
                format_type(&module, g.pointee_ty)
            );
        }
    }

    let _ = writeln!(out, "\ndefine void @{}() {{", prog.entry_name);
    for (bb_idx, bb) in body.blocks.iter().enumerate() {
        let _ = writeln!(out, "bb{bb_idx}:");
        for inst in &bb.instructions {
            let _ = writeln!(out, "  {}", format_inst(&prog, inst));
        }
    }
    out.push_str("}\n");

    Ok(out)
}
