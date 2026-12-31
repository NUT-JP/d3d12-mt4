//! Clean-room DXIL SSA/CFG to Metal Shading Language 4 code generator.
//!
//! Emits MSL matching `mt4-core`'s Metal 4 bindless ABI:
//! - Top-level root argument buffer at `[[buffer(2)]]` (`4B` inline root constants, `8B` GPU VAs).
//! - 24-byte `IrDescriptorTableEntry` records (`{ gpu_va, texture_view_id, metadata }`).
//! - Static samplers bound directly at `[[sampler(shader_register)]]`.
//! - Vertex stage-in attributes starting at `[[attribute(11)]]`.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::cfg::{self, LoopAfter, Region};
use crate::dxil::{
    DxilCompType, DxilInterpMode, DxilProgram, DxilResource, DxilResourceClass, DxilResourceShape,
    DxilSemanticKind, DxilSigElement,
};
use crate::ir::{ConstVal, Inst, InstKind, LlvmType};
use crate::{
    DescType, DxilError, DxilStageInAttr, DxilTranslation, MslArgumentSpace, MslBindingModel,
    PixelShaderOptions, RootBindingPlan, RootParamBinding, RtvFormatClass, ShaderStage,
    StageOutputVar, StandaloneDxilTranslation, StandaloneMslBinding, StaticSamplerBinding,
    StreamOutputPlan, STAGE_IN_ATTRIBUTE_START_INDEX,
};

const OFFSET_APPEND: u32 = u32::MAX;
const MAX_CONST_ARRAY_LEN: u64 = 65_536;
const MAX_CONST_EVAL_DEPTH: usize = 64;
const D3D12_SHADER_VISIBILITY_ALL: u32 = 0;
const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
const D3D12_SHADER_VISIBILITY_HULL: u32 = 2;
const D3D12_SHADER_VISIBILITY_DOMAIN: u32 = 3;
const D3D12_SHADER_VISIBILITY_GEOMETRY: u32 = 4;
const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;

#[derive(Clone, Debug)]
struct ResolvedRange {
    kind: DescType,
    num_descriptors: u32,
    base_register: u32,
    register_space: u32,
    offset_in_descriptors: u32,
}

#[derive(Clone, Debug)]
enum ResolvedParam {
    DescriptorTable {
        param_idx: usize,
        visibility: u32,
        ranges: Vec<ResolvedRange>,
    },
    Constants32Bit {
        param_idx: usize,
        visibility: u32,
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
    },
    Descriptor {
        param_idx: usize,
        visibility: u32,
        kind: DescType,
        shader_register: u32,
        register_space: u32,
    },
}

#[derive(Clone, Debug)]
enum BindingLoc {
    InlineConstants {
        param_idx: usize,
        num_32bit_values: u32,
    },
    RootDescriptor {
        param_idx: usize,
    },
    TableEntry {
        param_idx: usize,
        offset_in_descriptors: u32,
        base_register: u32,
    },
    DirectHeap {
        index_vid: usize,
    },
    StaticSampler {
        metal_slot: u32,
    },
    StandaloneBuffer {
        param_name: String,
        byte_len: u32,
        bounded: bool,
    },
    StandaloneTexture {
        param_name: String,
    },
    StandaloneSampler {
        param_name: String,
    },
}

#[derive(Copy, Clone, Debug, Ord, PartialOrd, Eq, PartialEq)]
struct RegKey(u32, u32);

struct StandaloneDxilBindings {
    params: Vec<String>,
    bindings: Vec<StandaloneMslBinding>,
    map: BTreeMap<(DescType, u32, u32), BindingLoc>,
}

fn build_standalone_dxil_bindings(
    prog: &DxilProgram<'_>,
) -> Result<StandaloneDxilBindings, DxilError> {
    let all_res = prog
        .cbvs
        .iter()
        .chain(prog.srvs.iter())
        .chain(prog.uavs.iter())
        .chain(prog.samplers.iter());
    for r in all_res {
        if r.range_size == 0 || r.range_size == u32::MAX || r.range_size > 64 {
            return Err(DxilError::EmitError(format!(
                "unbounded or overly large resource range '{}' (space {}) not supported in standalone MSL mode",
                r.name, r.space
            )));
        }
    }
    if prog.stage == ShaderStage::Vertex && !prog.uavs.is_empty() {
        return Err(DxilError::EmitError(
            "writable UAV resources in non-void vertex shader are unsupported in standalone MSL mode; use mt4-bindless mode".into(),
        ));
    }

    // Track createHandle calls for dynamic index checks & depth-compare usage.
    let body = prog.entry_body();
    let mut handle_class_id_reg: HashMap<usize, (DxilResourceClass, u32, u32)> = HashMap::new();
    let const_u64 = |vid: usize| -> Option<u64> {
        match body
            .local_consts
            .get(&vid)
            .or_else(|| prog.module.global_consts.get(&vid))?
        {
            ConstVal::Int(_, v) => Some(*v),
            ConstVal::Null(_) | ConstVal::Undef(_) => Some(0),
            _ => None,
        }
    };
    let find_res = |class: DxilResourceClass, id: u32| -> Option<&DxilResource> {
        match class {
            DxilResourceClass::Cbv => prog.cbvs.iter().find(|r| r.record_id == id),
            DxilResourceClass::Srv => prog.srvs.iter().find(|r| r.record_id == id),
            DxilResourceClass::Uav => prog.uavs.iter().find(|r| r.record_id == id),
            DxilResourceClass::Sampler => prog.samplers.iter().find(|r| r.record_id == id),
        }
    };

    let mut srv_uses_cmp: BTreeSet<RegKey> = BTreeSet::new();
    let mut srv_uses_non_cmp: BTreeSet<RegKey> = BTreeSet::new();
    let mut srv_uses_sample: BTreeSet<RegKey> = BTreeSet::new();

    for bb in &body.blocks {
        for inst in &bb.instructions {
            if let InstKind::Call { callee, args } = &inst.kind {
                let fname = prog
                    .module
                    .functions
                    .iter()
                    .find(|f| f.value_id == *callee)
                    .map(|f| f.name.as_str())
                    .unwrap_or("");
                if !fname.starts_with("dx.op.") {
                    continue;
                }
                let Some(op) = args.first().and_then(|&a| const_u64(a)).map(|v| v as u32) else {
                    continue;
                };
                match op {
                    57 => {
                        let class_raw = args.get(1).and_then(|&a| const_u64(a)).unwrap_or(99) as u32;
                        let range_id = args.get(2).and_then(|&a| const_u64(a)).unwrap_or(0) as u32;
                        let idx_vid = args.get(3).copied();
                        let Some(class) = DxilResourceClass::from_u32(class_raw) else {
                            continue;
                        };
                        let Some(res) = find_res(class, range_id) else {
                            continue;
                        };
                        let reg = if let Some(iv) = idx_vid {
                            match const_u64(iv) {
                                Some(c) => c as u32,
                                None => {
                                    return Err(DxilError::EmitError(format!(
                                        "dynamic resource indexing on '{}' is not supported in standalone MSL mode",
                                        res.name
                                    )));
                                }
                            }
                        } else {
                            res.lower_bound
                        };
                        if let Some(vid) = inst.value_id {
                            handle_class_id_reg.insert(vid, (class, range_id, reg));
                        }
                    }
                    70 => {
                        return Err(DxilError::EmitError(
                            "UAV bufferUpdateCounter is not supported in standalone MSL mode"
                                .into(),
                        ));
                    }
                    60..=67 | 72..=74 => {
                        let is_cmp = matches!(op, 64 | 65 | 74);
                        let is_sample = matches!(op, 60..=65 | 73 | 74);
                        if let Some(&hvid) = args.get(1) {
                            if let Some(&(DxilResourceClass::Srv, range_id, reg)) =
                                handle_class_id_reg.get(&hvid)
                            {
                                if let Some(res) = find_res(DxilResourceClass::Srv, range_id) {
                                    let key = RegKey(res.space, reg);
                                    if is_cmp {
                                        srv_uses_cmp.insert(key);
                                    } else {
                                        srv_uses_non_cmp.insert(key);
                                    }
                                    if is_sample {
                                        srv_uses_sample.insert(key);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if let Some(key) = srv_uses_cmp.intersection(&srv_uses_non_cmp).next() {
        return Err(DxilError::EmitError(format!(
            "SRV t{} (space {}) used for both depth-compare and non-compare ops in standalone MSL mode",
            key.1, key.0
        )));
    }

    let mut params = Vec::new();
    let mut bindings = Vec::new();
    let mut map = BTreeMap::new();
    let mut buf_slot = 0u32;
    let mut tex_slot = 0u32;
    let mut samp_slot = 0u32;

    let mut cbs: Vec<(RegKey, u32)> = Vec::new();
    for r in &prog.cbvs {
        for reg in r.lower_bound..r.lower_bound.saturating_add(r.range_size) {
            cbs.push((RegKey(r.space, reg), r.cb_size_bytes));
        }
    }
    cbs.sort_by_key(|(k, _)| *k);
    cbs.dedup_by_key(|(k, _)| *k);
    for (RegKey(space, reg), cb_size) in cbs {
        let name = format!("cb_s{space}_b{reg}");
        if buf_slot > 30 {
            return Err(DxilError::EmitError(
                "standalone MSL exceeds Metal's 31 buffer binding slots (0..=30); use mt4-bindless mode".into(),
            ));
        }
        let idx = buf_slot;
        buf_slot += 1;
        params.push(format!("const device uchar* {name} [[buffer({idx})]]"));
        bindings.push(StandaloneMslBinding {
            kind: DescType::Cbv,
            shader_register: reg,
            register_space: space,
            msl_space: MslArgumentSpace::Buffer,
            msl_index: idx,
            msl_name: name.clone(),
        });
        map.insert(
            (DescType::Cbv, space, reg),
            BindingLoc::StandaloneBuffer {
                param_name: name,
                byte_len: cb_size,
                bounded: cb_size > 0,
            },
        );
    }

    let mut srv_bufs: Vec<RegKey> = Vec::new();
    let mut srv_texs: Vec<(RegKey, &DxilResource)> = Vec::new();
    for r in &prog.srvs {
        for reg in r.lower_bound..r.lower_bound.saturating_add(r.range_size) {
            let key = RegKey(r.space, reg);
            if matches!(
                r.shape,
                DxilResourceShape::RawBuffer | DxilResourceShape::StructuredBuffer
            ) {
                srv_bufs.push(key);
            } else {
                srv_texs.push((key, r));
            }
        }
    }
    srv_bufs.sort();
    srv_bufs.dedup();
    for RegKey(space, reg) in srv_bufs {
        if buf_slot > 30 {
            return Err(DxilError::EmitError(
                "standalone MSL exceeds Metal's 31 buffer binding slots (0..=30); use mt4-bindless mode".into(),
            ));
        }
        let name = format!("srv_s{space}_t{reg}");
        let idx = buf_slot;
        buf_slot += 1;
        params.push(format!("const device uchar* {name} [[buffer({idx})]]"));
        bindings.push(StandaloneMslBinding {
            kind: DescType::Srv,
            shader_register: reg,
            register_space: space,
            msl_space: MslArgumentSpace::Buffer,
            msl_index: idx,
            msl_name: name.clone(),
        });
        map.insert(
            (DescType::Srv, space, reg),
            BindingLoc::StandaloneBuffer {
                param_name: name,
                byte_len: 0,
                bounded: false,
            },
        );
    }

    let mut uav_bufs: Vec<RegKey> = Vec::new();
    let mut uav_texs: Vec<(RegKey, &DxilResource)> = Vec::new();
    for r in &prog.uavs {
        for reg in r.lower_bound..r.lower_bound.saturating_add(r.range_size) {
            let key = RegKey(r.space, reg);
            if matches!(
                r.shape,
                DxilResourceShape::RawBuffer | DxilResourceShape::StructuredBuffer
            ) {
                uav_bufs.push(key);
            } else {
                uav_texs.push((key, r));
            }
        }
    }
    uav_bufs.sort();
    uav_bufs.dedup();
    for RegKey(space, reg) in uav_bufs {
        if buf_slot > 30 {
            return Err(DxilError::EmitError(
                "standalone MSL exceeds Metal's 31 buffer binding slots (0..=30); use mt4-bindless mode".into(),
            ));
        }
        let name = format!("uav_s{space}_u{reg}");
        let idx = buf_slot;
        buf_slot += 1;
        params.push(format!("device uchar* {name} [[buffer({idx})]]"));
        bindings.push(StandaloneMslBinding {
            kind: DescType::Uav,
            shader_register: reg,
            register_space: space,
            msl_space: MslArgumentSpace::Buffer,
            msl_index: idx,
            msl_name: name.clone(),
        });
        map.insert(
            (DescType::Uav, space, reg),
            BindingLoc::StandaloneBuffer {
                param_name: name,
                byte_len: 0,
                bounded: false,
            },
        );
    }

    srv_texs.sort_by_key(|(k, _)| *k);
    srv_texs.dedup_by_key(|(k, _)| *k);
    for (key @ RegKey(space, reg), res) in srv_texs {
        let is_cmp = srv_uses_cmp.contains(&key);
        let for_sample = srv_uses_sample.contains(&key);
        let tex_ty = msl_texture_type(res.shape, res.comp_type, false, is_cmp, for_sample)?;
        let name = format!("srv_s{space}_t{reg}");
        let idx = tex_slot;
        tex_slot += 1;
        params.push(format!("{tex_ty} {name} [[texture({idx})]]"));
        bindings.push(StandaloneMslBinding {
            kind: DescType::Srv,
            shader_register: reg,
            register_space: space,
            msl_space: MslArgumentSpace::Texture,
            msl_index: idx,
            msl_name: name.clone(),
        });
        map.insert(
            (DescType::Srv, space, reg),
            BindingLoc::StandaloneTexture { param_name: name },
        );
    }

    uav_texs.sort_by_key(|(k, _)| *k);
    uav_texs.dedup_by_key(|(k, _)| *k);
    for (RegKey(space, reg), res) in uav_texs {
        let tex_ty = msl_texture_type(res.shape, res.comp_type, true, false, false)?;
        let name = format!("uav_s{space}_u{reg}");
        let idx = tex_slot;
        tex_slot += 1;
        params.push(format!("{tex_ty} {name} [[texture({idx})]]"));
        bindings.push(StandaloneMslBinding {
            kind: DescType::Uav,
            shader_register: reg,
            register_space: space,
            msl_space: MslArgumentSpace::Texture,
            msl_index: idx,
            msl_name: name.clone(),
        });
        map.insert(
            (DescType::Uav, space, reg),
            BindingLoc::StandaloneTexture { param_name: name },
        );
    }

    let mut samps: Vec<RegKey> = Vec::new();
    for r in &prog.samplers {
        for reg in r.lower_bound..r.lower_bound.saturating_add(r.range_size) {
            samps.push(RegKey(r.space, reg));
        }
    }
    samps.sort();
    samps.dedup();
    for RegKey(space, reg) in samps {
        let name = format!("samp_s{space}_s{reg}");
        let idx = samp_slot;
        samp_slot += 1;
        params.push(format!("sampler {name} [[sampler({idx})]]"));
        bindings.push(StandaloneMslBinding {
            kind: DescType::Sampler,
            shader_register: reg,
            register_space: space,
            msl_space: MslArgumentSpace::Sampler,
            msl_index: idx,
            msl_name: name.clone(),
        });
        map.insert(
            (DescType::Sampler, space, reg),
            BindingLoc::StandaloneSampler { param_name: name },
        );
    }

    Ok(StandaloneDxilBindings {
        params,
        bindings,
        map,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HandleInfo {
    class: DxilResourceClass,
    space: u32,
    lower_bound: u32,
    index_vid: Option<usize>,
    from_heap: Option<(usize, bool)>,
    shape: DxilResourceShape,
    comp_type: DxilCompType,
    struct_stride: u32,
    cb_size_bytes: u32,
}

#[derive(Clone, Debug)]
enum GepStep {
    Index(String),
    Field(usize),
}

#[derive(Clone, Debug)]
struct PtrInfo {
    root: String,
    steps: Vec<GepStep>,
    cur_ty: usize,
    addr_space: u32,
    global_id: Option<usize>,
}

impl PtrInfo {
    fn to_expr(&self) -> String {
        let mut s = self.root.clone();
        for step in &self.steps {
            match step {
                GepStep::Index(idx) => {
                    let _ = write!(s, "[{idx}]");
                }
                GepStep::Field(f) => {
                    let _ = write!(s, ".f{f}");
                }
            }
        }
        s
    }
}

fn stage_matches_visibility(stage: ShaderStage, visibility: u32) -> bool {
    match visibility {
        D3D12_SHADER_VISIBILITY_ALL => true,
        D3D12_SHADER_VISIBILITY_VERTEX => stage == ShaderStage::Vertex,
        D3D12_SHADER_VISIBILITY_HULL => stage == ShaderStage::Hull,
        D3D12_SHADER_VISIBILITY_DOMAIN => stage == ShaderStage::Domain,
        D3D12_SHADER_VISIBILITY_GEOMETRY => stage == ShaderStage::Geometry,
        D3D12_SHADER_VISIBILITY_PIXEL => stage == ShaderStage::Pixel,
        _ => false,
    }
}

fn resolve_plan(plan: &RootBindingPlan) -> Vec<ResolvedParam> {
    let mut out = Vec::with_capacity(plan.params.len());
    for (param_idx, p) in plan.params.iter().enumerate() {
        match p {
            RootParamBinding::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
                visibility,
            } => out.push(ResolvedParam::Constants32Bit {
                param_idx,
                visibility: *visibility,
                shader_register: *shader_register,
                register_space: *register_space,
                num_32bit_values: *num_32bit_values,
            }),
            RootParamBinding::Descriptor {
                kind,
                shader_register,
                register_space,
                visibility,
            } => out.push(ResolvedParam::Descriptor {
                param_idx,
                visibility: *visibility,
                kind: *kind,
                shader_register: *shader_register,
                register_space: *register_space,
            }),
            RootParamBinding::DescriptorTable { ranges, visibility } => {
                let mut resolved = Vec::with_capacity(ranges.len());
                let mut running_offset = 0u32;
                for r in ranges {
                    let off = if r.offset_in_descriptors == OFFSET_APPEND {
                        running_offset
                    } else {
                        r.offset_in_descriptors
                    };
                    running_offset = if r.num_descriptors == u32::MAX {
                        u32::MAX
                    } else {
                        off.saturating_add(r.num_descriptors)
                    };
                    resolved.push(ResolvedRange {
                        kind: r.kind,
                        num_descriptors: r.num_descriptors,
                        base_register: r.base_register,
                        register_space: r.register_space,
                        offset_in_descriptors: off,
                    });
                }
                out.push(ResolvedParam::DescriptorTable {
                    param_idx,
                    visibility: *visibility,
                    ranges: resolved,
                });
            }
        }
    }
    out
}

pub fn emit_msl(
    prog: &DxilProgram<'_>,
    root_plan: &RootBindingPlan,
    so_plan: Option<&StreamOutputPlan>,
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<DxilTranslation, DxilError> {
    let params = resolve_plan(root_plan);
    let has_root_args = params.iter().any(|p| match p {
        ResolvedParam::Constants32Bit {
            num_32bit_values, ..
        } => *num_32bit_values > 0,
        ResolvedParam::Descriptor { .. } | ResolvedParam::DescriptorTable { .. } => true,
    });

    let mut em = Emitter {
        prog,
        params,
        static_samplers: &root_plan.static_samplers,
        so_plan,
        ps_opts,
        binding_model: MslBindingModel::Mt4Bindless,
        standalone_params: Vec::new(),
        standalone_bindings: Vec::new(),
        standalone_map: BTreeMap::new(),
        stage_out_vars: Vec::new(),
        out: String::with_capacity(8192),
        indent: 0,
        has_root_args,
        ret_stmt: "return;".to_string(),
        handles: HashMap::new(),
        ptrs: HashMap::new(),
        atomic_globals: HashSet::new(),
        emitted_structs: HashSet::new(),
        uses_tid: false,
        uses_tgid: false,
        uses_gtid: false,
        uses_gidx: false,
        uses_lane_id: false,
        uses_simd_size: false,
        uses_prim_id: false,
        uses_sample_id: false,
        uses_cov: false,
        uses_precise_math: false,
        uses_res_heap: false,
        uses_samp_heap: false,
    };

    let (entry_point, so_entry_point, stage_in_attributes) = em.emit_module()?;
    Ok(DxilTranslation {
        msl_source: em.out,
        entry_point,
        so_entry_point,
        stage: prog.stage,
        stage_in_attributes,
        stage_out_vars: em.stage_out_vars,
        threads_per_threadgroup: prog.threads_per_threadgroup,
    })
}

pub fn emit_msl_standalone(
    prog: &DxilProgram<'_>,
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<StandaloneDxilTranslation, DxilError> {
    let StandaloneDxilBindings {
        params: standalone_params,
        bindings: standalone_bindings,
        map: standalone_map,
    } = build_standalone_dxil_bindings(prog)?;

    let mut em = Emitter {
        prog,
        params: Vec::new(),
        static_samplers: &[],
        so_plan: None,
        ps_opts,
        binding_model: MslBindingModel::Standalone,
        standalone_params,
        standalone_bindings,
        standalone_map,
        stage_out_vars: Vec::new(),
        out: String::with_capacity(8192),
        indent: 0,
        has_root_args: false,
        ret_stmt: "return;".to_string(),
        handles: HashMap::new(),
        ptrs: HashMap::new(),
        atomic_globals: HashSet::new(),
        emitted_structs: HashSet::new(),
        uses_tid: false,
        uses_tgid: false,
        uses_gtid: false,
        uses_gidx: false,
        uses_lane_id: false,
        uses_simd_size: false,
        uses_prim_id: false,
        uses_sample_id: false,
        uses_cov: false,
        uses_precise_math: false,
        uses_res_heap: false,
        uses_samp_heap: false,
    };

    let (entry_point, so_entry_point, stage_in_attributes) = em.emit_module()?;
    Ok(StandaloneDxilTranslation {
        translation: DxilTranslation {
            msl_source: em.out,
            entry_point,
            so_entry_point,
            stage: prog.stage,
            stage_in_attributes,
            stage_out_vars: em.stage_out_vars,
            threads_per_threadgroup: prog.threads_per_threadgroup,
        },
        bindings: em.standalone_bindings,
    })
}

struct Emitter<'a> {
    prog: &'a DxilProgram<'a>,
    params: Vec<ResolvedParam>,
    static_samplers: &'a [StaticSamplerBinding],
    so_plan: Option<&'a StreamOutputPlan>,
    ps_opts: Option<&'a PixelShaderOptions>,
    binding_model: MslBindingModel,
    standalone_params: Vec<String>,
    standalone_bindings: Vec<StandaloneMslBinding>,
    standalone_map: BTreeMap<(DescType, u32, u32), BindingLoc>,
    stage_out_vars: Vec<StageOutputVar>,
    out: String,
    indent: usize,
    has_root_args: bool,
    ret_stmt: String,
    handles: HashMap<usize, HandleInfo>,
    ptrs: HashMap<usize, PtrInfo>,
    atomic_globals: HashSet<usize>,
    emitted_structs: HashSet<usize>,
    uses_tid: bool,
    uses_tgid: bool,
    uses_gtid: bool,
    uses_gidx: bool,
    uses_lane_id: bool,
    uses_simd_size: bool,
    uses_prim_id: bool,
    uses_sample_id: bool,
    uses_cov: bool,
    uses_precise_math: bool,
    uses_res_heap: bool,
    uses_samp_heap: bool,
}

fn lane_char(lane: u32) -> char {
    match lane & 3 {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

fn comp_type_to_format_class(ct: DxilCompType) -> RtvFormatClass {
    if ct.is_uint() {
        RtvFormatClass::Uint
    } else if ct.is_sint() {
        RtvFormatClass::Sint
    } else {
        RtvFormatClass::Float
    }
}

fn msl_vec4_ty_for_class(cls: RtvFormatClass) -> &'static str {
    match cls {
        RtvFormatClass::Uint => "uint4",
        RtvFormatClass::Sint => "int4",
        _ => "float4",
    }
}

fn msl_vec4_ty_for_comp(ct: DxilCompType) -> &'static str {
    if ct.is_uint() {
        "uint4"
    } else if ct.is_sint() {
        "int4"
    } else {
        "float4"
    }
}

fn desc_type_for_class(class: DxilResourceClass) -> DescType {
    match class {
        DxilResourceClass::Srv => DescType::Srv,
        DxilResourceClass::Uav => DescType::Uav,
        DxilResourceClass::Cbv => DescType::Cbv,
        DxilResourceClass::Sampler => DescType::Sampler,
    }
}

fn msl_texture_type(
    shape: DxilResourceShape,
    comp: DxilCompType,
    is_uav: bool,
    is_depth_cmp: bool,
    for_sample: bool,
) -> Result<String, DxilError> {
    if is_depth_cmp {
        return match shape {
            DxilResourceShape::Texture2D => Ok("depth2d<float, access::sample>".into()),
            DxilResourceShape::Texture2DArray => Ok("depth2d_array<float, access::sample>".into()),
            DxilResourceShape::TextureCube => Ok("depthcube<float, access::sample>".into()),
            DxilResourceShape::TextureCubeArray => {
                Ok("depthcube_array<float, access::sample>".into())
            }
            other => Err(DxilError::EmitError(format!(
                "comparison sampling unsupported on {other:?}"
            ))),
        };
    }
    let elem = if comp.is_uint() {
        "uint"
    } else if comp.is_sint() {
        "int"
    } else {
        "float"
    };
    let access = if is_uav {
        "access::read_write"
    } else if for_sample {
        if matches!(
            shape,
            DxilResourceShape::TypedBuffer
                | DxilResourceShape::Texture2DMS
                | DxilResourceShape::Texture2DMSArray
        ) {
            return Err(DxilError::UnsupportedOp(format!(
                "sampling unsupported on {shape:?}"
            )));
        }
        "access::sample"
    } else if matches!(
        shape,
        DxilResourceShape::TypedBuffer
            | DxilResourceShape::Texture2DMS
            | DxilResourceShape::Texture2DMSArray
    ) || comp.is_uint()
        || comp.is_sint()
    {
        "access::read"
    } else {
        "access::sample"
    };
    let kind = match shape {
        DxilResourceShape::TypedBuffer => "texture_buffer",
        DxilResourceShape::Texture1D => "texture1d",
        DxilResourceShape::Texture1DArray => "texture1d_array",
        DxilResourceShape::Texture2D => "texture2d",
        DxilResourceShape::Texture2DArray => "texture2d_array",
        DxilResourceShape::Texture2DMS => "texture2d_ms",
        DxilResourceShape::Texture2DMSArray => "texture2d_ms_array",
        DxilResourceShape::Texture3D => "texture3d",
        DxilResourceShape::TextureCube => "texturecube",
        DxilResourceShape::TextureCubeArray => "texturecube_array",
        other => {
            return Err(DxilError::EmitError(format!(
                "expected texture/typed-buffer shape, got {other:?}"
            )));
        }
    };
    Ok(format!("{kind}<{elem}, {access}>"))
}

fn collect_cfg_succs(body: &crate::ir::FunctionBody) -> Vec<Vec<usize>> {
    body.blocks
        .iter()
        .map(|bb| {
            let mut out = Vec::new();
            for inst in &bb.instructions {
                match &inst.kind {
                    InstKind::Br { target } if !out.contains(target) => {
                        out.push(*target);
                    }
                    InstKind::CondBr {
                        true_bb, false_bb, ..
                    } => {
                        if !out.contains(true_bb) {
                            out.push(*true_bb);
                        }
                        if !out.contains(false_bb) {
                            out.push(*false_bb);
                        }
                    }
                    InstKind::Switch {
                        default_bb, cases, ..
                    } => {
                        if !out.contains(default_bb) {
                            out.push(*default_bb);
                        }
                        for &(_, t) in cases {
                            if !out.contains(&t) {
                                out.push(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
            out
        })
        .collect()
}

fn region_entry(r: &Region) -> Option<usize> {
    match r {
        Region::Block { bb, .. } => Some(*bb),
        Region::Loop { header, .. } => Some(*header),
        Region::Dispatch { entry, .. } => Some(*entry),
    }
}

#[derive(Clone, Debug)]
enum EdgeAction {
    Continue,
    Break {
        var: Option<String>,
        run_flag: Option<String>,
    },
    Fall {
        var: Option<String>,
    },
    DispatchJump {
        var: String,
    },
    Inline,
    FallbackReturn,
}

#[derive(Clone, Debug, Default)]
struct CfgEnv {
    actions: HashMap<usize, EdgeAction>,
}

impl CfgEnv {
    fn new() -> Self {
        Self::default()
    }
    fn set_continue(&mut self, target: usize) {
        self.actions.insert(target, EdgeAction::Continue);
    }
    fn set_break(&mut self, target: usize, var: Option<String>, run_flag: Option<String>) {
        self.actions
            .insert(target, EdgeAction::Break { var, run_flag });
    }
    fn set_fall(&mut self, target: usize, var: Option<String>) {
        self.actions.insert(target, EdgeAction::Fall { var });
    }
    fn set_dispatch(&mut self, target: usize, var: String) {
        self.actions.insert(target, EdgeAction::DispatchJump { var });
    }
    fn set_inline(&mut self, target: usize) {
        self.actions.insert(target, EdgeAction::Inline);
    }
    fn edge_action(&self, target: usize) -> EdgeAction {
        self.actions
            .get(&target)
            .cloned()
            .unwrap_or(EdgeAction::FallbackReturn)
    }
}

fn is_handle_or_meta_struct(ty: &LlvmType) -> bool {
    match ty {
        LlvmType::Struct {
            name: Some(name), ..
        } => {
            name.contains("dx.types.Handle")
                || name.contains("dx.types.ResBind")
                || name.contains("dx.types.ResourceProperties")
        }
        LlvmType::Opaque | LlvmType::Void | LlvmType::Label | LlvmType::Metadata => true,
        _ => false,
    }
}

impl<'a> Emitter<'a> {
    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn const_val(&self, vid: usize) -> Option<&'a ConstVal> {
        let body = self.prog.entry_body();
        body.local_consts
            .get(&vid)
            .or_else(|| self.prog.module.global_consts.get(&vid))
    }

    fn const_u64(&self, vid: usize) -> Option<u64> {
        match self.const_val(vid)? {
            ConstVal::Int(_, v) => Some(*v),
            ConstVal::Null(_) | ConstVal::Undef(_) => Some(0),
            _ => None,
        }
    }

    fn val_ty(&self, vid: usize) -> usize {
        self.prog
            .entry_body()
            .value_types
            .get(&vid)
            .copied()
            .or_else(|| self.prog.module.value_types.get(&vid).copied())
            .unwrap_or(0)
    }

    fn fn_name(&self, callee_vid: usize) -> Option<&'a str> {
        self.prog
            .module
            .functions
            .iter()
            .find(|f| f.value_id == callee_vid)
            .map(|f| f.name.as_str())
    }

    fn msl_type(&self, ty_id: usize) -> Result<String, DxilError> {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Void) => Ok("void".into()),
            Some(LlvmType::Half) => Ok("half".into()),
            Some(LlvmType::Float) | Some(LlvmType::Double) => Ok("float".into()),
            Some(LlvmType::Int(1)) => Ok("bool".into()),
            Some(LlvmType::Int(8)) => Ok("uchar".into()),
            Some(LlvmType::Int(16)) => Ok("ushort".into()),
            Some(LlvmType::Int(32)) => Ok("uint".into()),
            Some(LlvmType::Int(64)) => Ok("uint64_t".into()),
            Some(LlvmType::Int(b)) if *b <= 32 => Ok("uint".into()),
            Some(LlvmType::Int(_)) => Ok("uint64_t".into()),
            Some(LlvmType::Vector { len, elem }) => {
                let base = self.msl_type(*elem)?;
                Ok(format!("{base}{len}"))
            }
            Some(LlvmType::Struct { .. }) => Ok(format!("Mt4Struct_{ty_id}")),
            other => Err(DxilError::EmitError(format!(
                "unsupported MSL value type {other:?} (id={ty_id})"
            ))),
        }
    }

    fn signed_msl_type(&self, ty_id: usize) -> &'static str {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Int(8)) => "char",
            Some(LlvmType::Int(16)) => "short",
            Some(LlvmType::Int(64)) => "int64_t",
            _ => "int",
        }
    }

    fn is_float_ty(&self, ty_id: usize) -> bool {
        matches!(
            self.prog.module.type_of(ty_id),
            Some(LlvmType::Half | LlvmType::Float | LlvmType::Double)
        )
    }

    fn int_bits(&self, ty_id: usize) -> u32 {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Int(b)) => *b,
            _ => 32,
        }
    }

    fn find_binding(&self, kind: DescType, reg: u32, space: u32) -> Option<BindingLoc> {
        if self.binding_model == MslBindingModel::Standalone {
            return self.standalone_map.get(&(kind, space, reg)).cloned();
        }
        let stage = self.prog.stage;
        for p in &self.params {
            match p {
                ResolvedParam::Constants32Bit {
                    param_idx,
                    visibility,
                    shader_register,
                    register_space,
                    num_32bit_values,
                } if stage_matches_visibility(stage, *visibility)
                    && kind == DescType::Cbv
                    && *shader_register == reg
                    && *register_space == space =>
                {
                    return Some(BindingLoc::InlineConstants {
                        param_idx: *param_idx,
                        num_32bit_values: *num_32bit_values,
                    });
                }
                ResolvedParam::Descriptor {
                    param_idx,
                    visibility,
                    kind: pk,
                    shader_register,
                    register_space,
                } if stage_matches_visibility(stage, *visibility)
                    && *pk == kind
                    && *shader_register == reg
                    && *register_space == space =>
                {
                    return Some(BindingLoc::RootDescriptor {
                        param_idx: *param_idx,
                    });
                }
                ResolvedParam::DescriptorTable {
                    param_idx,
                    visibility,
                    ranges,
                } if stage_matches_visibility(stage, *visibility) => {
                    for r in ranges {
                        if r.kind == kind && r.register_space == space && reg >= r.base_register {
                            let in_range = r.num_descriptors == u32::MAX
                                || reg < r.base_register.saturating_add(r.num_descriptors);
                            if in_range {
                                return Some(BindingLoc::TableEntry {
                                    param_idx: *param_idx,
                                    offset_in_descriptors: r.offset_in_descriptors,
                                    base_register: r.base_register,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if kind == DescType::Sampler {
            for s in self.static_samplers {
                if stage_matches_visibility(stage, s.visibility)
                    && s.shader_register == reg
                    && s.register_space == space
                {
                    return Some(BindingLoc::StaticSampler {
                        metal_slot: s.shader_register,
                    });
                }
            }
        }
        None
    }

    fn scan_entry_features(&mut self) {
        let body = self.prog.entry_body();
        let mut ptr_to_global: HashMap<usize, usize> = HashMap::new();
        for g in &self.prog.module.globals {
            ptr_to_global.insert(g.value_id, g.value_id);
        }
        for bb in &body.blocks {
            for inst in &bb.instructions {
                match &inst.kind {
                    InstKind::Gep { ptr, .. } => {
                        if let Some(&gid) = ptr_to_global.get(ptr) {
                            if let Some(vid) = inst.value_id {
                                ptr_to_global.insert(vid, gid);
                            }
                        }
                    }
                    InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                        if let Some(&gid) = ptr_to_global.get(ptr) {
                            self.atomic_globals.insert(gid);
                        }
                    }
                    InstKind::BinOp {
                        op,
                        fast_math_flags,
                        ..
                    } if matches!(*op, 0 | 1 | 2 | 4)
                        && self.is_float_ty(inst.ty)
                        && (*fast_math_flags & 1) == 0 =>
                    {
                        self.uses_precise_math = true;
                    }
                    InstKind::Call { callee, args } => {
                        if let Some(name) = self.fn_name(*callee) {
                            if name.starts_with("dx.op.") {
                                if let Some(op) = args.first().and_then(|&a| self.const_u64(a)) {
                                    match op as u32 {
                                        93 => self.uses_tid = true,
                                        94 => self.uses_tgid = true,
                                        95 => self.uses_gtid = true,
                                        96 => self.uses_gidx = true,
                                        111 => self.uses_lane_id = true,
                                        112 => self.uses_simd_size = true,
                                        108 => self.uses_prim_id = true,
                                        90 => self.uses_sample_id = true,
                                        91 => self.uses_cov = true,
                                        46 | 162 => self.uses_precise_math = true,
                                        218 => {
                                            let is_samp = args
                                                .get(2)
                                                .and_then(|&a| self.const_u64(a))
                                                .unwrap_or(0)
                                                != 0;
                                            if is_samp {
                                                self.uses_samp_heap = true;
                                            } else {
                                                self.uses_res_heap = true;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn emit_preamble(&mut self) {
        if self.uses_precise_math {
            self.out.push_str("// MT4_PRECISE_MATH\n");
        }
        self.out.push_str(
            r#"#include <metal_stdlib>
using namespace metal;
"#,
        );
        if self.binding_model != MslBindingModel::Standalone {
            self.out.push_str(
                r#"
struct Mt4BufDescEntry {
    uint64_t gpu_va;
    uint64_t tex_id;
    uint64_t metadata;
};
static_assert(sizeof(Mt4BufDescEntry) == 24, "Mt4BufDescEntry must be 24 bytes");

struct Mt4SamplerEntry {
    sampler samp;
    uint64_t tex_id;
    uint64_t metadata;
};
static_assert(sizeof(Mt4SamplerEntry) == 24, "Mt4SamplerEntry must be 24 bytes");

template <typename TexT>
struct Mt4TexDescEntry {
    uint64_t gpu_va;
    TexT tex;
    uint64_t metadata;
};
"#,
            );
        }
        self.out.push_str(
            r#"
static inline uint mt4_ftoi(float f) {
    if (isnan(f)) return 0u;
    if (f > 2147483520.0f) return 0x7FFFFFFFu;
    if (f <= -2147483648.0f) return 0x80000000u;
    return as_type<uint>(int(f));
}

static inline uint mt4_ftou(float f) {
    if (isnan(f) || f <= 0.0f) return 0u;
    if (f > 4294967040.0f) return 0xFFFFFFFFu;
    return uint(f);
}

static inline uint mt4_firstbit_hi(ushort v) { return (v == ushort(0u)) ? 0xFFFFFFFFu : uint(clz(v)); }
static inline uint mt4_firstbit_hi(uint v) { return (v == 0u) ? 0xFFFFFFFFu : clz(v); }
static inline uint mt4_firstbit_hi(uint64_t v) { return (v == 0ul) ? 0xFFFFFFFFu : uint(clz(v)); }
static inline uint mt4_firstbit_lo(ushort v) { return (v == ushort(0u)) ? 0xFFFFFFFFu : uint(ctz(v)); }
static inline uint mt4_firstbit_lo(uint v) { return (v == 0u) ? 0xFFFFFFFFu : ctz(v); }
static inline uint mt4_firstbit_lo(uint64_t v) { return (v == 0ul) ? 0xFFFFFFFFu : uint(ctz(v)); }
static inline uint mt4_firstbit_shi(short x) {
    ushort v = (x < short(0)) ? ushort(~ushort(x)) : ushort(x);
    return (v == ushort(0u)) ? 0xFFFFFFFFu : uint(clz(v));
}
static inline uint mt4_firstbit_shi(int x) {
    uint v = (x < 0) ? ~uint(x) : uint(x);
    return (v == 0u) ? 0xFFFFFFFFu : clz(v);
}
static inline uint mt4_firstbit_shi(int64_t x) {
    uint64_t v = (x < 0l) ? ~uint64_t(x) : uint64_t(x);
    return (v == 0ul) ? 0xFFFFFFFFu : uint(clz(v));
}

static inline uint mt4_ubfe(uint w, uint o, uint v) {
    if (w == 0u) return 0u;
    o &= 31u;
    if (w >= 32u) return v >> o;
    if (w + o < 32u) return (v << (32u - (w + o))) >> (32u - w);
    return v >> o;
}

static inline uint mt4_ibfe(uint w, uint o, uint v) {
    if (w == 0u) return 0u;
    o &= 31u;
    if (w >= 32u) return as_type<uint>(as_type<int>(v) >> o);
    if (w + o < 32u) return as_type<uint>(as_type<int>(v << (32u - (w + o))) >> (32u - w));
    return as_type<uint>(as_type<int>(v) >> o);
}

static inline uint mt4_bfi(uint w, uint o, uint ins, uint base) {
    if (w == 0u) return base;
    o &= 31u;
    uint mask = (w >= 32u) ? (0xFFFFFFFFu << o) : (((1u << w) - 1u) << o);
    return ((ins << o) & mask) | (base & ~mask);
}

static inline uint mt4_msad4(uint ref, uint src, uint accum) {
    uint sum = accum;
    for (uint i = 0u; i < 4u; ++i) {
        uint r = (ref >> (i * 8u)) & 0xFFu;
        uint s = (src >> (i * 8u)) & 0xFFu;
        if (r != 0u) {
            sum += (r >= s) ? (r - s) : (s - r);
        }
    }
    return sum;
}

static inline uint mt4_dot4_u8(uint a, uint b, uint acc) {
    uint sum = acc;
    for (uint i = 0u; i < 4u; ++i) {
        sum += ((a >> (i * 8u)) & 0xFFu) * ((b >> (i * 8u)) & 0xFFu);
    }
    return sum;
}

static inline uint mt4_dot4_i8(uint a, uint b, uint acc) {
    int sum = as_type<int>(acc);
    for (uint i = 0u; i < 4u; ++i) {
        int sa = int(char((a >> (i * 8u)) & 0xFFu));
        int sb = int(char((b >> (i * 8u)) & 0xFFu));
        sum += sa * sb;
    }
    return as_type<uint>(sum);
}

static inline uint mt4_load_buf_bytes(uint64_t va, uint byte_len, uint64_t byte_off, uint elem_bytes, bool bounded) {
    if (va == 0ul) return 0u;
    if (bounded && (byte_off + uint64_t(elem_bytes) > uint64_t(byte_len))) return 0u;
    const device uchar* p = reinterpret_cast<const device uchar*>(va + byte_off);
    if (elem_bytes == 1u) return uint(p[0]);
    if (elem_bytes == 2u) return uint(p[0]) | (uint(p[1]) << 8u);
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

static inline void mt4_store_buf_bytes(uint64_t va, uint byte_len, uint64_t byte_off, uint elem_bytes, uint val, bool bounded) {
    if (va == 0ul) return;
    if (bounded && (byte_off + uint64_t(elem_bytes) > uint64_t(byte_len))) return;
    device uchar* p = reinterpret_cast<device uchar*>(va + byte_off);
    p[0] = uchar(val & 0xFFu);
    if (elem_bytes >= 2u) p[1] = uchar((val >> 8u) & 0xFFu);
    if (elem_bytes >= 4u) {
        p[2] = uchar((val >> 16u) & 0xFFu);
        p[3] = uchar((val >> 24u) & 0xFFu);
    }
}

static inline uint mt4_f32tof16(float f) {
    uint bits = as_type<uint>(f);
    uint sign = (bits >> 16u) & 0x8000u;
    uint exp = (bits >> 23u) & 0xFFu;
    uint mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) return sign | ((mant != 0u) ? 0x7E00u : 0x7C00u);
    if (exp > 142u) return sign | 0x7BFFu;
    if (exp >= 113u) return sign | ((exp - 112u) << 10u) | (mant >> 13u);
    if (exp >= 103u) return sign | ((0x00800000u | mant) >> (126u - exp));
    return sign;
}
static inline float mt4_f16tof32(uint u) { return float(as_type<half>(ushort(u & 0xFFFFu))); }

static inline float mt4_precise_mad(float a, float b, float c) {
#pragma clang fp contract(off)
    volatile float p = a * b;
    return p + c;
}
static inline half mt4_precise_mad(half a, half b, half c) {
#pragma clang fp contract(off)
    volatile half p = a * b;
    return p + c;
}

static inline float2 mt4_sample_pos(uint count, uint idx) {
    if (count == 2u) {
        const float2 p2[2] = { float2(4.0f, 4.0f), float2(-4.0f, -4.0f) };
        return (idx < 2u) ? (p2[idx] / 16.0f) : float2(0.0f);
    }
    if (count == 4u) {
        const float2 p4[4] = {
            float2(-2.0f, -6.0f), float2(6.0f, -2.0f),
            float2(-6.0f, 2.0f), float2(2.0f, 6.0f)
        };
        return (idx < 4u) ? (p4[idx] / 16.0f) : float2(0.0f);
    }
    if (count == 8u) {
        const float2 p8[8] = {
            float2(1.0f, -3.0f), float2(-1.0f, 3.0f), float2(5.0f, 1.0f), float2(-3.0f, -5.0f),
            float2(-5.0f, 5.0f), float2(-7.0f, -1.0f), float2(3.0f, 7.0f), float2(7.0f, -7.0f)
        };
        return (idx < 8u) ? (p8[idx] / 16.0f) : float2(0.0f);
    }
    if (count == 16u) {
        const float2 p16[16] = {
            float2(1.0f, 1.0f), float2(-1.0f, -3.0f), float2(-3.0f, 2.0f), float2(4.0f, -1.0f),
            float2(-5.0f, -2.0f), float2(2.0f, 5.0f), float2(5.0f, 3.0f), float2(3.0f, -5.0f),
            float2(-2.0f, 6.0f), float2(0.0f, -7.0f), float2(-4.0f, -6.0f), float2(-6.0f, 4.0f),
            float2(-8.0f, 0.0f), float2(7.0f, -4.0f), float2(6.0f, 7.0f), float2(-7.0f, -8.0f)
        };
        return (idx < 16u) ? (p16[idx] / 16.0f) : float2(0.0f);
    }
    return float2(0.0f);
}

static inline uint mt4_load_buf_u32(uint64_t va, uint byte_len, uint64_t byte_off, bool bounded) {
    if (va == 0ul) return 0u;
    if (bounded && (byte_off + 4ul > uint64_t(byte_len))) return 0u;
    uint64_t addr = va + byte_off;
    if ((addr & 3ul) == 0ul) {
        return *reinterpret_cast<const device uint*>(addr);
    }
    const device uchar* p = reinterpret_cast<const device uchar*>(addr);
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

static inline void mt4_store_buf_u32(uint64_t va, uint byte_len, uint64_t byte_off, uint val, bool bounded) {
    if (va == 0ul) return;
    if (bounded && (byte_off + 4ul > uint64_t(byte_len))) return;
    uint64_t addr = va + byte_off;
    if ((addr & 3ul) == 0ul) {
        *reinterpret_cast<device uint*>(addr) = val;
        return;
    }
    device uchar* p = reinterpret_cast<device uchar*>(addr);
    p[0] = uchar(val & 0xFFu);
    p[1] = uchar((val >> 8u) & 0xFFu);
    p[2] = uchar((val >> 16u) & 0xFFu);
    p[3] = uchar((val >> 24u) & 0xFFu);
}

static inline uint4 mt4_load_cb_u4(uint64_t va, uint byte_len, uint vec_idx, bool bounded) {
    if (va == 0ul) return uint4(0u);
    uint64_t off = uint64_t(vec_idx) * 16ul;
    if (bounded && (off + 16ul > uint64_t(byte_len))) {
        uint4 res = uint4(0u);
        if (off + 4ul <= uint64_t(byte_len)) res.x = mt4_load_buf_u32(va, byte_len, off, false);
        if (off + 8ul <= uint64_t(byte_len)) res.y = mt4_load_buf_u32(va, byte_len, off + 4ul, false);
        if (off + 12ul <= uint64_t(byte_len)) res.z = mt4_load_buf_u32(va, byte_len, off + 8ul, false);
        return res;
    }
    uint64_t addr = va + off;
    if ((addr & 15ul) == 0ul) {
        return *reinterpret_cast<const device uint4*>(addr);
    }
    return uint4(
        mt4_load_buf_u32(va, byte_len, off, false),
        mt4_load_buf_u32(va, byte_len, off + 4ul, false),
        mt4_load_buf_u32(va, byte_len, off + 8ul, false),
        mt4_load_buf_u32(va, byte_len, off + 12ul, false)
    );
}

static inline uint4 mt4_pack_texel(float4 v) { return as_type<uint4>(v); }
static inline uint4 mt4_pack_texel(uint4 v) { return v; }
static inline uint4 mt4_pack_texel(int4 v) { return as_type<uint4>(v); }
"#,
        );
    }

    fn emit_root_args_struct(&mut self) {
        if !self.has_root_args {
            return;
        }
        self.out.push_str("\nstruct Mt4RootArgs {\n");
        for p in &self.params {
            match p {
                ResolvedParam::Constants32Bit {
                    param_idx,
                    num_32bit_values,
                    ..
                } => {
                    if *num_32bit_values > 0 {
                        let _ = writeln!(self.out, "    uint p{param_idx}[{num_32bit_values}];");
                    }
                }
                ResolvedParam::Descriptor { param_idx, .. }
                | ResolvedParam::DescriptorTable { param_idx, .. } => {
                    let _ = writeln!(self.out, "    uint64_t p{param_idx};");
                }
            }
        }
        self.out.push_str("};\n");
    }

    fn struct_contains_pointer(&self, ty_id: usize, depth: usize) -> bool {
        if depth > MAX_CONST_EVAL_DEPTH {
            return false;
        }
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Pointer { .. }) => true,
            Some(LlvmType::Array { elem, .. }) | Some(LlvmType::Vector { elem, .. }) => {
                self.struct_contains_pointer(*elem, depth + 1)
            }
            Some(LlvmType::Struct { fields, .. }) => fields
                .iter()
                .any(|&ft| self.struct_contains_pointer(ft, depth + 1)),
            _ => false,
        }
    }

    fn collect_structs(&self, ty_id: usize, needed: &mut Vec<usize>, depth: usize) {
        if depth > MAX_CONST_EVAL_DEPTH {
            return;
        }
        match self.prog.module.type_of(ty_id) {
            Some(ty @ LlvmType::Struct { .. })
                if !is_handle_or_meta_struct(ty)
                    && !self.struct_contains_pointer(ty_id, depth)
                    && !needed.contains(&ty_id) =>
            {
                needed.push(ty_id);
            }
            Some(LlvmType::Array { elem, .. }) | Some(LlvmType::Vector { elem, .. }) => {
                self.collect_structs(*elem, needed, depth + 1);
            }
            Some(LlvmType::Pointer { pointee, .. }) => {
                self.collect_structs(*pointee, needed, depth + 1);
            }
            _ => {}
        }
    }

    fn emit_needed_structs(&mut self) -> Result<(), DxilError> {
        let mut needed = Vec::new();
        for g in &self.prog.module.globals {
            if g.addr_space == 3
                || (g.is_const
                    && g.addr_space == 0
                    && g.init_val.is_some()
                    && matches!(
                        self.prog.module.type_of(g.pointee_ty),
                        Some(LlvmType::Array { .. })
                    ))
            {
                self.collect_structs(g.pointee_ty, &mut needed, 0);
            }
        }
        let body = self.prog.entry_body();
        for bb in &body.blocks {
            for inst in &bb.instructions {
                if let InstKind::Alloca { elem_ty, .. } = inst.kind {
                    self.collect_structs(elem_ty, &mut needed, 0);
                }
                if inst.value_id.is_some() {
                    self.collect_structs(inst.ty, &mut needed, 0);
                }
            }
        }

        for ty_id in needed {
            self.emit_struct_def(ty_id)?;
        }
        Ok(())
    }

    fn emit_struct_def(&mut self, ty_id: usize) -> Result<(), DxilError> {
        if !self.emitted_structs.insert(ty_id) {
            return Ok(());
        }
        let Some(LlvmType::Struct { fields, .. }) = self.prog.module.type_of(ty_id) else {
            return Ok(());
        };
        let fields = fields.clone();
        for &ft in &fields {
            if let Some(LlvmType::Struct { .. }) = self.prog.module.type_of(ft) {
                if !is_handle_or_meta_struct(self.prog.module.type_of(ft).unwrap()) {
                    self.emit_struct_def(ft)?;
                }
            }
        }
        let _ = writeln!(self.out, "\nstruct Mt4Struct_{ty_id} {{");
        for (i, &ft) in fields.iter().enumerate() {
            let fty = self.msl_type(ft)?;
            let _ = writeln!(self.out, "    {fty} f{i};");
        }
        if fields.is_empty() {
            self.out.push_str("    uint _pad;\n");
        }
        self.out.push_str("};\n");
        Ok(())
    }

    fn emit_const_globals(&mut self) -> Result<(), DxilError> {
        for g in &self.prog.module.globals {
            if !g.is_const || g.addr_space != 0 {
                continue;
            }
            let Some(init_vid) = g.init_val else {
                continue;
            };
            if let Some(LlvmType::Array { len, elem }) = self.prog.module.type_of(g.pointee_ty) {
                if *len > MAX_CONST_ARRAY_LEN {
                    return Err(DxilError::EmitError(format!(
                        "constant global array length {len} exceeds limit {MAX_CONST_ARRAY_LEN}"
                    )));
                }
                let elem_msl = self.msl_type(*elem)?;
                let vals = self.extract_const_array(init_vid, *len as usize, *elem)?;
                let _ = write!(self.out, "\nconstant {elem_msl} _g{}[{len}] = {{ ", g.value_id);
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(v);
                }
                self.out.push_str(" };\n");
            }
        }
        Ok(())
    }

    fn extract_const_array(
        &self,
        init_vid: usize,
        len: usize,
        elem_ty: usize,
    ) -> Result<Vec<String>, DxilError> {
        let mut out = Vec::with_capacity(len);
        match self.prog.module.global_consts.get(&init_vid) {
            Some(ConstVal::Aggregate(_, elems)) => {
                for &ev in elems {
                    out.push(self.eval_val(ev)?);
                }
            }
            Some(ConstVal::Data(_, raw)) => {
                for &bits in raw {
                    out.push(self.format_raw_const(elem_ty, bits));
                }
            }
            Some(ConstVal::Bytes(_, bytes)) => {
                for &b in bytes {
                    out.push(format!("{b}u"));
                }
            }
            _ => {
                let z = self.zero_val_for_ty(elem_ty)?;
                for _ in 0..len {
                    out.push(z.clone());
                }
            }
        }
        while out.len() < len {
            out.push(self.zero_val_for_ty(elem_ty)?);
        }
        out.truncate(len);
        Ok(out)
    }

    fn format_raw_const(&self, ty_id: usize, bits: u64) -> String {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Float) => format!("as_type<float>(0x{:08x}u)", bits as u32),
            Some(LlvmType::Half) => format!("as_type<half>(ushort(0x{:04x}u))", bits as u16),
            Some(LlvmType::Double) => {
                let f = f64::from_bits(bits) as f32;
                format!("as_type<float>(0x{:08x}u)", f.to_bits())
            }
            Some(LlvmType::Int(1)) => if bits != 0 { "true".into() } else { "false".into() },
            Some(LlvmType::Int(8)) => format!("uchar(0x{:02x}u)", bits as u8),
            Some(LlvmType::Int(16)) => format!("ushort(0x{:04x}u)", bits as u16),
            Some(LlvmType::Int(64)) => format!("0x{:016x}ul", bits),
            _ => format!("0x{:08x}u", bits as u32),
        }
    }

    fn zero_val_for_ty(&self, ty_id: usize) -> Result<String, DxilError> {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Half) => Ok("half(0.0h)".into()),
            Some(LlvmType::Float) | Some(LlvmType::Double) => Ok("0.0f".into()),
            Some(LlvmType::Int(1)) => Ok("false".into()),
            Some(LlvmType::Int(8)) => Ok("uchar(0u)".into()),
            Some(LlvmType::Int(16)) => Ok("ushort(0u)".into()),
            Some(LlvmType::Int(64)) => Ok("0ul".into()),
            Some(LlvmType::Int(_)) => Ok("0u".into()),
            Some(LlvmType::Vector { .. }) => {
                let ty = self.msl_type(ty_id)?;
                Ok(format!("{ty}(0)"))
            }
            Some(LlvmType::Struct { .. }) => {
                let ty = self.msl_type(ty_id)?;
                Ok(format!("{ty}{{}}"))
            }
            _ => Ok("0u".into()),
        }
    }

    fn eval_val(&self, vid: usize) -> Result<String, DxilError> {
        self.eval_val_depth(vid, 0)
    }

    fn eval_val_depth(&self, vid: usize, depth: usize) -> Result<String, DxilError> {
        if depth > MAX_CONST_EVAL_DEPTH {
            return Err(DxilError::IrDecodeError(
                "cyclic or excessively nested constant aggregate".into(),
            ));
        }
        if let Some(cv) = self.const_val(vid) {
            return match cv {
                ConstVal::Null(ty) | ConstVal::Undef(ty) => self.zero_val_for_ty(*ty),
                ConstVal::Int(ty, v) => Ok(self.format_raw_const(*ty, *v)),
                ConstVal::FloatBits(ty, bits) => Ok(self.format_raw_const(*ty, *bits)),
                ConstVal::Aggregate(ty, elems) => {
                    let mty = self.msl_type(*ty)?;
                    let mut parts = Vec::with_capacity(elems.len());
                    for &e in elems {
                        parts.push(self.eval_val_depth(e, depth + 1)?);
                    }
                    match self.prog.module.type_of(*ty) {
                        Some(LlvmType::Vector { .. }) => Ok(format!("{mty}({})", parts.join(", "))),
                        _ => Ok(format!("{mty}{{{}}}", parts.join(", "))),
                    }
                }
                ConstVal::Data(ty, raw) => {
                    let mty = self.msl_type(*ty)?;
                    let elem = match self.prog.module.type_of(*ty) {
                        Some(LlvmType::Vector { elem, .. }) => *elem,
                        _ => *ty,
                    };
                    let parts: Vec<String> =
                        raw.iter().map(|&b| self.format_raw_const(elem, b)).collect();
                    Ok(format!("{mty}({})", parts.join(", ")))
                }
                _ => {
                    let ty = self.val_ty(vid);
                    self.zero_val_for_ty(ty)
                }
            };
        }
        Ok(format!("v{vid}"))
    }

    fn eval_val_as_u32(&self, vid: usize) -> Result<String, DxilError> {
        let e = self.eval_val(vid)?;
        let ty = self.val_ty(vid);
        Ok(match self.prog.module.type_of(ty) {
            Some(LlvmType::Float) | Some(LlvmType::Double) => format!("as_type<uint>({e})"),
            Some(LlvmType::Half) => format!("uint(as_type<ushort>({e}))"),
            Some(LlvmType::Int(1)) => format!("(({e}) ? 1u : 0u)"),
            Some(LlvmType::Int(8) | LlvmType::Int(16) | LlvmType::Int(64)) => format!("uint({e})"),
            _ => e,
        })
    }

    fn eval_val_as_i32(&self, vid: usize) -> Result<String, DxilError> {
        let u = self.eval_val_as_u32(vid)?;
        Ok(format!("as_type<int>({u})"))
    }

    fn eval_val_as_f32(&self, vid: usize) -> Result<String, DxilError> {
        let e = self.eval_val(vid)?;
        let ty = self.val_ty(vid);
        Ok(match self.prog.module.type_of(ty) {
            Some(LlvmType::Float) | Some(LlvmType::Double) => e,
            Some(LlvmType::Half) => format!("float({e})"),
            Some(LlvmType::Int(32)) => format!("as_type<float>({e})"),
            _ => format!("float({e})"),
        })
    }

    fn arg_f32(&self, args: &[usize], idx: usize) -> Result<String, DxilError> {
        match args.get(idx) {
            Some(&vid) => self.eval_val_as_f32(vid),
            None => Ok("0.0f".into()),
        }
    }

    fn emit_binding_params(&self, params: &mut Vec<String>) {
        if self.binding_model == MslBindingModel::Standalone {
            for p in &self.standalone_params {
                params.push(p.clone());
            }
            return;
        }
        if self.uses_res_heap {
            params.push("const device Mt4BufDescEntry* _mt4_res_heap [[buffer(0)]]".to_string());
        }
        if self.uses_samp_heap {
            params.push("const device Mt4BufDescEntry* _mt4_samp_heap [[buffer(1)]]".to_string());
        }
        if self.has_root_args {
            params.push("constant Mt4RootArgs* root_args [[buffer(2)]]".to_string());
        }
        self.emit_static_sampler_params(params);
    }

    fn emit_static_sampler_params(&self, params: &mut Vec<String>) {
        let mut emitted = Vec::new();
        for s in self.static_samplers {
            if stage_matches_visibility(self.prog.stage, s.visibility)
                && !emitted.contains(&s.shader_register)
            {
                emitted.push(s.shader_register);
                params.push(format!(
                    "sampler mt4_static_s{} [[sampler({})]]",
                    s.shader_register, s.shader_register
                ));
            }
        }
    }

    fn emit_module(&mut self) -> Result<(String, Option<String>, Vec<DxilStageInAttr>), DxilError> {
        self.scan_entry_features();
        self.emit_preamble();
        self.emit_root_args_struct();
        self.emit_needed_structs()?;
        self.emit_const_globals()?;

        match self.prog.stage {
            ShaderStage::Compute => {
                self.emit_compute_entry()?;
                Ok(("main_cs".to_string(), None, Vec::new()))
            }
            ShaderStage::Vertex => {
                let (attrs, so_ep) = self.emit_vertex_entry()?;
                Ok(("main_vs".to_string(), so_ep, attrs))
            }
            ShaderStage::Pixel => {
                self.emit_pixel_entry()?;
                Ok(("main_ps".to_string(), None, Vec::new()))
            }
            other => Err(DxilError::UnsupportedStage(other)),
        }
    }

    fn emit_compute_entry(&mut self) -> Result<(), DxilError> {
        let mut fn_params = Vec::new();
        self.emit_binding_params(&mut fn_params);
        if self.uses_tid {
            fn_params.push("uint3 v_tid [[thread_position_in_grid]]".to_string());
        }
        if self.uses_tgid {
            fn_params.push("uint3 v_tgid [[threadgroup_position_in_grid]]".to_string());
        }
        if self.uses_gtid {
            fn_params.push("uint3 v_gtid [[thread_position_in_threadgroup]]".to_string());
        }
        if self.uses_gidx {
            fn_params.push("uint v_gidx [[thread_index_in_threadgroup]]".to_string());
        }
        if self.uses_lane_id {
            fn_params.push("uint v_lane_id [[thread_index_in_simdgroup]]".to_string());
        }
        if self.uses_simd_size {
            fn_params.push("uint v_simd_size [[threads_per_simdgroup]]".to_string());
        }

        self.ret_stmt = "return;".to_string();
        self.out.push_str("\nkernel void main_cs(\n");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        self.emit_entry_body()?;
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_vertex_entry(&mut self) -> Result<(Vec<DxilStageInAttr>, Option<String>), DxilError> {
        if self.uses_lane_id || self.uses_simd_size {
            return Err(DxilError::UnsupportedOp(
                "wave lane intrinsics in vertex stage".into(),
            ));
        }
        let mut stage_in_attrs = Vec::new();
        let mut vs_in_fields: Vec<(usize, &DxilSigElement, u32)> = Vec::new();
        let mut has_vertex_id = false;
        let mut has_instance_id = false;

        for elem in &self.prog.inputs {
            match elem.semantic_kind {
                DxilSemanticKind::VertexId => has_vertex_id = true,
                DxilSemanticKind::InstanceId => has_instance_id = true,
                _ => {
                    let k = vs_in_fields.len();
                    let base = if self.binding_model == MslBindingModel::Standalone {
                        0
                    } else {
                        STAGE_IN_ATTRIBUTE_START_INDEX
                    };
                    let attr_idx = base + k as u32;
                    stage_in_attrs.push(DxilStageInAttr {
                        name: elem.canonical_name(),
                        attribute_index: attr_idx,
                    });
                    vs_in_fields.push((k, elem, attr_idx));
                }
            }
        }

        if !vs_in_fields.is_empty() {
            self.out.push_str("\nstruct VsIn {\n");
            for (k, elem, attr_idx) in &vs_in_fields {
                let ty = msl_vec4_ty_for_comp(elem.comp_type);
                let _ = writeln!(self.out, "    {ty} a{k} [[attribute({attr_idx})]];");
            }
            self.out.push_str("};\n");
        }

        self.out.push_str("\nstruct VsOut {\n");
        let mut has_pos = false;
        for (idx, elem) in self.prog.outputs.iter().enumerate() {
            match elem.semantic_kind {
                DxilSemanticKind::Position => {
                    has_pos = true;
                    self.out.push_str("    float4 pos [[position]];\n");
                }
                DxilSemanticKind::RenderTargetArrayIndex => {
                    self.out
                        .push_str("    uint rt_index [[render_target_array_index]];\n");
                    self.out
                        .push_str("    uint4 rt_index_v [[user(s_sv_rt_idx)]] [[flat]];\n");
                    self.stage_out_vars.push(StageOutputVar {
                        user_tag: "s_sv_rt_idx".to_string(),
                        format_class: RtvFormatClass::Uint,
                    });
                }
                DxilSemanticKind::ViewportArrayIndex => {
                    self.out
                        .push_str("    uint vp_index [[viewport_array_index]];\n");
                    self.out
                        .push_str("    uint4 vp_index_v [[user(s_sv_vp_idx)]] [[flat]];\n");
                    self.stage_out_vars.push(StageOutputVar {
                        user_tag: "s_sv_vp_idx".to_string(),
                        format_class: RtvFormatClass::Uint,
                    });
                }
                DxilSemanticKind::Arbitrary
                | DxilSemanticKind::ClipDistance
                | DxilSemanticKind::CullDistance => {
                    let ty = msl_vec4_ty_for_comp(elem.comp_type);
                    let tag = elem.msl_user_tag();
                    let flat = if elem.comp_type.is_uint() || elem.comp_type.is_sint() {
                        " [[flat]]"
                    } else {
                        ""
                    };
                    let _ = writeln!(self.out, "    {ty} out_{idx} [[user({tag})]]{flat};");
                    self.stage_out_vars.push(StageOutputVar {
                        user_tag: tag,
                        format_class: comp_type_to_format_class(elem.comp_type),
                    });
                }
                _ => {}
            }
        }
        if !has_pos {
            self.out.push_str("    float4 pos [[position]];\n");
        }
        self.out.push_str("};\n");

        let mut fn_params = Vec::new();
        if !vs_in_fields.is_empty() {
            fn_params.push("VsIn in [[stage_in]]".to_string());
        }
        self.emit_binding_params(&mut fn_params);
        if has_vertex_id {
            fn_params.push("uint v_vid [[vertex_id]]".to_string());
            fn_params.push("uint v_base_vert [[base_vertex]]".to_string());
        }
        if has_instance_id {
            fn_params.push("uint v_iid [[instance_id]]".to_string());
            fn_params.push("uint v_base_inst [[base_instance]]".to_string());
        }

        self.ret_stmt = "return mt4_out;".to_string();
        self.out.push_str("\nvertex VsOut main_vs(\n");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        self.line("VsOut mt4_out = {};");
        self.emit_sig_in_storage_vs(&vs_in_fields);
        self.emit_entry_body()?;
        self.line("return mt4_out;");
        self.indent = 0;
        self.out.push_str("}\n");

        let so_ep = if let Some(so_plan) = self.so_plan {
            if !so_plan.entries.is_empty() {
                self.emit_vertex_so_entry(so_plan, &vs_in_fields)?;
                Some("main_vs_so".to_string())
            } else {
                None
            }
        } else {
            None
        };

        Ok((stage_in_attrs, so_ep))
    }

    fn emit_vertex_so_entry(
        &mut self,
        so_plan: &StreamOutputPlan,
        vs_in_fields: &[(usize, &DxilSigElement, u32)],
    ) -> Result<(), DxilError> {
        self.out.push_str(mt4_dxbc::msl::MT4_SO_MSL_HELPERS);
        self.out.push_str(
            "\nstatic inline void mt4_write_so(VsOut mt4_out, constant Mt4SoDrawInfo& so, uint gid) {\n",
        );
        self.indent = 1;
        let mut slot_byte_off = [0u32; 4];
        for entry in &so_plan.entries {
            if entry.stream != 0 || entry.output_slot >= 4 {
                continue;
            }
            let slot = entry.output_slot as usize;
            let field_off = slot_byte_off[slot];
            slot_byte_off[slot] = slot_byte_off[slot].saturating_add((entry.component_count as u32) * 4);
            if entry.semantic_name.is_empty() {
                continue;
            }
            if let Some((idx, out_elem)) = self.prog.outputs.iter().enumerate().find(|(_, o)| {
                o.semantic_name.eq_ignore_ascii_case(&entry.semantic_name)
                    && o.semantic_index == entry.semantic_index
            }) {
                let vec_expr = match out_elem.semantic_kind {
                    DxilSemanticKind::Position => "as_type<uint4>(mt4_out.pos)".to_string(),
                    DxilSemanticKind::RenderTargetArrayIndex => {
                        "uint4(mt4_out.rt_index, 0u, 0u, 0u)".to_string()
                    }
                    DxilSemanticKind::ViewportArrayIndex => {
                        "uint4(mt4_out.vp_index, 0u, 0u, 0u)".to_string()
                    }
                    DxilSemanticKind::Arbitrary
                    | DxilSemanticKind::ClipDistance
                    | DxilSemanticKind::CullDistance => {
                        if out_elem.comp_type.is_uint() {
                            format!("mt4_out.out_{idx}")
                        } else {
                            format!("as_type<uint4>(mt4_out.out_{idx})")
                        }
                    }
                    _ => continue,
                };
                self.line("{");
                self.indent += 1;
                self.line(&format!("uint4 so_v = {vec_expr};"));
                for c in 0..entry.component_count {
                    let lane = (entry.start_component + c) as u32;
                    if lane < 4 {
                        let off = field_off + (c as u32) * 4;
                        self.line(&format!(
                            "mt4_so_write_u32(so.targets[{slot}], gid, {off}u, so_v.{});",
                            lane_char(lane)
                        ));
                    }
                }
                self.indent -= 1;
                self.line("}");
            }
        }
        self.indent = 0;
        self.out.push_str("}\n");

        let mut fn_params = Vec::new();
        if self.uses_res_heap {
            fn_params.push("const device Mt4BufDescEntry* _mt4_res_heap [[buffer(0)]]".to_string());
        }
        if self.uses_samp_heap {
            fn_params.push("const device Mt4BufDescEntry* _mt4_samp_heap [[buffer(1)]]".to_string());
        }
        if self.has_root_args {
            fn_params.push("constant Mt4RootArgs* root_args [[buffer(2)]]".to_string());
        }
        fn_params.push("constant Mt4SoDrawInfo& so [[buffer(3)]]".to_string());
        self.emit_static_sampler_params(&mut fn_params);
        fn_params.push("uint gid [[thread_position_in_grid]]".to_string());

        self.ret_stmt = "mt4_write_so(mt4_out, so, gid); return;".to_string();
        self.out.push_str("\nkernel void main_vs_so(\n");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        self.line("if (gid >= so.total_verts) return;");
        self.line("uint inst = (so.emitted_per_inst > 0u) ? (gid / so.emitted_per_inst) : 0u;");
        self.line("uint out_v = (so.emitted_per_inst > 0u) ? (gid % so.emitted_per_inst) : 0u;");
        self.line("uint sv_vid = 0u;");
        self.line("uint vb_vid = mt4_so_resolve_vid(so, out_v, sv_vid);");
        self.line("(void)vb_vid; (void)sv_vid;");
        self.line("VsOut mt4_out = {};");

        for (_, elem, _) in vs_in_fields {
            let sid = elem.sig_id;
            if let Some(ve) = so_plan.input_elements.iter().find(|ie| {
                ie.semantic_name.eq_ignore_ascii_case(&elem.semantic_name)
                    && ie.semantic_index == elem.semantic_index
            }) {
                if ve.input_slot < 16 {
                    let idx_expr = if ve.per_instance {
                        if ve.step_rate == 0 {
                            "so.start_instance".to_string()
                        } else {
                            format!("(so.start_instance + (inst / {}u))", ve.step_rate)
                        }
                    } else {
                        "vb_vid".to_string()
                    };
                    self.line(&format!(
                        "uint4 _in_{sid} = mt4_so_pull_attr(so.vbs[{}], {idx_expr}, {}u, {}u);",
                        ve.input_slot, ve.byte_offset, ve.format
                    ));
                } else {
                    self.line(&format!("uint4 _in_{sid} = uint4(0u);"));
                }
            } else {
                self.line(&format!("uint4 _in_{sid} = uint4(0u);"));
            }
        }
        for elem in &self.prog.inputs {
            match elem.semantic_kind {
                DxilSemanticKind::VertexId => {
                    self.line(&format!("uint4 _in_{} = uint4(sv_vid);", elem.sig_id));
                }
                DxilSemanticKind::InstanceId => {
                    self.line(&format!("uint4 _in_{} = uint4(inst);", elem.sig_id));
                }
                _ => {}
            }
        }

        self.handles.clear();
        self.ptrs.clear();
        self.emit_entry_body()?;
        self.line("mt4_write_so(mt4_out, so, gid);");
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_sig_in_storage_vs(&mut self, vs_in_fields: &[(usize, &DxilSigElement, u32)]) {
        for (k, elem, _) in vs_in_fields {
            let sid = elem.sig_id;
            let expr = if elem.comp_type.is_uint() {
                format!("in.a{k}")
            } else {
                format!("as_type<uint4>(in.a{k})")
            };
            self.line(&format!("uint4 _in_{sid} = {expr};"));
        }
        for elem in &self.prog.inputs {
            match elem.semantic_kind {
                DxilSemanticKind::VertexId => {
                    self.line(&format!("uint4 _in_{} = uint4(v_vid - v_base_vert);", elem.sig_id));
                }
                DxilSemanticKind::InstanceId => {
                    self.line(&format!("uint4 _in_{} = uint4(v_iid - v_base_inst);", elem.sig_id));
                }
                _ => {}
            }
        }
    }

    fn emit_pixel_entry(&mut self) -> Result<(), DxilError> {
        let vs_outputs = self.ps_opts.and_then(|o| o.vs_outputs.as_deref());

        let mut ps_in_fields: Vec<(usize, &DxilSigElement, RtvFormatClass, String)> = Vec::new();
        let mut missing_ps_inputs: Vec<&DxilSigElement> = Vec::new();
        let mut has_pos_in = false;
        let mut has_ff_in = false;
        let mut has_rt_idx = false;
        let mut has_vp_idx = false;

        for elem in &self.prog.inputs {
            match elem.semantic_kind {
                DxilSemanticKind::Position => has_pos_in = true,
                DxilSemanticKind::IsFrontFace => has_ff_in = true,
                DxilSemanticKind::PrimitiveId => self.uses_prim_id = true,
                DxilSemanticKind::SampleIndex => self.uses_sample_id = true,
                DxilSemanticKind::RenderTargetArrayIndex => has_rt_idx = true,
                DxilSemanticKind::ViewportArrayIndex => has_vp_idx = true,
                DxilSemanticKind::Coverage => self.uses_cov = true,
                DxilSemanticKind::Arbitrary
                | DxilSemanticKind::ClipDistance
                | DxilSemanticKind::CullDistance => {
                    let tag = elem.msl_user_tag();
                    let cls = if let Some(vs_vars) = vs_outputs {
                        match vs_vars.iter().find(|v| v.user_tag == tag) {
                            Some(v) => v.format_class,
                            None => {
                                missing_ps_inputs.push(elem);
                                continue;
                            }
                        }
                    } else {
                        comp_type_to_format_class(elem.comp_type)
                    };
                    let idx = ps_in_fields.len();
                    ps_in_fields.push((idx, elem, cls, tag));
                }
                _ => {
                    missing_ps_inputs.push(elem);
                }
            }
        }
        let has_rt_idx_varying = has_rt_idx
            && vs_outputs.is_none_or(|vs| vs.iter().any(|o| o.user_tag == "s_sv_rt_idx"));
        let has_vp_idx_varying = has_vp_idx
            && vs_outputs.is_none_or(|vs| vs.iter().any(|o| o.user_tag == "s_sv_vp_idx"));
        let has_ps_in_struct = !ps_in_fields.is_empty() || has_rt_idx_varying || has_vp_idx_varying;

        if has_ps_in_struct {
            self.out.push_str("\nstruct PsIn {\n");
            for (idx, elem, cls, tag) in &ps_in_fields {
                let ty = msl_vec4_ty_for_class(*cls);
                let is_int = matches!(cls, RtvFormatClass::Uint | RtvFormatClass::Sint);
                let qual = if is_int || elem.interp_mode == DxilInterpMode::Constant {
                    " [[flat]]"
                } else {
                    match elem.interp_mode {
                        DxilInterpMode::LinearCentroid => " [[centroid_perspective]]",
                        DxilInterpMode::LinearNoperspective => " [[center_no_perspective]]",
                        DxilInterpMode::LinearNoperspectiveCentroid => {
                            " [[centroid_no_perspective]]"
                        }
                        DxilInterpMode::LinearSample => " [[sample_perspective]]",
                        DxilInterpMode::LinearNoperspectiveSample => " [[sample_no_perspective]]",
                        _ => "",
                    }
                };
                let _ = writeln!(self.out, "    {ty} in_{idx} [[user({tag})]]{qual};");
            }
            if has_rt_idx_varying {
                self.out
                    .push_str("    uint4 ps_rt_idx_v [[user(s_sv_rt_idx)]] [[flat]];\n");
            }
            if has_vp_idx_varying {
                self.out
                    .push_str("    uint4 ps_vp_idx_v [[user(s_sv_vp_idx)]] [[flat]];\n");
            }
            self.out.push_str("};\n");
        }

        let dual_src = self.ps_opts.is_some_and(|o| o.dual_source_blending);
        let mut ps_out_lines = Vec::new();
        for (idx, elem) in self.prog.outputs.iter().enumerate() {
            match elem.semantic_kind {
                DxilSemanticKind::Target => {
                    let rt = elem.semantic_index as usize;
                    let cls_slot = if dual_src && rt == 1 { 0 } else { rt };
                    let cls = match self.ps_opts.map(|o| o.rtv_formats.get(cls_slot).copied()) {
                        Some(Some(RtvFormatClass::Unused)) => continue,
                        Some(Some(RtvFormatClass::Float)) => RtvFormatClass::Float,
                        Some(Some(RtvFormatClass::Uint)) => RtvFormatClass::Uint,
                        Some(Some(RtvFormatClass::Sint)) => RtvFormatClass::Sint,
                        _ => comp_type_to_format_class(elem.comp_type),
                    };
                    let ty = msl_vec4_ty_for_class(cls);
                    if dual_src && rt == 0 {
                        ps_out_lines.push(format!("    {ty} out_{idx} [[color(0), index(0)]];\n"));
                    } else if dual_src && rt == 1 {
                        ps_out_lines.push(format!("    {ty} out_{idx} [[color(0), index(1)]];\n"));
                    } else {
                        ps_out_lines.push(format!("    {ty} out_{idx} [[color({rt})]];\n"));
                    }
                }
                DxilSemanticKind::Depth => {
                    ps_out_lines.push("    float depth [[depth(any)]];\n".to_string());
                }
                DxilSemanticKind::DepthGreaterEqual => {
                    ps_out_lines.push("    float depth [[depth(greater)]];\n".to_string());
                }
                DxilSemanticKind::DepthLessEqual => {
                    ps_out_lines.push("    float depth [[depth(less)]];\n".to_string());
                }
                DxilSemanticKind::Coverage => {
                    ps_out_lines.push("    uint coverage [[sample_mask]];\n".to_string());
                }
                DxilSemanticKind::StencilRef => {
                    ps_out_lines.push("    uint stencil [[stencil]];\n".to_string());
                }
                _ => {}
            }
        }
        let has_outputs = !ps_out_lines.is_empty();
        if has_outputs {
            self.out.push_str("\nstruct PsOut {\n");
            for l in &ps_out_lines {
                self.out.push_str(l);
            }
            self.out.push_str("};\n");
        }

        let mut fn_params = Vec::new();
        if has_ps_in_struct {
            fn_params.push("PsIn in [[stage_in]]".to_string());
        }
        self.emit_binding_params(&mut fn_params);
        if has_pos_in {
            fn_params.push("float4 v_pos [[position]]".to_string());
        }
        if has_ff_in {
            fn_params.push("bool v_ff [[front_facing]]".to_string());
        }
        if self.uses_prim_id {
            fn_params.push("uint v_prim_id [[primitive_id]]".to_string());
        }
        if self.uses_sample_id {
            fn_params.push("uint v_sample_id [[sample_id]]".to_string());
        }
        if self.uses_cov {
            fn_params.push("uint v_cov [[sample_mask]]".to_string());
        }
        if self.uses_lane_id {
            fn_params.push("uint v_lane_id [[thread_index_in_simdgroup]]".to_string());
        }
        if self.uses_simd_size {
            fn_params.push("uint v_simd_size [[threads_per_simdgroup]]".to_string());
        }

        let ret_ty = if has_outputs { "PsOut" } else { "void" };
        self.ret_stmt = if has_outputs {
            "return mt4_out;".to_string()
        } else {
            "return;".to_string()
        };
        let _ = writeln!(self.out, "\nfragment {ret_ty} main_ps(");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        if has_outputs {
            self.line("PsOut mt4_out = {};");
        }
        for (idx, elem, cls, _) in &ps_in_fields {
            let sid = elem.sig_id;
            let expr = match cls {
                RtvFormatClass::Uint => format!("in.in_{idx}"),
                _ => format!("as_type<uint4>(in.in_{idx})"),
            };
            self.line(&format!("uint4 _in_{sid} = {expr};"));
        }
        for elem in &missing_ps_inputs {
            self.line(&format!("uint4 _in_{} = uint4(0u);", elem.sig_id));
        }
        for elem in &self.prog.inputs {
            let sid = elem.sig_id;
            match elem.semantic_kind {
                DxilSemanticKind::Position => {
                    self.line(&format!("uint4 _in_{sid} = as_type<uint4>(v_pos);"));
                }
                DxilSemanticKind::IsFrontFace => {
                    self.line(&format!("uint4 _in_{sid} = uint4(v_ff ? 0xFFFFFFFFu : 0u);"));
                }
                DxilSemanticKind::PrimitiveId => {
                    self.line(&format!("uint4 _in_{sid} = uint4(v_prim_id);"));
                }
                DxilSemanticKind::SampleIndex => {
                    self.line(&format!("uint4 _in_{sid} = uint4(v_sample_id);"));
                }
                DxilSemanticKind::RenderTargetArrayIndex => {
                    let src = if has_rt_idx_varying {
                        "in.ps_rt_idx_v.x"
                    } else {
                        "0u"
                    };
                    self.line(&format!("uint4 _in_{sid} = uint4({src});"));
                }
                DxilSemanticKind::ViewportArrayIndex => {
                    let src = if has_vp_idx_varying {
                        "in.ps_vp_idx_v.x"
                    } else {
                        "0u"
                    };
                    self.line(&format!("uint4 _in_{sid} = uint4({src});"));
                }
                DxilSemanticKind::Coverage => {
                    self.line(&format!("uint4 _in_{sid} = uint4(v_cov);"));
                }
                _ => {}
            }
        }
        self.emit_entry_body()?;
        if has_outputs {
            self.line("return mt4_out;");
        }
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_entry_body(&mut self) -> Result<(), DxilError> {
        let body = self.prog.entry_body();

        for g in &self.prog.module.globals {
            if g.addr_space == 3 {
                let is_atomic = self.atomic_globals.contains(&g.value_id);
                let decl = self.emit_tgsm_decl(g.value_id, g.pointee_ty, is_atomic)?;
                self.line(&decl);
                self.ptrs.insert(
                    g.value_id,
                    PtrInfo {
                        root: format!("_tg{}", g.value_id),
                        steps: Vec::new(),
                        cur_ty: g.pointee_ty,
                        addr_space: 3,
                        global_id: Some(g.value_id),
                    },
                );
            } else if g.is_const
                && g.addr_space == 0
                && matches!(
                    self.prog.module.type_of(g.pointee_ty),
                    Some(LlvmType::Array { .. })
                )
            {
                self.ptrs.insert(
                    g.value_id,
                    PtrInfo {
                        root: format!("_g{}", g.value_id),
                        steps: Vec::new(),
                        cur_ty: g.pointee_ty,
                        addr_space: 0,
                        global_id: None,
                    },
                );
            }
        }

        for bb in &body.blocks {
            for inst in &bb.instructions {
                match &inst.kind {
                    InstKind::Alloca { elem_ty, count_val } => {
                        let vid = inst.value_id.unwrap_or(0);
                        let count = self.const_u64(*count_val).unwrap_or(1).max(1);
                        let (decl, is_array_of_elem) = self.emit_alloca_decl(vid, *elem_ty, count)?;
                        self.line(&decl);
                        let steps = if is_array_of_elem {
                            vec![GepStep::Index("0u".into())]
                        } else {
                            Vec::new()
                        };
                        self.ptrs.insert(
                            vid,
                            PtrInfo {
                                root: format!("_a{vid}"),
                                steps,
                                cur_ty: *elem_ty,
                                addr_space: 0,
                                global_id: None,
                            },
                        );
                    }
                    InstKind::Gep { .. } => {}
                    _ => {
                        if let Some(vid) = inst.value_id {
                            if let Some(ty) = self.prog.module.type_of(inst.ty) {
                                if !is_handle_or_meta_struct(ty)
                                    && !matches!(ty, LlvmType::Pointer { .. })
                                {
                                    let mty = self.msl_type(inst.ty)?;
                                    let z = self.zero_val_for_ty(inst.ty)?;
                                    self.line(&format!("{mty} v{vid} = {z};"));
                                    if matches!(inst.kind, InstKind::Phi { .. }) {
                                        self.line(&format!("{mty} _phi_{vid} = {z};"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for _ in 0..2 {
            for bb in &body.blocks {
                for inst in &bb.instructions {
                    let Some(vid) = inst.value_id else {
                        continue;
                    };
                    if self.ptrs.contains_key(&vid) {
                        continue;
                    }
                    match &inst.kind {
                        InstKind::Gep { ptr, indices } => {
                            if let Ok(Some(base)) = self.resolve_ptr(*ptr, 0) {
                                if let Ok(derived) = self.apply_gep_steps(&base, indices) {
                                    self.ptrs.insert(vid, derived);
                                }
                            }
                        }
                        InstKind::Cast { src, dst_ty, .. }
                            if matches!(
                                self.prog.module.type_of(*dst_ty),
                                Some(LlvmType::Pointer { .. })
                            ) =>
                        {
                            if let Ok(Some(p)) = self.resolve_ptr(*src, 0) {
                                self.ptrs.insert(vid, p);
                            }
                        }
                        InstKind::Select {
                            cond,
                            true_val,
                            false_val,
                        } if matches!(
                            self.prog.module.type_of(inst.ty),
                            Some(LlvmType::Pointer { .. })
                        ) =>
                        {
                            if let (Ok(Some(p1)), Ok(Some(p2)), Ok(c)) = (
                                self.resolve_ptr(*true_val, 0),
                                self.resolve_ptr(*false_val, 0),
                                self.eval_val(*cond),
                            ) {
                                self.ptrs.insert(
                                    vid,
                                    PtrInfo {
                                        root: format!(
                                            "(({c}) ? ({}) : ({}))",
                                            p1.to_expr(),
                                            p2.to_expr()
                                        ),
                                        steps: Vec::new(),
                                        cur_ty: p1.cur_ty,
                                        addr_space: p1.addr_space,
                                        global_id: p1.global_id.or(p2.global_id),
                                    },
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if body.blocks.len() <= 1 {
            if let Some(bb) = body.blocks.first() {
                for inst in &bb.instructions {
                    self.emit_inst(0, inst)?;
                }
            }
            return Ok(());
        }

        let succs = collect_cfg_succs(body);
        if let Some(root) = cfg::structurize(&succs) {
            let mut next_id = 0usize;
            let env = CfgEnv::new();
            self.emit_cfg_region(&root, &env, &mut next_id)?;
            return Ok(());
        }

        self.line("uint _bb = 0u;");
        self.line("while (true) {");
        self.indent += 1;
        self.line("switch (_bb) {");
        for (bb_idx, bb) in body.blocks.iter().enumerate() {
            self.line(&format!("case {bb_idx}u: {{"));
            self.indent += 1;
            for inst in &bb.instructions {
                self.emit_inst(bb_idx, inst)?;
            }
            self.indent -= 1;
            self.line("}");
        }
        self.line(&format!("default: {}", self.ret_stmt));
        self.line("}");
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_cfg_edge(
        &mut self,
        from_bb: usize,
        target: usize,
        env: &CfgEnv,
    ) -> Result<(), DxilError> {
        self.emit_phi_moves(from_bb, target)?;
        match env.edge_action(target) {
            EdgeAction::Continue => {
                self.line("continue;");
            }
            EdgeAction::Break { var, run_flag } => {
                if let Some(v) = var {
                    self.line(&format!("{v} = {target}u;"));
                }
                if let Some(rf) = run_flag {
                    self.line(&format!("{rf} = false;"));
                }
                self.line("break;");
            }
            EdgeAction::Fall { var } => {
                if let Some(v) = var {
                    self.line(&format!("{v} = {target}u;"));
                }
            }
            EdgeAction::DispatchJump { var } => {
                self.line(&format!("{var} = {target}u;"));
            }
            EdgeAction::Inline => {}
            EdgeAction::FallbackReturn => {
                let r = self.ret_stmt.clone();
                self.line(&r);
            }
        }
        Ok(())
    }

    fn emit_cfg_switch_term(
        &mut self,
        cur_bb: usize,
        cond: usize,
        default_bb: usize,
        cases: &[(usize, usize)],
        env: &CfgEnv,
        next_id: &mut usize,
    ) -> Result<(), DxilError> {
        let c = self.eval_val_as_u32(cond)?;
        let sw_id = *next_id;
        *next_id += 1;
        let sw_var = format!("_sw_{sw_id}");
        let mut uniq_targets: Vec<usize> = Vec::new();
        for &(_, t) in cases {
            if !uniq_targets.contains(&t) {
                uniq_targets.push(t);
            }
        }
        if !uniq_targets.contains(&default_bb) {
            uniq_targets.push(default_bb);
        }
        let needs_outer_dispatch = uniq_targets
            .iter()
            .any(|&t| matches!(env.edge_action(t), EdgeAction::Continue | EdgeAction::Break { .. }));
        if needs_outer_dispatch {
            self.line(&format!("uint {sw_var} = {default_bb}u;"));
        }
        self.line(&format!("switch ({c}) {{"));
        for &(case_vid, target_bb) in cases {
            let cv = self.const_u64(case_vid).unwrap_or(0) as u32;
            self.line(&format!("case {cv}u: {{"));
            self.indent += 1;
            self.emit_phi_moves(cur_bb, target_bb)?;
            if needs_outer_dispatch {
                self.line(&format!("{sw_var} = {target_bb}u; break;"));
            } else {
                match env.edge_action(target_bb) {
                    EdgeAction::Fall { var: Some(v) } => {
                        self.line(&format!("{v} = {target_bb}u; break;"));
                    }
                    EdgeAction::DispatchJump { var } => {
                        self.line(&format!("{var} = {target_bb}u; break;"));
                    }
                    EdgeAction::FallbackReturn => {
                        let r = self.ret_stmt.clone();
                        self.line(&r);
                    }
                    _ => {
                        self.line("break;");
                    }
                }
            }
            self.indent -= 1;
            self.line("}");
        }
        self.line("default: {");
        self.indent += 1;
        self.emit_phi_moves(cur_bb, default_bb)?;
        if needs_outer_dispatch {
            self.line(&format!("{sw_var} = {default_bb}u; break;"));
        } else {
            match env.edge_action(default_bb) {
                EdgeAction::Fall { var: Some(v) } => {
                    self.line(&format!("{v} = {default_bb}u; break;"));
                }
                EdgeAction::DispatchJump { var } => {
                    self.line(&format!("{var} = {default_bb}u; break;"));
                }
                EdgeAction::FallbackReturn => {
                    let r = self.ret_stmt.clone();
                    self.line(&r);
                }
                _ => {
                    self.line("break;");
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        self.line("}");
        if needs_outer_dispatch {
            let mut first = true;
            for &t in &uniq_targets {
                let kw = if first { "if" } else { "else if" };
                first = false;
                self.line(&format!("{kw} ({sw_var} == {t}u) {{"));
                self.indent += 1;
                // Phi moves already ran inside switch cases; emit control transfer only.
                match env.edge_action(t) {
                    EdgeAction::Continue => self.line("continue;"),
                    EdgeAction::Break { var, run_flag } => {
                        if let Some(v) = var {
                            self.line(&format!("{v} = {t}u;"));
                        }
                        if let Some(rf) = run_flag {
                            self.line(&format!("{rf} = false;"));
                        }
                        self.line("break;");
                    }
                    EdgeAction::Fall { var: Some(v) } => self.line(&format!("{v} = {t}u;")),
                    EdgeAction::DispatchJump { var } => self.line(&format!("{var} = {t}u;")),
                    EdgeAction::FallbackReturn => {
                        let r = self.ret_stmt.clone();
                        self.line(&r);
                    }
                    EdgeAction::Fall { var: None } | EdgeAction::Inline => {}
                }
                self.indent -= 1;
                self.line("}");
            }
        }
        Ok(())
    }

    fn emit_cfg_non_term(&mut self, bb_idx: usize) -> Result<Option<Inst>, DxilError> {
        let insts = self.prog.entry_body().blocks[bb_idx].instructions.clone();
        let mut term = None;
        for inst in insts {
            if matches!(
                inst.kind,
                InstKind::Br { .. }
                    | InstKind::CondBr { .. }
                    | InstKind::Switch { .. }
                    | InstKind::Ret { .. }
                    | InstKind::Unreachable
            ) {
                term = Some(inst);
                break;
            }
            self.emit_inst(bb_idx, &inst)?;
        }
        Ok(term)
    }

    fn emit_cfg_after(
        &mut self,
        after: &LoopAfter,
        exit_var: Option<&str>,
        outer_env: &CfgEnv,
        next_id: &mut usize,
    ) -> Result<(), DxilError> {
        match after {
            LoopAfter::None => Ok(()),
            LoopAfter::Single { target, region } => {
                if let Some(r) = region {
                    self.emit_cfg_region(r, outer_env, next_id)
                } else {
                    // Forward jump without re-running phi moves (already ran inside loop/dispatch).
                    self.emit_cfg_jump_only(*target, outer_env)
                }
            }
            LoopAfter::Switch {
                arms,
                shared,
                shared_entries,
            } => {
                let ev = exit_var.unwrap_or("_ex_0");
                let shared_var = if shared_entries.len() > 1 {
                    let sid = *next_id;
                    *next_id += 1;
                    let sv = format!("_sh_{sid}");
                    self.line(&format!("uint {sv} = 0u;"));
                    Some(sv)
                } else {
                    None
                };
                let mut arm_env = outer_env.clone();
                for &se in shared_entries {
                    arm_env.set_fall(se, shared_var.clone());
                }
                // Track outer jumps to execute *after* switch (since `break`/`continue`
                // inside `switch (ev)` would be captured by the switch or target the wrong stmt).
                let has_outer_jumps = arms.iter().any(|&(ex, ref r)| {
                    r.is_none()
                        && !shared_entries.contains(&ex)
                        && matches!(
                            outer_env.edge_action(ex),
                            EdgeAction::Continue | EdgeAction::Break { .. }
                        )
                });
                self.line(&format!("switch ({ev}) {{"));
                for (ex, region) in arms {
                    self.line(&format!("case {ex}u: {{"));
                    self.indent += 1;
                    if let Some(r) = region {
                        self.emit_cfg_region(r, &arm_env, next_id)?;
                    } else if shared_entries.contains(ex) {
                        if let Some(ref sv) = shared_var {
                            self.line(&format!("{sv} = {ex}u;"));
                        }
                    } else if !has_outer_jumps {
                        self.emit_cfg_jump_only(*ex, outer_env)?;
                    }
                    self.line("break;");
                    self.indent -= 1;
                    self.line("}");
                }
                self.line("}");
                if has_outer_jumps {
                    let mut first = true;
                    for (ex, region) in arms {
                        if region.is_none()
                            && !shared_entries.contains(ex)
                            && matches!(
                                outer_env.edge_action(*ex),
                                EdgeAction::Continue | EdgeAction::Break { .. }
                            )
                        {
                            let kw = if first { "if" } else { "else if" };
                            first = false;
                            self.line(&format!("{kw} ({ev} == {ex}u) {{"));
                            self.indent += 1;
                            self.emit_cfg_jump_only(*ex, outer_env)?;
                            self.indent -= 1;
                            self.line("}");
                        }
                    }
                }
                if let Some(sr) = shared {
                    if let Some(sv) = shared_var {
                        self.emit_cfg_dispatch_with_var(sr, &sv, outer_env, next_id)?;
                    } else {
                        self.emit_cfg_region(sr, outer_env, next_id)?;
                    }
                }
                Ok(())
            }
        }
    }

    fn emit_cfg_jump_only(&mut self, target: usize, env: &CfgEnv) -> Result<(), DxilError> {
        match env.edge_action(target) {
            EdgeAction::Continue => self.line("continue;"),
            EdgeAction::Break { var, run_flag } => {
                if let Some(v) = var {
                    self.line(&format!("{v} = {target}u;"));
                }
                if let Some(rf) = run_flag {
                    self.line(&format!("{rf} = false;"));
                }
                self.line("break;");
            }
            EdgeAction::Fall { var: Some(v) } => self.line(&format!("{v} = {target}u;")),
            EdgeAction::DispatchJump { var } => self.line(&format!("{var} = {target}u;")),
            EdgeAction::FallbackReturn => {
                let r = self.ret_stmt.clone();
                self.line(&r);
            }
            EdgeAction::Fall { var: None } | EdgeAction::Inline => {}
        }
        Ok(())
    }

    fn emit_cfg_dispatch_with_var(
        &mut self,
        region: &Region,
        state_var: &str,
        outer_env: &CfgEnv,
        next_id: &mut usize,
    ) -> Result<(), DxilError> {
        let Region::Dispatch {
            blocks,
            exits,
            after,
            ..
        } = region
        else {
            return self.emit_cfg_region(region, outer_env, next_id);
        };
        let did = *next_id;
        *next_id += 1;
        let run_flag = format!("_run_{did}");
        let exit_var = if exits.len() > 1 {
            let ev = format!("_dex_{did}");
            self.line(&format!("uint {ev} = 0u;"));
            Some(ev)
        } else {
            None
        };
        let mut inner_env = CfgEnv::new();
        for &b in blocks {
            inner_env.set_dispatch(b, state_var.to_string());
        }
        for &ex in exits {
            inner_env.set_break(ex, exit_var.clone(), Some(run_flag.clone()));
        }
        self.line(&format!("bool {run_flag} = true;"));
        self.line(&format!("while ({run_flag}) {{"));
        self.indent += 1;
        self.line(&format!("switch ({state_var}) {{"));
        for &b in blocks {
            self.line(&format!("case {b}u: {{"));
            self.indent += 1;
            if let Some(term) = self.emit_cfg_non_term(b)? {
                match term.kind {
                    InstKind::Br { target } => {
                        self.emit_phi_moves(b, target)?;
                        match inner_env.edge_action(target) {
                            EdgeAction::DispatchJump { var } => {
                                self.line(&format!("{var} = {target}u; break;"));
                            }
                            EdgeAction::Break { var, run_flag } => {
                                if let Some(v) = var {
                                    self.line(&format!("{v} = {target}u;"));
                                }
                                if let Some(rf) = run_flag {
                                    self.line(&format!("{rf} = false;"));
                                }
                                self.line("break;");
                            }
                            _ => {
                                let r = self.ret_stmt.clone();
                                self.line(&r);
                            }
                        }
                    }
                    InstKind::CondBr {
                        cond,
                        true_bb,
                        false_bb,
                    } => {
                        let c = self.eval_val(cond)?;
                        self.line(&format!("if ({c}) {{"));
                        self.indent += 1;
                        self.emit_phi_moves(b, true_bb)?;
                        self.emit_dispatch_arm(true_bb, &inner_env)?;
                        self.indent -= 1;
                        self.line("} else {");
                        self.indent += 1;
                        self.emit_phi_moves(b, false_bb)?;
                        self.emit_dispatch_arm(false_bb, &inner_env)?;
                        self.indent -= 1;
                        self.line("}");
                        self.line("break;");
                    }
                    InstKind::Switch {
                        cond,
                        default_bb,
                        cases,
                    } => {
                        self.emit_cfg_switch_term(b, cond, default_bb, &cases, &inner_env, next_id)?;
                        self.line("break;");
                    }
                    InstKind::Ret { .. } | InstKind::Unreachable => {
                        let r = self.ret_stmt.clone();
                        self.line(&r);
                    }
                    _ => {}
                }
            }
            self.indent -= 1;
            self.line("}");
        }
        self.line(&format!("default: {{ {run_flag} = false; break; }}"));
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.emit_cfg_after(after, exit_var.as_deref(), outer_env, next_id)
    }

    fn emit_dispatch_arm(&mut self, target: usize, env: &CfgEnv) -> Result<(), DxilError> {
        match env.edge_action(target) {
            EdgeAction::DispatchJump { var } => {
                self.line(&format!("{var} = {target}u;"));
            }
            EdgeAction::Break { var, run_flag } => {
                if let Some(v) = var {
                    self.line(&format!("{v} = {target}u;"));
                }
                if let Some(rf) = run_flag {
                    self.line(&format!("{rf} = false;"));
                }
            }
            _ => {
                let r = self.ret_stmt.clone();
                self.line(&r);
            }
        }
        Ok(())
    }

    fn emit_cfg_region(
        &mut self,
        region: &Region,
        env: &CfgEnv,
        next_id: &mut usize,
    ) -> Result<(), DxilError> {
        let mut cur = region;
        loop {
            match cur {
                Region::Loop {
                    header,
                    body,
                    exits,
                    after,
                } => {
                    let lid = *next_id;
                    *next_id += 1;
                    let exit_var = if exits.len() > 1 {
                        let ev = format!("_ex_{lid}");
                        self.line(&format!("uint {ev} = 0u;"));
                        Some(ev)
                    } else {
                        None
                    };
                    let mut loop_env = CfgEnv::new();
                    loop_env.set_continue(*header);
                    for &ex in exits {
                        loop_env.set_break(ex, exit_var.clone(), None);
                    }
                    self.line("while (true) {");
                    self.indent += 1;
                    self.emit_cfg_region(body, &loop_env, next_id)?;
                    self.indent -= 1;
                    self.line("}");
                    return self.emit_cfg_after(after, exit_var.as_deref(), env, next_id);
                }
                Region::Dispatch { entry, .. } => {
                    let sid = *next_id;
                    *next_id += 1;
                    let state_var = format!("_s_{sid}");
                    self.line(&format!("uint {state_var} = {entry}u;"));
                    return self.emit_cfg_dispatch_with_var(cur, &state_var, env, next_id);
                }
                Region::Block { bb, branch, next } => {
                    let Some(term) = self.emit_cfg_non_term(*bb)? else {
                        if let Some(n) = next {
                            cur = n;
                            continue;
                        }
                        return Ok(());
                    };
                    if let Some(bp) = branch {
                        // Structured 2-way CondBr branch with pre-split arm regions and optional merge.
                        if let InstKind::CondBr {
                            cond,
                            true_bb,
                            false_bb,
                        } = term.kind
                        {
                            let c = self.eval_val(cond)?;
                            let merge_var = if bp.merge_entries.len() > 1 {
                                let mid = *next_id;
                                *next_id += 1;
                                let mv = format!("_m_{mid}");
                                self.line(&format!("uint {mv} = 0u;"));
                                Some(mv)
                            } else {
                                None
                            };
                            let mut arm_env = env.clone();
                            for &me in &bp.merge_entries {
                                arm_env.set_fall(me, merge_var.clone());
                            }
                            self.line(&format!("if ({c}) {{"));
                            self.indent += 1;
                            if let Some(tr) = &bp.true_region {
                                self.emit_phi_moves(*bb, true_bb)?;
                                self.emit_cfg_region(tr, &arm_env, next_id)?;
                            } else {
                                self.emit_cfg_edge(*bb, true_bb, &arm_env)?;
                            }
                            self.indent -= 1;
                            self.line("} else {");
                            self.indent += 1;
                            if let Some(fr) = &bp.false_region {
                                self.emit_phi_moves(*bb, false_bb)?;
                                self.emit_cfg_region(fr, &arm_env, next_id)?;
                            } else {
                                self.emit_cfg_edge(*bb, false_bb, &arm_env)?;
                            }
                            self.indent -= 1;
                            self.line("}");
                            if let Some(mr) = &bp.merge_region {
                                if let Some(mv) = merge_var {
                                    return self.emit_cfg_dispatch_with_var(mr, &mv, env, next_id);
                                }
                                cur = mr;
                                continue;
                            }
                            return Ok(());
                        }
                    }

                    // Check if `next` is a `Dispatch` triggered directly by this block's terminator.
                    if let Some(n) = next.as_deref() {
                        if let Region::Dispatch { blocks, .. } = n {
                            let sid = *next_id;
                            *next_id += 1;
                            let state_var = format!("_s_{sid}");
                            self.line(&format!("uint {state_var} = 0u;"));
                            let mut term_env = env.clone();
                            for &b in blocks {
                                term_env.set_dispatch(b, state_var.clone());
                            }
                            match term.kind {
                                InstKind::Br { target } => {
                                    self.emit_cfg_edge(*bb, target, &term_env)?;
                                }
                                InstKind::CondBr {
                                    cond,
                                    true_bb,
                                    false_bb,
                                } => {
                                    let c = self.eval_val(cond)?;
                                    let t_in = blocks.contains(&true_bb);
                                    let f_in = blocks.contains(&false_bb);
                                    if t_in && f_in {
                                        self.line(&format!("if ({c}) {{"));
                                        self.indent += 1;
                                        self.emit_cfg_edge(*bb, true_bb, &term_env)?;
                                        self.indent -= 1;
                                        self.line("} else {");
                                        self.indent += 1;
                                        self.emit_cfg_edge(*bb, false_bb, &term_env)?;
                                        self.indent -= 1;
                                        self.line("}");
                                    } else if !t_in && f_in {
                                        self.line(&format!("if ({c}) {{"));
                                        self.indent += 1;
                                        self.emit_cfg_edge(*bb, true_bb, env)?;
                                        self.indent -= 1;
                                        self.line("}");
                                        self.emit_cfg_edge(*bb, false_bb, &term_env)?;
                                    } else if t_in && !f_in {
                                        self.line(&format!("if (!({c})) {{"));
                                        self.indent += 1;
                                        self.emit_cfg_edge(*bb, false_bb, env)?;
                                        self.indent -= 1;
                                        self.line("}");
                                        self.emit_cfg_edge(*bb, true_bb, &term_env)?;
                                    } else {
                                        self.line(&format!("if ({c}) {{"));
                                        self.indent += 1;
                                        self.emit_cfg_edge(*bb, true_bb, env)?;
                                        self.indent -= 1;
                                        self.line("} else {");
                                        self.indent += 1;
                                        self.emit_cfg_edge(*bb, false_bb, env)?;
                                        self.indent -= 1;
                                        self.line("}");
                                    }
                                }
                                InstKind::Switch {
                                    cond,
                                    default_bb,
                                    cases,
                                } => {
                                    self.emit_cfg_switch_term(
                                        *bb,
                                        cond,
                                        default_bb,
                                        &cases,
                                        &term_env,
                                        next_id,
                                    )?;
                                }
                                InstKind::Ret { .. } | InstKind::Unreachable => {
                                    let r = self.ret_stmt.clone();
                                    self.line(&r);
                                }
                                _ => {}
                            }
                            return self.emit_cfg_dispatch_with_var(n, &state_var, env, next_id);
                        }
                    }

                    // Normal single-inline continuation (`Br`, single-exit `CondBr`, `Ret`, `Switch`).
                    match term.kind {
                        InstKind::Br { target } => {
                            if let Some(n) = next {
                                self.emit_phi_moves(*bb, target)?;
                                cur = n;
                                continue;
                            }
                            return self.emit_cfg_edge(*bb, target, env);
                        }
                        InstKind::CondBr {
                            cond,
                            true_bb,
                            false_bb,
                        } => {
                            let c = self.eval_val(cond)?;
                            if let Some(n) = next {
                                let inline_tgt = region_entry(n);
                                if true_bb == false_bb && inline_tgt == Some(true_bb) {
                                    self.emit_phi_moves(*bb, true_bb)?;
                                    cur = n;
                                    continue;
                                } else if inline_tgt == Some(false_bb) {
                                    self.line(&format!("if ({c}) {{"));
                                    self.indent += 1;
                                    self.emit_cfg_edge(*bb, true_bb, env)?;
                                    self.indent -= 1;
                                    self.line("}");
                                    self.emit_phi_moves(*bb, false_bb)?;
                                    cur = n;
                                    continue;
                                } else if inline_tgt == Some(true_bb) {
                                    self.line(&format!("if (!({c})) {{"));
                                    self.indent += 1;
                                    self.emit_cfg_edge(*bb, false_bb, env)?;
                                    self.indent -= 1;
                                    self.line("}");
                                    self.emit_phi_moves(*bb, true_bb)?;
                                    cur = n;
                                    continue;
                                }
                            }
                            self.line(&format!("if ({c}) {{"));
                            self.indent += 1;
                            self.emit_cfg_edge(*bb, true_bb, env)?;
                            self.indent -= 1;
                            self.line("} else {");
                            self.indent += 1;
                            self.emit_cfg_edge(*bb, false_bb, env)?;
                            self.indent -= 1;
                            self.line("}");
                            return Ok(());
                        }
                        InstKind::Switch {
                            cond,
                            default_bb,
                            cases,
                        } => {
                            if let Some(n) = next {
                                if let Some(inline_tgt) = region_entry(n) {
                                    let mut sw_env = env.clone();
                                    sw_env.set_inline(inline_tgt);
                                    self.emit_cfg_switch_term(
                                        *bb, cond, default_bb, &cases, &sw_env, next_id,
                                    )?;
                                    cur = n;
                                    continue;
                                }
                            }
                            return self.emit_cfg_switch_term(
                                *bb, cond, default_bb, &cases, env, next_id,
                            );
                        }
                        InstKind::Ret { .. } | InstKind::Unreachable => {
                            let r = self.ret_stmt.clone();
                            self.line(&r);
                            return Ok(());
                        }
                        _ => return Ok(()),
                    }
                }
            }
        }
    }

    fn emit_tgsm_decl(
        &self,
        vid: usize,
        pointee_ty: usize,
        is_atomic: bool,
    ) -> Result<String, DxilError> {
        match self.prog.module.type_of(pointee_ty) {
            Some(LlvmType::Array { len, elem }) => {
                if *len > MAX_CONST_ARRAY_LEN {
                    return Err(DxilError::EmitError(format!(
                        "threadgroup array length {len} exceeds limit {MAX_CONST_ARRAY_LEN}"
                    )));
                }
                let mty = if is_atomic {
                    "atomic_uint".to_string()
                } else {
                    self.msl_type(*elem)?
                };
                Ok(format!("threadgroup {mty} _tg{vid}[{len}];"))
            }
            _ => {
                let mty = if is_atomic {
                    "atomic_uint".to_string()
                } else {
                    self.msl_type(pointee_ty)?
                };
                Ok(format!("threadgroup {mty} _tg{vid};"))
            }
        }
    }

    fn emit_alloca_decl(
        &self,
        vid: usize,
        elem_ty: usize,
        count: u64,
    ) -> Result<(String, bool), DxilError> {
        match self.prog.module.type_of(elem_ty) {
            Some(LlvmType::Array { len, elem }) => {
                let total = len.saturating_mul(count).max(1);
                if total > MAX_CONST_ARRAY_LEN {
                    return Err(DxilError::EmitError(format!(
                        "alloca array length {total} exceeds limit {MAX_CONST_ARRAY_LEN}"
                    )));
                }
                let mty = self.msl_type(*elem)?;
                Ok((format!("{mty} _a{vid}[{total}] = {{}};"), false))
            }
            _ => {
                if count > MAX_CONST_ARRAY_LEN {
                    return Err(DxilError::EmitError(format!(
                        "alloca count {count} exceeds limit {MAX_CONST_ARRAY_LEN}"
                    )));
                }
                let mty = self.msl_type(elem_ty)?;
                if count > 1 {
                    Ok((format!("{mty} _a{vid}[{count}] = {{}};"), true))
                } else {
                    let z = self.zero_val_for_ty(elem_ty)?;
                    Ok((format!("{mty} _a{vid} = {z};"), false))
                }
            }
        }
    }

    fn emit_phi_moves(&mut self, from_bb: usize, to_bb: usize) -> Result<(), DxilError> {
        let Some(target) = self.prog.entry_body().blocks.get(to_bb) else {
            return Ok(());
        };
        let mut copies = Vec::new();
        for inst in &target.instructions {
            if let InstKind::Phi { incoming } = &inst.kind {
                if let Some(phi_vid) = inst.value_id {
                    if let Some(&(val_vid, _)) = incoming.iter().find(|&&(_, p)| p == from_bb) {
                        if let Some(ty) = self.prog.module.type_of(inst.ty) {
                            if !is_handle_or_meta_struct(ty) {
                                let rhs = self.eval_val(val_vid)?;
                                copies.push((phi_vid, rhs));
                            } else if let Some(h) = self.handles.get(&val_vid).cloned() {
                                if let Some(existing) = self.handles.get(&phi_vid) {
                                    if *existing != h {
                                        return Err(DxilError::UnsupportedOp(
                                            "divergent resource handle PHI".into(),
                                        ));
                                    }
                                } else {
                                    self.handles.insert(phi_vid, h);
                                }
                            }
                        }
                    }
                }
            }
        }
        for (phi_vid, rhs) in &copies {
            self.line(&format!("_phi_{phi_vid} = {rhs};"));
        }
        for (phi_vid, _) in &copies {
            self.line(&format!("v{phi_vid} = _phi_{phi_vid};"));
        }
        Ok(())
    }

    fn resolve_ptr(&self, vid: usize, depth: usize) -> Result<Option<PtrInfo>, DxilError> {
        if depth > MAX_CONST_EVAL_DEPTH {
            return Ok(None);
        }
        if let Some(p) = self.ptrs.get(&vid) {
            return Ok(Some(p.clone()));
        }
        match self.const_val(vid) {
            Some(ConstVal::Cast(_, _, src)) => self.resolve_ptr(*src, depth + 1),
            Some(ConstVal::Gep(base_vid, indices)) => {
                if let Some(base) = self.resolve_ptr(*base_vid, depth + 1)? {
                    Ok(Some(self.apply_gep_steps(&base, indices)?))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    fn apply_gep_steps(&self, base: &PtrInfo, indices: &[usize]) -> Result<PtrInfo, DxilError> {
        let mut steps = base.steps.clone();
        let mut cur_ty = base.cur_ty;
        for (pos, &idx_vid) in indices.iter().enumerate() {
            if pos == 0 {
                if self.const_u64(idx_vid) != Some(0) {
                    let idx_e = self.eval_val_as_u32(idx_vid)?;
                    if let Some(GepStep::Index(prev)) = steps.last_mut() {
                        if prev == "0u" {
                            *prev = idx_e;
                        } else {
                            *prev = format!("(({prev}) + ({idx_e}))");
                        }
                    } else {
                        return Err(DxilError::EmitError(format!(
                            "non-zero pointer offset on non-array pointer {}",
                            base.root
                        )));
                    }
                }
            } else {
                match self.prog.module.type_of(cur_ty) {
                    Some(LlvmType::Struct { fields, .. }) => {
                        let field_idx = self.const_u64(idx_vid).ok_or_else(|| {
                            DxilError::EmitError("non-constant struct GEP index".into())
                        })? as usize;
                        let next_ty = *fields.get(field_idx).ok_or_else(|| {
                            DxilError::EmitError(format!(
                                "struct GEP field {field_idx} out of bounds"
                            ))
                        })?;
                        steps.push(GepStep::Field(field_idx));
                        cur_ty = next_ty;
                    }
                    Some(LlvmType::Array { elem, .. }) | Some(LlvmType::Vector { elem, .. }) => {
                        let idx_e = self.eval_val_as_u32(idx_vid)?;
                        steps.push(GepStep::Index(idx_e));
                        cur_ty = *elem;
                    }
                    _ => {
                        let idx_e = self.eval_val_as_u32(idx_vid)?;
                        steps.push(GepStep::Index(idx_e));
                    }
                }
            }
        }
        Ok(PtrInfo {
            root: base.root.clone(),
            steps,
            cur_ty,
            addr_space: base.addr_space,
            global_id: base.global_id,
        })
    }

    fn emit_inst(&mut self, cur_bb: usize, inst: &Inst) -> Result<(), DxilError> {
        match &inst.kind {
            InstKind::Phi { .. } | InstKind::Alloca { .. } => Ok(()),
            InstKind::BinOp { op, lhs, rhs, .. } => {
                let vid = inst.value_id.unwrap_or(0);
                let expr = self.emit_binop(*op, inst.ty, *lhs, *rhs)?;
                self.line(&format!("v{vid} = {expr};"));
                Ok(())
            }
            InstKind::Cast { op, src, dst_ty } => {
                let vid = inst.value_id.unwrap_or(0);
                if matches!(
                    self.prog.module.type_of(*dst_ty),
                    Some(LlvmType::Pointer { .. })
                ) {
                    if let Some(p) = self.resolve_ptr(*src, 0)? {
                        self.ptrs.insert(vid, p);
                    }
                    return Ok(());
                }
                let expr = self.emit_cast(*op, *src, *dst_ty)?;
                self.line(&format!("v{vid} = {expr};"));
                Ok(())
            }
            InstKind::Cmp { pred, lhs, rhs } => {
                let vid = inst.value_id.unwrap_or(0);
                let expr = self.emit_cmp(*pred, *lhs, *rhs)?;
                self.line(&format!("v{vid} = {expr};"));
                Ok(())
            }
            InstKind::Select {
                cond,
                true_val,
                false_val,
            } => {
                let vid = inst.value_id.unwrap_or(0);
                let c = self.eval_val(*cond)?;
                if matches!(
                    self.prog.module.type_of(inst.ty),
                    Some(LlvmType::Pointer { .. })
                ) {
                    if let (Some(p1), Some(p2)) = (
                        self.resolve_ptr(*true_val, 0)?,
                        self.resolve_ptr(*false_val, 0)?,
                    ) {
                        self.ptrs.insert(
                            vid,
                            PtrInfo {
                                root: format!("(({c}) ? ({}) : ({}))", p1.to_expr(), p2.to_expr()),
                                steps: Vec::new(),
                                cur_ty: p1.cur_ty,
                                addr_space: p1.addr_space,
                                global_id: p1.global_id.or(p2.global_id),
                            },
                        );
                    }
                    return Ok(());
                }
                let t = self.eval_val(*true_val)?;
                let f = self.eval_val(*false_val)?;
                self.line(&format!("v{vid} = ({c}) ? ({t}) : ({f});"));
                Ok(())
            }
            InstKind::ExtractVal { agg, indices } => {
                let vid = inst.value_id.unwrap_or(0);
                let a = self.eval_val(*agg)?;
                let mut access = a;
                for &idx in indices {
                    let _ = write!(access, ".f{idx}");
                }
                self.line(&format!("v{vid} = {access};"));
                Ok(())
            }
            InstKind::InsertVal { agg, val, indices } => {
                let vid = inst.value_id.unwrap_or(0);
                let a = self.eval_val(*agg)?;
                let v = self.eval_val(*val)?;
                self.line(&format!("v{vid} = {a};"));
                let mut access = format!("v{vid}");
                for &idx in indices {
                    let _ = write!(access, ".f{idx}");
                }
                self.line(&format!("{access} = {v};"));
                Ok(())
            }
            InstKind::ExtractElem { vec, idx } => {
                let vid = inst.value_id.unwrap_or(0);
                let v = self.eval_val(*vec)?;
                let i = self.eval_val_as_u32(*idx)?;
                self.line(&format!("v{vid} = ({v})[{i}];"));
                Ok(())
            }
            InstKind::InsertElem { vec, val, idx } => {
                let vid = inst.value_id.unwrap_or(0);
                let v = self.eval_val(*vec)?;
                let val_e = self.eval_val(*val)?;
                let i = self.eval_val_as_u32(*idx)?;
                self.line(&format!("v{vid} = {v}; v{vid}[{i}] = {val_e};"));
                Ok(())
            }
            InstKind::Gep { ptr, indices } => {
                let vid = inst.value_id.unwrap_or(0);
                if let Some(base) = self.resolve_ptr(*ptr, 0)? {
                    let derived = self.apply_gep_steps(&base, indices)?;
                    self.ptrs.insert(vid, derived);
                }
                Ok(())
            }
            InstKind::Load { ptr } => {
                let vid = inst.value_id.unwrap_or(0);
                let p = self.resolve_ptr(*ptr, 0)?.ok_or_else(|| {
                    DxilError::EmitError(format!("load from untracked pointer v{ptr}"))
                })?;
                let expr = p.to_expr();
                if self.is_atomic_ptr(&p) {
                    self.line(&format!(
                        "v{vid} = atomic_load_explicit(&({expr}), memory_order_relaxed);"
                    ));
                } else {
                    self.line(&format!("v{vid} = {expr};"));
                }
                Ok(())
            }
            InstKind::Store { ptr, val } => {
                let p = self.resolve_ptr(*ptr, 0)?.ok_or_else(|| {
                    DxilError::EmitError(format!("store to untracked pointer v{ptr}"))
                })?;
                let expr = p.to_expr();
                let is_atomic = self.is_atomic_ptr(&p);
                let v = self.eval_val(*val)?;
                if is_atomic {
                    self.line(&format!(
                        "atomic_store_explicit(&({expr}), uint({v}), memory_order_relaxed);"
                    ));
                } else {
                    self.line(&format!("{expr} = {v};"));
                }
                Ok(())
            }
            InstKind::AtomicRmw { op, ptr, val } => {
                let vid = inst.value_id.unwrap_or(0);
                let p = self.resolve_ptr(*ptr, 0)?.ok_or_else(|| {
                    DxilError::EmitError(format!("atomicrmw on untracked pointer v{ptr}"))
                })?;
                let expr = p.to_expr();
                let v = self.eval_val_as_u32(*val)?;
                let func = match *op {
                    0 => "atomic_exchange_explicit",
                    1 => "atomic_fetch_add_explicit",
                    2 => "atomic_fetch_sub_explicit",
                    3 => "atomic_fetch_and_explicit",
                    5 => "atomic_fetch_or_explicit",
                    6 => "atomic_fetch_xor_explicit",
                    7 => "atomic_fetch_max_explicit",
                    8 => "atomic_fetch_min_explicit",
                    9 => "atomic_fetch_max_explicit",
                    10 => "atomic_fetch_min_explicit",
                    other => {
                        return Err(DxilError::UnsupportedOp(format!("atomicrmw op {other}")));
                    }
                };
                if *op == 7 || *op == 8 {
                    self.line(&format!(
                        "v{vid} = as_type<uint>({func}(reinterpret_cast<threadgroup atomic_int*>(&({expr})), as_type<int>({v}), memory_order_relaxed));"
                    ));
                } else {
                    self.line(&format!(
                        "v{vid} = {func}(&({expr}), {v}, memory_order_relaxed);"
                    ));
                }
                Ok(())
            }
            InstKind::CmpXchg { ptr, cmp, new_val } => {
                let vid = inst.value_id.unwrap_or(0);
                let p = self.resolve_ptr(*ptr, 0)?.ok_or_else(|| {
                    DxilError::EmitError(format!("cmpxchg on untracked pointer v{ptr}"))
                })?;
                let expr = p.to_expr();
                let c = self.eval_val_as_u32(*cmp)?;
                let n = self.eval_val_as_u32(*new_val)?;
                self.line(&format!("{{ uint _exp = {c}; bool _ok = atomic_compare_exchange_weak_explicit(&({expr}), &_exp, {n}, memory_order_relaxed, memory_order_relaxed); v{vid} = _exp; (void)_ok; }}"));
                Ok(())
            }
            InstKind::Fence => {
                self.line("threadgroup_barrier(mem_flags::mem_device);");
                self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                Ok(())
            }
            InstKind::Call { callee, args } => self.emit_call(inst, *callee, args),
            InstKind::Br { target } => {
                self.emit_phi_moves(cur_bb, *target)?;
                self.line(&format!("_bb = {target}u; continue;"));
                Ok(())
            }
            InstKind::CondBr {
                cond,
                true_bb,
                false_bb,
            } => {
                let c = self.eval_val(*cond)?;
                self.line(&format!("if ({c}) {{"));
                self.indent += 1;
                self.emit_phi_moves(cur_bb, *true_bb)?;
                self.line(&format!("_bb = {true_bb}u; continue;"));
                self.indent -= 1;
                self.line("} else {");
                self.indent += 1;
                self.emit_phi_moves(cur_bb, *false_bb)?;
                self.line(&format!("_bb = {false_bb}u; continue;"));
                self.indent -= 1;
                self.line("}");
                Ok(())
            }
            InstKind::Switch {
                cond,
                default_bb,
                cases,
            } => {
                let c = self.eval_val_as_u32(*cond)?;
                self.line(&format!("switch ({c}) {{"));
                for &(case_vid, target_bb) in cases {
                    let cv = self.const_u64(case_vid).unwrap_or(0) as u32;
                    self.line(&format!("case {cv}u: {{"));
                    self.indent += 1;
                    self.emit_phi_moves(cur_bb, target_bb)?;
                    self.line(&format!("_bb = {target_bb}u; break;"));
                    self.indent -= 1;
                    self.line("}");
                }
                self.line("default: {");
                self.indent += 1;
                self.emit_phi_moves(cur_bb, *default_bb)?;
                self.line(&format!("_bb = {default_bb}u; break;"));
                self.indent -= 1;
                self.line("}");
                self.line("}");
                self.line("continue;");
                Ok(())
            }
            InstKind::Ret { .. } => {
                let r = self.ret_stmt.clone();
                self.line(&r);
                Ok(())
            }
            InstKind::Unreachable => {
                let r = self.ret_stmt.clone();
                self.line(&r);
                Ok(())
            }
            InstKind::ShuffleVec { .. } => Err(DxilError::UnsupportedOp("shufflevector".into())),
        }
    }

    fn is_atomic_ptr(&self, p: &PtrInfo) -> bool {
        p.addr_space == 3
            && p.global_id
                .is_some_and(|gid| self.atomic_globals.contains(&gid))
    }

    fn emit_binop(&self, op: u32, ty: usize, lhs: usize, rhs: usize) -> Result<String, DxilError> {
        let a = self.eval_val(lhs)?;
        let b = self.eval_val(rhs)?;
        if matches!(self.prog.module.type_of(ty), Some(LlvmType::Int(1))) {
            return match op {
                0 | 1 | 12 => Ok(format!("(({a}) != ({b}))")),
                2 | 10 => Ok(format!("(({a}) && ({b}))")),
                11 => Ok(format!("(({a}) || ({b}))")),
                3 | 4 => Ok(format!("((!({b})) ? true : ({a}))")),
                5 | 6 => Ok(format!("(!({b}))")),
                7..=9 => Ok(format!("({a})")),
                other => Err(DxilError::UnsupportedOp(format!("LLVM i1 binop {other}"))),
            };
        }
        let is_fp = self.is_float_ty(ty);
        let st = self.signed_msl_type(ty);
        let ut = self.msl_type(ty)?;
        let bits = self.int_bits(ty);
        let shift_mask = bits.saturating_sub(1);

        match op {
            0 => Ok(format!("(({a}) + ({b}))")), // Add / FAdd
            1 => Ok(format!("(({a}) - ({b}))")), // Sub / FSub
            2 => Ok(format!("(({a}) * ({b}))")), // Mul / FMul
            3 => {
                // UDiv
                Ok(format!("((({b}) == {ut}(0)) ? ~{ut}(0) : (({a}) / ({b})))"))
            }
            4 => {
                // SDiv / FDiv
                if is_fp {
                    Ok(format!("(({a}) / ({b}))"))
                } else {
                    Ok(format!(
                        "((({b}) == {ut}(0)) ? ~{ut}(0) : as_type<{ut}>(as_type<{st}>({a}) / as_type<{st}>({b})))"
                    ))
                }
            }
            5 => {
                // URem
                Ok(format!("((({b}) == {ut}(0)) ? ~{ut}(0) : (({a}) % ({b})))"))
            }
            6 => {
                // SRem / FRem
                if is_fp {
                    Ok(format!("fmod(({a}), ({b}))"))
                } else {
                    Ok(format!(
                        "((({b}) == {ut}(0)) ? ~{ut}(0) : as_type<{ut}>(as_type<{st}>({a}) % as_type<{st}>({b})))"
                    ))
                }
            }
            7 => Ok(format!("(({a}) << (({b}) & {ut}({shift_mask}u)))")), // Shl
            8 => Ok(format!("(({a}) >> (({b}) & {ut}({shift_mask}u)))")), // LShr
            9 => Ok(format!(
                "as_type<{ut}>(as_type<{st}>({a}) >> (({b}) & {ut}({shift_mask}u)))"
            )), // AShr
            10 => Ok(format!("(({a}) & ({b}))")), // And
            11 => Ok(format!("(({a}) | ({b}))")), // Or
            12 => Ok(format!("(({a}) ^ ({b}))")), // Xor
            other => Err(DxilError::UnsupportedOp(format!("LLVM binop {other}"))),
        }
    }

    fn emit_cast(&self, op: u32, src: usize, dst_ty: usize) -> Result<String, DxilError> {
        let s = self.eval_val(src)?;
        let src_ty = self.val_ty(src);
        let dt = self.msl_type(dst_ty)?;
        let dst_is_bool = matches!(self.prog.module.type_of(dst_ty), Some(LlvmType::Int(1)));
        let src_is_bool = matches!(self.prog.module.type_of(src_ty), Some(LlvmType::Int(1)));

        match op {
            0 => {
                // Trunc
                if dst_is_bool {
                    Ok(format!("((({s}) & 1u) != 0u)"))
                } else {
                    Ok(format!("{dt}({s})"))
                }
            }
            1 => {
                // ZExt
                if src_is_bool {
                    Ok(format!("(({s}) ? {dt}(1) : {dt}(0))"))
                } else {
                    Ok(format!("{dt}({s})"))
                }
            }
            2 => {
                // SExt
                if src_is_bool {
                    Ok(format!("(({s}) ? ~{dt}(0) : {dt}(0))"))
                } else {
                    let sst = self.signed_msl_type(src_ty);
                    let dst_st = self.signed_msl_type(dst_ty);
                    Ok(format!("as_type<{dt}>({dst_st}(as_type<{sst}>({s})))"))
                }
            }
            3 => {
                // FPToUI
                if matches!(self.prog.module.type_of(dst_ty), Some(LlvmType::Int(32))) {
                    Ok(format!("mt4_ftou(float({s}))"))
                } else {
                    Ok(format!("{dt}({s})"))
                }
            }
            4 => {
                // FPToSI
                if matches!(self.prog.module.type_of(dst_ty), Some(LlvmType::Int(32))) {
                    Ok(format!("mt4_ftoi(float({s}))"))
                } else {
                    let dst_st = self.signed_msl_type(dst_ty);
                    Ok(format!("as_type<{dt}>({dst_st}({s}))"))
                }
            }
            5 => {
                // UIToFP
                if src_is_bool {
                    Ok(format!("(({s}) ? {dt}(1.0) : {dt}(0.0))"))
                } else {
                    Ok(format!("{dt}({s})"))
                }
            }
            6 => {
                // SIToFP
                if src_is_bool {
                    Ok(format!("(({s}) ? {dt}(-1.0) : {dt}(0.0))"))
                } else {
                    let sst = self.signed_msl_type(src_ty);
                    Ok(format!("{dt}(as_type<{sst}>({s}))"))
                }
            }
            7 | 8 => Ok(format!("{dt}({s})")), // FPTrunc / FPExt
            11 => {
                // BitCast: Metal lacks native f64 (Double lowers to 32-bit float), so reject size-mismatched bitcasts.
                if matches!(self.prog.module.type_of(src_ty), Some(LlvmType::Double))
                    || matches!(self.prog.module.type_of(dst_ty), Some(LlvmType::Double))
                {
                    return Err(DxilError::UnsupportedOp(
                        "bitcast involving 64-bit double".into(),
                    ));
                }
                if src_is_bool != dst_is_bool {
                    return Err(DxilError::UnsupportedOp(
                        "bitcast between i1 and non-i1".into(),
                    ));
                }
                Ok(format!("as_type<{dt}>({s})"))
            }
            other => Err(DxilError::UnsupportedOp(format!("LLVM cast {other}"))),
        }
    }

    fn emit_cmp(&self, pred: u32, lhs: usize, rhs: usize) -> Result<String, DxilError> {
        let a = self.eval_val(lhs)?;
        let b = self.eval_val(rhs)?;
        let ty = self.val_ty(lhs);
        let is_bool = matches!(self.prog.module.type_of(ty), Some(LlvmType::Int(1)));
        let st = self.signed_msl_type(ty);
        let sa = if is_bool {
            format!("(({a}) ? -1 : 0)")
        } else {
            format!("as_type<{st}>({a})")
        };
        let sb = if is_bool {
            format!("(({b}) ? -1 : 0)")
        } else {
            format!("as_type<{st}>({b})")
        };
        match pred {
            // FCmp
            0 => Ok("false".into()),
            1 => Ok(format!("(({a}) == ({b}))")), // OEQ
            2 => Ok(format!("(({a}) > ({b}))")),  // OGT
            3 => Ok(format!("(({a}) >= ({b}))")), // OGE
            4 => Ok(format!("(({a}) < ({b}))")),  // OLT
            5 => Ok(format!("(({a}) <= ({b}))")), // OLE
            6 => Ok(format!("((({a}) != ({b})) && !isnan({a}) && !isnan({b}))")), // ONE
            7 => Ok(format!("(!isnan({a}) && !isnan({b}))")), // ORD
            8 => Ok(format!("(isnan({a}) || isnan({b}))")), // UNO
            9 => Ok(format!("((({a}) == ({b})) || isnan({a}) || isnan({b}))")), // UEQ
            10 => Ok(format!("((({a}) > ({b})) || isnan({a}) || isnan({b}))")), // UGT
            11 => Ok(format!("((({a}) >= ({b})) || isnan({a}) || isnan({b}))")), // UGE
            12 => Ok(format!("((({a}) < ({b})) || isnan({a}) || isnan({b}))")), // ULT
            13 => Ok(format!("((({a}) <= ({b})) || isnan({a}) || isnan({b}))")), // ULE
            14 => Ok(format!("(({a}) != ({b}))")), // UNE
            15 => Ok("true".into()),
            // ICmp
            32 => Ok(format!("(({a}) == ({b}))")), // EQ
            33 => Ok(format!("(({a}) != ({b}))")), // NE
            34 => Ok(format!("(({a}) > ({b}))")),  // UGT
            35 => Ok(format!("(({a}) >= ({b}))")), // UGE
            36 => Ok(format!("(({a}) < ({b}))")),  // ULT
            37 => Ok(format!("(({a}) <= ({b}))")), // ULE
            38 => Ok(format!("({sa} > {sb})")),    // SGT
            39 => Ok(format!("({sa} >= {sb})")),   // SGE
            40 => Ok(format!("({sa} < {sb})")),    // SLT
            41 => Ok(format!("({sa} <= {sb})")),   // SLE
            other => Err(DxilError::UnsupportedOp(format!("LLVM cmp predicate {other}"))),
        }
    }

    fn emit_call(&mut self, inst: &Inst, callee: usize, args: &[usize]) -> Result<(), DxilError> {
        let name = self.fn_name(callee).unwrap_or("");
        if name.starts_with("llvm.dbg.") || name.starts_with("llvm.lifetime.") {
            return Ok(());
        }
        if !name.starts_with("dx.op.") {
            return Err(DxilError::UnsupportedOp(format!(
                "non-DXIL function call '{name}'"
            )));
        }
        let op = args
            .first()
            .and_then(|&a| self.const_u64(a))
            .ok_or_else(|| DxilError::EmitError(format!("missing dx.op opcode in call '{name}'")))?
            as u32;

        let vid = inst.value_id;
        match op {
            // CreateHandle(op, class, rangeId, index, nonUniform)
            57 => {
                let class_u = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let range_id = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let index_vid = args.get(3).copied();
                let class = DxilResourceClass::from_u32(class_u).ok_or_else(|| {
                    DxilError::EmitError(format!("invalid DXIL resource class {class_u}"))
                })?;
                let res = self.prog.find_resource(class, range_id).ok_or_else(|| {
                    DxilError::EmitError(format!(
                        "resource {class:?} record_id {range_id} not in dx.resources"
                    ))
                })?;
                if let Some(v) = vid {
                    self.handles
                        .insert(v, handle_from_resource(res, index_vid));
                }
                Ok(())
            }
            // CreateHandleFromBinding(op, bindStruct, index, nonUniform) (SM6.6)
            217 => {
                let bind_vid = args.get(1).copied().unwrap_or(0);
                let index_vid = args.get(2).copied();
                let (lower, _upper, space, class_u) = self.extract_res_bind(bind_vid);
                let class = DxilResourceClass::from_u32(class_u).unwrap_or(DxilResourceClass::Uav);
                let info = if let Some(res) = self.prog.find_resource_by_binding(class, space, lower) {
                    handle_from_resource(res, index_vid)
                } else {
                    HandleInfo {
                        class,
                        space,
                        lower_bound: lower,
                        index_vid,
                        from_heap: None,
                        shape: DxilResourceShape::RawBuffer,
                        comp_type: DxilCompType::U32,
                        struct_stride: 0,
                        cb_size_bytes: 0,
                    }
                };
                if let Some(v) = vid {
                    self.handles.insert(v, info);
                }
                Ok(())
            }
            // CreateHandleFromHeap(op, index, samplerHeap, nonUniform) (SM6.6)
            218 => {
                if self.binding_model == MslBindingModel::Standalone {
                    return Err(DxilError::UnsupportedOp(
                        "SM6.6 direct heap indexing (createHandleFromHeap) requires mt4-bindless MSL mode".into(),
                    ));
                }
                let index_vid = args.get(1).copied().unwrap_or(0);
                let is_sampler = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0) != 0;
                let info = HandleInfo {
                    class: if is_sampler {
                        DxilResourceClass::Sampler
                    } else {
                        DxilResourceClass::Srv
                    },
                    space: 0,
                    lower_bound: 0,
                    index_vid: Some(index_vid),
                    from_heap: Some((index_vid, is_sampler)),
                    shape: if is_sampler {
                        DxilResourceShape::Invalid
                    } else {
                        DxilResourceShape::RawBuffer
                    },
                    comp_type: DxilCompType::U32,
                    struct_stride: 0,
                    cb_size_bytes: 0,
                };
                if let Some(v) = vid {
                    self.handles.insert(v, info);
                }
                Ok(())
            }
            // AnnotateHandle(op, handle, props) (SM6.6)
            216 => {
                let src_h = args.get(1).copied().unwrap_or(0);
                let props_vid = args.get(2).copied().unwrap_or(0);
                if let Some(mut info) = self.handles.get(&src_h).cloned() {
                    let (w0, w1) = self.extract_res_props(props_vid);
                    let shape_u = w0 & 0xFF;
                    if shape_u != 0 {
                        info.shape = DxilResourceShape::from_u32(shape_u);
                    }
                    if info.shape == DxilResourceShape::CBuffer {
                        info.class = DxilResourceClass::Cbv;
                    } else if info.shape == DxilResourceShape::Sampler {
                        info.class = DxilResourceClass::Sampler;
                    } else {
                        let is_uav = (w0 & (1 << 12)) != 0;
                        if is_uav && info.class == DxilResourceClass::Srv {
                            info.class = DxilResourceClass::Uav;
                        }
                    }
                    match info.shape {
                        DxilResourceShape::StructuredBuffer => {
                            if w1 > 0 {
                                info.struct_stride = w1;
                            }
                        }
                        DxilResourceShape::CBuffer => {
                            if w1 > 0 {
                                info.cb_size_bytes = w1;
                            }
                        }
                        _ => {
                            let comp_u = w1 & 0xFF;
                            if comp_u != 0 {
                                info.comp_type = DxilCompType::from_u32(comp_u);
                            }
                        }
                    }
                    if let Some(v) = vid {
                        self.handles.insert(v, info);
                    }
                }
                Ok(())
            }
            // LoadInput(op, inputSigId, row, col, gsVertexAxis)
            4 => self.emit_load_input(inst, args),
            // StoreOutput(op, outputSigId, row, col, value)
            5 => self.emit_store_output(args),
            // Unary/Binary/Ternary math & bit intrinsics
            6..=56 | 130 | 131 => self.emit_math_op(inst, op, args),
            // CBufferLoad(op, handle, byteOffset, alignment)
            58 => self.emit_cbuffer_load(inst, args, false),
            // CBufferLoadLegacy(op, handle, regIndex)
            59 => self.emit_cbuffer_load(inst, args, true),
            // Sample / SampleBias / SampleLevel / SampleGrad / SampleCmp / SampleCmpLevelZero
            60..=65 => self.emit_sample(inst, op, args),
            // TextureLoad(op, handle, mipOrSample, c0, c1, c2, off0, off1, off2)
            66 => self.emit_texture_load(inst, args),
            // TextureStore(op, handle, c0, c1, c2, v0, v1, v2, v3, mask)
            67 => self.emit_texture_store(args),
            // BufferLoad(op, handle, c0, c1)
            68 => self.emit_buffer_load(inst, args, false),
            // BufferStore(op, handle, c0, c1, v0, v1, v2, v3, mask)
            69 => self.emit_buffer_store(args, false),
            // BufferUpdateCounter(op, handle, inc)
            70 => self.emit_buffer_update_counter(inst, args),
            // CheckAccessFullyMapped
            71 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = true;"));
                }
                Ok(())
            }
            // GetDimensions(op, handle, mipLevel)
            72 => self.emit_get_dimensions(inst, args),
            // TextureGather / TextureGatherCmp
            73 | 74 => self.emit_gather(inst, op, args),
            // Texture2DMSGetSamplePosition(op, handle, index)
            75 => {
                let v = vid.unwrap_or(0);
                let handle_vid = *args.get(1).unwrap_or(&0);
                let idx = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                self.line("{");
                self.indent += 1;
                self.line(&format!(
                    "float2 _sp = mt4_sample_pos(({tex_e}).get_num_samples(), {idx});"
                ));
                self.line("uint4 _val = as_type<uint4>(float4(_sp.x, _sp.y, 0.0f, 0.0f));");
                self.emit_pack_struct_from_u4(v, inst.ty, "_val")?;
                self.indent -= 1;
                self.line("}");
                Ok(())
            }
            // RenderTargetGetSamplePosition(op, index)
            76 => {
                let v = vid.unwrap_or(0);
                let idx = self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?;
                let sc = self.ps_opts.map_or(1, |o| o.sample_count.max(1));
                self.line("{");
                self.indent += 1;
                self.line(&format!("float2 _sp = mt4_sample_pos({sc}u, {idx});"));
                self.line("uint4 _val = as_type<uint4>(float4(_sp.x, _sp.y, 0.0f, 0.0f));");
                self.emit_pack_struct_from_u4(v, inst.ty, "_val")?;
                self.indent -= 1;
                self.line("}");
                Ok(())
            }
            // RenderTargetGetSampleCount(op)
            77 => {
                if let Some(v) = vid {
                    let sc = self.ps_opts.map_or(1, |o| o.sample_count.max(1));
                    self.line(&format!("v{v} = {sc}u;"));
                }
                Ok(())
            }
            // AtomicBinOp(op, handle, atomicOp, c0, c1, c2, val)
            78 => self.emit_atomic_binop(inst, args),
            // AtomicCompareExchange(op, handle, c0, c1, c2, cmpVal, newVal)
            79 => self.emit_atomic_cmpxchg(inst, args),
            // Barrier(op, mode)
            80 => {
                let mode = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(1) as u32;
                let sync_tg = (mode & 1) != 0;
                let uav_g = (mode & 2) != 0;
                let uav_tg = (mode & 4) != 0;
                let tgsm = (mode & 8) != 0;
                if sync_tg || uav_g || uav_tg || tgsm {
                    match (uav_g || uav_tg, tgsm) {
                        (true, true) => {
                            self.line("threadgroup_barrier(mem_flags::mem_device);");
                            self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                        }
                        (true, false) => self.line("threadgroup_barrier(mem_flags::mem_device);"),
                        (false, true) => self.line("threadgroup_barrier(mem_flags::mem_threadgroup);"),
                        (false, false) => self.line("threadgroup_barrier(mem_flags::mem_none);"),
                    }
                }
                Ok(())
            }
            // Discard(op, cond)
            82 => {
                let cond = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("if ({cond}) discard_fragment();"));
                Ok(())
            }
            // Derivatives
            83 | 85 => {
                let v = vid.unwrap_or(0);
                let x = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{v} = dfdx({x});"));
                Ok(())
            }
            84 | 86 => {
                let v = vid.unwrap_or(0);
                let x = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{v} = dfdy({x});"));
                Ok(())
            }
            // Coverage / PrimitiveID / SampleIndex
            91 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_cov;"));
                }
                Ok(())
            }
            108 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_prim_id;"));
                }
                Ok(())
            }
            90 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_sample_id;"));
                }
                Ok(())
            }
            // ThreadId / GroupId / ThreadIdInGroup / FlattenedThreadIdInGroup
            93 => {
                let comp = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let c = lane_char(comp);
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_tid.{c};"));
                }
                Ok(())
            }
            94 => {
                let comp = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let c = lane_char(comp);
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_tgid.{c};"));
                }
                Ok(())
            }
            95 => {
                let comp = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let c = lane_char(comp);
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_gtid.{c};"));
                }
                Ok(())
            }
            96 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_gidx;"));
                }
                Ok(())
            }
            // Wave & Quad intrinsics (SM6.0+)
            110..=123 | 135 | 136 => self.emit_wave_op(inst, op, args),
            // ViewID (SM6.1 multiview; always 0 when multiview is not advertised)
            138 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = 0u;"));
                }
                Ok(())
            }
            // RawBufferLoad(op, handle, index, elemOffset, mask, alignment)
            139 => self.emit_buffer_load(inst, args, true),
            // RawBufferStore(op, handle, index, elemOffset, v0, v1, v2, v3, mask, alignment)
            140 => self.emit_buffer_store(args, true),
            // Dot2AddHalf(op, acc, a0, a1, b0, b1)
            162 => {
                self.uses_precise_math = true;
                let v = vid.unwrap_or(0);
                let acc = self.eval_val_as_f32(*args.get(1).unwrap_or(&0))?;
                let a0 = self.eval_val_as_f32(*args.get(2).unwrap_or(&0))?;
                let a1 = self.eval_val_as_f32(*args.get(3).unwrap_or(&0))?;
                let b0 = self.eval_val_as_f32(*args.get(4).unwrap_or(&0))?;
                let b1 = self.eval_val_as_f32(*args.get(5).unwrap_or(&0))?;
                self.line(&format!("v{v} = ((({a0}) * ({b0}) + ({a1}) * ({b1})) + ({acc}));"));
                Ok(())
            }
            // Dot4AddI8Packed(op, acc, a, b) / Dot4AddU8Packed(op, acc, a, b)
            163 => {
                let v = vid.unwrap_or(0);
                let acc = self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?;
                let a = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
                let b = self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?;
                self.line(&format!("v{v} = mt4_dot4_i8({a}, {b}, {acc});"));
                Ok(())
            }
            164 => {
                let v = vid.unwrap_or(0);
                let acc = self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?;
                let a = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
                let b = self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?;
                self.line(&format!("v{v} = mt4_dot4_u8({a}, {b}, {acc});"));
                Ok(())
            }
            // Unpack4x8(op, unpackMode, pk) (SM6.6): mode 0=Signed, 1=Unsigned
            219 => {
                if let Some(v) = vid {
                    let mode = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                    let pk = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
                    let is_16 = match self.prog.module.type_of(inst.ty) {
                        Some(LlvmType::Vector { elem, .. }) => {
                            matches!(self.prog.module.type_of(*elem), Some(LlvmType::Int(16)))
                        }
                        Some(LlvmType::Struct { fields, .. }) => fields
                            .first()
                            .is_some_and(|&f| matches!(self.prog.module.type_of(f), Some(LlvmType::Int(16)))),
                        _ => false,
                    };
                    let mut lanes = Vec::with_capacity(4);
                    for i in 0..4u32 {
                        let shift = i * 8;
                        let byte_e = format!("((({pk}) >> {shift}u) & 0xFFu)");
                        let lane = match (mode, is_16) {
                            (1, true) => format!("ushort({byte_e})"),
                            (1, false) => byte_e,
                            (_, true) => format!("as_type<ushort>(short(as_type<char>(uchar({byte_e}))))"),
                            (_, false) => format!("as_type<uint>(int(as_type<char>(uchar({byte_e}))))"),
                        };
                        lanes.push(lane);
                    }
                    match self.prog.module.type_of(inst.ty) {
                        Some(LlvmType::Struct { .. }) => {
                            for (i, lane) in lanes.iter().enumerate() {
                                self.line(&format!("v{v}.f{i} = {lane};"));
                            }
                        }
                        _ => {
                            let vec_ty = if is_16 { "ushort4" } else { "uint4" };
                            self.line(&format!("v{v} = {vec_ty}({});", lanes.join(", ")));
                        }
                    }
                }
                Ok(())
            }
            // Pack4x8(op, packMode, x, y, z, w) (SM6.6): mode 0=Trunc, 1=UClamp [0,255], 2=SClamp [-128,127]
            220 => {
                if let Some(v) = vid {
                    let mode = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                    let mut parts = Vec::with_capacity(4);
                    for i in 0..4usize {
                        let c_vid = *args.get(2 + i).unwrap_or(&0);
                        let is_i16 = matches!(
                            self.prog.module.type_of(self.val_ty(c_vid)),
                            Some(LlvmType::Int(16))
                        );
                        let byte_e = match mode {
                            1 => {
                                let sv = if is_i16 {
                                    format!("int(as_type<short>(ushort({})))", self.eval_val(c_vid)?)
                                } else {
                                    format!("as_type<int>({})", self.eval_val_as_u32(c_vid)?)
                                };
                                format!("(uint(clamp({sv}, 0, 255)) & 0xFFu)")
                            }
                            2 => {
                                let sv = if is_i16 {
                                    format!("int(as_type<short>(ushort({})))", self.eval_val(c_vid)?)
                                } else {
                                    format!("as_type<int>({})", self.eval_val_as_u32(c_vid)?)
                                };
                                format!("(uint(clamp({sv}, -128, 127)) & 0xFFu)")
                            }
                            _ => {
                                format!("(uint({}) & 0xFFu)", self.eval_val_as_u32(c_vid)?)
                            }
                        };
                        parts.push(format!("({byte_e} << {}u)", i * 8));
                    }
                    self.line(&format!("v{v} = ({});", parts.join(" | ")));
                }
                Ok(())
            }
            // IsHelperLane(op)
            221 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = simd_is_helper_thread();"));
                }
                Ok(())
            }
            // QuadVote(op, cond, mode): 0=Any, 1=All
            222 => {
                if let Some(v) = vid {
                    let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                    let mode = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                    let f = if mode == 1 { "quad_all" } else { "quad_any" };
                    self.line(&format!("v{v} = {f}({c});"));
                }
                Ok(())
            }
            other => Err(DxilError::UnsupportedOp(format!(
                "dx.op opcode {other} ({name})"
            ))),
        }
    }

    fn extract_res_bind(&self, vid: usize) -> (u32, u32, u32, u32) {
        if let Some(ConstVal::Aggregate(_, elems)) = self.const_val(vid) {
            let g = |i: usize| {
                elems
                    .get(i)
                    .and_then(|&e| self.const_u64(e))
                    .unwrap_or(0) as u32
            };
            return (g(0), g(1), g(2), g(3));
        }
        // LLVM folds `{ i32 0, i32 0, i32 0, i8 0 }` (SRV t0, space 0) to zeroinitializer.
        (0, 0, 0, 0)
    }

    fn extract_res_props(&self, vid: usize) -> (u32, u32) {
        if let Some(ConstVal::Aggregate(_, elems)) = self.const_val(vid) {
            let g = |i: usize| {
                elems
                    .get(i)
                    .and_then(|&e| self.const_u64(e))
                    .unwrap_or(0) as u32
            };
            return (g(0), g(1));
        }
        (0, 0)
    }

    fn emit_load_input(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let sig_id = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let row = args.get(2).and_then(|&a| self.const_u64(a));
        if row != Some(0) {
            return Err(DxilError::UnsupportedOp(format!(
                "multi-row loadInput (sig_id={sig_id}, row={row:?})"
            )));
        }
        let col = args.get(3).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let lc = lane_char(col);
        let raw = format!("_in_{sig_id}.{lc}");
        let converted = match self.prog.module.type_of(inst.ty) {
            Some(LlvmType::Float) | Some(LlvmType::Double) => format!("as_type<float>({raw})"),
            Some(LlvmType::Half) => format!("half(as_type<float>({raw}))"),
            Some(LlvmType::Int(1)) => format!("(({raw}) != 0u)"),
            Some(LlvmType::Int(16)) => format!("ushort({raw})"),
            Some(LlvmType::Int(8)) => format!("uchar({raw})"),
            _ => raw,
        };
        self.line(&format!("v{vid} = {converted};"));
        Ok(())
    }

    fn emit_store_output(&mut self, args: &[usize]) -> Result<(), DxilError> {
        let sig_id = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let row = args.get(2).and_then(|&a| self.const_u64(a));
        if row != Some(0) {
            return Err(DxilError::UnsupportedOp(format!(
                "multi-row storeOutput (sig_id={sig_id}, row={row:?})"
            )));
        }
        let col = args.get(3).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let val_vid = *args.get(4).unwrap_or(&0);
        let lc = lane_char(col);

        let Some((idx, elem)) = self
            .prog
            .outputs
            .iter()
            .enumerate()
            .find(|(_, e)| e.sig_id == sig_id)
        else {
            return Ok(());
        };

        let val_expr = if elem.comp_type.is_uint() {
            self.eval_val_as_u32(val_vid)?
        } else if elem.comp_type.is_sint() {
            self.eval_val_as_i32(val_vid)?
        } else {
            self.eval_val_as_f32(val_vid)?
        };

        match elem.semantic_kind {
            DxilSemanticKind::Position => {
                self.line(&format!("mt4_out.pos.{lc} = {val_expr};"));
            }
            DxilSemanticKind::RenderTargetArrayIndex => {
                let u = self.eval_val_as_u32(val_vid)?;
                self.line(&format!("mt4_out.rt_index = {u};"));
                self.line(&format!("mt4_out.rt_index_v = uint4({u}, 0u, 0u, 0u);"));
            }
            DxilSemanticKind::ViewportArrayIndex => {
                let u = self.eval_val_as_u32(val_vid)?;
                self.line(&format!("mt4_out.vp_index = {u};"));
                self.line(&format!("mt4_out.vp_index_v = uint4({u}, 0u, 0u, 0u);"));
            }
            DxilSemanticKind::Depth
            | DxilSemanticKind::DepthGreaterEqual
            | DxilSemanticKind::DepthLessEqual => {
                let f = self.eval_val_as_f32(val_vid)?;
                self.line(&format!("mt4_out.depth = {f};"));
            }
            DxilSemanticKind::Coverage => {
                let u = self.eval_val_as_u32(val_vid)?;
                self.line(&format!("mt4_out.coverage = {u};"));
            }
            DxilSemanticKind::StencilRef => {
                let u = self.eval_val_as_u32(val_vid)?;
                self.line(&format!("mt4_out.stencil = {u};"));
            }
            DxilSemanticKind::Target => {
                let rt = elem.semantic_index as usize;
                let dual_src = self.ps_opts.is_some_and(|o| o.dual_source_blending);
                let cls_slot = if dual_src && rt == 1 { 0 } else { rt };
                let cls = match self.ps_opts.map(|o| o.rtv_formats.get(cls_slot).copied()) {
                    Some(Some(RtvFormatClass::Unused)) => return Ok(()),
                    Some(Some(RtvFormatClass::Float)) => RtvFormatClass::Float,
                    Some(Some(RtvFormatClass::Uint)) => RtvFormatClass::Uint,
                    Some(Some(RtvFormatClass::Sint)) => RtvFormatClass::Sint,
                    _ => comp_type_to_format_class(elem.comp_type),
                };
                let coerced = match cls {
                    RtvFormatClass::Uint => self.eval_val_as_u32(val_vid)?,
                    RtvFormatClass::Sint => self.eval_val_as_i32(val_vid)?,
                    _ => self.eval_val_as_f32(val_vid)?,
                };
                self.line(&format!("mt4_out.out_{idx}.{lc} = {coerced};"));
            }
            DxilSemanticKind::Arbitrary
            | DxilSemanticKind::ClipDistance
            | DxilSemanticKind::CullDistance => {
                self.line(&format!("mt4_out.out_{idx}.{lc} = {val_expr};"));
            }
            _ => {}
        }
        Ok(())
    }

    fn emit_math_op(&mut self, inst: &Inst, op: u32, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let a1 = || self.eval_val(*args.get(1).unwrap_or(&0));
        let a2 = || self.eval_val(*args.get(2).unwrap_or(&0));
        let a3 = || self.eval_val(*args.get(3).unwrap_or(&0));
        let st = self.signed_msl_type(inst.ty);
        let ut = self.msl_type(inst.ty)?;

        let expr = match op {
            6 => format!("fabs({})", a1()?),
            7 => format!("saturate({})", a1()?),
            8 => format!("isnan({})", a1()?),
            9 => format!("isinf({})", a1()?),
            10 => format!("isfinite({})", a1()?),
            11 => format!("isnormal({})", a1()?),
            12 => format!("cos({})", a1()?),
            13 => format!("sin({})", a1()?),
            14 => format!("tan({})", a1()?),
            15 => format!("acos({})", a1()?),
            16 => format!("asin({})", a1()?),
            17 => format!("atan({})", a1()?),
            18 => format!("cosh({})", a1()?),
            19 => format!("sinh({})", a1()?),
            20 => format!("tanh({})", a1()?),
            21 => format!("exp2({})", a1()?),
            22 => format!("fract({})", a1()?),
            23 => format!("log2({})", a1()?),
            24 => format!("sqrt({})", a1()?),
            25 => format!("rsqrt({})", a1()?),
            26 => format!("rint({})", a1()?),
            27 => format!("floor({})", a1()?),
            28 => format!("ceil({})", a1()?),
            29 => format!("trunc({})", a1()?),
            30 => format!("reverse_bits({})", a1()?),
            31 => format!("uint(popcount({}))", a1()?),
            32 => {
                let a = *args.get(1).unwrap_or(&0);
                format!("mt4_firstbit_lo({})", self.eval_val(a)?)
            }
            33 => {
                let a = *args.get(1).unwrap_or(&0);
                format!("mt4_firstbit_hi({})", self.eval_val(a)?)
            }
            34 => {
                let a = *args.get(1).unwrap_or(&0);
                let st = self.signed_msl_type(self.val_ty(a));
                format!("mt4_firstbit_shi(as_type<{st}>({}))", self.eval_val(a)?)
            }
            35 => format!("fmax({}, {})", a1()?, a2()?),
            36 => format!("fmin({}, {})", a1()?, a2()?),
            37 => format!("as_type<{ut}>(max(as_type<{st}>({}), as_type<{st}>({})))", a1()?, a2()?),
            38 => format!("as_type<{ut}>(min(as_type<{st}>({}), as_type<{st}>({})))", a1()?, a2()?),
            39 => format!("max({}, {})", a1()?, a2()?),
            40 => format!("min({}, {})", a1()?, a2()?),
            46 => format!("mt4_precise_mad({}, {}, {})", a1()?, a2()?, a3()?),
            47 => format!("fma({}, {}, {})", a1()?, a2()?, a3()?),
            48 => format!(
                "as_type<{ut}>(as_type<{st}>({}) * as_type<{st}>({}) + as_type<{st}>({}))",
                a1()?,
                a2()?,
                a3()?
            ),
            49 => format!("(({}) * ({}) + ({}))", a1()?, a2()?, a3()?),
            50 => format!(
                "mt4_msad4({}, {}, {})",
                self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?,
            ),
            51 => format!(
                "mt4_ibfe({}, {}, {})",
                self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?,
            ),
            52 => format!(
                "mt4_ubfe({}, {}, {})",
                self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?,
            ),
            53 => format!(
                "mt4_bfi({}, {}, {}, {})",
                self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(4).unwrap_or(&0))?,
            ),
            54 => {
                let x0 = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let y0 = self.eval_val(*args.get(2).unwrap_or(&0))?;
                let x1 = self.eval_val(*args.get(3).unwrap_or(&0))?;
                let y1 = self.eval_val(*args.get(4).unwrap_or(&0))?;
                format!("(({x0}) * ({x1}) + ({y0}) * ({y1}))")
            }
            55 => {
                let x0 = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let y0 = self.eval_val(*args.get(2).unwrap_or(&0))?;
                let z0 = self.eval_val(*args.get(3).unwrap_or(&0))?;
                let x1 = self.eval_val(*args.get(4).unwrap_or(&0))?;
                let y1 = self.eval_val(*args.get(5).unwrap_or(&0))?;
                let z1 = self.eval_val(*args.get(6).unwrap_or(&0))?;
                format!("(({x0}) * ({x1}) + ({y0}) * ({y1}) + ({z0}) * ({z1}))")
            }
            56 => {
                let x0 = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let y0 = self.eval_val(*args.get(2).unwrap_or(&0))?;
                let z0 = self.eval_val(*args.get(3).unwrap_or(&0))?;
                let w0 = self.eval_val(*args.get(4).unwrap_or(&0))?;
                let x1 = self.eval_val(*args.get(5).unwrap_or(&0))?;
                let y1 = self.eval_val(*args.get(6).unwrap_or(&0))?;
                let z1 = self.eval_val(*args.get(7).unwrap_or(&0))?;
                let w1 = self.eval_val(*args.get(8).unwrap_or(&0))?;
                format!("(({x0}) * ({x1}) + ({y0}) * ({y1}) + ({z0}) * ({z1}) + ({w0}) * ({w1}))")
            }
            130 => format!("mt4_f32tof16(float({}))", a1()?),
            131 => format!("mt4_f16tof32({})", self.eval_val_as_u32(*args.get(1).unwrap_or(&0))?),
            other => return Err(DxilError::UnsupportedOp(format!("dx.op math {other}"))),
        };
        self.line(&format!("v{vid} = {expr};"));
        Ok(())
    }

    fn emit_wave_op(&mut self, inst: &Inst, op: u32, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        match op {
            110 => self.line(&format!("v{vid} = simd_is_first();")),
            111 => self.line(&format!("v{vid} = v_lane_id;")),
            112 => self.line(&format!("v{vid} = v_simd_size;")),
            113 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = simd_any({c});"));
            }
            114 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = simd_all({c});"));
            }
            115 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = simd_all(({v}) == simd_broadcast_first({v}));"));
            }
            116 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                if matches!(
                    self.prog.module.type_of(inst.ty),
                    Some(LlvmType::Struct { .. })
                ) {
                    self.line(&format!(
                        "{{ uint64_t _bm = uint64_t(simd_ballot({c})); v{vid}.f0 = uint(_bm & 0xFFFFFFFFul); v{vid}.f1 = uint(_bm >> 32ul); v{vid}.f2 = 0u; v{vid}.f3 = 0u; }}"
                    ));
                } else {
                    self.line(&format!(
                        "{{ uint64_t _bm = uint64_t(simd_ballot({c})); v{vid} = uint4(uint(_bm & 0xFFFFFFFFul), uint(_bm >> 32ul), 0u, 0u); }}"
                    ));
                }
            }
            117 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let lane = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
                self.line(&format!("v{vid} = simd_shuffle({v}, ushort({lane}));"));
            }
            118 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = simd_broadcast_first({v});"));
            }
            119 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let wop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let signed = args.get(3).and_then(|&a| self.const_u64(a)).unwrap_or(0) == 0;
                let ut = self.msl_type(inst.ty)?;
                let st = self.signed_msl_type(inst.ty);
                let is_fp = self.is_float_ty(inst.ty);
                let func = match wop {
                    0 => "simd_sum",
                    1 => "simd_product",
                    2 => "simd_min",
                    3 => "simd_max",
                    _ => return Err(DxilError::UnsupportedOp(format!("WaveActiveOp kind {wop}"))),
                };
                if !is_fp && signed {
                    self.line(&format!("v{vid} = as_type<{ut}>({func}(as_type<{st}>({v})));"));
                } else {
                    self.line(&format!("v{vid} = {func}({v});"));
                }
            }
            120 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let bop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let func = match bop {
                    0 => "simd_and",
                    1 => "simd_or",
                    2 => "simd_xor",
                    _ => return Err(DxilError::UnsupportedOp(format!("WaveActiveBit kind {bop}"))),
                };
                self.line(&format!("v{vid} = {func}({v});"));
            }
            121 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let pop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let func = match pop {
                    0 => "simd_prefix_exclusive_sum",
                    1 => "simd_prefix_exclusive_product",
                    _ => return Err(DxilError::UnsupportedOp(format!("WavePrefixOp kind {pop}"))),
                };
                self.line(&format!("v{vid} = {func}({v});"));
            }
            122 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let lane = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
                self.line(&format!("v{vid} = quad_shuffle({v}, ushort({lane}));"));
            }
            123 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let qop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let mask = match qop {
                    0 => 1,
                    1 => 2,
                    2 => 3,
                    _ => return Err(DxilError::UnsupportedOp(format!("QuadOp kind {qop}"))),
                };
                self.line(&format!("v{vid} = quad_shuffle_xor({v}, ushort({mask}));"));
            }
            135 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = uint(popcount(uint64_t(simd_ballot({c}))));"));
            }
            136 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = simd_prefix_exclusive_sum(({c}) ? 1u : 0u);"));
            }
            other => return Err(DxilError::UnsupportedOp(format!("dx.op wave {other}"))),
        }
        Ok(())
    }

    fn resolve_handle(&self, vid: usize) -> Result<(HandleInfo, BindingLoc), DxilError> {
        let info = self
            .handles
            .get(&vid)
            .cloned()
            .ok_or_else(|| DxilError::EmitError(format!("untracked DXIL resource handle v{vid}")))?;
        if let Some((index_vid, _is_sampler)) = info.from_heap {
            return Ok((
                info,
                BindingLoc::DirectHeap {
                    index_vid,
                },
            ));
        }
        let lookup_reg = info
            .index_vid
            .and_then(|iv| self.const_u64(iv))
            .map(|v| v as u32)
            .unwrap_or(info.lower_bound);
        let kind = desc_type_for_class(info.class);
        let binding = self
            .find_binding(kind, lookup_reg, info.space)
            .or_else(|| self.find_binding(kind, info.lower_bound, info.space))
            .ok_or_else(|| {
                DxilError::EmitError(format!(
                    "resource {:?} reg {} (space {}) not in root signature",
                    info.class, lookup_reg, info.space
                ))
            })?;
        Ok((info, binding))
    }

    fn slot_expr_for_handle(
        &self,
        info: &HandleInfo,
        offset_in_descriptors: u32,
        base_register: u32,
    ) -> Result<String, DxilError> {
        if let Some(iv) = info.index_vid {
            if let Some(c) = self.const_u64(iv) {
                let slot = offset_in_descriptors.saturating_add((c as u32).saturating_sub(base_register));
                return Ok(format!("{slot}u"));
            }
            let ie = self.eval_val_as_u32(iv)?;
            return Ok(format!("({offset_in_descriptors}u + (({ie}) - {base_register}u))"));
        }
        let slot = offset_in_descriptors.saturating_add(info.lower_bound.saturating_sub(base_register));
        Ok(format!("{slot}u"))
    }

    fn emit_buf_va_and_len(&mut self, handle_vid: usize) -> Result<HandleInfo, DxilError> {
        let (info, binding) = self.resolve_handle(handle_vid)?;
        match binding {
            BindingLoc::RootDescriptor { param_idx } => {
                self.line(&format!("uint64_t _va = root_args->p{param_idx};"));
                self.line("uint _blen = 0u;");
                self.line("bool _bounded = false;");
            }
            BindingLoc::StandaloneBuffer {
                param_name,
                byte_len,
                bounded,
            } => {
                self.line(&format!(
                    "uint64_t _va = reinterpret_cast<uint64_t>({param_name});"
                ));
                self.line(&format!("uint _blen = {byte_len}u;"));
                self.line(&format!(
                    "bool _bounded = {};",
                    if bounded { "true" } else { "false" }
                ));
            }
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                self.line(&format!(
                    "const device Mt4BufDescEntry& _de = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}];"
                ));
                self.line("uint64_t _va = _de.gpu_va;");
                self.line("uint _blen = uint(_de.metadata & 0xFFFFFFFFul);");
                self.line("bool _bounded = true;");
            }
            BindingLoc::DirectHeap { index_vid, .. } => {
                let ie = self.eval_val_as_u32(index_vid)?;
                self.line(&format!("const device Mt4BufDescEntry& _de = _mt4_res_heap[{ie}];"));
                self.line("uint64_t _va = _de.gpu_va;");
                self.line("uint _blen = uint(_de.metadata & 0xFFFFFFFFul);");
                self.line("bool _bounded = true;");
            }
            _ => {
                return Err(DxilError::EmitError(
                    "buffer resource bound to non-buffer root param".into(),
                ));
            }
        }
        Ok(info)
    }

    fn emit_tex_expr(
        &self,
        handle_vid: usize,
        is_depth_cmp: bool,
        for_sample: bool,
    ) -> Result<(HandleInfo, String), DxilError> {
        let (info, binding) = self.resolve_handle(handle_vid)?;
        let is_uav = info.class == DxilResourceClass::Uav;
        let tex_ty = msl_texture_type(info.shape, info.comp_type, is_uav, is_depth_cmp, for_sample)?;
        match binding {
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                Ok((
                    info,
                    format!(
                        "reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(root_args->p{param_idx})[{slot}].tex"
                    ),
                ))
            }
            BindingLoc::DirectHeap { index_vid, .. } => {
                let ie = self.eval_val_as_u32(index_vid)?;
                Ok((
                    info,
                    format!(
                        "reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(_mt4_res_heap)[{ie}].tex"
                    ),
                ))
            }
            BindingLoc::StandaloneTexture { param_name } => Ok((info, param_name)),
            _ => Err(DxilError::EmitError(
                "texture resource must be bound in descriptor table".into(),
            )),
        }
    }

    fn emit_tex_id_expr(&self, handle_vid: usize) -> Result<String, DxilError> {
        let (info, binding) = self.resolve_handle(handle_vid)?;
        match binding {
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                Ok(format!(
                    "reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}].tex_id"
                ))
            }
            BindingLoc::DirectHeap { index_vid, .. } => {
                let ie = self.eval_val_as_u32(index_vid)?;
                Ok(format!("_mt4_res_heap[{ie}].tex_id"))
            }
            BindingLoc::StandaloneTexture { param_name } => {
                Ok(format!("(is_null_texture({param_name}) ? 0ul : 1ul)"))
            }
            _ => Err(DxilError::EmitError(
                "texture resource must be bound in descriptor table".into(),
            )),
        }
    }

    fn emit_tex_meta_expr(&self, handle_vid: usize) -> Result<String, DxilError> {
        let (info, binding) = self.resolve_handle(handle_vid)?;
        match binding {
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                Ok(format!(
                    "reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}].metadata"
                ))
            }
            BindingLoc::DirectHeap { index_vid, .. } => {
                let ie = self.eval_val_as_u32(index_vid)?;
                Ok(format!("_mt4_res_heap[{ie}].metadata"))
            }
            BindingLoc::StandaloneTexture { .. } => Ok("0ul".into()),
            _ => Err(DxilError::EmitError(
                "texture resource must be bound in descriptor table".into(),
            )),
        }
    }

    fn is_undef(&self, vid: usize) -> bool {
        matches!(self.const_val(vid), Some(ConstVal::Undef(_)))
    }

    fn emit_sampler_expr(&self, handle_vid: usize) -> Result<String, DxilError> {
        let (info, binding) = self.resolve_handle(handle_vid)?;
        match binding {
            BindingLoc::StaticSampler { metal_slot } => Ok(format!("mt4_static_s{metal_slot}")),
            BindingLoc::StandaloneSampler { param_name } => Ok(param_name),
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                Ok(format!(
                    "reinterpret_cast<const device Mt4SamplerEntry*>(root_args->p{param_idx})[{slot}].samp"
                ))
            }
            BindingLoc::DirectHeap { index_vid, .. } => {
                let ie = self.eval_val_as_u32(index_vid)?;
                Ok(format!(
                    "reinterpret_cast<const device Mt4SamplerEntry*>(_mt4_samp_heap)[{ie}].samp"
                ))
            }
            _ => Err(DxilError::EmitError("invalid sampler binding".into())),
        }
    }

    fn emit_cbuffer_load(
        &mut self,
        inst: &Inst,
        args: &[usize],
        is_legacy: bool,
    ) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let off_vid = *args.get(2).unwrap_or(&0);
        let (info, binding) = self.resolve_handle(handle_vid)?;

        let idx_expr = self.eval_val_as_u32(off_vid)?;
        let is_struct = matches!(self.prog.module.type_of(inst.ty), Some(LlvmType::Struct { .. }));

        self.line("{");
        self.indent += 1;
        if is_legacy {
            match binding {
                BindingLoc::InlineConstants {
                    param_idx,
                    num_32bit_values,
                } => {
                    self.line(&format!("uint _base = ({idx_expr}) * 4u;"));
                    self.line("uint4 _cb = uint4(0u);");
                    for lane in 0..4u32 {
                        let lc = lane_char(lane);
                        self.line(&format!(
                            "if (_base + {lane}u < {num_32bit_values}u) _cb.{lc} = root_args->p{param_idx}[_base + {lane}u];"
                        ));
                    }
                }
                BindingLoc::RootDescriptor { param_idx } => {
                    self.line(&format!(
                        "uint4 _cb = mt4_load_cb_u4(root_args->p{param_idx}, 0u, {idx_expr}, false);"
                    ));
                }
                BindingLoc::TableEntry {
                    param_idx,
                    offset_in_descriptors,
                    base_register,
                } => {
                    let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                    self.line(&format!(
                        "const device Mt4BufDescEntry& _de = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}];"
                    ));
                    self.line(&format!(
                        "uint4 _cb = mt4_load_cb_u4(_de.gpu_va, uint(_de.metadata & 0xFFFFFFFFul), {idx_expr}, true);"
                    ));
                }
                BindingLoc::DirectHeap { index_vid, .. } => {
                    let ie = self.eval_val_as_u32(index_vid)?;
                    self.line(&format!(
                        "const device Mt4BufDescEntry& _de = _mt4_res_heap[{ie}];"
                    ));
                    self.line(&format!(
                        "uint4 _cb = mt4_load_cb_u4(_de.gpu_va, uint(_de.metadata & 0xFFFFFFFFul), {idx_expr}, true);"
                    ));
                }
                BindingLoc::StandaloneBuffer {
                    param_name,
                    byte_len,
                    bounded,
                } => {
                    let b_str = if bounded { "true" } else { "false" };
                    self.line(&format!(
                        "uint4 _cb = mt4_load_cb_u4(reinterpret_cast<uint64_t>({param_name}), {byte_len}u, {idx_expr}, {b_str});"
                    ));
                }
                _ => {
                    return Err(DxilError::EmitError("invalid CBV binding".into()));
                }
            }
            if is_struct {
                self.emit_pack_struct_from_u4(vid, inst.ty, "_cb")?;
            } else {
                let conv = self.cast_u32_to_ty("_cb.x", inst.ty)?;
                self.line(&format!("v{vid} = {conv};"));
            }
        } else {
            let elem_bytes = match self.prog.module.type_of(inst.ty) {
                Some(LlvmType::Int(8)) => 1u32,
                Some(LlvmType::Int(16) | LlvmType::Half) => 2u32,
                Some(LlvmType::Int(64)) => 8u32,
                _ => 4u32,
            };
            match binding {
                BindingLoc::InlineConstants {
                    param_idx,
                    num_32bit_values,
                } => {
                    self.line(&format!("uint _boff = {idx_expr};"));
                    self.line("uint _dw = _boff >> 2u;");
                    self.line(&format!(
                        "uint _w0 = (_dw < {num_32bit_values}u) ? root_args->p{param_idx}[_dw] : 0u;"
                    ));
                    if elem_bytes == 8 {
                        self.line(&format!(
                            "uint _w1 = (_dw + 1u < {num_32bit_values}u) ? root_args->p{param_idx}[_dw + 1u] : 0u;"
                        ));
                        self.line(&format!(
                            "v{vid} = uint64_t(_w0) | (uint64_t(_w1) << 32ul);"
                        ));
                    } else if elem_bytes < 4 {
                        self.line("uint _shifted = _w0 >> ((_boff & 3u) * 8u);");
                        let conv = self.cast_u32_to_ty("_shifted", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    } else {
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    }
                }
                BindingLoc::RootDescriptor { param_idx } => {
                    self.line(&format!("uint64_t _va = root_args->p{param_idx};"));
                    self.line("uint _blen = 0u;");
                    self.line("bool _bounded = false;");
                    if elem_bytes == 8 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        self.line(&format!(
                            "uint _w1 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}) + 4ul, _bounded);"
                        ));
                        self.line(&format!(
                            "v{vid} = uint64_t(_w0) | (uint64_t(_w1) << 32ul);"
                        ));
                    } else if elem_bytes < 4 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_bytes(_va, _blen, uint64_t({idx_expr}), {elem_bytes}u, _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    } else {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    }
                }
                BindingLoc::TableEntry {
                    param_idx,
                    offset_in_descriptors,
                    base_register,
                } => {
                    let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                    self.line(&format!(
                        "const device Mt4BufDescEntry& _de = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}];"
                    ));
                    self.line("uint64_t _va = _de.gpu_va;");
                    self.line("uint _blen = uint(_de.metadata & 0xFFFFFFFFul);");
                    self.line("bool _bounded = true;");
                    if elem_bytes == 8 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        self.line(&format!(
                            "uint _w1 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}) + 4ul, _bounded);"
                        ));
                        self.line(&format!(
                            "v{vid} = uint64_t(_w0) | (uint64_t(_w1) << 32ul);"
                        ));
                    } else if elem_bytes < 4 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_bytes(_va, _blen, uint64_t({idx_expr}), {elem_bytes}u, _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    } else {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    }
                }
                BindingLoc::DirectHeap { index_vid, .. } => {
                    let ie = self.eval_val_as_u32(index_vid)?;
                    self.line(&format!(
                        "const device Mt4BufDescEntry& _de = _mt4_res_heap[{ie}];"
                    ));
                    self.line("uint64_t _va = _de.gpu_va;");
                    self.line("uint _blen = uint(_de.metadata & 0xFFFFFFFFul);");
                    self.line("bool _bounded = true;");
                    if elem_bytes == 8 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        self.line(&format!(
                            "uint _w1 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}) + 4ul, _bounded);"
                        ));
                        self.line(&format!(
                            "v{vid} = uint64_t(_w0) | (uint64_t(_w1) << 32ul);"
                        ));
                    } else if elem_bytes < 4 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_bytes(_va, _blen, uint64_t({idx_expr}), {elem_bytes}u, _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    } else {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    }
                }
                BindingLoc::StandaloneBuffer {
                    param_name,
                    byte_len,
                    bounded,
                } => {
                    self.line(&format!(
                        "uint64_t _va = reinterpret_cast<uint64_t>({param_name});"
                    ));
                    self.line(&format!("uint _blen = {byte_len}u;"));
                    self.line(&format!(
                        "bool _bounded = {};",
                        if bounded { "true" } else { "false" }
                    ));
                    if elem_bytes == 8 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        self.line(&format!(
                            "uint _w1 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}) + 4ul, _bounded);"
                        ));
                        self.line(&format!(
                            "v{vid} = uint64_t(_w0) | (uint64_t(_w1) << 32ul);"
                        ));
                    } else if elem_bytes < 4 {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_bytes(_va, _blen, uint64_t({idx_expr}), {elem_bytes}u, _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    } else {
                        self.line(&format!(
                            "uint _w0 = mt4_load_buf_u32(_va, _blen, uint64_t({idx_expr}), _bounded);"
                        ));
                        let conv = self.cast_u32_to_ty("_w0", inst.ty)?;
                        self.line(&format!("v{vid} = {conv};"));
                    }
                }
                _ => return Err(DxilError::EmitError("invalid CBV binding".into())),
            }
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn cast_u32_to_ty(&self, expr: &str, ty_id: usize) -> Result<String, DxilError> {
        Ok(match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Float) | Some(LlvmType::Double) => format!("as_type<float>({expr})"),
            Some(LlvmType::Half) => format!("as_type<half>(ushort(({expr}) & 0xFFFFu))"),
            Some(LlvmType::Int(1)) => format!("(({expr}) != 0u)"),
            Some(LlvmType::Int(8)) => format!("uchar(({expr}) & 0xFFu)"),
            Some(LlvmType::Int(16)) => format!("ushort(({expr}) & 0xFFFFu)"),
            Some(LlvmType::Int(64)) => format!("uint64_t({expr})"),
            _ => expr.to_string(),
        })
    }

    fn emit_pack_struct_from_u4(
        &mut self,
        vid: usize,
        struct_ty: usize,
        u4_name: &str,
    ) -> Result<(), DxilError> {
        let Some(LlvmType::Struct { fields, .. }) = self.prog.module.type_of(struct_ty) else {
            return Err(DxilError::EmitError("expected struct return type".into()));
        };
        let fields = fields.clone();
        // CBufRet.f16 / CBufRet.i16 packs 8x 16-bit elements across a 16-byte register (uint4).
        if fields.len() == 8
            && fields.iter().all(|&ft| {
                matches!(
                    self.prog.module.type_of(ft),
                    Some(LlvmType::Half | LlvmType::Int(16))
                )
            })
        {
            for (i, &ft) in fields.iter().enumerate() {
                let lc = lane_char((i / 2) as u32);
                let shift = (i % 2) * 16;
                let expr = if shift == 0 {
                    format!("{u4_name}.{lc}")
                } else {
                    format!("({u4_name}.{lc} >> 16u)")
                };
                let conv = self.cast_u32_to_ty(&expr, ft)?;
                self.line(&format!("v{vid}.f{i} = {conv};"));
            }
            return Ok(());
        }
        // CBufRet.i64 packs 2x 64-bit elements across a 16-byte register (uint4).
        if fields.len() == 2
            && fields
                .iter()
                .all(|&ft| matches!(self.prog.module.type_of(ft), Some(LlvmType::Int(64))))
        {
            self.line(&format!(
                "v{vid}.f0 = uint64_t({u4_name}.x) | (uint64_t({u4_name}.y) << 32ul);"
            ));
            self.line(&format!(
                "v{vid}.f1 = uint64_t({u4_name}.z) | (uint64_t({u4_name}.w) << 32ul);"
            ));
            return Ok(());
        }
        for (i, &ft) in fields.iter().enumerate() {
            if i < 4 {
                let lc = lane_char(i as u32);
                let conv = self.cast_u32_to_ty(&format!("{u4_name}.{lc}"), ft)?;
                self.line(&format!("v{vid}.f{i} = {conv};"));
            } else {
                // Status field (index 4 in ResRet) = 0
                let z = self.zero_val_for_ty(ft)?;
                self.line(&format!("v{vid}.f{i} = {z};"));
            }
        }
        Ok(())
    }

    fn emit_buffer_load(
        &mut self,
        inst: &Inst,
        args: &[usize],
        is_raw_op: bool,
    ) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = args
            .get(3)
            .map(|&a| self.eval_val_as_u32(a))
            .transpose()?
            .unwrap_or_else(|| "0u".into());
        let mask = if is_raw_op {
            args.get(4).and_then(|&a| self.const_u64(a)).unwrap_or(0xF) as u32
        } else {
            0xF
        };
        let alignment = if is_raw_op {
            args.get(5).and_then(|&a| self.const_u64(a)).unwrap_or(4) as u32
        } else {
            4
        };
        let elem_bytes = match self.prog.module.type_of(inst.ty) {
            Some(LlvmType::Struct { fields, .. }) => match fields.first().and_then(|&ft| self.prog.module.type_of(ft)) {
                Some(LlvmType::Int(8)) => 1u32,
                Some(LlvmType::Int(16) | LlvmType::Half) => 2u32,
                Some(LlvmType::Int(64)) => 8u32,
                _ => 4u32,
            },
            _ => 4u32,
        };

        let info = self.handles.get(&handle_vid).cloned().ok_or_else(|| {
            DxilError::EmitError(format!("untracked handle v{handle_vid} in bufferLoad"))
        })?;

        self.line("{");
        self.indent += 1;
        if info.shape == DxilResourceShape::TypedBuffer {
            let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
            self.line(&format!("uint4 _val = mt4_pack_texel(({tex_e}).read({c0}));"));
            self.emit_pack_struct_from_u4(vid, inst.ty, "_val")?;
        } else {
            let info = self.emit_buf_va_and_len(handle_vid)?;
            let byte_off = if info.shape == DxilResourceShape::StructuredBuffer && info.struct_stride > 0 {
                format!("(uint64_t({c0}) * {}ul + uint64_t({c1}))", info.struct_stride)
            } else {
                format!("uint64_t({c0})")
            };
            self.line(&format!("uint64_t _off = {byte_off};"));
            if elem_bytes == 8 {
                let fields_len = match self.prog.module.type_of(inst.ty) {
                    Some(LlvmType::Struct { fields, .. }) => fields.len(),
                    _ => 0,
                };
                for lane in 0..4u32 {
                    if (lane as usize) >= fields_len {
                        break;
                    }
                    if (mask & (1 << lane)) != 0 {
                        let d_lo = lane * 8;
                        let d_hi = d_lo + 4;
                        self.line(&format!(
                            "uint _lo{lane} = mt4_load_buf_u32(_va, _blen, _off + {d_lo}ul, _bounded);"
                        ));
                        self.line(&format!(
                            "uint _hi{lane} = mt4_load_buf_u32(_va, _blen, _off + {d_hi}ul, _bounded);"
                        ));
                        self.line(&format!(
                            "v{vid}.f{lane} = uint64_t(_lo{lane}) | (uint64_t(_hi{lane}) << 32ul);"
                        ));
                    } else {
                        self.line(&format!("v{vid}.f{lane} = 0ul;"));
                    }
                }
                if fields_len > 4 {
                    self.line(&format!("v{vid}.f4 = 0u;"));
                }
            } else {
                self.line("uint4 _val = uint4(0u);");
                let use_bytes = elem_bytes < 4 || alignment < 4;
                for lane in 0..4u32 {
                    if (mask & (1 << lane)) != 0 {
                        let lc = lane_char(lane);
                        let delta = lane * elem_bytes;
                        if use_bytes {
                            self.line(&format!(
                                "_val.{lc} = mt4_load_buf_bytes(_va, _blen, _off + {delta}ul, {elem_bytes}u, _bounded);"
                            ));
                        } else {
                            self.line(&format!(
                                "_val.{lc} = mt4_load_buf_u32(_va, _blen, _off + {delta}ul, _bounded);"
                            ));
                        }
                    }
                }
                self.emit_pack_struct_from_u4(vid, inst.ty, "_val")?;
            }
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_buffer_store(&mut self, args: &[usize], is_raw_op: bool) -> Result<(), DxilError> {
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = args
            .get(3)
            .map(|&a| self.eval_val_as_u32(a))
            .transpose()?
            .unwrap_or_else(|| "0u".into());
        let val0_vid = *args.get(4).unwrap_or(&0);
        let elem_bytes = match self.prog.module.type_of(self.val_ty(val0_vid)) {
            Some(LlvmType::Int(8)) => 1u32,
            Some(LlvmType::Int(16) | LlvmType::Half) => 2u32,
            Some(LlvmType::Int(64)) => 8u32,
            _ => 4u32,
        };
        let mask = args.get(8).and_then(|&a| self.const_u64(a)).unwrap_or(0xF) as u32;
        let alignment = if is_raw_op {
            args.get(9).and_then(|&a| self.const_u64(a)).unwrap_or(4) as u32
        } else {
            4
        };

        let info = self.handles.get(&handle_vid).cloned().ok_or_else(|| {
            DxilError::EmitError(format!("untracked handle v{handle_vid} in bufferStore"))
        })?;

        self.line("{");
        self.indent += 1;
        if info.shape == DxilResourceShape::TypedBuffer {
            let vals = [
                self.eval_val_as_u32(val0_vid)?,
                self.eval_val_as_u32(*args.get(5).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(6).unwrap_or(&0))?,
                self.eval_val_as_u32(*args.get(7).unwrap_or(&0))?,
            ];
            let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
            let vec_expr = if info.comp_type.is_uint() {
                format!("uint4({}, {}, {}, {})", vals[0], vals[1], vals[2], vals[3])
            } else if info.comp_type.is_sint() {
                format!(
                    "as_type<int4>(uint4({}, {}, {}, {}))",
                    vals[0], vals[1], vals[2], vals[3]
                )
            } else {
                format!(
                    "as_type<float4>(uint4({}, {}, {}, {}))",
                    vals[0], vals[1], vals[2], vals[3]
                )
            };
            self.line(&format!("({tex_e}).write({vec_expr}, {c0});"));
        } else {
            let info = self.emit_buf_va_and_len(handle_vid)?;
            let byte_off = if info.shape == DxilResourceShape::StructuredBuffer && info.struct_stride > 0 {
                format!("(uint64_t({c0}) * {}ul + uint64_t({c1}))", info.struct_stride)
            } else {
                format!("uint64_t({c0})")
            };
            self.line(&format!("uint64_t _off = {byte_off};"));
            if elem_bytes == 8 {
                for lane in 0..4u32 {
                    if (mask & (1 << lane)) != 0 {
                        let v64 = self.eval_val(*args.get(4 + lane as usize).unwrap_or(&0))?;
                        let d_lo = lane * 8;
                        let d_hi = d_lo + 4;
                        self.line(&format!("uint64_t _v64_{lane} = uint64_t({v64});"));
                        self.line(&format!(
                            "mt4_store_buf_u32(_va, _blen, _off + {d_lo}ul, uint(_v64_{lane} & 0xFFFFFFFFul), _bounded);"
                        ));
                        self.line(&format!(
                            "mt4_store_buf_u32(_va, _blen, _off + {d_hi}ul, uint(_v64_{lane} >> 32ul), _bounded);"
                        ));
                    }
                }
            } else {
                let vals = [
                    self.eval_val_as_u32(val0_vid)?,
                    self.eval_val_as_u32(*args.get(5).unwrap_or(&0))?,
                    self.eval_val_as_u32(*args.get(6).unwrap_or(&0))?,
                    self.eval_val_as_u32(*args.get(7).unwrap_or(&0))?,
                ];
                let use_bytes = elem_bytes < 4 || alignment < 4;
                for lane in 0..4u32 {
                    if (mask & (1 << lane)) != 0 {
                        let delta = lane * elem_bytes;
                        if use_bytes {
                            self.line(&format!(
                                "mt4_store_buf_bytes(_va, _blen, _off + {delta}ul, {elem_bytes}u, {}, _bounded);",
                                vals[lane as usize]
                            ));
                        } else {
                            self.line(&format!(
                                "mt4_store_buf_u32(_va, _blen, _off + {delta}ul, {}, _bounded);",
                                vals[lane as usize]
                            ));
                        }
                    }
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_buffer_update_counter(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id;
        let handle_vid = *args.get(1).unwrap_or(&0);
        let inc_raw = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(1) as i8;
        let (info, binding) = self.resolve_handle(handle_vid)?;
        if !matches!(
            info.shape,
            DxilResourceShape::RawBuffer | DxilResourceShape::StructuredBuffer
        ) {
            return Err(DxilError::UnsupportedOp(format!(
                "bufferUpdateCounter on {:?}",
                info.shape
            )));
        }
        self.line("{");
        self.indent += 1;
        self.line("uint _cnt = 0u;");
        if let BindingLoc::DirectHeap { index_vid, .. } = binding {
            let ie = self.eval_val_as_u32(index_vid)?;
            self.line(&format!("uint64_t _cva = _mt4_res_heap[{ie}].tex_id;"));
            self.line("if (_cva != 0ul) {");
            self.indent += 1;
            if inc_raw >= 0 {
                self.line("_cnt = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(_cva), 1u, memory_order_relaxed);");
            } else {
                self.line("_cnt = atomic_fetch_sub_explicit(reinterpret_cast<device atomic_uint*>(_cva), 1u, memory_order_relaxed) - 1u;");
            }
            self.indent -= 1;
            self.line("}");
        } else if let BindingLoc::TableEntry {
            param_idx,
            offset_in_descriptors,
            base_register,
        } = binding
        {
            let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
            self.line(&format!(
                "uint64_t _cva = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}].tex_id;"
            ));
            self.line("if (_cva != 0ul) {");
            self.indent += 1;
            if inc_raw >= 0 {
                self.line("_cnt = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(_cva), 1u, memory_order_relaxed);");
            } else {
                self.line("_cnt = atomic_fetch_sub_explicit(reinterpret_cast<device atomic_uint*>(_cva), 1u, memory_order_relaxed) - 1u;");
            }
            self.indent -= 1;
            self.line("}");
        }
        if let Some(v) = vid {
            let conv = self.cast_u32_to_ty("_cnt", inst.ty)?;
            self.line(&format!("v{v} = {conv};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_texture_load(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let mip = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
        let c0 = self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?;
        let c1 = self.eval_val_as_u32(*args.get(4).unwrap_or(&0))?;
        let c2 = self.eval_val_as_u32(*args.get(5).unwrap_or(&0))?;
        let (info, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
        let is_uav = info.class == DxilResourceClass::Uav;

        let read_call = match info.shape {
            DxilResourceShape::Texture1D => format!("({tex_e}).read({c0})"),
            DxilResourceShape::Texture1DArray => format!("({tex_e}).read({c0}, {c1})"),
            DxilResourceShape::Texture2D => {
                if is_uav {
                    format!("({tex_e}).read(uint2({c0}, {c1}))")
                } else {
                    format!("({tex_e}).read(uint2({c0}, {c1}), {mip})")
                }
            }
            DxilResourceShape::Texture2DArray => {
                if is_uav {
                    format!("({tex_e}).read(uint2({c0}, {c1}), {c2})")
                } else {
                    format!("({tex_e}).read(uint2({c0}, {c1}), {c2}, {mip})")
                }
            }
            DxilResourceShape::Texture2DMS => format!("({tex_e}).read(uint2({c0}, {c1}), {mip})"),
            DxilResourceShape::Texture2DMSArray => {
                format!("({tex_e}).read(uint2({c0}, {c1}), {c2}, {mip})")
            }
            DxilResourceShape::Texture3D => {
                if is_uav {
                    format!("({tex_e}).read(uint3({c0}, {c1}, {c2}))")
                } else {
                    format!("({tex_e}).read(uint3({c0}, {c1}, {c2}), {mip})")
                }
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "textureLoad on {other:?}"
                )));
            }
        };

        self.line("{");
        self.indent += 1;
        self.line(&format!("uint4 _val = mt4_pack_texel({read_call});"));
        self.emit_pack_struct_from_u4(vid, inst.ty, "_val")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_texture_store(&mut self, args: &[usize]) -> Result<(), DxilError> {
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?;
        let c2 = self.eval_val_as_u32(*args.get(4).unwrap_or(&0))?;
        let vals = [
            self.eval_val_as_u32(*args.get(5).unwrap_or(&0))?,
            self.eval_val_as_u32(*args.get(6).unwrap_or(&0))?,
            self.eval_val_as_u32(*args.get(7).unwrap_or(&0))?,
            self.eval_val_as_u32(*args.get(8).unwrap_or(&0))?,
        ];
        let (info, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
        let vec_expr = if info.comp_type.is_uint() {
            format!("uint4({}, {}, {}, {})", vals[0], vals[1], vals[2], vals[3])
        } else if info.comp_type.is_sint() {
            format!(
                "as_type<int4>(uint4({}, {}, {}, {}))",
                vals[0], vals[1], vals[2], vals[3]
            )
        } else {
            format!(
                "as_type<float4>(uint4({}, {}, {}, {}))",
                vals[0], vals[1], vals[2], vals[3]
            )
        };
        let call = match info.shape {
            DxilResourceShape::Texture1D => format!("({tex_e}).write({vec_expr}, {c0});"),
            DxilResourceShape::Texture1DArray => {
                format!("({tex_e}).write({vec_expr}, {c0}, {c1});")
            }
            DxilResourceShape::Texture2D => {
                format!("({tex_e}).write({vec_expr}, uint2({c0}, {c1}));")
            }
            DxilResourceShape::Texture2DArray => {
                format!("({tex_e}).write({vec_expr}, uint2({c0}, {c1}), {c2});")
            }
            DxilResourceShape::Texture3D => {
                format!("({tex_e}).write({vec_expr}, uint3({c0}, {c1}, {c2}));")
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "textureStore on {other:?}"
                )));
            }
        };
        self.line(&call);
        Ok(())
    }

    fn emit_sample(&mut self, inst: &Inst, op: u32, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let samp_vid = *args.get(2).unwrap_or(&0);
        let is_cmp = op == 64 || op == 65;
        let (info, tex_e) = self.emit_tex_expr(handle_vid, is_cmp, true)?;
        let samp_e = self.emit_sampler_expr(samp_vid)?;

        let f0 = self.arg_f32(args, 3)?;
        let f1 = self.arg_f32(args, 4)?;
        let f2 = self.arg_f32(args, 5)?;
        let f3 = self.arg_f32(args, 6)?;

        let coord = match info.shape {
            DxilResourceShape::Texture1D => f0,
            DxilResourceShape::Texture1DArray => format!("{f0}, uint(max(0.0f, rint({f1})))"),
            DxilResourceShape::Texture2D => format!("float2({f0}, {f1})"),
            DxilResourceShape::Texture2DArray => {
                format!("float2({f0}, {f1}), uint(max(0.0f, rint({f2})))")
            }
            DxilResourceShape::Texture3D | DxilResourceShape::TextureCube => {
                format!("float3({f0}, {f1}, {f2})")
            }
            DxilResourceShape::TextureCubeArray => {
                format!("float3({f0}, {f1}, {f2}), uint(max(0.0f, rint({f3})))")
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!("sample on {other:?}")));
            }
        };

        let sample_call = match op {
            60 => format!("mt4_pack_texel(({tex_e}).sample({samp_e}, {coord}))"),
            61 => {
                let bias = self.eval_val_as_f32(*args.get(10).unwrap_or(&0))?;
                format!("mt4_pack_texel(({tex_e}).sample({samp_e}, {coord}, bias({bias})))")
            }
            62 => {
                let lod = self.eval_val_as_f32(*args.get(10).unwrap_or(&0))?;
                format!("mt4_pack_texel(({tex_e}).sample({samp_e}, {coord}, level({lod})))")
            }
            63 => {
                let dx0 = self.arg_f32(args, 10)?;
                let dx1 = self.arg_f32(args, 11)?;
                let dx2 = self.arg_f32(args, 12)?;
                let dy0 = self.arg_f32(args, 13)?;
                let dy1 = self.arg_f32(args, 14)?;
                let dy2 = self.arg_f32(args, 15)?;
                let grad = match info.shape {
                    DxilResourceShape::Texture2D | DxilResourceShape::Texture2DArray => {
                        format!("gradient2d(float2({dx0}, {dx1}), float2({dy0}, {dy1}))")
                    }
                    DxilResourceShape::Texture3D => {
                        format!("gradient3d(float3({dx0}, {dx1}, {dx2}), float3({dy0}, {dy1}, {dy2}))")
                    }
                    DxilResourceShape::TextureCube | DxilResourceShape::TextureCubeArray => {
                        format!("gradientcube(float3({dx0}, {dx1}, {dx2}), float3({dy0}, {dy1}, {dy2}))")
                    }
                    other => {
                        return Err(DxilError::UnsupportedOp(format!(
                            "sampleGrad on {other:?}"
                        )));
                    }
                };
                format!("mt4_pack_texel(({tex_e}).sample({samp_e}, {coord}, {grad}))")
            }
            64 => {
                let cmp_v = self.eval_val_as_f32(*args.get(10).unwrap_or(&0))?;
                format!("as_type<uint4>(float4(({tex_e}).sample_compare({samp_e}, {coord}, {cmp_v})))")
            }
            65 => {
                let cmp_v = self.eval_val_as_f32(*args.get(10).unwrap_or(&0))?;
                format!("as_type<uint4>(float4(({tex_e}).sample_compare({samp_e}, {coord}, {cmp_v}, level(0.0f))))")
            }
            _ => unreachable!(),
        };

        self.line("{");
        self.indent += 1;
        self.line(&format!("uint4 _val = {sample_call};"));
        self.emit_pack_struct_from_u4(vid, inst.ty, "_val")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_gather(&mut self, inst: &Inst, op: u32, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let samp_vid = *args.get(2).unwrap_or(&0);
        let is_cmp = op == 74;
        let (info, tex_e) = self.emit_tex_expr(handle_vid, is_cmp, true)?;
        let samp_e = self.emit_sampler_expr(samp_vid)?;
        let f0 = self.arg_f32(args, 3)?;
        let f1 = self.arg_f32(args, 4)?;
        let f2 = self.arg_f32(args, 5)?;
        let f3 = self.arg_f32(args, 6)?;
        let has_dyn_off = args.get(7).is_some_and(|&a| !self.is_undef(a))
            || args.get(8).is_some_and(|&a| !self.is_undef(a));
        let uv_expr = if has_dyn_off
            && matches!(
                info.shape,
                DxilResourceShape::Texture2D | DxilResourceShape::Texture2DArray
            )
        {
            let ox = args
                .get(7)
                .filter(|&&a| !self.is_undef(a))
                .map(|&a| self.eval_val_as_i32(a))
                .transpose()?
                .unwrap_or_else(|| "0".into());
            let oy = args
                .get(8)
                .filter(|&&a| !self.is_undef(a))
                .map(|&a| self.eval_val_as_i32(a))
                .transpose()?
                .unwrap_or_else(|| "0".into());
            format!(
                "(float2({f0}, {f1}) + float2(float({ox}) / float(max(({tex_e}).get_width(), 1u)), float({oy}) / float(max(({tex_e}).get_height(), 1u))))"
            )
        } else {
            format!("float2({f0}, {f1})")
        };
        let (coord, has_offset_arg) = match info.shape {
            DxilResourceShape::Texture2D => (uv_expr, true),
            DxilResourceShape::Texture2DArray => (
                format!("{uv_expr}, uint(max(0.0f, rint({f2})))"),
                true,
            ),
            DxilResourceShape::TextureCube => (format!("float3({f0}, {f1}, {f2})"), false),
            DxilResourceShape::TextureCubeArray => (
                format!("float3({f0}, {f1}, {f2}), uint(max(0.0f, rint({f3})))"),
                false,
            ),
            other => return Err(DxilError::UnsupportedOp(format!("gather on {other:?}"))),
        };
        let call = if is_cmp {
            let cmp_v = self.eval_val_as_f32(*args.get(10).unwrap_or(&0))?;
            format!("as_type<uint4>(({tex_e}).gather_compare({samp_e}, {coord}, {cmp_v}))")
        } else {
            let chan = args.get(9).and_then(|&a| self.const_u64(a)).unwrap_or(0);
            let comp_enum = match chan {
                0 => "component::x",
                1 => "component::y",
                2 => "component::z",
                _ => "component::w",
            };
            if has_offset_arg {
                format!("mt4_pack_texel(({tex_e}).gather({samp_e}, {coord}, int2(0), {comp_enum}))")
            } else {
                format!("mt4_pack_texel(({tex_e}).gather({samp_e}, {coord}, {comp_enum}))")
            }
        };
        self.line("{");
        self.indent += 1;
        self.line(&format!("uint4 _val = {call};"));
        self.emit_pack_struct_from_u4(vid, inst.ty, "_val")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_get_dimensions(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let mip = args
            .get(2)
            .map(|&a| self.eval_val_as_u32(a))
            .transpose()?
            .unwrap_or_else(|| "0u".into());
        let info = self.handles.get(&handle_vid).cloned().ok_or_else(|| {
            DxilError::EmitError(format!("untracked handle v{handle_vid} in getDimensions"))
        })?;
        self.line("{");
        self.indent += 1;
        match info.shape {
            DxilResourceShape::RawBuffer | DxilResourceShape::StructuredBuffer => {
                let info = self.emit_buf_va_and_len(handle_vid)?;
                let count = if info.shape == DxilResourceShape::StructuredBuffer && info.struct_stride > 0 {
                    format!("(_blen / {}u)", info.struct_stride)
                } else {
                    "_blen".to_string()
                };
                self.line(&format!("uint4 _dim = uint4({count}, 0u, 0u, 0u);"));
            }
            DxilResourceShape::TypedBuffer => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                let raw_meta = self.emit_tex_meta_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _pad = uint(({raw_meta} >> 32) & 0xFFFFul);"));
                self.line(&format!("    uint _w = ({tex_e}).get_width();"));
                self.line("    _dim = uint4((_w > _pad) ? (_w - _pad) : 0u, 0u, 0u, 0u);");
                self.line("}");
            }
            DxilResourceShape::Texture1D => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width(), 0u, 0u, _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            DxilResourceShape::Texture1DArray => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width(), ({tex_e}).get_array_size(), 0u, _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            DxilResourceShape::Texture2D => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width({mip}), ({tex_e}).get_height({mip}), 0u, _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            DxilResourceShape::Texture2DArray => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width({mip}), ({tex_e}).get_height({mip}), ({tex_e}).get_array_size(), _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            DxilResourceShape::Texture2DMS => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line(&format!(
                    "uint4 _dim = ({raw_id} != 0ul) ? uint4(({tex_e}).get_width(), ({tex_e}).get_height(), 0u, ({tex_e}).get_num_samples()) : uint4(0u);"
                ));
            }
            DxilResourceShape::Texture2DMSArray => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line(&format!(
                    "uint4 _dim = ({raw_id} != 0ul) ? uint4(({tex_e}).get_width(), ({tex_e}).get_height(), ({tex_e}).get_array_size(), ({tex_e}).get_num_samples()) : uint4(0u);"
                ));
            }
            DxilResourceShape::Texture3D => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width({mip}), ({tex_e}).get_height({mip}), ({tex_e}).get_depth({mip}), _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            DxilResourceShape::TextureCube => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width({mip}), ({tex_e}).get_height({mip}), 0u, _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            DxilResourceShape::TextureCubeArray => {
                let (_, tex_e) = self.emit_tex_expr(handle_vid, false, false)?;
                let raw_id = self.emit_tex_id_expr(handle_vid)?;
                self.line("uint4 _dim = uint4(0u);");
                self.line(&format!("if ({raw_id} != 0ul) {{"));
                self.line(&format!("    uint _nm = ({tex_e}).get_num_mip_levels();"));
                self.line(&format!(
                    "    _dim = (({mip}) < _nm) ? uint4(({tex_e}).get_width({mip}), ({tex_e}).get_height({mip}), ({tex_e}).get_array_size(), _nm) : uint4(0u, 0u, 0u, _nm);"
                ));
                self.line("}");
            }
            _ => {
                self.line("uint4 _dim = uint4(0u);");
            }
        }
        self.emit_pack_struct_from_u4(vid, inst.ty, "_dim")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_atomic_binop(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id;
        let handle_vid = *args.get(1).unwrap_or(&0);
        let atomic_op = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let c0 = self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?;
        let c1 = self.eval_val_as_u32(*args.get(4).unwrap_or(&0))?;
        let c2 = self.eval_val_as_u32(*args.get(5).unwrap_or(&0))?;
        let val = self.eval_val_as_u32(*args.get(6).unwrap_or(&0))?;

        let (info, binding) = self.resolve_handle(handle_vid)?;
        self.line("{");
        self.indent += 1;
        self.line("uint _old = 0u;");
        if matches!(
            info.shape,
            DxilResourceShape::Texture1D
                | DxilResourceShape::Texture1DArray
                | DxilResourceShape::Texture2D
                | DxilResourceShape::Texture2DArray
                | DxilResourceShape::Texture3D
        ) {
            let is_signed = atomic_op == 4 || atomic_op == 5;
            let comp = if is_signed {
                DxilCompType::I32
            } else {
                DxilCompType::U32
            };
            let tex_ty = msl_texture_type(info.shape, comp, true, false, false)?;
            match binding {
                BindingLoc::TableEntry {
                    param_idx,
                    offset_in_descriptors,
                    base_register,
                } => {
                    let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                    self.line(&format!(
                        "auto _tex = reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(root_args->p{param_idx})[{slot}].tex;"
                    ));
                }
                BindingLoc::DirectHeap { index_vid, .. } => {
                    let ie = self.eval_val_as_u32(index_vid)?;
                    self.line(&format!(
                        "auto _tex = reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(_mt4_res_heap)[{ie}].tex;"
                    ));
                }
                BindingLoc::StandaloneTexture { param_name } => {
                    self.line(&format!("auto _tex = {param_name};"));
                }
                _ => {
                    return Err(DxilError::EmitError(
                        "texture UAV atomic requires descriptor table".into(),
                    ));
                }
            }
            let (coord_arg, bounds_cond) = match info.shape {
                DxilResourceShape::Texture1D => (
                    c0.clone(),
                    format!("(({c0}) < _tex.get_width())"),
                ),
                DxilResourceShape::Texture1DArray => (
                    format!("{c0}, {c1}"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_array_size())"),
                ),
                DxilResourceShape::Texture2D => (
                    format!("uint2({c0}, {c1})"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_height())"),
                ),
                DxilResourceShape::Texture2DArray => (
                    format!("uint2({c0}, {c1}), {c2}"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_height() && ({c2}) < _tex.get_array_size())"),
                ),
                DxilResourceShape::Texture3D => (
                    format!("uint3({c0}, {c1}, {c2})"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_height() && ({c2}) < _tex.get_depth())"),
                ),
                _ => unreachable!(),
            };
            let fn_name = match atomic_op {
                0 => "atomic_fetch_add",
                1 => "atomic_fetch_and",
                2 => "atomic_fetch_or",
                3 => "atomic_fetch_xor",
                4 | 6 => "atomic_fetch_min",
                5 | 7 => "atomic_fetch_max",
                8 => "atomic_exchange",
                other => return Err(DxilError::UnsupportedOp(format!("dx.op.atomicBinOp {other}"))),
            };
            self.line(&format!("if ({bounds_cond}) {{"));
            self.indent += 1;
            if is_signed {
                self.line(&format!(
                    "_old = as_type<uint>(_tex.{fn_name}({coord_arg}, int4(as_type<int>({val}), 0, 0, 0)).x);"
                ));
            } else {
                self.line(&format!(
                    "_old = _tex.{fn_name}({coord_arg}, uint4({val}, 0u, 0u, 0u)).x;"
                ));
            }
            self.indent -= 1;
            self.line("}");
        } else {
            let info = self.emit_buf_va_and_len(handle_vid)?;
            let byte_off = match info.shape {
                DxilResourceShape::StructuredBuffer if info.struct_stride > 0 => {
                    format!("(uint64_t({c0}) * {}ul + uint64_t({c1}))", info.struct_stride)
                }
                DxilResourceShape::TypedBuffer => format!("(uint64_t({c0}) * 4ul)"),
                _ => format!("uint64_t({c0})"),
            };
            self.line(&format!("uint64_t _off = {byte_off};"));
            self.line("if (_va != 0ul && (!_bounded || _off + 4ul <= uint64_t(_blen))) {");
            self.indent += 1;
            let call = match atomic_op {
                0 => format!("atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                1 => format!("atomic_fetch_and_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                2 => format!("atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                3 => format!("atomic_fetch_xor_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                4 => format!("as_type<uint>(atomic_fetch_min_explicit(reinterpret_cast<device atomic_int*>(_va + _off), as_type<int>({val}), memory_order_relaxed))"),
                5 => format!("as_type<uint>(atomic_fetch_max_explicit(reinterpret_cast<device atomic_int*>(_va + _off), as_type<int>({val}), memory_order_relaxed))"),
                6 => format!("atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                7 => format!("atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                8 => format!("atomic_exchange_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), {val}, memory_order_relaxed)"),
                other => return Err(DxilError::UnsupportedOp(format!("dx.op.atomicBinOp {other}"))),
            };
            self.line(&format!("_old = {call};"));
            self.indent -= 1;
            self.line("}");
        }
        if let Some(v) = vid {
            let conv = self.cast_u32_to_ty("_old", inst.ty)?;
            self.line(&format!("v{v} = {conv};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_atomic_cmpxchg(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id;
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_val_as_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = self.eval_val_as_u32(*args.get(3).unwrap_or(&0))?;
        let c2 = self.eval_val_as_u32(*args.get(4).unwrap_or(&0))?;
        let cmp = self.eval_val_as_u32(*args.get(5).unwrap_or(&0))?;
        let new_val = self.eval_val_as_u32(*args.get(6).unwrap_or(&0))?;

        let (info, binding) = self.resolve_handle(handle_vid)?;
        self.line("{");
        self.indent += 1;
        self.line("uint _old = 0u;");
        if matches!(
            info.shape,
            DxilResourceShape::Texture1D
                | DxilResourceShape::Texture1DArray
                | DxilResourceShape::Texture2D
                | DxilResourceShape::Texture2DArray
                | DxilResourceShape::Texture3D
        ) {
            let tex_ty = msl_texture_type(info.shape, DxilCompType::U32, true, false, false)?;
            match binding {
                BindingLoc::TableEntry {
                    param_idx,
                    offset_in_descriptors,
                    base_register,
                } => {
                    let slot = self.slot_expr_for_handle(&info, offset_in_descriptors, base_register)?;
                    self.line(&format!(
                        "auto _tex = reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(root_args->p{param_idx})[{slot}].tex;"
                    ));
                }
                BindingLoc::DirectHeap { index_vid, .. } => {
                    let ie = self.eval_val_as_u32(index_vid)?;
                    self.line(&format!(
                        "auto _tex = reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(_mt4_res_heap)[{ie}].tex;"
                    ));
                }
                BindingLoc::StandaloneTexture { param_name } => {
                    self.line(&format!("auto _tex = {param_name};"));
                }
                _ => {
                    return Err(DxilError::EmitError(
                        "texture UAV atomic requires descriptor table".into(),
                    ));
                }
            }
            let (coord_arg, bounds_cond) = match info.shape {
                DxilResourceShape::Texture1D => (
                    c0.clone(),
                    format!("(({c0}) < _tex.get_width())"),
                ),
                DxilResourceShape::Texture1DArray => (
                    format!("{c0}, {c1}"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_array_size())"),
                ),
                DxilResourceShape::Texture2D => (
                    format!("uint2({c0}, {c1})"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_height())"),
                ),
                DxilResourceShape::Texture2DArray => (
                    format!("uint2({c0}, {c1}), {c2}"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_height() && ({c2}) < _tex.get_array_size())"),
                ),
                DxilResourceShape::Texture3D => (
                    format!("uint3({c0}, {c1}, {c2})"),
                    format!("(({c0}) < _tex.get_width() && ({c1}) < _tex.get_height() && ({c2}) < _tex.get_depth())"),
                ),
                _ => unreachable!(),
            };
            self.line(&format!("if ({bounds_cond}) {{"));
            self.indent += 1;
            self.line(&format!(
                "uint4 _exp4 = uint4({cmp}, 0u, 0u, 0u); _tex.atomic_compare_exchange_weak({coord_arg}, &_exp4, uint4({new_val}, 0u, 0u, 0u)); _old = _exp4.x;"
            ));
            self.indent -= 1;
            self.line("}");
        } else {
            let info = self.emit_buf_va_and_len(handle_vid)?;
            let byte_off = match info.shape {
                DxilResourceShape::StructuredBuffer if info.struct_stride > 0 => {
                    format!("(uint64_t({c0}) * {}ul + uint64_t({c1}))", info.struct_stride)
                }
                DxilResourceShape::TypedBuffer => format!("(uint64_t({c0}) * 4ul)"),
                _ => format!("uint64_t({c0})"),
            };
            self.line(&format!("uint64_t _off = {byte_off};"));
            self.line("if (_va != 0ul && (!_bounded || _off + 4ul <= uint64_t(_blen))) {");
            self.indent += 1;
            self.line(&format!(
                "uint _exp = {cmp}; while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(_va + _off), &_exp, {new_val}, memory_order_relaxed, memory_order_relaxed) && _exp == ({cmp})) {{}} _old = _exp;"
            ));
            self.indent -= 1;
            self.line("}");
        }
        if let Some(v) = vid {
            let conv = self.cast_u32_to_ty("_old", inst.ty)?;
            self.line(&format!("v{v} = {conv};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }
}

fn handle_from_resource(res: &DxilResource, index_vid: Option<usize>) -> HandleInfo {
    HandleInfo {
        class: res.class,
        space: res.space,
        lower_bound: res.lower_bound,
        index_vid,
        from_heap: None,
        shape: res.shape,
        comp_type: res.comp_type,
        struct_stride: res.struct_stride,
        cb_size_bytes: res.cb_size_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, FunctionBody, FunctionDecl, LlvmModule};

    #[test]
    fn view_id_and_wave_active_ballot_struct_return_compile_metal31() {
        // Types: 0=void, 1=i32, 2=i1, 3=%dx.types.fouruint {i32,i32,i32,i32}, 4=fn()
        let types = vec![
            LlvmType::Void,
            LlvmType::Int(32),
            LlvmType::Int(1),
            LlvmType::Struct {
                name: Some("dx.types.fouruint".into()),
                fields: vec![1, 1, 1, 1],
            },
            LlvmType::Function {
                ret: 0,
                params: vec![],
                is_vararg: false,
            },
        ];

        // Constants: 10 = i32 138 (viewID), 11 = i32 116 (waveActiveBallot), 12 = i1 true
        let mut global_consts = HashMap::new();
        global_consts.insert(10, ConstVal::Int(1, 138));
        global_consts.insert(11, ConstVal::Int(1, 116));
        global_consts.insert(12, ConstVal::Int(2, 1));

        let functions = vec![
            FunctionDecl {
                value_id: 1,
                name: "main".into(),
                fn_ty: 4,
                is_proto: false,
            },
            FunctionDecl {
                value_id: 2,
                name: "dx.op.viewID.i32".into(),
                fn_ty: 4,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 3,
                name: "dx.op.waveActiveBallot".into(),
                fn_ty: 4,
                is_proto: true,
            },
        ];

        let mut value_types = HashMap::new();
        value_types.insert(10, 1);
        value_types.insert(11, 1);
        value_types.insert(12, 2);
        value_types.insert(20, 1);
        value_types.insert(21, 3);
        value_types.insert(22, 1);
        value_types.insert(23, 1);

        let body = FunctionBody {
            decl_idx: 0,
            param_value_ids: vec![],
            local_consts: HashMap::new(),
            value_types: value_types.clone(),
            blocks: vec![BasicBlock {
                instructions: vec![
                    Inst {
                        value_id: Some(20),
                        ty: 1,
                        kind: InstKind::Call {
                            callee: 2,
                            args: vec![10],
                        },
                    },
                    Inst {
                        value_id: Some(21),
                        ty: 3,
                        kind: InstKind::Call {
                            callee: 3,
                            args: vec![11, 12],
                        },
                    },
                    Inst {
                        value_id: Some(22),
                        ty: 1,
                        kind: InstKind::ExtractVal {
                            agg: 21,
                            indices: vec![0],
                        },
                    },
                    Inst {
                        value_id: Some(23),
                        ty: 1,
                        kind: InstKind::BinOp {
                            op: 0,
                            lhs: 20,
                            rhs: 22,
                            fast_math_flags: 0,
                        },
                    },
                    Inst {
                        value_id: None,
                        ty: 0,
                        kind: InstKind::Ret { val: None },
                    },
                ],
            }],
        };

        let module = LlvmModule {
            types,
            globals: vec![],
            functions,
            global_consts,
            value_types,
            value_names: HashMap::new(),
            metadata: vec![],
            named_metadata: HashMap::new(),
            bodies: vec![body],
            num_module_values: 30,
        };

        let prog = DxilProgram {
            module: &module,
            stage: ShaderStage::Compute,
            shader_model: (6, 1),
            entry_name: "main".into(),
            entry_body_idx: 0,
            threads_per_threadgroup: [32, 1, 1],
            inputs: vec![],
            outputs: vec![],
            srvs: vec![],
            uavs: vec![],
            cbvs: vec![],
            samplers: vec![],
        };

        let tr = emit_msl(&prog, &RootBindingPlan::default(), None, None)
            .expect("emit_msl viewID + waveActiveBallot");
        assert!(tr.msl_source.contains("v20 = 0u;"), "missing viewID lowering:\n{}", tr.msl_source);
        assert!(
            tr.msl_source.contains("v21.f0 = uint(_bm & 0xFFFFFFFFul);"),
            "missing struct waveActiveBallot lowering:\n{}",
            tr.msl_source
        );
        assert!(
            tr.msl_source.contains("v21.f1 = uint(_bm >> 32ul);"),
            "missing struct waveActiveBallot upper half:\n{}",
            tr.msl_source
        );
        #[cfg(target_os = "macos")]
        {
            let dir = std::env::temp_dir().join("mt4_dxil_wave_test");
            let _ = std::fs::create_dir_all(&dir);
            let src = dir.join("viewid_ballot.metal");
            let air = dir.join("viewid_ballot.air");
            std::fs::write(&src, &tr.msl_source).expect("write temp metal");
            let out = std::process::Command::new("xcrun")
                .args([
                    "-sdk",
                    "macosx",
                    "metal",
                    "-std=metal3.1",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-function",
                    "-Wno-unused-but-set-variable",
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
                "xcrun metal failed:\nstdout: {}\nstderr: {}\n--- MSL ---\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
                tr.msl_source
            );
        }
    }

    #[test]
    fn unpack4x8_pack4x8_ptr_cast_and_const_gep_compile_metal31() {
        use crate::ir::GlobalVar;

        // Types: 0=void, 1=i32, 2=i8, 3=v4i32, 4=fn(), 5=[2 x i32], 6=[2 x i32]*, 7=i8*, 8=i32*
        //        9=struct containing pointer (must be skipped by emit_needed_structs)
        let types = vec![
            LlvmType::Void,
            LlvmType::Int(32),
            LlvmType::Int(8),
            LlvmType::Vector { len: 4, elem: 1 },
            LlvmType::Function {
                ret: 0,
                params: vec![],
                is_vararg: false,
            },
            LlvmType::Array { len: 2, elem: 1 },
            LlvmType::Pointer {
                pointee: 5,
                addr_space: 0,
            },
            LlvmType::Pointer {
                pointee: 2,
                addr_space: 0,
            },
            LlvmType::Pointer {
                pointee: 1,
                addr_space: 0,
            },
            LlvmType::Struct {
                name: Some("class.RWBuffer".into()),
                fields: vec![7],
            },
        ];

        let mut global_consts = HashMap::new();
        global_consts.insert(10, ConstVal::Int(1, 219)); // Unpack4x8
        global_consts.insert(11, ConstVal::Int(1, 220)); // Pack4x8
        global_consts.insert(12, ConstVal::Int(2, 0)); // Signed / Trunc
        global_consts.insert(13, ConstVal::Int(2, 1)); // Unsigned / UClamp
        global_consts.insert(14, ConstVal::Int(2, 2)); // SClamp
        global_consts.insert(15, ConstVal::Int(1, 0x0102_03FE));
        global_consts.insert(16, ConstVal::Int(1, 0));
        global_consts.insert(17, ConstVal::Int(1, 1));
        global_consts.insert(18, ConstVal::Data(5, vec![11, 22]));
        // Global array @g19 = constant [2 x i32] [11, 22]
        // ConstVal::Gep into @g19[1]
        global_consts.insert(20, ConstVal::Gep(19, vec![16, 17]));

        let globals = vec![
            GlobalVar {
                value_id: 19,
                name: "tbl".into(),
                ty: 6,
                pointee_ty: 5,
                addr_space: 0,
                is_const: true,
                init_val: Some(18),
            },
            GlobalVar {
                value_id: 21,
                name: "res_meta".into(),
                ty: 9,
                pointee_ty: 9,
                addr_space: 0,
                is_const: false,
                init_val: None,
            },
        ];

        let functions = vec![
            FunctionDecl {
                value_id: 1,
                name: "main".into(),
                fn_ty: 4,
                is_proto: false,
            },
            FunctionDecl {
                value_id: 2,
                name: "dx.op.unpack4x8.i32".into(),
                fn_ty: 4,
                is_proto: true,
            },
            FunctionDecl {
                value_id: 3,
                name: "dx.op.pack4x8.i32".into(),
                fn_ty: 4,
                is_proto: true,
            },
        ];

        let mut value_types = HashMap::new();
        for &(id, ty) in &[
            (10, 1),
            (11, 1),
            (12, 2),
            (13, 2),
            (14, 2),
            (15, 1),
            (16, 1),
            (17, 1),
            (18, 5),
            (19, 6),
            (20, 8),
            (21, 9),
            (30, 8),
            (31, 7),
            (32, 3),
            (33, 1),
            (34, 1),
            (35, 1),
            (36, 1),
            (37, 1),
        ] {
            value_types.insert(id, ty);
        }

        let body = FunctionBody {
            decl_idx: 0,
            param_value_ids: vec![],
            local_consts: HashMap::new(),
            value_types: value_types.clone(),
            blocks: vec![BasicBlock {
                instructions: vec![
                    Inst {
                        value_id: Some(30),
                        ty: 8,
                        kind: InstKind::Alloca {
                            elem_ty: 1,
                            count_val: 17,
                        },
                    },
                    // Pointer bitcast (i32* -> i8*) must not emit `unsupported MSL value type Pointer`.
                    Inst {
                        value_id: Some(31),
                        ty: 7,
                        kind: InstKind::Cast {
                            op: 11,
                            src: 30,
                            dst_ty: 7,
                        },
                    },
                    Inst {
                        value_id: None,
                        ty: 0,
                        kind: InstKind::Store { ptr: 30, val: 15 },
                    },
                    // Load from ConstVal::Gep into constant global array.
                    Inst {
                        value_id: Some(33),
                        ty: 1,
                        kind: InstKind::Load { ptr: 20 },
                    },
                    Inst {
                        value_id: Some(32),
                        ty: 3,
                        kind: InstKind::Call {
                            callee: 2,
                            args: vec![10, 12, 15],
                        },
                    },
                    Inst {
                        value_id: Some(34),
                        ty: 1,
                        kind: InstKind::ExtractElem { vec: 32, idx: 16 },
                    },
                    Inst {
                        value_id: Some(35),
                        ty: 1,
                        kind: InstKind::Call {
                            callee: 3,
                            args: vec![11, 13, 34, 33, 15, 16],
                        },
                    },
                    Inst {
                        value_id: Some(36),
                        ty: 1,
                        kind: InstKind::Call {
                            callee: 3,
                            args: vec![11, 14, 34, 33, 15, 16],
                        },
                    },
                    Inst {
                        value_id: Some(37),
                        ty: 1,
                        kind: InstKind::BinOp {
                            op: 0,
                            lhs: 35,
                            rhs: 36,
                            fast_math_flags: 0,
                        },
                    },
                    Inst {
                        value_id: None,
                        ty: 0,
                        kind: InstKind::Ret { val: None },
                    },
                ],
            }],
        };

        let module = LlvmModule {
            types,
            globals,
            functions,
            global_consts,
            value_types,
            value_names: HashMap::new(),
            metadata: vec![],
            named_metadata: HashMap::new(),
            bodies: vec![body],
            num_module_values: 40,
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
            srvs: vec![],
            uavs: vec![],
            cbvs: vec![],
            samplers: vec![],
        };

        let tr = emit_msl(&prog, &RootBindingPlan::default(), None, None)
            .expect("emit_msl unpack4x8/pack4x8 + const gep + ptr cast");
        assert!(tr.msl_source.contains("_g19[0x00000001u]"), "missing const gep load:\n{}", tr.msl_source);
        assert!(tr.msl_source.contains("clamp("), "missing clamp for pack4x8:\n{}", tr.msl_source);
        assert!(!tr.msl_source.contains("Mt4Struct_9"), "must skip pointer-containing struct:\n{}", tr.msl_source);

        #[cfg(target_os = "macos")]
        {
            let dir = std::env::temp_dir().join("mt4_dxil_pack_test");
            let _ = std::fs::create_dir_all(&dir);
            let src = dir.join("pack_unpack.metal");
            let air = dir.join("pack_unpack.air");
            std::fs::write(&src, &tr.msl_source).expect("write temp metal");
            let out = std::process::Command::new("xcrun")
                .args([
                    "-sdk",
                    "macosx",
                    "metal",
                    "-std=metal3.1",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-function",
                    "-Wno-unused-but-set-variable",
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
                "xcrun metal failed:\nstdout: {}\nstderr: {}\n--- MSL ---\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
                tr.msl_source
            );
        }
    }
}
