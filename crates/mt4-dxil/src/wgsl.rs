//! Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, pure-Rust translator from DirectX
//! Intermediate Language (DXIL, LLVM 3.7 bitcode, Shader Model 6.0 through 6.6) to
//! WebGPU Shading Language (WGSL).

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::dxil::{
    DxilCompType, DxilContainer, DxilInterpMode, DxilProgram, DxilResource, DxilResourceClass,
    DxilResourceShape, DxilSemanticKind, DxilSigElement,
};
use crate::ir::{ConstVal, Inst, InstKind, LlvmModule, LlvmType};
use crate::{DescType, DxilError, ShaderStage, WgslBinding, WgslBindingKind};

const MAX_CONST_ARRAY_LEN: u64 = 65_536;
const MAX_CONST_EVAL_DEPTH: usize = 64;

/// Output of [`translate_dxil_to_wgsl`] and [`emit_wgsl`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgslDxilTranslation {
    pub wgsl_source: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub threads_per_threadgroup: [u32; 3],
    pub bindings: Vec<WgslBinding>,
}

/// Translates a DXBC-wrapped or raw LLVM 3.7 DXIL blob directly to WGSL source.
pub fn translate_dxil_to_wgsl(bytes: &[u8]) -> Result<WgslDxilTranslation, DxilError> {
    let container = DxilContainer::parse(bytes)?;
    let module = LlvmModule::parse(container.bitcode())?;
    let program = DxilProgram::from_module(&container, &module)?;
    emit_wgsl(&program)
}

#[derive(Copy, Clone, Debug, Ord, PartialOrd, Eq, PartialEq)]
struct RegKey(u32, u32);

#[derive(Clone, Debug)]
struct ResEntry {
    binding: u32,
    name: String,
    wgsl_kind: WgslBindingKind,
    shape: DxilResourceShape,
    comp_type: DxilCompType,
    is_atomic_buf: bool,
    cb_vec4s: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HandleInfo {
    class: DxilResourceClass,
    space: u32,
    reg: u32,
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
                GepStep::Index(i) => {
                    let _ = write!(s, "[{i}]");
                }
                GepStep::Field(f) => {
                    let _ = write!(s, ".f{f}");
                }
            }
        }
        s
    }
}

fn lane_char(i: u32) -> char {
    match i & 3 {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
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

fn struct_contains_pointer(module: &LlvmModule, ty_id: usize, depth: usize) -> bool {
    if depth > 16 {
        return true;
    }
    match module.type_of(ty_id) {
        Some(LlvmType::Pointer { .. }) => true,
        Some(LlvmType::Struct { fields, .. }) => fields
            .iter()
            .any(|&f| struct_contains_pointer(module, f, depth + 1)),
        Some(LlvmType::Array { elem, .. }) | Some(LlvmType::Vector { elem, .. }) => {
            struct_contains_pointer(module, *elem, depth + 1)
        }
        _ => false,
    }
}

fn wgsl_tex_elem_ty(comp: DxilCompType) -> &'static str {
    if comp.is_uint() {
        "u32"
    } else if comp.is_sint() {
        "i32"
    } else {
        "f32"
    }
}

fn wgsl_storage_tex_fmt(comp: DxilCompType) -> &'static str {
    if comp.is_uint() {
        "rgba32uint"
    } else if comp.is_sint() {
        "rgba32sint"
    } else {
        "rgba32float"
    }
}

fn wgsl_texture_type(
    shape: DxilResourceShape,
    comp: DxilCompType,
    is_depth: bool,
) -> Result<String, DxilError> {
    if is_depth {
        return Ok(match shape {
            DxilResourceShape::Texture2D => "texture_depth_2d".into(),
            DxilResourceShape::Texture2DArray => "texture_depth_2d_array".into(),
            DxilResourceShape::TextureCube => "texture_depth_cube".into(),
            DxilResourceShape::TextureCubeArray => "texture_depth_cube_array".into(),
            DxilResourceShape::Texture2DMS => "texture_depth_multisampled_2d".into(),
            other => {
                return Err(DxilError::EmitError(format!(
                    "unsupported WGSL depth texture shape {other:?}"
                )));
            }
        });
    }
    let e = wgsl_tex_elem_ty(comp);
    Ok(match shape {
        DxilResourceShape::Texture1D => format!("texture_1d<{e}>"),
        DxilResourceShape::Texture2D => format!("texture_2d<{e}>"),
        DxilResourceShape::Texture2DArray => format!("texture_2d_array<{e}>"),
        DxilResourceShape::Texture3D => format!("texture_3d<{e}>"),
        DxilResourceShape::TextureCube => format!("texture_cube<{e}>"),
        DxilResourceShape::TextureCubeArray => format!("texture_cube_array<{e}>"),
        DxilResourceShape::Texture2DMS => format!("texture_multisampled_2d<{e}>"),
        other => {
            return Err(DxilError::EmitError(format!(
                "unsupported WGSL texture shape {other:?}"
            )));
        }
    })
}

fn wgsl_storage_tex_type(
    shape: DxilResourceShape,
    comp: DxilCompType,
    read_write: bool,
) -> Result<String, DxilError> {
    let f = wgsl_storage_tex_fmt(comp);
    let access = if read_write { "read_write" } else { "write" };
    Ok(match shape {
        DxilResourceShape::Texture1D => format!("texture_storage_1d<{f}, {access}>"),
        DxilResourceShape::Texture2D => format!("texture_storage_2d<{f}, {access}>"),
        DxilResourceShape::Texture2DArray => format!("texture_storage_2d_array<{f}, {access}>"),
        DxilResourceShape::Texture3D => format!("texture_storage_3d<{f}, {access}>"),
        other => {
            return Err(DxilError::EmitError(format!(
                "unsupported WGSL storage texture shape {other:?}"
            )));
        }
    })
}

fn wgsl_scalar_for_comp(comp: DxilCompType) -> &'static str {
    if comp.is_uint() {
        "u32"
    } else if comp.is_sint() {
        "i32"
    } else {
        "f32"
    }
}

fn desc_type_for_class(class: DxilResourceClass) -> DescType {
    match class {
        DxilResourceClass::Cbv => DescType::Cbv,
        DxilResourceClass::Srv => DescType::Srv,
        DxilResourceClass::Uav => DescType::Uav,
        DxilResourceClass::Sampler => DescType::Sampler,
    }
}

fn is_buffer_shape(shape: DxilResourceShape) -> bool {
    matches!(
        shape,
        DxilResourceShape::RawBuffer
            | DxilResourceShape::StructuredBuffer
            | DxilResourceShape::TypedBuffer
    )
}

fn handle_from_resource(r: &DxilResource) -> HandleInfo {
    HandleInfo {
        class: r.class,
        space: r.space,
        reg: r.lower_bound,
        shape: r.shape,
        comp_type: r.comp_type,
        struct_stride: r.struct_stride,
        cb_size_bytes: r.cb_size_bytes,
    }
}

/// Emits WGSL source from an already-decoded [`DxilProgram`].
pub fn emit_wgsl(prog: &DxilProgram<'_>) -> Result<WgslDxilTranslation, DxilError> {
    match prog.stage {
        ShaderStage::Compute | ShaderStage::Vertex | ShaderStage::Pixel => {}
        other => return Err(DxilError::UnsupportedStage(other)),
    }

    for r in prog
        .cbvs
        .iter()
        .chain(prog.srvs.iter())
        .chain(prog.uavs.iter())
        .chain(prog.samplers.iter())
    {
        if r.range_size != 1 {
            return Err(DxilError::EmitError(format!(
                "WGSL backend does not support arrayed/unbounded resource '{}' (range_size={})",
                r.name, r.range_size
            )));
        }
        if r.has_counter {
            return Err(DxilError::EmitError(format!(
                "WGSL backend does not support UAV counter on '{}'",
                r.name
            )));
        }
    }

    let body = prog.entry_body();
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
    let const_val = |vid: usize| -> Option<&ConstVal> {
        body.local_consts
            .get(&vid)
            .or_else(|| prog.module.global_consts.get(&vid))
    };
    let extract_res_bind = |vid: usize| -> (u32, u32, u32, u32) {
        if let Some(ConstVal::Aggregate(_, elems)) = const_val(vid) {
            let g = |i: usize| {
                elems
                    .get(i)
                    .and_then(|&e| const_u64(e))
                    .unwrap_or(0) as u32
            };
            return (g(0), g(1), g(2), g(3));
        }
        (0, 0, 0, 0)
    };
    let extract_res_props = |vid: usize| -> (u32, u32) {
        if let Some(ConstVal::Aggregate(_, elems)) = const_val(vid) {
            let g = |i: usize| {
                elems
                    .get(i)
                    .and_then(|&e| const_u64(e))
                    .unwrap_or(0) as u32
            };
            return (g(0), g(1));
        }
        (0, 0)
    };

    // Pre-scan handles, atomics, depth compare textures/samplers, and system inputs.
    let mut prescan_handles: HashMap<usize, HandleInfo> = HashMap::new();
    let mut atomic_uavs: BTreeSet<RegKey> = BTreeSet::new();
    let mut rw_uav_textures: BTreeSet<RegKey> = BTreeSet::new();
    let mut depth_srvs: BTreeSet<RegKey> = BTreeSet::new();
    let mut non_depth_srvs: BTreeSet<RegKey> = BTreeSet::new();
    let mut cmp_samplers: BTreeSet<RegKey> = BTreeSet::new();
    let mut non_cmp_samplers: BTreeSet<RegKey> = BTreeSet::new();
    let mut atomic_globals: HashSet<usize> = HashSet::new();
    let mut uses_tid = false;
    let mut uses_tgid = false;
    let mut uses_gtid = false;
    let mut uses_gidx = false;
    let mut uses_sample_id = false;
    let mut uses_cov = false;
    let mut uses_subgroups = false;
    let mut uses_subgroup_id = false;
    let mut uses_subgroup_size = false;

    let mut ptr_to_global: HashMap<usize, usize> = HashMap::new();
    for g in &prog.module.globals {
        if g.addr_space == 3 {
            ptr_to_global.insert(g.value_id, g.value_id);
        }
    }

    for bb in &body.blocks {
        for inst in &bb.instructions {
            match &inst.kind {
                InstKind::Gep { ptr, .. } => {
                    if let (Some(vid), Some(&gid)) = (inst.value_id, ptr_to_global.get(ptr)) {
                        ptr_to_global.insert(vid, gid);
                    }
                }
                InstKind::Cast { src, dst_ty, .. }
                    if matches!(
                        prog.module.type_of(*dst_ty),
                        Some(LlvmType::Pointer { .. })
                    ) =>
                {
                    if let (Some(vid), Some(&gid)) = (inst.value_id, ptr_to_global.get(src)) {
                        ptr_to_global.insert(vid, gid);
                    }
                }
                InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                    if let Some(&gid) = ptr_to_global.get(ptr) {
                        atomic_globals.insert(gid);
                    }
                }
                InstKind::Call { callee, args } => {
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
                    let Some(op) = args.first().and_then(|&a| const_u64(a)).map(|v| v as u32)
                    else {
                        continue;
                    };
                    match op {
                        57 => {
                            let class_u =
                                args.get(1).and_then(|&a| const_u64(a)).unwrap_or(99) as u32;
                            let range_id =
                                args.get(2).and_then(|&a| const_u64(a)).unwrap_or(0) as u32;
                            let Some(class) = DxilResourceClass::from_u32(class_u) else {
                                continue;
                            };
                            let Some(res) = prog.find_resource(class, range_id) else {
                                continue;
                            };
                            if let Some(&idx_vid) = args.get(3) {
                                match const_u64(idx_vid) {
                                    Some(c) if (c as u32) == res.lower_bound => {}
                                    None => {
                                        return Err(DxilError::EmitError(format!(
                                            "dynamic resource indexing on '{}' is not supported in WGSL backend",
                                            res.name
                                        )));
                                    }
                                    _ => {}
                                }
                            }
                            if let Some(v) = inst.value_id {
                                prescan_handles.insert(v, handle_from_resource(res));
                            }
                        }
                        217 => {
                            let bind_vid = args.get(1).copied().unwrap_or(0);
                            let (lower, _upper, space, class_u) = extract_res_bind(bind_vid);
                            let class =
                                DxilResourceClass::from_u32(class_u).unwrap_or(DxilResourceClass::Uav);
                            let info = if let Some(res) =
                                prog.find_resource_by_binding(class, space, lower)
                            {
                                handle_from_resource(res)
                            } else {
                                HandleInfo {
                                    class,
                                    space,
                                    reg: lower,
                                    shape: DxilResourceShape::RawBuffer,
                                    comp_type: DxilCompType::U32,
                                    struct_stride: 0,
                                    cb_size_bytes: 0,
                                }
                            };
                            if let Some(v) = inst.value_id {
                                prescan_handles.insert(v, info);
                            }
                        }
                        216 => {
                            let src_h = args.get(1).copied().unwrap_or(0);
                            let props_vid = args.get(2).copied().unwrap_or(0);
                            if let Some(mut info) = prescan_handles.get(&src_h).cloned() {
                                let (w0, w1) = extract_res_props(props_vid);
                                let shape_u = w0 & 0xFF;
                                if shape_u != 0 {
                                    info.shape = DxilResourceShape::from_u32(shape_u);
                                }
                                if (w0 & (1 << 12)) != 0 && info.class == DxilResourceClass::Srv {
                                    info.class = DxilResourceClass::Uav;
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
                                if let Some(v) = inst.value_id {
                                    prescan_handles.insert(v, info);
                                }
                            }
                        }
                        70 => {
                            return Err(DxilError::EmitError(
                                "WGSL backend does not support dx.op.bufferUpdateCounter".into(),
                            ));
                        }
                        78 | 79 => {
                            if let Some(&hvid) = args.get(1) {
                                if let Some(info) = prescan_handles.get(&hvid) {
                                    if info.class == DxilResourceClass::Uav {
                                        atomic_uavs.insert(RegKey(info.space, info.reg));
                                    }
                                }
                            }
                        }
                        60..=67 | 72..=74 => {
                            let is_cmp = matches!(op, 64 | 65 | 74);
                            if let Some(&hvid) = args.get(1) {
                                if let Some(info) = prescan_handles.get(&hvid) {
                                    if info.class == DxilResourceClass::Srv && !is_buffer_shape(info.shape) {
                                        let key = RegKey(info.space, info.reg);
                                        if is_cmp {
                                            depth_srvs.insert(key);
                                        } else {
                                            non_depth_srvs.insert(key);
                                        }
                                    }
                                    if op == 66 && info.class == DxilResourceClass::Uav && !is_buffer_shape(info.shape) {
                                        rw_uav_textures.insert(RegKey(info.space, info.reg));
                                    }
                                }
                            }
                            if matches!(op, 60..=65 | 73 | 74) {
                                if let Some(&svid) = args.get(2) {
                                    if let Some(info) = prescan_handles.get(&svid) {
                                        if info.class == DxilResourceClass::Sampler {
                                            let key = RegKey(info.space, info.reg);
                                            if is_cmp {
                                                cmp_samplers.insert(key);
                                            } else {
                                                non_cmp_samplers.insert(key);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        90 => uses_sample_id = true,
                        91 => uses_cov = true,
                        93 => uses_tid = true,
                        94 => uses_tgid = true,
                        95 => uses_gtid = true,
                        96 => uses_gidx = true,
                        110 | 111 => {
                            uses_subgroups = true;
                            uses_subgroup_id = true;
                        }
                        112 => {
                            uses_subgroups = true;
                            uses_subgroup_size = true;
                        }
                        113..=123 | 135 | 136 => {
                            uses_subgroups = true;
                        }
                        218 => {
                            return Err(DxilError::UnsupportedOp(
                                "SM6.6 direct heap indexing (createHandleFromHeap) requires mt4-bindless MSL mode".into(),
                            ));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(k) = depth_srvs.intersection(&non_depth_srvs).next() {
        return Err(DxilError::EmitError(format!(
            "SRV t{} (space {}) used for both depth-compare and non-compare ops in WGSL backend",
            k.1, k.0
        )));
    }
    if let Some(k) = cmp_samplers.intersection(&non_cmp_samplers).next() {
        return Err(DxilError::EmitError(format!(
            "Sampler s{} (space {}) used for both compare and non-compare ops in WGSL backend",
            k.1, k.0
        )));
    }

    // Assign @group(0) @binding(N) slots in deterministic sorted order.
    let mut bindings = Vec::new();
    let mut res_map: BTreeMap<(DescType, u32, u32), ResEntry> = BTreeMap::new();
    let mut next_binding = 0u32;

    let mut cbvs = prog.cbvs.clone();
    cbvs.sort_by_key(|r| (r.space, r.lower_bound));
    for r in cbvs {
        let key = (DescType::Cbv, r.space, r.lower_bound);
        if res_map.contains_key(&key) {
            continue;
        }
        let b = next_binding;
        next_binding += 1;
        let name = if r.space == 0 {
            format!("cb{}", r.lower_bound)
        } else {
            format!("cb{}_sp{}", r.lower_bound, r.space)
        };
        let cb_vec4s = (r.cb_size_bytes.max(16) as usize).div_ceil(16).clamp(1, 4096) as u32;
        bindings.push(WgslBinding {
            kind: DescType::Cbv,
            shader_register: r.lower_bound,
            register_space: r.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind: WgslBindingKind::UniformBuffer,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            key,
            ResEntry {
                binding: b,
                name,
                wgsl_kind: WgslBindingKind::UniformBuffer,
                shape: r.shape,
                comp_type: r.comp_type,
                is_atomic_buf: false,
                cb_vec4s,
            },
        );
    }

    let mut srvs = prog.srvs.clone();
    srvs.sort_by_key(|r| (r.space, r.lower_bound));
    for r in srvs {
        let key = (DescType::Srv, r.space, r.lower_bound);
        if res_map.contains_key(&key) {
            continue;
        }
        let b = next_binding;
        next_binding += 1;
        let name = if r.space == 0 {
            format!("t{}", r.lower_bound)
        } else {
            format!("t{}_sp{}", r.lower_bound, r.space)
        };
        let wgsl_kind = if is_buffer_shape(r.shape) {
            WgslBindingKind::StorageBufferReadOnly
        } else if depth_srvs.contains(&RegKey(r.space, r.lower_bound)) {
            WgslBindingKind::DepthTexture
        } else {
            WgslBindingKind::Texture
        };
        bindings.push(WgslBinding {
            kind: DescType::Srv,
            shader_register: r.lower_bound,
            register_space: r.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            key,
            ResEntry {
                binding: b,
                name,
                wgsl_kind,
                shape: r.shape,
                comp_type: r.comp_type,
                is_atomic_buf: false,
                cb_vec4s: 0,
            },
        );
    }

    let mut uavs = prog.uavs.clone();
    uavs.sort_by_key(|r| (r.space, r.lower_bound));
    for r in uavs {
        let key = (DescType::Uav, r.space, r.lower_bound);
        if res_map.contains_key(&key) {
            continue;
        }
        let b = next_binding;
        next_binding += 1;
        let name = if r.space == 0 {
            format!("u{}", r.lower_bound)
        } else {
            format!("u{}_sp{}", r.lower_bound, r.space)
        };
        let is_buf = is_buffer_shape(r.shape);
        let is_atomic_buf = is_buf && atomic_uavs.contains(&RegKey(r.space, r.lower_bound));
        let wgsl_kind = if is_buf {
            WgslBindingKind::StorageBufferReadWrite
        } else if rw_uav_textures.contains(&RegKey(r.space, r.lower_bound)) {
            WgslBindingKind::StorageTextureReadWrite
        } else {
            WgslBindingKind::StorageTextureWrite
        };
        bindings.push(WgslBinding {
            kind: DescType::Uav,
            shader_register: r.lower_bound,
            register_space: r.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            key,
            ResEntry {
                binding: b,
                name,
                wgsl_kind,
                shape: r.shape,
                comp_type: r.comp_type,
                is_atomic_buf,
                cb_vec4s: 0,
            },
        );
    }

    let mut samplers = prog.samplers.clone();
    samplers.sort_by_key(|r| (r.space, r.lower_bound));
    for r in samplers {
        let key = (DescType::Sampler, r.space, r.lower_bound);
        if res_map.contains_key(&key) {
            continue;
        }
        let b = next_binding;
        next_binding += 1;
        let name = if r.space == 0 {
            format!("s{}", r.lower_bound)
        } else {
            format!("s{}_sp{}", r.lower_bound, r.space)
        };
        let wgsl_kind = if r.is_comparison_sampler
            || cmp_samplers.contains(&RegKey(r.space, r.lower_bound))
        {
            WgslBindingKind::ComparisonSampler
        } else {
            WgslBindingKind::Sampler
        };
        bindings.push(WgslBinding {
            kind: DescType::Sampler,
            shader_register: r.lower_bound,
            register_space: r.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            key,
            ResEntry {
                binding: b,
                name,
                wgsl_kind,
                shape: r.shape,
                comp_type: r.comp_type,
                is_atomic_buf: false,
                cb_vec4s: 0,
            },
        );
    }

    let entry_point = match prog.stage {
        ShaderStage::Compute => "main_cs",
        ShaderStage::Vertex => "main_vs",
        ShaderStage::Pixel => "main_ps",
        _ => unreachable!(),
    };

    let mut em = WgslEmitter {
        prog,
        res_map,
        atomic_globals,
        handles: HashMap::new(),
        ptrs: HashMap::new(),
        emitted_structs: HashSet::new(),
        out: String::with_capacity(4096),
        indent: 0,
        tmp_counter: 0,
        entry_point,
        multi_block: body.blocks.len() > 1,
        uses_tid,
        uses_tgid,
        uses_gtid,
        uses_gidx,
        uses_sample_id,
        uses_cov,
        uses_subgroups,
        uses_subgroup_id,
        uses_subgroup_size,
    };

    em.emit_module()?;

    Ok(WgslDxilTranslation {
        wgsl_source: em.out,
        entry_point: entry_point.to_string(),
        stage: prog.stage,
        threads_per_threadgroup: if prog.stage == ShaderStage::Compute {
            [
                prog.threads_per_threadgroup[0].max(1),
                prog.threads_per_threadgroup[1].max(1),
                prog.threads_per_threadgroup[2].max(1),
            ]
        } else {
            prog.threads_per_threadgroup
        },
        bindings,
    })
}

struct WgslEmitter<'a> {
    prog: &'a DxilProgram<'a>,
    res_map: BTreeMap<(DescType, u32, u32), ResEntry>,
    atomic_globals: HashSet<usize>,
    handles: HashMap<usize, HandleInfo>,
    ptrs: HashMap<usize, PtrInfo>,
    emitted_structs: HashSet<usize>,
    out: String,
    indent: usize,
    tmp_counter: usize,
    entry_point: &'static str,
    multi_block: bool,
    uses_tid: bool,
    uses_tgid: bool,
    uses_gtid: bool,
    uses_gidx: bool,
    uses_sample_id: bool,
    uses_cov: bool,
    uses_subgroups: bool,
    uses_subgroup_id: bool,
    uses_subgroup_size: bool,
}

impl<'a> WgslEmitter<'a> {
    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn next_tmp(&mut self, prefix: &str) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("_{prefix}_{id}")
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
        let body = self.prog.entry_body();
        body.value_types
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

    fn is_float_ty(&self, ty_id: usize) -> bool {
        matches!(
            self.prog.module.type_of(ty_id),
            Some(LlvmType::Half | LlvmType::Float | LlvmType::Double)
        )
    }

    fn wgsl_type(&self, ty_id: usize) -> Result<String, DxilError> {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Int(1)) => Ok("bool".into()),
            Some(LlvmType::Int(8 | 16 | 32)) => Ok("u32".into()),
            Some(LlvmType::Int(64)) => Err(DxilError::UnsupportedOp(
                "64-bit integer scalar type not supported in baseline WGSL".into(),
            )),
            Some(LlvmType::Half | LlvmType::Float) => Ok("f32".into()),
            Some(LlvmType::Double) => Err(DxilError::UnsupportedOp(
                "64-bit double scalar type not supported in baseline WGSL".into(),
            )),
            Some(LlvmType::Vector { len, elem }) => {
                let e = self.wgsl_type(*elem)?;
                match *len {
                    2..=4 => Ok(format!("vec{len}<{e}>")),
                    _ => Err(DxilError::UnsupportedOp(format!(
                        "vector length {len} not supported in WGSL"
                    ))),
                }
            }
            Some(LlvmType::Array { len, elem }) => {
                let e = self.wgsl_type(*elem)?;
                Ok(format!("array<{e}, {len}>"))
            }
            Some(LlvmType::Struct { .. }) => Ok(format!("Mt4Struct_{ty_id}")),
            other => Err(DxilError::EmitError(format!(
                "unsupported WGSL type {other:?}"
            ))),
        }
    }

    fn zero_val(&self, ty_id: usize) -> Result<String, DxilError> {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Int(1)) => Ok("false".into()),
            Some(LlvmType::Int(8 | 16 | 32)) => Ok("0u".into()),
            Some(LlvmType::Half | LlvmType::Float) => Ok("0.0".into()),
            Some(LlvmType::Vector { .. }) | Some(LlvmType::Array { .. }) => {
                let t = self.wgsl_type(ty_id)?;
                Ok(format!("{t}()"))
            }
            Some(LlvmType::Struct { .. }) => Ok(format!("Mt4Struct_{ty_id}()")),
            _ => Err(DxilError::UnsupportedOp(format!(
                "unsupported WGSL zero value for type {ty_id}"
            ))),
        }
    }

    fn format_raw_const(&self, ty_id: usize, bits: u64) -> Result<String, DxilError> {
        match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Float) => {
                let f = f32::from_bits(bits as u32);
                if f.is_finite() {
                    let s = format!("{f:?}");
                    if s.contains('.') || s.contains('e') || s.contains('E') {
                        Ok(s)
                    } else {
                        Ok(format!("{s}.0"))
                    }
                } else {
                    Ok(format!("bitcast<f32>(0x{:08x}u)", bits as u32))
                }
            }
            Some(LlvmType::Half) => Ok(format!("mt4_f16tof32(0x{:04x}u)", bits as u16)),
            Some(LlvmType::Int(1)) => Ok(if bits != 0 { "true".into() } else { "false".into() }),
            Some(LlvmType::Int(8)) => Ok(format!("0x{:02x}u", bits as u8)),
            Some(LlvmType::Int(16)) => Ok(format!("0x{:04x}u", bits as u16)),
            Some(LlvmType::Int(32)) => Ok(format!("0x{:08x}u", bits as u32)),
            Some(LlvmType::Int(64)) => Err(DxilError::UnsupportedOp(
                "64-bit integer constant not supported in baseline WGSL".into(),
            )),
            Some(LlvmType::Double) => Err(DxilError::UnsupportedOp(
                "64-bit double constant not supported in baseline WGSL".into(),
            )),
            _ => Ok(format!("0x{:08x}u", bits as u32)),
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
                ConstVal::Null(ty) | ConstVal::Undef(ty) => self.zero_val(*ty),
                ConstVal::Int(ty, v) => self.format_raw_const(*ty, *v),
                ConstVal::FloatBits(ty, bits) => self.format_raw_const(*ty, *bits),
                ConstVal::Aggregate(ty, elems) => {
                    let wty = self.wgsl_type(*ty)?;
                    let mut parts = Vec::with_capacity(elems.len());
                    for &e in elems {
                        parts.push(self.eval_val_depth(e, depth + 1)?);
                    }
                    Ok(format!("{wty}({})", parts.join(", ")))
                }
                ConstVal::Data(ty, raw) => {
                    let wty = self.wgsl_type(*ty)?;
                    let elem = match self.prog.module.type_of(*ty) {
                        Some(LlvmType::Vector { elem, .. })
                        | Some(LlvmType::Array { elem, .. }) => *elem,
                        _ => *ty,
                    };
                    let mut parts = Vec::with_capacity(raw.len());
                    for &b in raw {
                        parts.push(self.format_raw_const(elem, b)?);
                    }
                    Ok(format!("{wty}({})", parts.join(", ")))
                }
                _ => self.zero_val(self.val_ty(vid)),
            };
        }
        Ok(format!("v{vid}"))
    }

    fn eval_u32(&self, vid: usize) -> Result<String, DxilError> {
        let e = self.eval_val(vid)?;
        let ty = self.val_ty(vid);
        Ok(match self.prog.module.type_of(ty) {
            Some(LlvmType::Float | LlvmType::Half) => format!("bitcast<u32>({e})"),
            Some(LlvmType::Int(1)) => format!("select(0u, 1u, {e})"),
            _ => e,
        })
    }

    fn eval_i32(&self, vid: usize) -> Result<String, DxilError> {
        let u = self.eval_u32(vid)?;
        Ok(format!("bitcast<i32>({u})"))
    }

    fn eval_f32(&self, vid: usize) -> Result<String, DxilError> {
        let e = self.eval_val(vid)?;
        let ty = self.val_ty(vid);
        Ok(match self.prog.module.type_of(ty) {
            Some(LlvmType::Float | LlvmType::Half) => e,
            Some(LlvmType::Int(1)) => format!("select(0.0, 1.0, {e})"),
            _ => format!("bitcast<f32>({e})"),
        })
    }

    fn arg_f32(&self, args: &[usize], idx: usize) -> Result<String, DxilError> {
        match args.get(idx) {
            Some(&vid) => self.eval_f32(vid),
            None => Ok("0.0".into()),
        }
    }

    fn collect_structs(&self, ty_id: usize, needed: &mut Vec<usize>, depth: usize) {
        if depth > 16 {
            return;
        }
        match self.prog.module.type_of(ty_id) {
            Some(ty @ LlvmType::Struct { .. })
                if !is_handle_or_meta_struct(ty)
                    && !struct_contains_pointer(self.prog.module, ty_id, 0)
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
            if let Some(ty @ LlvmType::Struct { .. }) = self.prog.module.type_of(ft) {
                if !is_handle_or_meta_struct(ty) {
                    self.emit_struct_def(ft)?;
                }
            }
        }
        let _ = writeln!(self.out, "struct Mt4Struct_{ty_id} {{");
        for (i, &ft) in fields.iter().enumerate() {
            let fty = self.wgsl_type(ft)?;
            let _ = writeln!(self.out, "    f{i}: {fty},");
        }
        if fields.is_empty() {
            self.out.push_str("    _pad: u32,\n");
        }
        self.out.push_str("};\n\n");
        Ok(())
    }

    fn emit_module_globals(&mut self) -> Result<(), DxilError> {
        for g in &self.prog.module.globals {
            if g.addr_space == 3 {
                let is_atomic = self.atomic_globals.contains(&g.value_id);
                let decl = match self.prog.module.type_of(g.pointee_ty) {
                    Some(LlvmType::Array { len, elem }) => {
                        if *len > MAX_CONST_ARRAY_LEN {
                            return Err(DxilError::EmitError(format!(
                                "workgroup array length {len} exceeds limit {MAX_CONST_ARRAY_LEN}"
                            )));
                        }
                        let ty = if is_atomic {
                            "atomic<u32>".into()
                        } else {
                            self.wgsl_type(*elem)?
                        };
                        format!("var<workgroup> _tg{}: array<{ty}, {len}>;\n", g.value_id)
                    }
                    _ => {
                        let ty = if is_atomic {
                            "atomic<u32>".into()
                        } else {
                            self.wgsl_type(g.pointee_ty)?
                        };
                        format!("var<workgroup> _tg{}: {ty};\n", g.value_id)
                    }
                };
                self.out.push_str(&decl);
            } else if g.is_const && g.addr_space == 0 {
                let Some(init_vid) = g.init_val else {
                    continue;
                };
                if let Some(LlvmType::Array { len, elem }) = self.prog.module.type_of(g.pointee_ty)
                {
                    if *len > MAX_CONST_ARRAY_LEN {
                        return Err(DxilError::EmitError(format!(
                            "constant global array length {len} exceeds limit {MAX_CONST_ARRAY_LEN}"
                        )));
                    }
                    let elem_ty = self.wgsl_type(*elem)?;
                    let mut vals = Vec::with_capacity(*len as usize);
                    match self.prog.module.global_consts.get(&init_vid) {
                        Some(ConstVal::Aggregate(_, elems)) => {
                            for &ev in elems {
                                vals.push(self.eval_val(ev)?);
                            }
                        }
                        Some(ConstVal::Data(_, raw)) => {
                            for &bits in raw {
                                vals.push(self.format_raw_const(*elem, bits)?);
                            }
                        }
                        Some(ConstVal::Bytes(_, bytes)) => {
                            for &b in bytes {
                                vals.push(format!("{b}u"));
                            }
                        }
                        _ => {}
                    }
                    while vals.len() < *len as usize {
                        vals.push(self.zero_val(*elem)?);
                    }
                    vals.truncate(*len as usize);
                    let _ = writeln!(
                        self.out,
                        "var<private> _g{}: array<{elem_ty}, {len}> = array<{elem_ty}, {len}>({});",
                        g.value_id,
                        vals.join(", ")
                    );
                }
            }
        }
        Ok(())
    }

    fn emit_module(&mut self) -> Result<(), DxilError> {
        if self.uses_subgroups && self.prog.stage == ShaderStage::Vertex {
            return Err(DxilError::UnsupportedOp(
                "WGSL subgroups builtins are not supported in vertex stage".into(),
            ));
        }
        self.out
            .push_str("// Generated by mt4-dxil (clean-room pure-Rust DXIL -> WGSL backend)\n\n");
        if self.uses_subgroups {
            self.out.push_str("enable subgroups;\n\n");
        }

        // Emit @group(0) @binding(N) declarations sorted by binding index.
        let mut entries: Vec<ResEntry> = self.res_map.values().cloned().collect();
        entries.sort_by_key(|e| e.binding);
        for e in &entries {
            match e.wgsl_kind {
                WgslBindingKind::UniformBuffer => {
                    let _ = writeln!(
                        self.out,
                        "struct Mt4Cb_{} {{\n    data: array<vec4<u32>, {}>,\n}};",
                        e.name,
                        e.cb_vec4s.max(1)
                    );
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var<uniform> {}: Mt4Cb_{};\n",
                        e.binding, e.name, e.name
                    );
                }
                WgslBindingKind::StorageBufferReadOnly => {
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var<storage, read> {}: array<u32>;\n",
                        e.binding, e.name
                    );
                }
                WgslBindingKind::StorageBufferReadWrite => {
                    if e.is_atomic_buf {
                        let _ = writeln!(
                            self.out,
                            "@group(0) @binding({}) var<storage, read_write> {}: array<atomic<u32>>;\n",
                            e.binding, e.name
                        );
                    } else {
                        let _ = writeln!(
                            self.out,
                            "@group(0) @binding({}) var<storage, read_write> {}: array<u32>;\n",
                            e.binding, e.name
                        );
                    }
                }
                WgslBindingKind::Texture => {
                    let tty = wgsl_texture_type(e.shape, e.comp_type, false)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::DepthTexture => {
                    let tty = wgsl_texture_type(e.shape, e.comp_type, true)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::StorageTextureWrite => {
                    let tty = wgsl_storage_tex_type(e.shape, e.comp_type, false)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::StorageTextureReadWrite => {
                    let tty = wgsl_storage_tex_type(e.shape, e.comp_type, true)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::Sampler => {
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: sampler;\n",
                        e.binding, e.name
                    );
                }
                WgslBindingKind::ComparisonSampler => {
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: sampler_comparison;\n",
                        e.binding, e.name
                    );
                }
            }
        }

        self.emit_needed_structs()?;
        self.emit_module_globals()?;

        // Helper functions (always pure WGSL, zero extensions required).
        self.out.push_str(
            "\nfn mt4_isnan(x: f32) -> bool {\n\
             \x20   let b = bitcast<u32>(x);\n\
             \x20   return ((b & 0x7f800000u) == 0x7f800000u) && ((b & 0x007fffffu) != 0u);\n\
             }\n\
             fn mt4_isinf(x: f32) -> bool {\n\
             \x20   let b = bitcast<u32>(x);\n\
             \x20   return (b & 0x7fffffffu) == 0x7f800000u;\n\
             }\n\
             fn mt4_ftoi(f: f32) -> u32 {\n\
             \x20   if (mt4_isnan(f)) { return 0u; }\n\
             \x20   return bitcast<u32>(i32(clamp(f, -2147483648.0, 2147483520.0)));\n\
             }\n\
             fn mt4_ftou(f: f32) -> u32 {\n\
             \x20   if (mt4_isnan(f) || f <= 0.0) { return 0u; }\n\
             \x20   return u32(min(f, 4294967040.0));\n\
             }\n\
             fn mt4_ubfe(w: u32, o: u32, v: u32) -> u32 {\n\
             \x20   let cw = w & 31u; let co = o & 31u;\n\
             \x20   if (cw == 0u) { return 0u; }\n\
             \x20   if (cw + co < 32u) { return (v << (32u - (cw + co))) >> (32u - cw); }\n\
             \x20   return v >> co;\n\
             }\n\
             fn mt4_ibfe(w: u32, o: u32, v: u32) -> u32 {\n\
             \x20   let cw = w & 31u; let co = o & 31u;\n\
             \x20   if (cw == 0u) { return 0u; }\n\
             \x20   let sv = bitcast<i32>(v);\n\
             \x20   if (cw + co < 32u) { return bitcast<u32>((sv << (32u - (cw + co))) >> (32u - cw)); }\n\
             \x20   return bitcast<u32>(sv >> co);\n\
             }\n\
             fn mt4_bfi(w: u32, o: u32, ins: u32, base: u32) -> u32 {\n\
             \x20   let cw = w & 31u; let co = o & 31u;\n\
             \x20   if (cw == 0u) { return base; }\n\
             \x20   let mask = select(((1u << cw) - 1u) << co, 0xFFFFFFFFu << co, cw >= 32u);\n\
             \x20   return ((ins << co) & mask) | (base & ~mask);\n\
             }\n\
             fn mt4_f16tof32(h: u32) -> f32 {\n\
             \x20   let u = unpack2x16float(h & 0xFFFFu);\n\
             \x20   return u.x;\n\
             }\n\
             fn mt4_f32tof16(f: f32) -> u32 {\n\
             \x20   return pack2x16float(vec2<f32>(f, 0.0)) & 0xFFFFu;\n\
             }\n\
             fn mt4_udiv(a: u32, b: u32) -> u32 {\n\
             \x20   return select(0xFFFFFFFFu, a / max(b, 1u), b != 0u);\n\
             }\n\
             fn mt4_urem(a: u32, b: u32) -> u32 {\n\
             \x20   return select(0xFFFFFFFFu, a % max(b, 1u), b != 0u);\n\
             }\n\
             fn mt4_sdiv(a: u32, b: u32) -> u32 {\n\
             \x20   if (b == 0u) { return 0xFFFFFFFFu; }\n\
             \x20   let sa = bitcast<i32>(a); let sb = bitcast<i32>(b);\n\
             \x20   if (sa == -2147483648 && sb == -1) { return a; }\n\
             \x20   return bitcast<u32>(sa / sb);\n\
             }\n\
             fn mt4_srem(a: u32, b: u32) -> u32 {\n\
             \x20   if (b == 0u) { return 0xFFFFFFFFu; }\n\
             \x20   let sa = bitcast<i32>(a); let sb = bitcast<i32>(b);\n\
             \x20   if (sa == -2147483648 && sb == -1) { return 0u; }\n\
             \x20   return bitcast<u32>(sa % sb);\n\
             }\n\n",
        );

        match self.prog.stage {
            ShaderStage::Compute => self.emit_compute_entry(),
            ShaderStage::Vertex => self.emit_vertex_entry(),
            ShaderStage::Pixel => self.emit_pixel_entry(),
            _ => unreachable!(),
        }
    }

    fn emit_compute_entry(&mut self) -> Result<(), DxilError> {
        let [x, y, z] = [
            self.prog.threads_per_threadgroup[0].max(1),
            self.prog.threads_per_threadgroup[1].max(1),
            self.prog.threads_per_threadgroup[2].max(1),
        ];
        let mut params = Vec::new();
        if self.uses_tid {
            params.push("@builtin(global_invocation_id) v_tid: vec3<u32>");
        }
        if self.uses_tgid {
            params.push("@builtin(workgroup_id) v_tgid: vec3<u32>");
        }
        if self.uses_gtid {
            params.push("@builtin(local_invocation_id) v_gtid: vec3<u32>");
        }
        if self.uses_gidx {
            params.push("@builtin(local_invocation_index) v_gidx: u32");
        }
        if self.uses_subgroup_id {
            params.push("@builtin(subgroup_invocation_id) v_sg_id: u32");
        }
        if self.uses_subgroup_size {
            params.push("@builtin(subgroup_size) v_sg_size: u32");
        }
        let _ = writeln!(self.out, "@compute @workgroup_size({x}, {y}, {z})");
        let _ = writeln!(self.out, "fn {}({}) {{", self.entry_point, params.join(", "));
        self.indent = 1;
        self.emit_entry_body()?;
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_vertex_entry(&mut self) -> Result<(), DxilError> {
        let mut in_fields = Vec::new();
        let mut vs_in_locs: Vec<&DxilSigElement> = Vec::new();
        let mut has_vid = false;
        let mut has_iid = false;
        let mut loc = 0u32;
        for el in &self.prog.inputs {
            match el.semantic_kind {
                DxilSemanticKind::VertexId => {
                    if !has_vid {
                        has_vid = true;
                        in_fields.push("    @builtin(vertex_index) sv_vid: u32,".into());
                    }
                }
                DxilSemanticKind::InstanceId => {
                    if !has_iid {
                        has_iid = true;
                        in_fields.push("    @builtin(instance_index) sv_iid: u32,".into());
                    }
                }
                _ => {
                    let s = wgsl_scalar_for_comp(el.comp_type);
                    let interp = if el.comp_type.is_uint() || el.comp_type.is_sint() {
                        " @interpolate(flat)"
                    } else {
                        ""
                    };
                    in_fields.push(format!(
                        "    @location({loc}){interp} in_{}: vec4<{s}>,",
                        el.sig_id
                    ));
                    vs_in_locs.push(el);
                    loc += 1;
                }
            }
        }

        let mut out_fields = Vec::new();
        let mut has_pos = false;
        let mut out_loc = 0u32;
        for (idx, el) in self.prog.outputs.iter().enumerate() {
            match el.semantic_kind {
                DxilSemanticKind::Position => {
                    has_pos = true;
                    out_fields.push("    @builtin(position) pos: vec4<f32>,".into());
                }
                DxilSemanticKind::Arbitrary
                | DxilSemanticKind::ClipDistance
                | DxilSemanticKind::CullDistance => {
                    let s = wgsl_scalar_for_comp(el.comp_type);
                    let interp = if el.comp_type.is_uint() || el.comp_type.is_sint() {
                        " @interpolate(flat)"
                    } else {
                        ""
                    };
                    out_fields.push(format!(
                        "    @location({out_loc}){interp} out_{idx}: vec4<{s}>,"
                    ));
                    out_loc += 1;
                }
                _ => {}
            }
        }
        if !has_pos {
            out_fields.push("    @builtin(position) pos: vec4<f32>,".into());
        }

        if !in_fields.is_empty() {
            self.out.push_str("struct Mt4VsIn {\n");
            for f in &in_fields {
                self.out.push_str(f);
                self.out.push('\n');
            }
            self.out.push_str("};\n\n");
        }
        self.out.push_str("struct Mt4VsOut {\n");
        for f in &out_fields {
            self.out.push_str(f);
            self.out.push('\n');
        }
        self.out.push_str("};\n\n");

        if !in_fields.is_empty() {
            let _ = writeln!(self.out, "@vertex\nfn {}(in: Mt4VsIn) -> Mt4VsOut {{", self.entry_point);
        } else {
            let _ = writeln!(self.out, "@vertex\nfn {}() -> Mt4VsOut {{", self.entry_point);
        }
        self.indent = 1;
        self.line("var mt4_out: Mt4VsOut;");
        if !has_pos {
            self.line("mt4_out.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);");
        }
        for el in &self.prog.inputs {
            match el.semantic_kind {
                DxilSemanticKind::VertexId => {
                    self.line(&format!(
                        "var _in_{}: vec4<u32> = vec4<u32>(in.sv_vid);",
                        el.sig_id
                    ));
                }
                DxilSemanticKind::InstanceId => {
                    self.line(&format!(
                        "var _in_{}: vec4<u32> = vec4<u32>(in.sv_iid);",
                        el.sig_id
                    ));
                }
                _ => {
                    let expr = if el.comp_type.is_uint() {
                        format!("in.in_{}", el.sig_id)
                    } else {
                        format!("bitcast<vec4<u32>>(in.in_{})", el.sig_id)
                    };
                    self.line(&format!("var _in_{}: vec4<u32> = {expr};", el.sig_id));
                }
            }
        }
        self.emit_entry_body()?;
        self.line("return mt4_out;");
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_pixel_entry(&mut self) -> Result<(), DxilError> {
        let mut in_fields = Vec::new();
        let mut has_pos = false;
        let mut has_ff = false;
        let mut has_si = false;
        let mut in_loc = 0u32;
        for el in &self.prog.inputs {
            match el.semantic_kind {
                DxilSemanticKind::Position if !has_pos => {
                    has_pos = true;
                    in_fields.push("    @builtin(position) sv_pos: vec4<f32>,".into());
                }
                DxilSemanticKind::IsFrontFace if !has_ff => {
                    has_ff = true;
                    in_fields.push("    @builtin(front_facing) sv_ff: bool,".into());
                }
                DxilSemanticKind::SampleIndex if !has_si => {
                    has_si = true;
                    in_fields.push("    @builtin(sample_index) sv_si: u32,".into());
                }
                DxilSemanticKind::Arbitrary
                | DxilSemanticKind::ClipDistance
                | DxilSemanticKind::CullDistance => {
                    let s = wgsl_scalar_for_comp(el.comp_type);
                    let interp = if el.comp_type.is_uint()
                        || el.comp_type.is_sint()
                        || el.interp_mode == DxilInterpMode::Constant
                    {
                        " @interpolate(flat)"
                    } else {
                        ""
                    };
                    in_fields.push(format!(
                        "    @location({in_loc}){interp} in_{}: vec4<{s}>,",
                        el.sig_id
                    ));
                    in_loc += 1;
                }
                _ => {}
            }
        }

        let mut out_fields = Vec::new();
        for (idx, el) in self.prog.outputs.iter().enumerate() {
            match el.semantic_kind {
                DxilSemanticKind::Target => {
                    let s = wgsl_scalar_for_comp(el.comp_type);
                    out_fields.push(format!(
                        "    @location({}) out_{idx}: vec4<{s}>,",
                        el.semantic_index
                    ));
                }
                DxilSemanticKind::Depth
                | DxilSemanticKind::DepthGreaterEqual
                | DxilSemanticKind::DepthLessEqual => {
                    out_fields.push("    @builtin(frag_depth) depth: f32,".into());
                }
                DxilSemanticKind::Coverage => {
                    out_fields.push("    @builtin(sample_mask) coverage: u32,".into());
                }
                _ => {}
            }
        }
        let has_outputs = !out_fields.is_empty();

        if !in_fields.is_empty() {
            self.out.push_str("struct Mt4PsIn {\n");
            for f in &in_fields {
                self.out.push_str(f);
                self.out.push('\n');
            }
            self.out.push_str("};\n\n");
        }
        if has_outputs {
            self.out.push_str("struct Mt4PsOut {\n");
            for f in &out_fields {
                self.out.push_str(f);
                self.out.push('\n');
            }
            self.out.push_str("};\n\n");
        }

        let mut params = Vec::new();
        if !in_fields.is_empty() {
            params.push("in: Mt4PsIn");
        }
        if self.uses_sample_id && !has_si {
            params.push("@builtin(sample_index) v_sample_id: u32");
        }
        if self.uses_cov {
            params.push("@builtin(sample_mask) v_cov: u32");
        }
        if self.uses_subgroup_id {
            params.push("@builtin(subgroup_invocation_id) v_sg_id: u32");
        }
        if self.uses_subgroup_size {
            params.push("@builtin(subgroup_size) v_sg_size: u32");
        }
        let ret = if has_outputs { " -> Mt4PsOut" } else { "" };
        let _ = writeln!(
            self.out,
            "@fragment\nfn {}({}){ret} {{",
            self.entry_point,
            params.join(", ")
        );
        self.indent = 1;
        if has_outputs {
            self.line("var mt4_out: Mt4PsOut;");
        }
        for el in &self.prog.inputs {
            match el.semantic_kind {
                DxilSemanticKind::Position => {
                    self.line(&format!(
                        "var _in_{}: vec4<u32> = bitcast<vec4<u32>>(in.sv_pos);",
                        el.sig_id
                    ));
                }
                DxilSemanticKind::IsFrontFace => {
                    self.line(&format!(
                        "var _in_{}: vec4<u32> = vec4<u32>(select(0u, 0xFFFFFFFFu, in.sv_ff));",
                        el.sig_id
                    ));
                }
                DxilSemanticKind::SampleIndex => {
                    self.line(&format!(
                        "var _in_{}: vec4<u32> = vec4<u32>(in.sv_si);",
                        el.sig_id
                    ));
                }
                DxilSemanticKind::Arbitrary
                | DxilSemanticKind::ClipDistance
                | DxilSemanticKind::CullDistance => {
                    let expr = if el.comp_type.is_uint() {
                        format!("in.in_{}", el.sig_id)
                    } else {
                        format!("bitcast<vec4<u32>>(in.in_{})", el.sig_id)
                    };
                    self.line(&format!("var _in_{}: vec4<u32> = {expr};", el.sig_id));
                }
                _ => {
                    self.line(&format!("var _in_{}: vec4<u32> = vec4<u32>(0u);", el.sig_id));
                }
            }
        }
        if self.uses_sample_id && has_si {
            self.line("let v_sample_id: u32 = in.sv_si;");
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
                        let (decl, is_arr) = match self.prog.module.type_of(*elem_ty) {
                            Some(LlvmType::Array { len, elem }) => {
                                let total = len.saturating_mul(count).max(1);
                                if total > MAX_CONST_ARRAY_LEN {
                                    return Err(DxilError::EmitError(format!(
                                        "alloca array length {total} exceeds limit"
                                    )));
                                }
                                let ty = self.wgsl_type(*elem)?;
                                (format!("var _a{vid}: array<{ty}, {total}>;"), false)
                            }
                            _ => {
                                let ty = self.wgsl_type(*elem_ty)?;
                                if count > 1 {
                                    if count > MAX_CONST_ARRAY_LEN {
                                        return Err(DxilError::EmitError(format!(
                                            "alloca count {count} exceeds limit"
                                        )));
                                    }
                                    (format!("var _a{vid}: array<{ty}, {count}>;"), true)
                                } else {
                                    let z = self.zero_val(*elem_ty)?;
                                    (format!("var _a{vid}: {ty} = {z};"), false)
                                }
                            }
                        };
                        self.line(&decl);
                        let steps = if is_arr {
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
                                    let wty = self.wgsl_type(inst.ty)?;
                                    let z = self.zero_val(inst.ty)?;
                                    self.line(&format!("var v{vid}: {wty} = {z};"));
                                    if matches!(inst.kind, InstKind::Phi { .. }) {
                                        self.line(&format!("var _phi_{vid}: {wty} = {z};"));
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
                    let Some(vid) = inst.value_id else { continue };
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
                        _ => {}
                    }
                }
            }
        }

        if body.blocks.len() <= 1 {
            if let Some(bb) = body.blocks.first() {
                for (i, inst) in bb.instructions.iter().enumerate() {
                    if i + 1 == bb.instructions.len()
                        && matches!(inst.kind, InstKind::Ret { .. } | InstKind::Unreachable)
                    {
                        continue;
                    }
                    self.emit_inst(0, inst)?;
                }
            }
            return Ok(());
        }

        // Structured CFG loop: never emit `continue` inside a WGSL `switch` case.
        self.line("var _bb: u32 = 0u;");
        self.line("var _done: bool = false;");
        self.line("loop {");
        self.indent += 1;
        self.line("if (_done) { break; }");
        self.line("switch (_bb) {");
        self.indent += 1;
        for (bb_idx, bb) in body.blocks.iter().enumerate() {
            self.line(&format!("case {bb_idx}u: {{"));
            self.indent += 1;
            let mut terminated = false;
            for inst in &bb.instructions {
                if matches!(
                    inst.kind,
                    InstKind::Br { .. }
                        | InstKind::CondBr { .. }
                        | InstKind::Switch { .. }
                        | InstKind::Ret { .. }
                        | InstKind::Unreachable
                ) {
                    terminated = true;
                }
                self.emit_inst(bb_idx, inst)?;
            }
            if !terminated {
                self.line("_done = true;");
                self.line("break;");
            }
            self.indent -= 1;
            self.line("}");
        }
        self.line("default: {");
        self.indent += 1;
        self.line("_done = true;");
        self.line("break;");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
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
                    let idx_e = self.eval_u32(idx_vid)?;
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
                        let idx_e = self.eval_u32(idx_vid)?;
                        steps.push(GepStep::Index(idx_e));
                        cur_ty = *elem;
                    }
                    _ => {
                        let idx_e = self.eval_u32(idx_vid)?;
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

    fn is_atomic_ptr(&self, p: &PtrInfo) -> bool {
        p.addr_space == 3
            && p.global_id
                .is_some_and(|gid| self.atomic_globals.contains(&gid))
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
                                self.handles.entry(phi_vid).or_insert(h);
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
                if matches!(
                    self.prog.module.type_of(inst.ty),
                    Some(LlvmType::Pointer { .. })
                ) {
                    return Err(DxilError::UnsupportedOp(
                        "pointer select not supported in WGSL backend".into(),
                    ));
                }
                let vid = inst.value_id.unwrap_or(0);
                let c = self.eval_val(*cond)?;
                let t = self.eval_val(*true_val)?;
                let f = self.eval_val(*false_val)?;
                self.line(&format!("v{vid} = select({f}, {t}, {c});"));
                Ok(())
            }
            InstKind::ExtractVal { agg, indices } => {
                let vid = inst.value_id.unwrap_or(0);
                let mut access = self.eval_val(*agg)?;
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
                let i = self.eval_u32(*idx)?;
                self.line(&format!("v{vid} = ({v})[{i}];"));
                Ok(())
            }
            InstKind::InsertElem { vec, val, idx } => {
                let vid = inst.value_id.unwrap_or(0);
                let v = self.eval_val(*vec)?;
                let val_e = self.eval_val(*val)?;
                let i = self.eval_u32(*idx)?;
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
                    self.line(&format!("v{vid} = atomicLoad(&{expr});"));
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
                let v = self.eval_val(*val)?;
                if self.is_atomic_ptr(&p) {
                    self.line(&format!("atomicStore(&{expr}, {v});"));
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
                let v = self.eval_u32(*val)?;
                let f = match *op {
                    0 => "atomicExchange",
                    1 => "atomicAdd",
                    3 => "atomicAnd",
                    5 => "atomicOr",
                    6 => "atomicXor",
                    9 => "atomicMax",
                    10 => "atomicMin",
                    other => {
                        return Err(DxilError::UnsupportedOp(format!(
                            "WGSL atomicrmw op {other}"
                        )));
                    }
                };
                self.line(&format!("v{vid} = {f}(&{expr}, {v});"));
                Ok(())
            }
            InstKind::CmpXchg { ptr, cmp, new_val } => {
                let vid = inst.value_id.unwrap_or(0);
                let p = self.resolve_ptr(*ptr, 0)?.ok_or_else(|| {
                    DxilError::EmitError(format!("cmpxchg on untracked pointer v{ptr}"))
                })?;
                let expr = p.to_expr();
                let c = self.eval_u32(*cmp)?;
                let n = self.eval_u32(*new_val)?;
                self.line(&format!(
                    "v{vid} = atomicCompareExchangeWeak(&{expr}, {c}, {n}).old_value;"
                ));
                Ok(())
            }
            InstKind::Fence => {
                if self.prog.stage != ShaderStage::Compute || self.multi_block {
                    return Err(DxilError::EmitError(
                        "WGSL barrier requires uniform single-block compute control flow".into(),
                    ));
                }
                self.line("storageBarrier();");
                self.line("workgroupBarrier();");
                Ok(())
            }
            InstKind::Call { callee, args } => self.emit_call(inst, *callee, args),
            InstKind::Br { target } => {
                self.emit_phi_moves(cur_bb, *target)?;
                self.line(&format!("_bb = {target}u;"));
                self.line("break;");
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
                self.line(&format!("_bb = {true_bb}u;"));
                self.indent -= 1;
                self.line("} else {");
                self.indent += 1;
                self.emit_phi_moves(cur_bb, *false_bb)?;
                self.line(&format!("_bb = {false_bb}u;"));
                self.indent -= 1;
                self.line("}");
                self.line("break;");
                Ok(())
            }
            InstKind::Switch {
                cond,
                default_bb,
                cases,
            } => {
                let c = self.eval_u32(*cond)?;
                let next_var = self.next_tmp("next_bb");
                self.line(&format!("var {next_var}: u32 = {default_bb}u;"));
                self.line(&format!("switch ({c}) {{"));
                self.indent += 1;
                for &(case_vid, target_bb) in cases {
                    let cv = self.const_u64(case_vid).unwrap_or(0) as u32;
                    self.line(&format!("case {cv}u: {{"));
                    self.indent += 1;
                    self.emit_phi_moves(cur_bb, target_bb)?;
                    self.line(&format!("{next_var} = {target_bb}u;"));
                    self.line("break;");
                    self.indent -= 1;
                    self.line("}");
                }
                self.line("default: {");
                self.indent += 1;
                self.emit_phi_moves(cur_bb, *default_bb)?;
                self.line(&format!("{next_var} = {default_bb}u;"));
                self.line("break;");
                self.indent -= 1;
                self.line("}");
                self.indent -= 1;
                self.line("}");
                self.line(&format!("_bb = {next_var};"));
                self.line("break;");
                Ok(())
            }
            InstKind::Ret { .. } | InstKind::Unreachable => {
                if self.multi_block {
                    self.line("_done = true;");
                    self.line("break;");
                } else {
                    match self.prog.stage {
                        ShaderStage::Compute => self.line("return;"),
                        ShaderStage::Vertex => self.line("return mt4_out;"),
                        ShaderStage::Pixel => {
                            if self.prog.outputs.is_empty() {
                                self.line("return;");
                            } else {
                                self.line("return mt4_out;");
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            InstKind::ShuffleVec { .. } => {
                Err(DxilError::UnsupportedOp("shufflevector".into()))
            }
        }
    }

    fn emit_binop(&self, op: u32, ty: usize, lhs: usize, rhs: usize) -> Result<String, DxilError> {
        let a = self.eval_val(lhs)?;
        let b = self.eval_val(rhs)?;
        if matches!(self.prog.module.type_of(ty), Some(LlvmType::Int(1))) {
            return match op {
                0 | 1 | 12 => Ok(format!("(({a}) != ({b}))")),
                2 | 10 => Ok(format!("(({a}) && ({b}))")),
                11 => Ok(format!("(({a}) || ({b}))")),
                3 | 4 => Ok(format!("select(({a}), true, !({b}))")),
                5 | 6 => Ok(format!("(!({b}))")),
                7..=9 => Ok(format!("({a})")),
                other => Err(DxilError::UnsupportedOp(format!("LLVM i1 binop {other}"))),
            };
        }
        let is_fp = self.is_float_ty(ty);
        match op {
            0 => Ok(format!("(({a}) + ({b}))")),
            1 => Ok(format!("(({a}) - ({b}))")),
            2 => Ok(format!("(({a}) * ({b}))")),
            3 => Ok(format!("mt4_udiv({a}, {b})")),
            4 => {
                if is_fp {
                    Ok(format!("(({a}) / ({b}))"))
                } else {
                    Ok(format!("mt4_sdiv({a}, {b})"))
                }
            }
            5 => Ok(format!("mt4_urem({a}, {b})")),
            6 => {
                if is_fp {
                    Ok(format!("(({a}) - ({b}) * trunc(({a}) / ({b})))"))
                } else {
                    Ok(format!("mt4_srem({a}, {b})"))
                }
            }
            7 => Ok(format!("(({a}) << (({b}) & 31u))")),
            8 => Ok(format!("(({a}) >> (({b}) & 31u))")),
            9 => Ok(format!(
                "bitcast<u32>(bitcast<i32>({a}) >> (({b}) & 31u))"
            )),
            10 => Ok(format!("(({a}) & ({b}))")),
            11 => Ok(format!("(({a}) | ({b}))")),
            12 => Ok(format!("(({a}) ^ ({b}))")),
            other => Err(DxilError::UnsupportedOp(format!("LLVM binop {other}"))),
        }
    }

    fn emit_cast(&self, op: u32, src: usize, dst_ty: usize) -> Result<String, DxilError> {
        let s = self.eval_val(src)?;
        let src_ty = self.val_ty(src);
        let dt = self.wgsl_type(dst_ty)?;
        let dst_is_bool = matches!(self.prog.module.type_of(dst_ty), Some(LlvmType::Int(1)));
        let src_is_bool = matches!(self.prog.module.type_of(src_ty), Some(LlvmType::Int(1)));
        match op {
            0 => {
                if dst_is_bool {
                    Ok(format!("((({s}) & 1u) != 0u)"))
                } else if let Some(LlvmType::Int(bits)) = self.prog.module.type_of(dst_ty) {
                    if *bits < 32 {
                        let mask = (1u32 << bits) - 1;
                        Ok(format!("(({s}) & 0x{mask:x}u)"))
                    } else {
                        Ok(s)
                    }
                } else {
                    Ok(s)
                }
            }
            1 => {
                if src_is_bool {
                    Ok(format!("select(0u, 1u, {s})"))
                } else {
                    Ok(s)
                }
            }
            2 => {
                if src_is_bool {
                    Ok(format!("select(0u, 0xFFFFFFFFu, {s})"))
                } else if let Some(LlvmType::Int(bits)) = self.prog.module.type_of(src_ty) {
                    if *bits < 32 {
                        let shift = 32 - bits;
                        Ok(format!(
                            "bitcast<u32>((bitcast<i32>({s}) << {shift}u) >> {shift}u)"
                        ))
                    } else {
                        Ok(s)
                    }
                } else {
                    Ok(s)
                }
            }
            3 => Ok(format!("mt4_ftou(f32({s}))")),
            4 => Ok(format!("mt4_ftoi(f32({s}))")),
            5 => {
                if src_is_bool {
                    Ok(format!("select(0.0, 1.0, {s})"))
                } else {
                    Ok(format!("f32({s})"))
                }
            }
            6 => {
                if src_is_bool {
                    Ok(format!("select(0.0, -1.0, {s})"))
                } else {
                    Ok(format!("f32(bitcast<i32>({s}))"))
                }
            }
            7 | 8 => Ok(format!("f32({s})")),
            11 => {
                if src_is_bool != dst_is_bool {
                    return Err(DxilError::UnsupportedOp(
                        "bitcast between i1 and non-i1".into(),
                    ));
                }
                Ok(format!("bitcast<{dt}>({s})"))
            }
            other => Err(DxilError::UnsupportedOp(format!("LLVM cast {other}"))),
        }
    }

    fn emit_cmp(&self, pred: u32, lhs: usize, rhs: usize) -> Result<String, DxilError> {
        let a = self.eval_val(lhs)?;
        let b = self.eval_val(rhs)?;
        let ty = self.val_ty(lhs);
        let is_bool = matches!(self.prog.module.type_of(ty), Some(LlvmType::Int(1)));
        let sa = if is_bool {
            format!("select(0, -1, {a})")
        } else {
            format!("bitcast<i32>({a})")
        };
        let sb = if is_bool {
            format!("select(0, -1, {b})")
        } else {
            format!("bitcast<i32>({b})")
        };
        match pred {
            0 => Ok("false".into()),
            1 => Ok(format!("(({a}) == ({b}))")),
            2 => Ok(format!("(({a}) > ({b}))")),
            3 => Ok(format!("(({a}) >= ({b}))")),
            4 => Ok(format!("(({a}) < ({b}))")),
            5 => Ok(format!("(({a}) <= ({b}))")),
            6 => Ok(format!(
                "((({a}) != ({b})) && !mt4_isnan({a}) && !mt4_isnan({b}))"
            )),
            7 => Ok(format!("(!mt4_isnan({a}) && !mt4_isnan({b}))")),
            8 => Ok(format!("(mt4_isnan({a}) || mt4_isnan({b}))")),
            9 => Ok(format!(
                "((({a}) == ({b})) || mt4_isnan({a}) || mt4_isnan({b}))"
            )),
            10 => Ok(format!(
                "((({a}) > ({b})) || mt4_isnan({a}) || mt4_isnan({b}))"
            )),
            11 => Ok(format!(
                "((({a}) >= ({b})) || mt4_isnan({a}) || mt4_isnan({b}))"
            )),
            12 => Ok(format!(
                "((({a}) < ({b})) || mt4_isnan({a}) || mt4_isnan({b}))"
            )),
            13 => Ok(format!(
                "((({a}) <= ({b})) || mt4_isnan({a}) || mt4_isnan({b}))"
            )),
            14 => Ok(format!("(({a}) != ({b}))")),
            15 => Ok("true".into()),
            32 => Ok(format!("(({a}) == ({b}))")),
            33 => Ok(format!("(({a}) != ({b}))")),
            34 => Ok(format!("(({a}) > ({b}))")),
            35 => Ok(format!("(({a}) >= ({b}))")),
            36 => Ok(format!("(({a}) < ({b}))")),
            37 => Ok(format!("(({a}) <= ({b}))")),
            38 => Ok(format!("({sa} > {sb})")),
            39 => Ok(format!("({sa} >= {sb})")),
            40 => Ok(format!("({sa} < {sb})")),
            41 => Ok(format!("({sa} <= {sb})")),
            other => Err(DxilError::UnsupportedOp(format!(
                "LLVM cmp predicate {other}"
            ))),
        }
    }

    fn resolve_handle(&self, vid: usize) -> Result<(HandleInfo, ResEntry), DxilError> {
        let info = self
            .handles
            .get(&vid)
            .cloned()
            .ok_or_else(|| DxilError::EmitError(format!("untracked DXIL handle v{vid}")))?;
        let key = (desc_type_for_class(info.class), info.space, info.reg);
        let entry = self.res_map.get(&key).cloned().ok_or_else(|| {
            DxilError::EmitError(format!(
                "WGSL binding not found for {:?} reg {} (space {})",
                info.class, info.reg, info.space
            ))
        })?;
        Ok((info, entry))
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
            .ok_or_else(|| DxilError::EmitError(format!("missing dx.op opcode in '{name}'")))?
            as u32;
        let vid = inst.value_id;

        match op {
            57 => {
                let class_u = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let range_id = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
                let class = DxilResourceClass::from_u32(class_u).ok_or_else(|| {
                    DxilError::EmitError(format!("invalid DXIL resource class {class_u}"))
                })?;
                let res = self.prog.find_resource(class, range_id).ok_or_else(|| {
                    DxilError::EmitError(format!(
                        "resource {class:?} record_id {range_id} not in dx.resources"
                    ))
                })?;
                if let Some(v) = vid {
                    self.handles.insert(v, handle_from_resource(res));
                }
                Ok(())
            }
            217 => {
                let bind_vid = args.get(1).copied().unwrap_or(0);
                let (lower, _upper, space, class_u) = if let Some(ConstVal::Aggregate(_, elems)) =
                    self.const_val(bind_vid)
                {
                    let g = |i: usize| {
                        elems
                            .get(i)
                            .and_then(|&e| self.const_u64(e))
                            .unwrap_or(0) as u32
                    };
                    (g(0), g(1), g(2), g(3))
                } else {
                    (0, 0, 0, 0)
                };
                let class = DxilResourceClass::from_u32(class_u).unwrap_or(DxilResourceClass::Uav);
                let info = if let Some(res) = self.prog.find_resource_by_binding(class, space, lower)
                {
                    handle_from_resource(res)
                } else {
                    HandleInfo {
                        class,
                        space,
                        reg: lower,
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
            216 => {
                let src_h = args.get(1).copied().unwrap_or(0);
                let props_vid = args.get(2).copied().unwrap_or(0);
                if let Some(mut info) = self.handles.get(&src_h).cloned() {
                    if let Some(ConstVal::Aggregate(_, elems)) = self.const_val(props_vid) {
                        let w0 = elems.first().and_then(|&e| self.const_u64(e)).unwrap_or(0) as u32;
                        let w1 = elems.get(1).and_then(|&e| self.const_u64(e)).unwrap_or(0) as u32;
                        let shape_u = w0 & 0xFF;
                        if shape_u != 0 {
                            info.shape = DxilResourceShape::from_u32(shape_u);
                        }
                        if (w0 & (1 << 12)) != 0 && info.class == DxilResourceClass::Srv {
                            info.class = DxilResourceClass::Uav;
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
                    }
                    if let Some(v) = vid {
                        self.handles.insert(v, info);
                    }
                }
                Ok(())
            }
            4 => self.emit_load_input(inst, args),
            5 => self.emit_store_output(args),
            6..=40 | 46..=56 | 130 | 131 => self.emit_math_op(inst, op, args),
            58 => self.emit_cbuffer_load(inst, args, false),
            59 => self.emit_cbuffer_load(inst, args, true),
            60..=65 => self.emit_sample(inst, op, args),
            66 => self.emit_texture_load(inst, args),
            67 => self.emit_texture_store(args),
            68 => self.emit_buffer_load(inst, args, false),
            69 => self.emit_buffer_store(args, false),
            70 => Err(DxilError::EmitError(
                "WGSL backend does not support dx.op.bufferUpdateCounter".into(),
            )),
            71 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = true;"));
                }
                Ok(())
            }
            72 => self.emit_get_dimensions(inst, args),
            78 => self.emit_atomic_binop(inst, args),
            79 => self.emit_atomic_cmpxchg(inst, args),
            80 => {
                if self.prog.stage != ShaderStage::Compute || self.multi_block {
                    return Err(DxilError::EmitError(
                        "WGSL barrier requires uniform single-block compute control flow".into(),
                    ));
                }
                let mode = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(1) as u32;
                if (mode & 0x6) != 0 {
                    self.line("storageBarrier();");
                }
                if (mode & 0x9) != 0 || mode == 0 {
                    self.line("workgroupBarrier();");
                }
                Ok(())
            }
            82 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("if ({c}) {{ discard; }}"));
                Ok(())
            }
            83..=86 => {
                if self.prog.stage != ShaderStage::Pixel || self.multi_block {
                    return Err(DxilError::EmitError(
                        "WGSL derivative ops require uniform single-block pixel control flow"
                            .into(),
                    ));
                }
                let v = vid.unwrap_or(0);
                let x = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let f = match op {
                    83 => "dpdxCoarse",
                    84 => "dpdyCoarse",
                    85 => "dpdxFine",
                    _ => "dpdyFine",
                };
                self.line(&format!("v{v} = {f}({x});"));
                Ok(())
            }
            90 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_sample_id;"));
                }
                Ok(())
            }
            91 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_cov;"));
                }
                Ok(())
            }
            93 => {
                let c = lane_char(args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32);
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_tid.{c};"));
                }
                Ok(())
            }
            94 => {
                let c = lane_char(args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32);
                if let Some(v) = vid {
                    self.line(&format!("v{v} = v_tgid.{c};"));
                }
                Ok(())
            }
            95 => {
                let c = lane_char(args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32);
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
            110..=123 | 135 | 136 => self.emit_wave_op(inst, op, args),
            218 => Err(DxilError::UnsupportedOp(
                "SM6.6 direct heap indexing (createHandleFromHeap) requires mt4-bindless MSL mode".into(),
            )),
            138 => {
                if let Some(v) = vid {
                    self.line(&format!("v{v} = 0u;"));
                }
                Ok(())
            }
            139 => self.emit_buffer_load(inst, args, true),
            140 => self.emit_buffer_store(args, true),
            162 => {
                if let Some(v) = vid {
                    let acc = self.eval_f32(*args.get(1).unwrap_or(&0))?;
                    let a0 = self.eval_f32(*args.get(2).unwrap_or(&0))?;
                    let a1 = self.eval_f32(*args.get(3).unwrap_or(&0))?;
                    let b0 = self.eval_f32(*args.get(4).unwrap_or(&0))?;
                    let b1 = self.eval_f32(*args.get(5).unwrap_or(&0))?;
                    self.line(&format!(
                        "v{v} = ((({a0}) * ({b0}) + ({a1}) * ({b1})) + ({acc}));"
                    ));
                }
                Ok(())
            }
            163 | 164 => {
                if let Some(v) = vid {
                    let acc = self.eval_u32(*args.get(1).unwrap_or(&0))?;
                    let a = self.eval_u32(*args.get(2).unwrap_or(&0))?;
                    let b = self.eval_u32(*args.get(3).unwrap_or(&0))?;
                    if op == 163 {
                        let tmp = self.next_tmp("d4i");
                        self.line(&format!("var {tmp}: i32 = bitcast<i32>({acc});"));
                        for i in 0..4u32 {
                            let sh = i * 8;
                            self.line(&format!(
                                "{tmp} += ((bitcast<i32>({a} >> {sh}u) << 24u) >> 24u) * ((bitcast<i32>({b} >> {sh}u) << 24u) >> 24u);"
                            ));
                        }
                        self.line(&format!("v{v} = bitcast<u32>({tmp});"));
                    } else {
                        let tmp = self.next_tmp("d4u");
                        self.line(&format!("var {tmp}: u32 = {acc};"));
                        for i in 0..4u32 {
                            let sh = i * 8;
                            self.line(&format!(
                                "{tmp} += (({a} >> {sh}u) & 0xFFu) * (({b} >> {sh}u) & 0xFFu);"
                            ));
                        }
                        self.line(&format!("v{v} = {tmp};"));
                    }
                }
                Ok(())
            }
            219 => {
                if let Some(v) = vid {
                    let mode = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                    let pk = self.eval_u32(*args.get(2).unwrap_or(&0))?;
                    let mut lanes = Vec::with_capacity(4);
                    for i in 0..4u32 {
                        let sh = i * 8;
                        let byte_e = format!("((({pk}) >> {sh}u) & 0xFFu)");
                        let lane = if mode == 1 {
                            byte_e
                        } else {
                            format!("bitcast<u32>((bitcast<i32>({byte_e}) << 24u) >> 24u)")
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
                            self.line(&format!("v{v} = vec4<u32>({});", lanes.join(", ")));
                        }
                    }
                }
                Ok(())
            }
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
                                let raw = self.eval_u32(c_vid)?;
                                let sv = if is_i16 {
                                    format!("((bitcast<i32>({raw}) << 16u) >> 16u)")
                                } else {
                                    format!("bitcast<i32>({raw})")
                                };
                                format!("(u32(clamp({sv}, 0, 255)) & 0xFFu)")
                            }
                            2 => {
                                let raw = self.eval_u32(c_vid)?;
                                let sv = if is_i16 {
                                    format!("((bitcast<i32>({raw}) << 16u) >> 16u)")
                                } else {
                                    format!("bitcast<i32>({raw})")
                                };
                                format!("(u32(clamp({sv}, -128, 127)) & 0xFFu)")
                            }
                            _ => format!("(({}) & 0xFFu)", self.eval_u32(c_vid)?),
                        };
                        parts.push(format!("({byte_e} << {}u)", i * 8));
                    }
                    self.line(&format!("v{v} = ({});", parts.join(" | ")));
                }
                Ok(())
            }
            other => Err(DxilError::UnsupportedOp(format!(
                "WGSL backend does not support dx.op opcode {other} ({name})"
            ))),
        }
    }

    fn emit_load_input(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let sig_id = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let col = args.get(3).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let lc = lane_char(col);
        let raw = format!("_in_{sig_id}.{lc}");
        let converted = match self.prog.module.type_of(inst.ty) {
            Some(LlvmType::Float | LlvmType::Half) => format!("bitcast<f32>({raw})"),
            Some(LlvmType::Int(1)) => format!("(({raw}) != 0u)"),
            _ => raw,
        };
        self.line(&format!("v{vid} = {converted};"));
        Ok(())
    }

    fn emit_store_output(&mut self, args: &[usize]) -> Result<(), DxilError> {
        let sig_id = args.get(1).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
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
        match elem.semantic_kind {
            DxilSemanticKind::Position => {
                let f = self.eval_f32(val_vid)?;
                self.line(&format!("mt4_out.pos.{lc} = {f};"));
            }
            DxilSemanticKind::Depth
            | DxilSemanticKind::DepthGreaterEqual
            | DxilSemanticKind::DepthLessEqual => {
                let f = self.eval_f32(val_vid)?;
                self.line(&format!("mt4_out.depth = {f};"));
            }
            DxilSemanticKind::Coverage => {
                let u = self.eval_u32(val_vid)?;
                self.line(&format!("mt4_out.coverage = {u};"));
            }
            DxilSemanticKind::Target
            | DxilSemanticKind::Arbitrary
            | DxilSemanticKind::ClipDistance
            | DxilSemanticKind::CullDistance => {
                let val_expr = if elem.comp_type.is_uint() {
                    self.eval_u32(val_vid)?
                } else if elem.comp_type.is_sint() {
                    self.eval_i32(val_vid)?
                } else {
                    self.eval_f32(val_vid)?
                };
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
        let expr = match op {
            6 => format!("abs({})", a1()?),
            7 => format!("saturate({})", a1()?),
            8 => format!("mt4_isnan({})", a1()?),
            9 => format!("mt4_isinf({})", a1()?),
            10 => format!("(!mt4_isnan({0}) && !mt4_isinf({0}))", a1()?),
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
            25 => format!("inverseSqrt({})", a1()?),
            26 => format!("round({})", a1()?),
            27 => format!("floor({})", a1()?),
            28 => format!("ceil({})", a1()?),
            29 => format!("trunc({})", a1()?),
            30 => format!("reverseBits({})", a1()?),
            31 => format!("countOneBits({})", a1()?),
            32 => format!("select(0xFFFFFFFFu, countTrailingZeros({0}), ({0}) != 0u)", a1()?),
            33 => format!("select(0xFFFFFFFFu, 31u - countLeadingZeros({0}), ({0}) != 0u)", a1()?),
            35 | 39 => format!("max({}, {})", a1()?, a2()?),
            36 | 40 => format!("min({}, {})", a1()?, a2()?),
            37 => format!(
                "bitcast<u32>(max(bitcast<i32>({}), bitcast<i32>({})))",
                a1()?,
                a2()?
            ),
            38 => format!(
                "bitcast<u32>(min(bitcast<i32>({}), bitcast<i32>({})))",
                a1()?,
                a2()?
            ),
            46 | 47 => format!("fma({}, {}, {})", a1()?, a2()?, a3()?),
            48 | 49 => format!("(({}) * ({}) + ({}))", a1()?, a2()?, a3()?),
            51 => format!(
                "mt4_ibfe({}, {}, {})",
                self.eval_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_u32(*args.get(3).unwrap_or(&0))?,
            ),
            52 => format!(
                "mt4_ubfe({}, {}, {})",
                self.eval_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_u32(*args.get(3).unwrap_or(&0))?,
            ),
            53 => format!(
                "mt4_bfi({}, {}, {}, {})",
                self.eval_u32(*args.get(1).unwrap_or(&0))?,
                self.eval_u32(*args.get(2).unwrap_or(&0))?,
                self.eval_u32(*args.get(3).unwrap_or(&0))?,
                self.eval_u32(*args.get(4).unwrap_or(&0))?,
            ),
            54 => {
                let x0 = a1()?;
                let y0 = a2()?;
                let x1 = a3()?;
                let y1 = self.eval_val(*args.get(4).unwrap_or(&0))?;
                format!("(({x0}) * ({x1}) + ({y0}) * ({y1}))")
            }
            55 => {
                let x0 = a1()?;
                let y0 = a2()?;
                let z0 = a3()?;
                let x1 = self.eval_val(*args.get(4).unwrap_or(&0))?;
                let y1 = self.eval_val(*args.get(5).unwrap_or(&0))?;
                let z1 = self.eval_val(*args.get(6).unwrap_or(&0))?;
                format!("(({x0}) * ({x1}) + ({y0}) * ({y1}) + ({z0}) * ({z1}))")
            }
            56 => {
                let x0 = a1()?;
                let y0 = a2()?;
                let z0 = a3()?;
                let w0 = self.eval_val(*args.get(4).unwrap_or(&0))?;
                let x1 = self.eval_val(*args.get(5).unwrap_or(&0))?;
                let y1 = self.eval_val(*args.get(6).unwrap_or(&0))?;
                let z1 = self.eval_val(*args.get(7).unwrap_or(&0))?;
                let w1 = self.eval_val(*args.get(8).unwrap_or(&0))?;
                format!("(({x0}) * ({x1}) + ({y0}) * ({y1}) + ({z0}) * ({z1}) + ({w0}) * ({w1}))")
            }
            130 => format!("mt4_f32tof16(f32({}))", a1()?),
            131 => format!("mt4_f16tof32({})", self.eval_u32(*args.get(1).unwrap_or(&0))?),
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "WGSL dx.op math {other}"
                )));
            }
        };
        self.line(&format!("v{vid} = {expr};"));
        Ok(())
    }

    fn cast_u32_to_ty(&self, expr: &str, ty_id: usize) -> Result<String, DxilError> {
        Ok(match self.prog.module.type_of(ty_id) {
            Some(LlvmType::Float | LlvmType::Half) => format!("bitcast<f32>({expr})"),
            Some(LlvmType::Int(1)) => format!("(({expr}) != 0u)"),
            Some(LlvmType::Int(8)) => format!("(({expr}) & 0xFFu)"),
            Some(LlvmType::Int(16)) => format!("(({expr}) & 0xFFFFu)"),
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
        for (i, &ft) in fields.iter().enumerate() {
            if i < 4 {
                let lc = lane_char(i as u32);
                let conv = self.cast_u32_to_ty(&format!("{u4_name}.{lc}"), ft)?;
                self.line(&format!("v{vid}.f{i} = {conv};"));
            } else {
                let z = self.zero_val(ft)?;
                self.line(&format!("v{vid}.f{i} = {z};"));
            }
        }
        Ok(())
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
        let (_, entry) = self.resolve_handle(handle_vid)?;
        let idx_e = self.eval_u32(off_vid)?;
        let max_row = entry.cb_vec4s.saturating_sub(1);
        let is_struct = matches!(self.prog.module.type_of(inst.ty), Some(LlvmType::Struct { .. }));

        if is_legacy {
            let tmp = self.next_tmp("cb");
            self.line(&format!(
                "let {tmp} = {}.data[min({idx_e}, {max_row}u)];",
                entry.name
            ));
            if is_struct {
                self.emit_pack_struct_from_u4(vid, inst.ty, &tmp)?;
            } else {
                let conv = self.cast_u32_to_ty(&format!("{tmp}.x"), inst.ty)?;
                self.line(&format!("v{vid} = {conv};"));
            }
        } else {
            let tmp_w = self.next_tmp("cbw");
            self.line(&format!(
                "let {tmp_w} = {}.data[min(({idx_e}) >> 4u, {max_row}u)][(({idx_e}) >> 2u) & 3u];",
                entry.name
            ));
            let conv = self.cast_u32_to_ty(&tmp_w, inst.ty)?;
            self.line(&format!("v{vid} = {conv};"));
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
        let c0 = self.eval_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = args
            .get(3)
            .map(|&a| self.eval_u32(a))
            .transpose()?
            .unwrap_or_else(|| "0u".into());
        let mask = if is_raw_op {
            args.get(4).and_then(|&a| self.const_u64(a)).unwrap_or(0xF) as u32
        } else {
            0xF
        };
        let (info, entry) = self.resolve_handle(handle_vid)?;
        let base_w = match info.shape {
            DxilResourceShape::StructuredBuffer if info.struct_stride > 0 => {
                let sw = info.struct_stride.max(4) / 4;
                format!("(({c0}) * {sw}u + (({c1}) >> 2u))")
            }
            DxilResourceShape::TypedBuffer => format!("({c0})"),
            _ => format!("(({c0}) >> 2u)"),
        };
        let tmp = self.next_tmp("bl");
        self.line(&format!("var {tmp}: vec4<u32> = vec4<u32>(0u);"));
        for lane in 0..4u32 {
            if (mask & (1 << lane)) != 0 {
                let lc = lane_char(lane);
                let expr = if entry.is_atomic_buf {
                    format!("atomicLoad(&{}[{base_w} + {lane}u])", entry.name)
                } else {
                    format!("{}[{base_w} + {lane}u]", entry.name)
                };
                self.line(&format!("{tmp}.{lc} = {expr};"));
            }
        }
        self.emit_pack_struct_from_u4(vid, inst.ty, &tmp)?;
        Ok(())
    }

    fn emit_buffer_store(&mut self, args: &[usize], is_raw_op: bool) -> Result<(), DxilError> {
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = args
            .get(3)
            .map(|&a| self.eval_u32(a))
            .transpose()?
            .unwrap_or_else(|| "0u".into());
        let mask = args.get(8).and_then(|&a| self.const_u64(a)).unwrap_or(0xF) as u32;
        let _ = is_raw_op;
        let (info, entry) = self.resolve_handle(handle_vid)?;
        let base_w = match info.shape {
            DxilResourceShape::StructuredBuffer if info.struct_stride > 0 => {
                let sw = info.struct_stride.max(4) / 4;
                format!("(({c0}) * {sw}u + (({c1}) >> 2u))")
            }
            DxilResourceShape::TypedBuffer => format!("({c0})"),
            _ => format!("(({c0}) >> 2u)"),
        };
        for lane in 0..4u32 {
            if (mask & (1 << lane)) != 0 {
                let val = self.eval_u32(*args.get(4 + lane as usize).unwrap_or(&0))?;
                if entry.is_atomic_buf {
                    self.line(&format!(
                        "atomicStore(&{}[{base_w} + {lane}u], {val});",
                        entry.name
                    ));
                } else {
                    self.line(&format!("{}[{base_w} + {lane}u] = {val};", entry.name));
                }
            }
        }
        Ok(())
    }

    fn emit_atomic_binop(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id;
        let handle_vid = *args.get(1).unwrap_or(&0);
        let atomic_op = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0) as u32;
        let c0 = self.eval_u32(*args.get(3).unwrap_or(&0))?;
        let c1 = self.eval_u32(*args.get(4).unwrap_or(&0))?;
        let val = self.eval_u32(*args.get(6).unwrap_or(&0))?;
        let (info, entry) = self.resolve_handle(handle_vid)?;
        if !is_buffer_shape(info.shape) {
            return Err(DxilError::EmitError(
                "WGSL backend does not support texture UAV atomics".into(),
            ));
        }
        let word_idx = match info.shape {
            DxilResourceShape::StructuredBuffer if info.struct_stride > 0 => {
                let sw = info.struct_stride.max(4) / 4;
                format!("(({c0}) * {sw}u + (({c1}) >> 2u))")
            }
            DxilResourceShape::TypedBuffer => format!("({c0})"),
            _ => format!("(({c0}) >> 2u)"),
        };
        let old_var = self.next_tmp("old");
        match atomic_op {
            0..=3 | 6..=8 => {
                let f = match atomic_op {
                    0 => "atomicAdd",
                    1 => "atomicAnd",
                    2 => "atomicOr",
                    3 => "atomicXor",
                    6 => "atomicMin",
                    7 => "atomicMax",
                    _ => "atomicExchange",
                };
                self.line(&format!("let {old_var} = {f}(&{}[{word_idx}], {val});", entry.name));
            }
            4 | 5 => {
                let cmp_op = if atomic_op == 4 { "<" } else { ">" };
                let idx_v = self.next_tmp("ai");
                let cur_v = self.next_tmp("ac");
                let desired_v = self.next_tmp("ad");
                let res_v = self.next_tmp("ar");
                self.line(&format!("let {idx_v} = {word_idx};"));
                self.line(&format!("var {cur_v} = atomicLoad(&{}[{idx_v}]);", entry.name));
                self.line(&format!("var {old_var} = {cur_v};"));
                self.line("loop {");
                self.indent += 1;
                self.line(&format!(
                    "let {desired_v} = select({cur_v}, {val}, bitcast<i32>({val}) {cmp_op} bitcast<i32>({cur_v}));"
                ));
                self.line(&format!(
                    "let {res_v} = atomicCompareExchangeWeak(&{}[{idx_v}], {cur_v}, {desired_v});",
                    entry.name
                ));
                self.line(&format!("{old_var} = {res_v}.old_value;"));
                self.line(&format!("if ({res_v}.exchanged || {res_v}.old_value == {cur_v}) {{ break; }}"));
                self.line(&format!("{cur_v} = {res_v}.old_value;"));
                self.indent -= 1;
                self.line("}");
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "WGSL dx.op.atomicBinOp {other}"
                )));
            }
        }
        if let Some(v) = vid {
            let conv = self.cast_u32_to_ty(&old_var, inst.ty)?;
            self.line(&format!("v{v} = {conv};"));
        }
        Ok(())
    }

    fn emit_atomic_cmpxchg(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id;
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_u32(*args.get(2).unwrap_or(&0))?;
        let c1 = self.eval_u32(*args.get(3).unwrap_or(&0))?;
        let cmp = self.eval_u32(*args.get(5).unwrap_or(&0))?;
        let new_val = self.eval_u32(*args.get(6).unwrap_or(&0))?;
        let (info, entry) = self.resolve_handle(handle_vid)?;
        if !is_buffer_shape(info.shape) {
            return Err(DxilError::EmitError(
                "WGSL backend does not support texture UAV atomics".into(),
            ));
        }
        let word_idx = match info.shape {
            DxilResourceShape::StructuredBuffer if info.struct_stride > 0 => {
                let sw = info.struct_stride.max(4) / 4;
                format!("(({c0}) * {sw}u + (({c1}) >> 2u))")
            }
            DxilResourceShape::TypedBuffer => format!("({c0})"),
            _ => format!("(({c0}) >> 2u)"),
        };
        let old_var = self.next_tmp("cas");
        self.line(&format!(
            "let {old_var} = atomicCompareExchangeWeak(&{}[{word_idx}], {cmp}, {new_val}).old_value;",
            entry.name
        ));
        if let Some(v) = vid {
            let conv = self.cast_u32_to_ty(&old_var, inst.ty)?;
            self.line(&format!("v{v} = {conv};"));
        }
        Ok(())
    }

    fn emit_sample(&mut self, inst: &Inst, op: u32, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let samp_vid = *args.get(2).unwrap_or(&0);
        let (info, tex) = self.resolve_handle(handle_vid)?;
        let (_, smp) = self.resolve_handle(samp_vid)?;
        let f0 = self.arg_f32(args, 3)?;
        let f1 = self.arg_f32(args, 4)?;
        let f2 = self.arg_f32(args, 5)?;
        let f3 = self.arg_f32(args, 6)?;
        let coord = match info.shape {
            DxilResourceShape::Texture1D => f0,
            DxilResourceShape::Texture2D => format!("vec2<f32>({f0}, {f1})"),
            DxilResourceShape::Texture2DArray => {
                format!("vec2<f32>({f0}, {f1}), i32(max(0.0, round({f2})))")
            }
            DxilResourceShape::Texture3D | DxilResourceShape::TextureCube => {
                format!("vec3<f32>({f0}, {f1}, {f2})")
            }
            DxilResourceShape::TextureCubeArray => {
                format!("vec3<f32>({f0}, {f1}, {f2}), i32(max(0.0, round({f3})))")
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "WGSL sample on {other:?}"
                )));
            }
        };
        let force_level = self.prog.stage != ShaderStage::Pixel || self.multi_block;
        let call = match op {
            60 => {
                if force_level {
                    format!("bitcast<vec4<u32>>(textureSampleLevel({}, {}, {coord}, 0.0))", tex.name, smp.name)
                } else {
                    format!("bitcast<vec4<u32>>(textureSample({}, {}, {coord}))", tex.name, smp.name)
                }
            }
            61 => {
                if force_level {
                    return Err(DxilError::EmitError(
                        "WGSL textureSampleBias requires uniform single-block pixel control flow".into(),
                    ));
                }
                let bias = self.eval_f32(*args.get(10).unwrap_or(&0))?;
                format!("bitcast<vec4<u32>>(textureSampleBias({}, {}, {coord}, {bias}))", tex.name, smp.name)
            }
            62 => {
                let lod = self.eval_f32(*args.get(10).unwrap_or(&0))?;
                format!("bitcast<vec4<u32>>(textureSampleLevel({}, {}, {coord}, {lod}))", tex.name, smp.name)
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
                        format!("vec2<f32>({dx0}, {dx1}), vec2<f32>({dy0}, {dy1})")
                    }
                    _ => {
                        format!("vec3<f32>({dx0}, {dx1}, {dx2}), vec3<f32>({dy0}, {dy1}, {dy2})")
                    }
                };
                format!("bitcast<vec4<u32>>(textureSampleGrad({}, {}, {coord}, {grad}))", tex.name, smp.name)
            }
            64 => {
                let cmp = self.eval_f32(*args.get(10).unwrap_or(&0))?;
                if force_level {
                    format!("bitcast<vec4<u32>>(vec4<f32>(textureSampleCompareLevel({}, {}, {coord}, {cmp})))", tex.name, smp.name)
                } else {
                    format!("bitcast<vec4<u32>>(vec4<f32>(textureSampleCompare({}, {}, {coord}, {cmp})))", tex.name, smp.name)
                }
            }
            65 => {
                let cmp = self.eval_f32(*args.get(10).unwrap_or(&0))?;
                format!("bitcast<vec4<u32>>(vec4<f32>(textureSampleCompareLevel({}, {}, {coord}, {cmp})))", tex.name, smp.name)
            }
            _ => unreachable!(),
        };
        let tmp = self.next_tmp("smp");
        self.line(&format!("let {tmp} = {call};"));
        self.emit_pack_struct_from_u4(vid, inst.ty, &tmp)?;
        Ok(())
    }

    fn emit_wave_op(&mut self, inst: &Inst, op: u32, args: &[usize]) -> Result<(), DxilError> {
        let Some(vid) = inst.value_id else {
            return Ok(());
        };
        let is_fp = matches!(
            self.prog.module.type_of(inst.ty),
            Some(LlvmType::Float | LlvmType::Half | LlvmType::Double)
        );
        match op {
            110 => self.line(&format!("v{vid} = (v_sg_id == 0u);")),
            111 => self.line(&format!("v{vid} = v_sg_id;")),
            112 => self.line(&format!("v{vid} = v_sg_size;")),
            113 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = subgroupAny({c});"));
            }
            114 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = subgroupAll({c});"));
            }
            115 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = subgroupAll(({v}) == subgroupBroadcastFirst({v}));"));
            }
            116 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                if matches!(self.prog.module.type_of(inst.ty), Some(LlvmType::Struct { .. })) {
                    self.line(&format!(
                        "{{ let _bm = subgroupBallot({c}); v{vid}.f0 = _bm.x; v{vid}.f1 = _bm.y; v{vid}.f2 = _bm.z; v{vid}.f3 = _bm.w; }}"
                    ));
                } else {
                    self.line(&format!("v{vid} = subgroupBallot({c});"));
                }
            }
            117 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let lane_vid = *args.get(2).unwrap_or(&0);
                if let Some(c) = self.const_u64(lane_vid) {
                    self.line(&format!("v{vid} = subgroupBroadcast({v}, {c}u);"));
                } else {
                    let lane = self.eval_u32(lane_vid)?;
                    self.line(&format!("v{vid} = subgroupShuffle({v}, {lane});"));
                }
            }
            118 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = subgroupBroadcastFirst({v});"));
            }
            119 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let wop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let signed = args.get(3).and_then(|&a| self.const_u64(a)).unwrap_or(0) == 0;
                let func = match wop {
                    0 => "subgroupAdd",
                    1 => "subgroupMul",
                    2 => "subgroupMin",
                    3 => "subgroupMax",
                    _ => return Err(DxilError::UnsupportedOp(format!("WGSL WaveActiveOp kind {wop}"))),
                };
                if !is_fp && signed {
                    self.line(&format!("v{vid} = bitcast<u32>({func}(bitcast<i32>({v})));"));
                } else {
                    self.line(&format!("v{vid} = {func}({v});"));
                }
            }
            120 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let bop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let func = match bop {
                    0 => "subgroupAnd",
                    1 => "subgroupOr",
                    2 => "subgroupXor",
                    _ => return Err(DxilError::UnsupportedOp(format!("WGSL WaveActiveBit kind {bop}"))),
                };
                self.line(&format!("v{vid} = {func}({v});"));
            }
            121 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let pop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let func = match pop {
                    0 => "subgroupExclusiveAdd",
                    1 => "subgroupExclusiveMul",
                    _ => return Err(DxilError::UnsupportedOp(format!("WGSL WavePrefixOp kind {pop}"))),
                };
                self.line(&format!("v{vid} = {func}({v});"));
            }
            122 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let lane = self.eval_u32(*args.get(2).unwrap_or(&0))?;
                self.line(&format!("v{vid} = quadBroadcast({v}, {lane});"));
            }
            123 => {
                let v = self.eval_val(*args.get(1).unwrap_or(&0))?;
                let qop = args.get(2).and_then(|&a| self.const_u64(a)).unwrap_or(0);
                let func = match qop {
                    0 => "quadSwapX",
                    1 => "quadSwapY",
                    2 => "quadSwapDiagonal",
                    _ => return Err(DxilError::UnsupportedOp(format!("WGSL QuadOp kind {qop}"))),
                };
                self.line(&format!("v{vid} = {func}({v});"));
            }
            135 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!(
                    "{{ let _bm = subgroupBallot({c}); v{vid} = countOneBits(_bm.x) + countOneBits(_bm.y) + countOneBits(_bm.z) + countOneBits(_bm.w); }}"
                ));
            }
            136 => {
                let c = self.eval_val(*args.get(1).unwrap_or(&0))?;
                self.line(&format!("v{vid} = subgroupExclusiveAdd(select(0u, 1u, {c}));"));
            }
            other => return Err(DxilError::UnsupportedOp(format!("WGSL dx.op wave {other}"))),
        }
        Ok(())
    }

    fn emit_texture_load(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let mip = self.eval_i32(*args.get(2).unwrap_or(&0))?;
        let c0 = self.eval_i32(*args.get(3).unwrap_or(&0))?;
        let c1 = self.eval_i32(*args.get(4).unwrap_or(&0))?;
        let c2 = self.eval_i32(*args.get(5).unwrap_or(&0))?;
        let (info, tex) = self.resolve_handle(handle_vid)?;
        let is_uav = info.class == DxilResourceClass::Uav;
        let call = match info.shape {
            DxilResourceShape::Texture1D => {
                if is_uav {
                    format!("textureLoad({}, {c0})", tex.name)
                } else {
                    format!("textureLoad({}, {c0}, {mip})", tex.name)
                }
            }
            DxilResourceShape::Texture2D | DxilResourceShape::Texture2DMS => {
                if is_uav {
                    format!("textureLoad({}, vec2<i32>({c0}, {c1}))", tex.name)
                } else {
                    format!("textureLoad({}, vec2<i32>({c0}, {c1}), {mip})", tex.name)
                }
            }
            DxilResourceShape::Texture2DArray => {
                if is_uav {
                    format!("textureLoad({}, vec2<i32>({c0}, {c1}), {c2})", tex.name)
                } else {
                    format!("textureLoad({}, vec2<i32>({c0}, {c1}), {c2}, {mip})", tex.name)
                }
            }
            DxilResourceShape::Texture3D => {
                if is_uav {
                    format!("textureLoad({}, vec3<i32>({c0}, {c1}, {c2}))", tex.name)
                } else {
                    format!("textureLoad({}, vec3<i32>({c0}, {c1}, {c2}), {mip})", tex.name)
                }
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "WGSL textureLoad on {other:?}"
                )));
            }
        };
        let tmp = self.next_tmp("tl");
        let is_depth = tex.wgsl_kind == WgslBindingKind::DepthTexture;
        if is_depth {
            self.line(&format!("let {tmp} = bitcast<vec4<u32>>(vec4<f32>({call}));"));
        } else {
            self.line(&format!("let {tmp} = bitcast<vec4<u32>>({call});"));
        }
        self.emit_pack_struct_from_u4(vid, inst.ty, &tmp)?;
        Ok(())
    }

    fn emit_texture_store(&mut self, args: &[usize]) -> Result<(), DxilError> {
        let handle_vid = *args.get(1).unwrap_or(&0);
        let c0 = self.eval_i32(*args.get(2).unwrap_or(&0))?;
        let c1 = self.eval_i32(*args.get(3).unwrap_or(&0))?;
        let c2 = self.eval_i32(*args.get(4).unwrap_or(&0))?;
        let (info, tex) = self.resolve_handle(handle_vid)?;
        let vec_expr = if info.comp_type.is_uint() {
            format!(
                "vec4<u32>({}, {}, {}, {})",
                self.eval_u32(*args.get(5).unwrap_or(&0))?,
                self.eval_u32(*args.get(6).unwrap_or(&0))?,
                self.eval_u32(*args.get(7).unwrap_or(&0))?,
                self.eval_u32(*args.get(8).unwrap_or(&0))?
            )
        } else if info.comp_type.is_sint() {
            format!(
                "vec4<i32>({}, {}, {}, {})",
                self.eval_i32(*args.get(5).unwrap_or(&0))?,
                self.eval_i32(*args.get(6).unwrap_or(&0))?,
                self.eval_i32(*args.get(7).unwrap_or(&0))?,
                self.eval_i32(*args.get(8).unwrap_or(&0))?
            )
        } else {
            format!(
                "vec4<f32>({}, {}, {}, {})",
                self.eval_f32(*args.get(5).unwrap_or(&0))?,
                self.eval_f32(*args.get(6).unwrap_or(&0))?,
                self.eval_f32(*args.get(7).unwrap_or(&0))?,
                self.eval_f32(*args.get(8).unwrap_or(&0))?
            )
        };
        let stmt = match info.shape {
            DxilResourceShape::Texture1D => {
                format!("textureStore({}, {c0}, {vec_expr});", tex.name)
            }
            DxilResourceShape::Texture2D => {
                format!("textureStore({}, vec2<i32>({c0}, {c1}), {vec_expr});", tex.name)
            }
            DxilResourceShape::Texture2DArray => {
                format!("textureStore({}, vec2<i32>({c0}, {c1}), {c2}, {vec_expr});", tex.name)
            }
            DxilResourceShape::Texture3D => {
                format!("textureStore({}, vec3<i32>({c0}, {c1}, {c2}), {vec_expr});", tex.name)
            }
            other => {
                return Err(DxilError::UnsupportedOp(format!(
                    "WGSL textureStore on {other:?}"
                )));
            }
        };
        self.line(&stmt);
        Ok(())
    }

    fn emit_get_dimensions(&mut self, inst: &Inst, args: &[usize]) -> Result<(), DxilError> {
        let vid = inst.value_id.unwrap_or(0);
        let handle_vid = *args.get(1).unwrap_or(&0);
        let (info, entry) = self.resolve_handle(handle_vid)?;
        let tmp = self.next_tmp("dim");
        match info.shape {
            DxilResourceShape::RawBuffer | DxilResourceShape::StructuredBuffer => {
                let len_expr = if info.shape == DxilResourceShape::StructuredBuffer
                    && info.struct_stride > 0
                {
                    let sw = info.struct_stride.max(4) / 4;
                    format!("(arrayLength(&{}) / {sw}u)", entry.name)
                } else {
                    format!("(arrayLength(&{}) * 4u)", entry.name)
                };
                self.line(&format!("let {tmp} = vec4<u32>({len_expr}, 0u, 0u, 0u);"));
            }
            DxilResourceShape::Texture2D => {
                if matches!(
                    entry.wgsl_kind,
                    WgslBindingKind::StorageTextureWrite | WgslBindingKind::StorageTextureReadWrite
                ) {
                    self.line(&format!(
                        "let {tmp} = vec4<u32>(textureDimensions({}), 0u, 1u);",
                        entry.name
                    ));
                } else {
                    self.line(&format!(
                        "let {tmp} = vec4<u32>(textureDimensions({}), 0u, textureNumLevels({}));",
                        entry.name, entry.name
                    ));
                }
            }
            DxilResourceShape::Texture3D => {
                if matches!(
                    entry.wgsl_kind,
                    WgslBindingKind::StorageTextureWrite | WgslBindingKind::StorageTextureReadWrite
                ) {
                    self.line(&format!(
                        "let {tmp} = vec4<u32>(textureDimensions({}), 1u);",
                        entry.name
                    ));
                } else {
                    self.line(&format!(
                        "let {tmp} = vec4<u32>(textureDimensions({}), textureNumLevels({}));",
                        entry.name, entry.name
                    ));
                }
            }
            _ => {
                self.line(&format!("let {tmp} = vec4<u32>(0u);"));
            }
        }
        self.emit_pack_struct_from_u4(vid, inst.ty, &tmp)?;
        Ok(())
    }
}
