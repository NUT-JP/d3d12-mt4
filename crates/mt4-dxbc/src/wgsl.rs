//! Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, pure-Rust translator from Direct3D
//! DXBC Shader Model 4.0 / 5.0 / 5.1 bytecode to WebGPU Shading Language (WGSL).

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::container::{DxbcContainer, ShaderStage, SigComponentType, SystemValue};
use crate::sm5::{
    Instruction, Opcode, Operand, OperandIndex, OperandModifier, OperandType, ResourceDim,
    ReturnType, Sm5Program,
};
use crate::{DescType, DxbcError};

/// WebGPU resource binding category emitted for a WGSL `@group(0) @binding(N)` declaration.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WgslBindingKind {
    UniformBuffer,
    StorageBufferReadOnly,
    StorageBufferReadWrite,
    Texture,
    DepthTexture,
    StorageTextureWrite,
    StorageTextureReadWrite,
    Sampler,
    ComparisonSampler,
}

/// Reflected mapping from a Direct3D shader register to a WGSL `@group(0) @binding(N)` slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgslBinding {
    pub kind: DescType,
    pub shader_register: u32,
    pub register_space: u32,
    pub wgsl_group: u32,
    pub wgsl_binding: u32,
    pub wgsl_kind: WgslBindingKind,
    pub wgsl_name: String,
}

/// Output of [`translate_dxbc_to_wgsl`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgslDxbcTranslation {
    pub wgsl_source: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub threads_per_threadgroup: [u32; 3],
    pub bindings: Vec<WgslBinding>,
}

/// Translates a DXBC Shader Model 4.0/5.0/5.1 binary blob to WGSL.
pub fn translate_dxbc_to_wgsl(bytes: &[u8]) -> Result<WgslDxbcTranslation, DxbcError> {
    let container = DxbcContainer::parse(bytes)?;
    let prog = Sm5Program::decode(container.shader_words())?;
    emit_wgsl(&container, &prog)
}

#[derive(Clone, Debug)]
struct ResEntry {
    binding: u32,
    name: String,
    wgsl_kind: WgslBindingKind,
    dim: ResourceDim,
    ret: ReturnType,
    byte_stride: u32,
    is_atomic_buf: bool,
    cb_vec4s: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CfBlock {
    If { seen_else: bool },
    Loop,
    Switch { in_case: bool, has_default: bool },
}

fn need_ops(ops: &[Operand], n: usize) -> Result<(), DxbcError> {
    if ops.len() < n {
        return Err(DxbcError::DecodeError("truncated instruction operands".into()));
    }
    Ok(())
}

/// Emits WGSL source from an already-decoded DXBC container and SM4/5 program.
pub fn emit_wgsl(
    container: &DxbcContainer,
    prog: &Sm5Program,
) -> Result<WgslDxbcTranslation, DxbcError> {
    match prog.stage {
        ShaderStage::Compute | ShaderStage::Vertex | ShaderStage::Pixel => {}
        other => return Err(DxbcError::UnsupportedStage(other)),
    }

    let mut atomic_uavs = BTreeSet::new();
    let mut atomic_tgsms = BTreeSet::new();
    let mut counter_uavs = BTreeSet::new();
    let mut rw_uav_textures = BTreeSet::new();
    let mut depth_srvs = BTreeSet::new();
    let mut cmp_samplers = BTreeSet::new();

    for inst in &prog.instructions {
        match inst.opcode {
            Opcode::LdUavTyped => {
                if let Some(uav) = inst
                    .operands
                    .iter()
                    .find(|o| o.kind == OperandType::UnorderedAccessView)
                {
                    if let Some(id) = uav.indices.first().and_then(|i| i.as_imm()) {
                        rw_uav_textures.insert(id);
                    }
                }
            }
            Opcode::ImmAtomicAlloc | Opcode::ImmAtomicConsume => {
                for op in &inst.operands {
                    if op.kind == OperandType::UnorderedAccessView {
                        if let Some(id) = op.indices.first().and_then(|i| i.as_imm()) {
                            counter_uavs.insert(id);
                        }
                    }
                }
            }
            Opcode::AtomicAnd
            | Opcode::AtomicOr
            | Opcode::AtomicXor
            | Opcode::AtomicCmpStore
            | Opcode::AtomicIAdd
            | Opcode::AtomicIMax
            | Opcode::AtomicIMin
            | Opcode::AtomicUMax
            | Opcode::AtomicUMin
            | Opcode::ImmAtomicIAdd
            | Opcode::ImmAtomicAnd
            | Opcode::ImmAtomicOr
            | Opcode::ImmAtomicXor
            | Opcode::ImmAtomicExch
            | Opcode::ImmAtomicCmpExch
            | Opcode::ImmAtomicIMax
            | Opcode::ImmAtomicIMin
            | Opcode::ImmAtomicUMax
            | Opcode::ImmAtomicUMin => {
                for op in &inst.operands {
                    if op.kind == OperandType::UnorderedAccessView {
                        if let Some(id) = op.indices.first().and_then(|i| i.as_imm()) {
                            atomic_uavs.insert(id);
                        }
                    } else if op.kind == OperandType::ThreadGroupSharedMemory {
                        if let Some(id) = op.indices.first().and_then(|i| i.as_imm()) {
                            atomic_tgsms.insert(id);
                        }
                    }
                }
            }
            Opcode::SampleC | Opcode::SampleCLz | Opcode::Gather4C | Opcode::Gather4PoC => {
                if let Some(tex) = inst
                    .operands
                    .iter()
                    .find(|o| o.kind == OperandType::Resource)
                {
                    if let Some(id) = tex.indices.first().and_then(|i| i.as_imm()) {
                        depth_srvs.insert(id);
                    }
                }
                if let Some(smp) = inst
                    .operands
                    .iter()
                    .find(|o| o.kind == OperandType::Sampler)
                {
                    if let Some(id) = smp.indices.first().and_then(|i| i.as_imm()) {
                        cmp_samplers.insert(id);
                    }
                }
            }
            _ => {}
        }
    }

    let mut bindings = Vec::new();
    let mut res_map: BTreeMap<(DescType, u32), ResEntry> = BTreeMap::new();
    let mut next_binding = 0u32;

    let mut cb_list = prog.cbuffers.clone();
    cb_list.sort_by_key(|c| (c.space, c.lower_bound, c.id));
    for cb in cb_list {
        if cb.lower_bound != cb.upper_bound {
            return Err(DxbcError::EmitError(
                "WGSL backend does not support unbounded or arrayed constant buffers".into(),
            ));
        }
        let b = next_binding;
        next_binding += 1;
        let name = if cb.space == 0 {
            format!("cb{}", cb.lower_bound)
        } else {
            format!("cb{}_sp{}", cb.lower_bound, cb.space)
        };
        let cb_vec4s = cb.size_vec4s.max(1);
        bindings.push(WgslBinding {
            kind: DescType::Cbv,
            shader_register: cb.lower_bound,
            register_space: cb.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind: WgslBindingKind::UniformBuffer,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            (DescType::Cbv, cb.id),
            ResEntry {
                binding: b,
                name,
                wgsl_kind: WgslBindingKind::UniformBuffer,
                dim: ResourceDim::Buffer,
                ret: ReturnType::Float,
                byte_stride: 16,
                is_atomic_buf: false,
                cb_vec4s,
            },
        );
    }

    let mut srv_list = prog.srvs.clone();
    srv_list.sort_by_key(|r| (r.space, r.lower_bound, r.id));
    for srv in srv_list {
        if srv.lower_bound != srv.upper_bound {
            return Err(DxbcError::EmitError(
                "WGSL backend does not support unbounded or arrayed SRVs".into(),
            ));
        }
        let b = next_binding;
        next_binding += 1;
        let name = if srv.space == 0 {
            format!("t{}", srv.lower_bound)
        } else {
            format!("t{}_sp{}", srv.lower_bound, srv.space)
        };
        let is_buf = matches!(
            srv.dim,
            ResourceDim::Buffer | ResourceDim::RawBuffer | ResourceDim::StructuredBuffer
        );
        let wgsl_kind = if is_buf {
            WgslBindingKind::StorageBufferReadOnly
        } else if depth_srvs.contains(&srv.id) {
            WgslBindingKind::DepthTexture
        } else {
            WgslBindingKind::Texture
        };
        bindings.push(WgslBinding {
            kind: DescType::Srv,
            shader_register: srv.lower_bound,
            register_space: srv.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            (DescType::Srv, srv.id),
            ResEntry {
                binding: b,
                name,
                wgsl_kind,
                dim: srv.dim,
                ret: srv.return_type,
                byte_stride: srv.byte_stride,
                is_atomic_buf: false,
                cb_vec4s: 0,
            },
        );
    }

    let mut uav_list = prog.uavs.clone();
    uav_list.sort_by_key(|r| (r.space, r.lower_bound, r.id));
    for uav in uav_list {
        if uav.lower_bound != uav.upper_bound {
            return Err(DxbcError::EmitError(
                "WGSL backend does not support unbounded or arrayed UAVs".into(),
            ));
        }
        if counter_uavs.contains(&uav.id) {
            return Err(DxbcError::EmitError(format!(
                "WGSL backend does not support UAV counter operations on u{}",
                uav.lower_bound
            )));
        }
        let b = next_binding;
        next_binding += 1;
        let name = if uav.space == 0 {
            format!("u{}", uav.lower_bound)
        } else {
            format!("u{}_sp{}", uav.lower_bound, uav.space)
        };
        let is_buf = matches!(
            uav.dim,
            ResourceDim::Buffer | ResourceDim::RawBuffer | ResourceDim::StructuredBuffer
        );
        let is_atomic_buf = is_buf && atomic_uavs.contains(&uav.id);
        let wgsl_kind = if is_buf {
            WgslBindingKind::StorageBufferReadWrite
        } else if rw_uav_textures.contains(&uav.id) {
            WgslBindingKind::StorageTextureReadWrite
        } else {
            WgslBindingKind::StorageTextureWrite
        };
        bindings.push(WgslBinding {
            kind: DescType::Uav,
            shader_register: uav.lower_bound,
            register_space: uav.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            (DescType::Uav, uav.id),
            ResEntry {
                binding: b,
                name,
                wgsl_kind,
                dim: uav.dim,
                ret: uav.return_type,
                byte_stride: uav.byte_stride,
                is_atomic_buf,
                cb_vec4s: 0,
            },
        );
    }

    let mut smp_list = prog.samplers.clone();
    smp_list.sort_by_key(|s| (s.space, s.lower_bound, s.id));
    for smp in smp_list {
        if smp.lower_bound != smp.upper_bound {
            return Err(DxbcError::EmitError(
                "WGSL backend does not support unbounded or arrayed samplers".into(),
            ));
        }
        let b = next_binding;
        next_binding += 1;
        let name = if smp.space == 0 {
            format!("s{}", smp.lower_bound)
        } else {
            format!("s{}_sp{}", smp.lower_bound, smp.space)
        };
        let wgsl_kind = if smp.is_comparison || cmp_samplers.contains(&smp.id) {
            WgslBindingKind::ComparisonSampler
        } else {
            WgslBindingKind::Sampler
        };
        bindings.push(WgslBinding {
            kind: DescType::Sampler,
            shader_register: smp.lower_bound,
            register_space: smp.space,
            wgsl_group: 0,
            wgsl_binding: b,
            wgsl_kind,
            wgsl_name: name.clone(),
        });
        res_map.insert(
            (DescType::Sampler, smp.id),
            ResEntry {
                binding: b,
                name,
                wgsl_kind,
                dim: ResourceDim::Unknown,
                ret: ReturnType::Unknown,
                byte_stride: 0,
                is_atomic_buf: false,
                cb_vec4s: 0,
            },
        );
    }

    let mut em = WgslEmitter {
        container,
        prog,
        res_map,
        atomic_tgsms,
        out: String::with_capacity(4096),
        indent: 0,
        control_depth: 0,
        cf_stack: Vec::new(),
        tmp_counter: 0,
        max_input_reg: compute_max_reg(
            container.inputs.iter().map(|e| e.register),
            prog.inputs.iter().filter_map(|d| d.register),
        ),
        max_output_reg: compute_max_reg(
            container.outputs.iter().map(|e| e.register),
            prog.outputs.iter().filter_map(|d| d.register),
        ),
        entry_point: match prog.stage {
            ShaderStage::Compute => "main_cs",
            ShaderStage::Vertex => "main_vs",
            ShaderStage::Pixel => "main_ps",
            _ => unreachable!(),
        },
        uses_tid: false,
        uses_tgid: false,
        uses_gtid: false,
        uses_gidx: false,
        uses_vid: false,
        uses_iid: false,
        ret_stmt: "return;".to_string(),
    };

    em.emit_module()?;

    Ok(WgslDxbcTranslation {
        wgsl_source: em.out,
        entry_point: em.entry_point.to_string(),
        stage: prog.stage,
        threads_per_threadgroup: if prog.stage == ShaderStage::Compute {
            [
                prog.thread_group[0].max(1),
                prog.thread_group[1].max(1),
                prog.thread_group[2].max(1),
            ]
        } else {
            prog.thread_group
        },
        bindings,
    })
}

fn compute_max_reg(
    sig_regs: impl Iterator<Item = u32>,
    decl_regs: impl Iterator<Item = u32>,
) -> usize {
    let mut count = 0usize;
    for r in sig_regs.chain(decl_regs) {
        if r < 64 {
            count = count.max(r as usize + 1);
        }
    }
    count
}

fn lane_ch(i: usize) -> char {
    match i & 3 {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

fn comp_ty_to_wgsl(ct: SigComponentType) -> &'static str {
    match ct {
        SigComponentType::Uint32 => "u32",
        SigComponentType::Sint32 => "i32",
        SigComponentType::Float32 | SigComponentType::Unknown => "f32",
    }
}

fn wgsl_tex_elem_ty(ret: ReturnType) -> &'static str {
    match ret {
        ReturnType::Uint => "u32",
        ReturnType::Sint => "i32",
        _ => "f32",
    }
}

fn wgsl_storage_tex_fmt(ret: ReturnType) -> &'static str {
    match ret {
        ReturnType::Uint => "rgba32uint",
        ReturnType::Sint => "rgba32sint",
        _ => "rgba32float",
    }
}

fn wgsl_texture_type(dim: ResourceDim, ret: ReturnType, is_depth: bool) -> Result<String, DxbcError> {
    if is_depth {
        return Ok(match dim {
            ResourceDim::Texture2D => "texture_depth_2d".into(),
            ResourceDim::Texture2DArray => "texture_depth_2d_array".into(),
            ResourceDim::TextureCube => "texture_depth_cube".into(),
            ResourceDim::TextureCubeArray => "texture_depth_cube_array".into(),
            ResourceDim::Texture2DMS => "texture_depth_multisampled_2d".into(),
            other => {
                return Err(DxbcError::EmitError(format!(
                    "unsupported WGSL depth texture dim {other:?}"
                )));
            }
        });
    }
    let e = wgsl_tex_elem_ty(ret);
    Ok(match dim {
        ResourceDim::Texture1D => format!("texture_1d<{e}>"),
        ResourceDim::Texture2D => format!("texture_2d<{e}>"),
        ResourceDim::Texture2DArray => format!("texture_2d_array<{e}>"),
        ResourceDim::Texture3D => format!("texture_3d<{e}>"),
        ResourceDim::TextureCube => format!("texture_cube<{e}>"),
        ResourceDim::TextureCubeArray => format!("texture_cube_array<{e}>"),
        ResourceDim::Texture2DMS => format!("texture_multisampled_2d<{e}>"),
        other => {
            return Err(DxbcError::EmitError(format!(
                "unsupported WGSL texture dim {other:?}"
            )));
        }
    })
}

fn wgsl_storage_tex_type(dim: ResourceDim, ret: ReturnType, read_write: bool) -> Result<String, DxbcError> {
    let f = wgsl_storage_tex_fmt(ret);
    let access = if read_write { "read_write" } else { "write" };
    Ok(match dim {
        ResourceDim::Texture1D => format!("texture_storage_1d<{f}, {access}>"),
        ResourceDim::Texture2D => format!("texture_storage_2d<{f}, {access}>"),
        ResourceDim::Texture2DArray => format!("texture_storage_2d_array<{f}, {access}>"),
        ResourceDim::Texture3D => format!("texture_storage_3d<{f}, {access}>"),
        other => {
            return Err(DxbcError::EmitError(format!(
                "unsupported WGSL storage texture dim {other:?}"
            )));
        }
    })
}

struct WgslEmitter<'a> {
    container: &'a DxbcContainer,
    prog: &'a Sm5Program,
    res_map: BTreeMap<(DescType, u32), ResEntry>,
    atomic_tgsms: BTreeSet<u32>,
    out: String,
    indent: usize,
    control_depth: usize,
    cf_stack: Vec<CfBlock>,
    tmp_counter: usize,
    max_input_reg: usize,
    max_output_reg: usize,
    entry_point: &'static str,
    uses_tid: bool,
    uses_tgid: bool,
    uses_gtid: bool,
    uses_gidx: bool,
    uses_vid: bool,
    uses_iid: bool,
    ret_stmt: String,
}

impl<'a> WgslEmitter<'a> {
    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn scan_system_inputs(&mut self) {
        for inst in &self.prog.instructions {
            for op in &inst.operands {
                match op.kind {
                    OperandType::InputThreadId => self.uses_tid = true,
                    OperandType::InputThreadGroupId => self.uses_tgid = true,
                    OperandType::InputThreadIdInGroup => self.uses_gtid = true,
                    OperandType::InputThreadIdInGroupFlattened => self.uses_gidx = true,
                    _ => {}
                }
            }
        }
        for el in &self.container.inputs {
            if el.system_value == SystemValue::VertexId {
                self.uses_vid = true;
            }
            if el.system_value == SystemValue::InstanceId {
                self.uses_iid = true;
            }
        }
    }

    fn emit_module(&mut self) -> Result<(), DxbcError> {
        self.scan_system_inputs();

        self.out.push_str(
            "// Generated by mt4-dxbc (clean-room pure-Rust DXBC -> WGSL backend)\n\n",
        );

        // Emit bindings in ascending @binding(N) order
        let mut entries: Vec<((DescType, u32), ResEntry)> =
            self.res_map.iter().map(|(&k, v)| (k, v.clone())).collect();
        entries.sort_by_key(|(_, e)| e.binding);
        for (_, e) in &entries {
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
                    let tty = wgsl_texture_type(e.dim, e.ret, false)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::DepthTexture => {
                    let tty = wgsl_texture_type(e.dim, e.ret, true)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::StorageTextureWrite => {
                    let tty = wgsl_storage_tex_type(e.dim, e.ret, false)?;
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var {}: {};\n",
                        e.binding, e.name, tty
                    );
                }
                WgslBindingKind::StorageTextureReadWrite => {
                    let tty = wgsl_storage_tex_type(e.dim, e.ret, true)?;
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

        // Emit TGSM declarations
        for g in &self.prog.tgsms {
            let words = (g.byte_size.max(4) as usize).div_ceil(4);
            if self.atomic_tgsms.contains(&g.index) {
                let _ = writeln!(
                    self.out,
                    "var<workgroup> tgsm{}: array<atomic<u32>, {}>;\n",
                    g.index, words
                );
            } else {
                let _ = writeln!(
                    self.out,
                    "var<workgroup> tgsm{}: array<u32, {}>;\n",
                    g.index, words
                );
            }
        }

        // Emit helper functions
        self.out.push_str(
            "fn mt4_ftoi(f: f32) -> u32 {\n\
             \x20   if (f != f) { return 0u; }\n\
             \x20   return bitcast<u32>(i32(clamp(f, -2147483648.0, 2147483520.0)));\n\
             }\n\
             fn mt4_ftou(f: f32) -> u32 {\n\
             \x20   if (f != f || f <= 0.0) { return 0u; }\n\
             \x20   return u32(min(f, 4294967040.0));\n\
             }\n\
             fn mt4_bmask(b: bool) -> u32 { return select(0u, 0xFFFFFFFFu, b); }\n\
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
             }\n\n",
        );

        match self.prog.stage {
            ShaderStage::Compute => self.emit_compute_entry(),
            ShaderStage::Vertex => self.emit_vertex_entry(),
            ShaderStage::Pixel => self.emit_pixel_entry(),
            _ => unreachable!(),
        }
    }

    fn emit_register_arrays(&mut self) {
        let temps = self.prog.temp_count.max(1);
        for i in 0..temps {
            self.line(&format!("var r{i}: vec4<u32> = vec4<u32>(0u);"));
        }
        for it in &self.prog.indexable_temps {
            let n = it.vec4_count.max(1);
            self.line(&format!(
                "var x{}: array<vec4<u32>, {n}>;",
                it.index
            ));
        }
        for i in 0..self.max_input_reg {
            self.line(&format!("var v_reg{i}: vec4<u32> = vec4<u32>(0u);"));
        }
        for i in 0..self.max_output_reg {
            self.line(&format!("var o_reg{i}: vec4<u32> = vec4<u32>(0u);"));
        }
        if self.prog.stage == ShaderStage::Pixel {
            self.line("var o_depth: f32 = 0.0;");
            self.line("var has_o_depth: bool = false;");
        }
    }

    fn emit_body(&mut self) -> Result<(), DxbcError> {
        let insts = self.prog.instructions.clone();
        for (idx, inst) in insts.iter().enumerate() {
            if idx + 1 == insts.len() && self.cf_stack.is_empty() && inst.opcode == Opcode::Ret {
                continue;
            }
            self.emit_inst(inst)?;
        }
        if !self.cf_stack.is_empty() {
            return Err(DxbcError::DecodeError("unterminated control-flow block".into()));
        }
        Ok(())
    }

    fn emit_compute_entry(&mut self) -> Result<(), DxbcError> {
        let [x, y, z] = [
            self.prog.thread_group[0].max(1),
            self.prog.thread_group[1].max(1),
            self.prog.thread_group[2].max(1),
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
        let _ = writeln!(self.out, "@compute @workgroup_size({x}, {y}, {z})");
        let _ = writeln!(self.out, "fn {}({}) {{", self.entry_point, params.join(", "));
        self.indent = 1;
        self.ret_stmt = "return;".to_string();
        self.emit_register_arrays();
        self.emit_body()?;
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_vertex_entry(&mut self) -> Result<(), DxbcError> {
        let mut in_fields = Vec::new();
        let mut out_fields = Vec::new();
        let mut user_in_loc = 0u32;
        let mut in_bindings: Vec<(usize, u32, String, SigComponentType, u8)> = Vec::new();

        for (idx, el) in self.container.inputs.iter().enumerate() {
            match el.system_value {
                SystemValue::VertexId => {
                    if !in_fields.iter().any(|f: &String| f.contains("sv_vid")) {
                        in_fields.push("    @builtin(vertex_index) sv_vid: u32,".to_string());
                    }
                    in_bindings.push((idx, el.register, "sv_vid".to_string(), el.component_type, el.mask));
                }
                SystemValue::InstanceId => {
                    if !in_fields.iter().any(|f: &String| f.contains("sv_iid")) {
                        in_fields.push("    @builtin(instance_index) sv_iid: u32,".to_string());
                    }
                    in_bindings.push((idx, el.register, "sv_iid".to_string(), el.component_type, el.mask));
                }
                _ => {
                    let cty = comp_ty_to_wgsl(el.component_type);
                    let interp = if matches!(
                        el.component_type,
                        SigComponentType::Uint32 | SigComponentType::Sint32
                    ) {
                        " @interpolate(flat)"
                    } else {
                        ""
                    };
                    let fname = format!("in_loc{user_in_loc}");
                    in_fields.push(format!(
                        "    @location({user_in_loc}){interp} {fname}: vec4<{cty}>,"
                    ));
                    in_bindings.push((idx, el.register, fname, el.component_type, el.mask));
                    user_in_loc += 1;
                }
            }
        }

        let mut has_pos = false;
        let mut out_loc = 0u32;
        let mut out_bindings: Vec<(u32, String, SigComponentType, u8)> = Vec::new();
        for el in &self.container.outputs {
            if el.register >= 64 {
                continue;
            }
            if el.system_value == SystemValue::Position && !has_pos {
                has_pos = true;
                let fname = format!("out_pos_{}", el.register);
                out_fields.push(format!("    @builtin(position) {fname}: vec4<f32>,"));
                out_bindings.push((el.register, fname, el.component_type, el.mask));
            } else {
                let cty = comp_ty_to_wgsl(el.component_type);
                let interp = if matches!(
                    el.component_type,
                    SigComponentType::Uint32 | SigComponentType::Sint32
                ) {
                    " @interpolate(flat)"
                } else {
                    ""
                };
                let fname = format!("out_loc{out_loc}");
                out_fields.push(format!(
                    "    @location({out_loc}){interp} {fname}: vec4<{cty}>,"
                ));
                out_bindings.push((el.register, fname, el.component_type, el.mask));
                out_loc += 1;
            }
        }
        if !has_pos {
            out_fields.push("    @builtin(position) _pos: vec4<f32>,".to_string());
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

        let mut ret_build = String::from("var _out: Mt4VsOut;\n");
        for (r, fname, cty, _mask) in &out_bindings {
            let expr = match cty {
                SigComponentType::Uint32 => format!("o_reg{r}"),
                SigComponentType::Sint32 => format!("bitcast<vec4<i32>>(o_reg{r})"),
                _ => format!("bitcast<vec4<f32>>(o_reg{r})"),
            };
            let _ = writeln!(ret_build, "    _out.{fname} = {expr};");
        }
        if !has_pos {
            ret_build.push_str("    _out._pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n");
        }
        ret_build.push_str("    return _out;");

        let sig = if !in_fields.is_empty() {
            "@vertex\nfn main_vs(in: Mt4VsIn) -> Mt4VsOut {\n"
        } else {
            "@vertex\nfn main_vs() -> Mt4VsOut {\n"
        };
        self.out.push_str(sig);
        self.indent = 1;
        self.ret_stmt = format!("{{ {ret_build} }}");
        self.emit_register_arrays();

        for (_idx, reg, fname, cty, mask) in &in_bindings {
            if (*reg as usize) >= self.max_input_reg {
                continue;
            }
            if fname == "sv_vid" || fname == "sv_iid" {
                self.line(&format!("v_reg{reg}.x = in.{fname};"));
            } else {
                let expr = if *cty == SigComponentType::Uint32 {
                    format!("in.{fname}")
                } else {
                    format!("bitcast<vec4<u32>>(in.{fname})")
                };
                if *mask == 0 || *mask == 0xF {
                    self.line(&format!("v_reg{reg} = {expr};"));
                } else {
                    for c in 0..4 {
                        if (mask & (1 << c)) != 0 {
                            let ch = lane_ch(c);
                            self.line(&format!("v_reg{reg}.{ch} = {expr}.{ch};"));
                        }
                    }
                }
            }
        }

        self.emit_body()?;
        self.line(&ret_build);
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_pixel_entry(&mut self) -> Result<(), DxbcError> {
        let mut in_fields = Vec::new();
        let mut in_loc = 0u32;
        let mut ps_in_bindings: Vec<(u32, String, SystemValue, SigComponentType, u8)> = Vec::new();
        let mut has_pos_in = false;
        let mut has_ff_in = false;
        let mut has_si_in = false;
        for el in &self.container.inputs {
            if el.register >= 64 {
                continue;
            }
            match el.system_value {
                SystemValue::Position => {
                    let fname = "in_sv_pos".to_string();
                    if !has_pos_in {
                        has_pos_in = true;
                        in_fields.push(format!("    @builtin(position) {fname}: vec4<f32>,"));
                    }
                    ps_in_bindings.push((el.register, fname, el.system_value, el.component_type, el.mask));
                }
                SystemValue::IsFrontFace => {
                    let fname = "in_sv_ff".to_string();
                    if !has_ff_in {
                        has_ff_in = true;
                        in_fields.push(format!("    @builtin(front_facing) {fname}: bool,"));
                    }
                    ps_in_bindings.push((el.register, fname, el.system_value, el.component_type, el.mask));
                }
                SystemValue::SampleIndex => {
                    let fname = "in_sv_si".to_string();
                    if !has_si_in {
                        has_si_in = true;
                        in_fields.push(format!("    @builtin(sample_index) {fname}: u32,"));
                    }
                    ps_in_bindings.push((el.register, fname, el.system_value, el.component_type, el.mask));
                }
                _ => {
                    let cty = comp_ty_to_wgsl(el.component_type);
                    let interp = if matches!(
                        el.component_type,
                        SigComponentType::Uint32 | SigComponentType::Sint32
                    ) {
                        " @interpolate(flat)"
                    } else {
                        ""
                    };
                    let fname = format!("in_loc{in_loc}");
                    in_fields.push(format!(
                        "    @location({in_loc}){interp} {fname}: vec4<{cty}>,"
                    ));
                    ps_in_bindings.push((el.register, fname, el.system_value, el.component_type, el.mask));
                    in_loc += 1;
                }
            }
        }

        let mut out_fields = Vec::new();
        let mut has_depth = false;
        let mut seen_out_locs = BTreeSet::new();
        for el in &self.container.outputs {
            if el.system_value == SystemValue::Depth
                || el.system_value == SystemValue::DepthGreaterEqual
                || el.system_value == SystemValue::DepthLessEqual
            {
                if !has_depth {
                    has_depth = true;
                    out_fields.push("    @builtin(frag_depth) depth: f32,".to_string());
                }
            } else if el.register < 8 && seen_out_locs.insert(el.register) {
                let cty = comp_ty_to_wgsl(el.component_type);
                out_fields.push(format!(
                    "    @location({}) out_{}: vec4<{cty}>,",
                    el.register, el.register
                ));
            }
        }

        if !in_fields.is_empty() {
            self.out.push_str("struct Mt4PsIn {\n");
            for f in &in_fields {
                self.out.push_str(f);
                self.out.push('\n');
            }
            self.out.push_str("};\n\n");
        }
        if !out_fields.is_empty() {
            self.out.push_str("struct Mt4PsOut {\n");
            for f in &out_fields {
                self.out.push_str(f);
                self.out.push('\n');
            }
            self.out.push_str("};\n\n");
        }

        let ret_build = if out_fields.is_empty() {
            "return;".to_string()
        } else {
            let mut rb = String::from("var _out: Mt4PsOut;\n");
            let mut wrote_depth = false;
            let mut wrote_out_locs = BTreeSet::new();
            for el in &self.container.outputs {
                if matches!(
                    el.system_value,
                    SystemValue::Depth
                        | SystemValue::DepthGreaterEqual
                        | SystemValue::DepthLessEqual
                ) {
                    if !wrote_depth {
                        wrote_depth = true;
                        rb.push_str("    _out.depth = o_depth;\n");
                    }
                } else if el.register < 8 && wrote_out_locs.insert(el.register) {
                    let r = el.register;
                    let expr = match el.component_type {
                        SigComponentType::Uint32 => format!("o_reg{r}"),
                        SigComponentType::Sint32 => format!("bitcast<vec4<i32>>(o_reg{r})"),
                        _ => format!("bitcast<vec4<f32>>(o_reg{r})"),
                    };
                    let _ = writeln!(rb, "    _out.out_{r} = {expr};");
                }
            }
            rb.push_str("    return _out;");
            let _ = has_depth;
            rb
        };

        let sig = if !in_fields.is_empty() && !out_fields.is_empty() {
            "@fragment\nfn main_ps(in: Mt4PsIn) -> Mt4PsOut {\n"
        } else if !in_fields.is_empty() {
            "@fragment\nfn main_ps(in: Mt4PsIn) {\n"
        } else if !out_fields.is_empty() {
            "@fragment\nfn main_ps() -> Mt4PsOut {\n"
        } else {
            "@fragment\nfn main_ps() {\n"
        };
        self.out.push_str(sig);
        self.indent = 1;
        self.ret_stmt = if out_fields.is_empty() {
            "return;".to_string()
        } else {
            format!("{{ {ret_build} }}")
        };
        self.emit_register_arrays();

        for (reg, fname, sys_val, cty, mask) in &ps_in_bindings {
            match sys_val {
                SystemValue::IsFrontFace => {
                    self.line(&format!(
                        "v_reg{reg}.x = select(0u, 0xFFFFFFFFu, in.{fname});"
                    ));
                }
                SystemValue::SampleIndex => {
                    self.line(&format!("v_reg{reg}.x = in.{fname};"));
                }
                _ => {
                    let expr = if *cty == SigComponentType::Uint32 {
                        format!("in.{fname}")
                    } else {
                        format!("bitcast<vec4<u32>>(in.{fname})")
                    };
                    if *mask == 0 || *mask == 0xF {
                        self.line(&format!("v_reg{reg} = {expr};"));
                    } else {
                        for c in 0..4 {
                            if (mask & (1 << c)) != 0 {
                                let ch = lane_ch(c);
                                self.line(&format!("v_reg{reg}.{ch} = {expr}.{ch};"));
                            }
                        }
                    }
                }
            }
        }

        self.emit_body()?;
        self.line(&ret_build);
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn idx_expr(&self, idx: &OperandIndex) -> String {
        match idx {
            OperandIndex::Imm(v) => format!("{v}u"),
            OperandIndex::Rel(op) => self.read_u32(op, op.first_selected_lane()),
            OperandIndex::ImmPlusRel(base, op) => {
                format!("({base}u + ({}))", self.read_u32(op, op.first_selected_lane()))
            }
        }
    }

    fn read_u32(&self, op: &Operand, lane: usize) -> String {
        let l = op.swizzle_lane(lane);
        let ch = lane_ch(l);
        let raw = match op.kind {
            OperandType::Immediate32 => {
                let idx = l.min(op.imm32.len().saturating_sub(1));
                format!("{}u", op.imm32.get(idx).copied().unwrap_or(0))
            }
            OperandType::Temp => {
                let r = op.indices.first().and_then(|i| i.as_imm()).unwrap_or(0);
                let max_t = self.prog.temp_count.max(1);
                if r < max_t {
                    format!("r{r}.{ch}")
                } else {
                    "0u".into()
                }
            }
            OperandType::IndexableTemp => {
                let x = op.indices.first().and_then(|i| i.as_imm()).unwrap_or(0);
                if let Some(decl) = self.prog.indexable_temps.iter().find(|d| d.index == x) {
                    let i = op.indices.get(1).map(|i| self.idx_expr(i)).unwrap_or_else(|| "0u".into());
                    let max_n = decl.vec4_count.max(1);
                    format!("x{x}[min({i}, {}u)].{ch}", max_n - 1)
                } else {
                    "0u".into()
                }
            }
            OperandType::Input => {
                let r = op.indices.first().and_then(|i| i.as_imm()).unwrap_or(0);
                if (r as usize) < self.max_input_reg {
                    format!("v_reg{r}.{ch}")
                } else {
                    "0u".into()
                }
            }
            OperandType::Output => {
                let r = op.indices.first().and_then(|i| i.as_imm()).unwrap_or(0);
                if (r as usize) < self.max_output_reg {
                    format!("o_reg{r}.{ch}")
                } else {
                    "0u".into()
                }
            }
            OperandType::ConstantBuffer => {
                let id = op.indices.first().and_then(|i| i.as_imm()).unwrap_or(0);
                let row_idx = if self.prog.is_sm51() && op.indices.len() == 3 {
                    op.indices.get(2)
                } else {
                    op.indices.get(1)
                };
                let row = row_idx.map(|i| self.idx_expr(i)).unwrap_or_else(|| "0u".into());
                if let Some(e) = self.res_map.get(&(DescType::Cbv, id)) {
                    format!("{}.data[min({row}, {}u)].{ch}", e.name, e.cb_vec4s.saturating_sub(1))
                } else {
                    "0u".into()
                }
            }
            OperandType::InputThreadId => {
                if l < 3 { format!("v_tid.{ch}") } else { "0u".into() }
            }
            OperandType::InputThreadGroupId => {
                if l < 3 { format!("v_tgid.{ch}") } else { "0u".into() }
            }
            OperandType::InputThreadIdInGroup => {
                if l < 3 { format!("v_gtid.{ch}") } else { "0u".into() }
            }
            OperandType::InputThreadIdInGroupFlattened => "v_gidx".into(),
            OperandType::Null => "0u".into(),
            _ => "0u".into(),
        };
        match op.modifier {
            OperandModifier::None => raw,
            OperandModifier::Neg => format!("bitcast<u32>(-(bitcast<f32>({raw})))"),
            OperandModifier::Abs => format!("bitcast<u32>(abs(bitcast<f32>({raw})))"),
            OperandModifier::AbsNeg => format!("bitcast<u32>(-(abs(bitcast<f32>({raw}))))"),
        }
    }

    fn read_f32(&self, op: &Operand, lane: usize) -> String {
        let l = op.swizzle_lane(lane);
        let raw = if op.kind == OperandType::Immediate32 {
            let idx = l.min(op.imm32.len().saturating_sub(1));
            let bits = op.imm32.get(idx).copied().unwrap_or(0);
            let f = f32::from_bits(bits);
            if f.is_finite() {
                let s = format!("{f:?}");
                if s.contains('.') || s.contains('e') || s.contains('E') {
                    s
                } else {
                    format!("{s}.0")
                }
            } else {
                format!("bitcast<f32>({bits}u)")
            }
        } else {
            let mut base_op = op.clone();
            base_op.modifier = OperandModifier::None;
            format!("bitcast<f32>({})", self.read_u32(&base_op, lane))
        };
        match op.modifier {
            OperandModifier::None => raw,
            OperandModifier::Neg => format!("(-({raw}))"),
            OperandModifier::Abs => format!("abs({raw})"),
            OperandModifier::AbsNeg => format!("(-abs({raw}))"),
        }
    }

    fn read_i32(&self, op: &Operand, lane: usize) -> String {
        format!("bitcast<i32>({})", self.read_u32(op, lane))
    }

    fn write_u32(&mut self, dst: &Operand, lane: usize, expr: &str) -> Result<(), DxbcError> {
        if dst.kind == OperandType::Null {
            return Ok(());
        }
        let ch = lane_ch(lane);
        match dst.kind {
            OperandType::Temp => {
                let r = dst.indices.first().and_then(|i| i.as_imm()).ok_or_else(|| {
                    DxbcError::EmitError("dst temp missing register index".into())
                })?;
                if r >= self.prog.temp_count.max(1) {
                    return Err(DxbcError::EmitError(format!(
                        "dst temp register r{r} exceeds dcl_temps {}",
                        self.prog.temp_count.max(1)
                    )));
                }
                self.line(&format!("r{r}.{ch} = {expr};"));
            }
            OperandType::IndexableTemp => {
                let x = dst.indices.first().and_then(|i| i.as_imm()).ok_or_else(|| {
                    DxbcError::EmitError("dst indexable temp missing array id".into())
                })?;
                let decl = self
                    .prog
                    .indexable_temps
                    .iter()
                    .find(|d| d.index == x)
                    .ok_or_else(|| DxbcError::EmitError(format!("undeclared indexable temp x{x}")))?;
                let i = dst.indices.get(1).map(|i| self.idx_expr(i)).unwrap_or_else(|| "0u".into());
                let max_n = decl.vec4_count.max(1);
                self.line(&format!("x{x}[min({i}, {}u)].{ch} = {expr};", max_n - 1));
            }
            OperandType::Output => {
                let r = dst.indices.first().and_then(|i| i.as_imm()).ok_or_else(|| {
                    DxbcError::EmitError("dst output missing register index".into())
                })?;
                if (r as usize) >= self.max_output_reg {
                    return Err(DxbcError::EmitError(format!(
                        "dst output register o{r} exceeds declared outputs {}",
                        self.max_output_reg
                    )));
                }
                self.line(&format!("o_reg{r}.{ch} = {expr};"));
            }
            OperandType::OutputDepth
            | OperandType::OutputDepthGreaterEqual
            | OperandType::OutputDepthLessEqual
                if self.prog.stage == ShaderStage::Pixel =>
            {
                self.line(&format!("o_depth = bitcast<f32>({expr}); has_o_depth = true;"));
            }
            _ => {}
        }
        Ok(())
    }

    fn write_f32(&mut self, dst: &Operand, lane: usize, expr: &str, saturate: bool) -> Result<(), DxbcError> {
        let clamped = if saturate {
            format!("clamp({expr}, 0.0, 1.0)")
        } else {
            expr.to_string()
        };
        self.write_u32(dst, lane, &format!("bitcast<u32>({clamped})"))
    }

    fn next_tmp(&mut self, prefix: &str) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("_{prefix}_{id}")
    }

    fn buf_target(&self, op: &Operand) -> Option<(String, bool, u32)> {
        if op.kind == OperandType::ThreadGroupSharedMemory {
            let idx = op.indices.first().and_then(|i| i.as_imm())?;
            let tg = self.prog.tgsms.iter().find(|t| t.index == idx)?;
            return Some((
                format!("tgsm{idx}"),
                self.atomic_tgsms.contains(&idx),
                tg.byte_stride,
            ));
        }
        let e = self.res_entry(op)?;
        Some((e.name.clone(), e.is_atomic_buf, e.byte_stride))
    }

    fn res_entry(&self, op: &Operand) -> Option<&ResEntry> {
        let kind = match op.kind {
            OperandType::Resource => DescType::Srv,
            OperandType::UnorderedAccessView => DescType::Uav,
            OperandType::Sampler => DescType::Sampler,
            OperandType::ConstantBuffer => DescType::Cbv,
            _ => return None,
        };
        let id = op.indices.first().and_then(|i| i.as_imm())?;
        self.res_map.get(&(kind, id))
    }

    fn emit_inst(&mut self, inst: &Instruction) -> Result<(), DxbcError> {
        let ops = &inst.operands;
        let sat = inst.saturate;

        match inst.opcode {
            Opcode::Nop => {}
            Opcode::Ret => {
                let stmt = self.ret_stmt.clone();
                self.line(&stmt);
            }
            Opcode::RetC => {
                need_ops(ops, 1)?;
                let c = self.read_u32(&ops[0], 0);
                let cond = if inst.test_nonzero {
                    format!("({c} != 0u)")
                } else {
                    format!("({c} == 0u)")
                };
                let stmt = self.ret_stmt.clone();
                self.line(&format!("if ({cond}) {{ {stmt} }}"));
            }
            Opcode::Discard => {
                need_ops(ops, 1)?;
                let c = self.read_u32(&ops[0], 0);
                let cond = if inst.test_nonzero {
                    format!("({c} != 0u)")
                } else {
                    format!("({c} == 0u)")
                };
                self.line(&format!("if ({cond}) {{ discard; }}"));
            }
            Opcode::If => {
                need_ops(ops, 1)?;
                let c = self.read_u32(&ops[0], 0);
                let cond = if inst.test_nonzero {
                    format!("({c} != 0u)")
                } else {
                    format!("({c} == 0u)")
                };
                self.line(&format!("if ({cond}) {{"));
                self.indent += 1;
                self.control_depth += 1;
                self.cf_stack.push(CfBlock::If { seen_else: false });
            }
            Opcode::Else => {
                match self.cf_stack.last_mut() {
                    Some(CfBlock::If { seen_else }) if !*seen_else => *seen_else = true,
                    _ => return Err(DxbcError::DecodeError("unmatched else".into())),
                }
                self.indent = self.indent.saturating_sub(1);
                self.line("} else {");
                self.indent += 1;
            }
            Opcode::EndIf => {
                match self.cf_stack.pop() {
                    Some(CfBlock::If { .. }) => {}
                    _ => return Err(DxbcError::DecodeError("unmatched endif".into())),
                }
                self.indent = self.indent.saturating_sub(1);
                self.control_depth = self.control_depth.saturating_sub(1);
                self.line("}");
            }
            Opcode::Loop => {
                self.line("loop {");
                self.indent += 1;
                self.control_depth += 1;
                self.cf_stack.push(CfBlock::Loop);
            }
            Opcode::EndLoop => {
                match self.cf_stack.pop() {
                    Some(CfBlock::Loop) => {}
                    _ => return Err(DxbcError::DecodeError("unmatched endloop".into())),
                }
                self.indent = self.indent.saturating_sub(1);
                self.control_depth = self.control_depth.saturating_sub(1);
                self.line("}");
            }
            Opcode::Break => {
                if !self
                    .cf_stack
                    .iter()
                    .any(|b| matches!(b, CfBlock::Loop | CfBlock::Switch { .. }))
                {
                    return Err(DxbcError::DecodeError("break outside loop or switch".into()));
                }
                self.line("break;");
            }
            Opcode::BreakC => {
                need_ops(ops, 1)?;
                if !self
                    .cf_stack
                    .iter()
                    .any(|b| matches!(b, CfBlock::Loop | CfBlock::Switch { .. }))
                {
                    return Err(DxbcError::DecodeError("breakc outside loop or switch".into()));
                }
                let c = self.read_u32(&ops[0], 0);
                let cond = if inst.test_nonzero {
                    format!("({c} != 0u)")
                } else {
                    format!("({c} == 0u)")
                };
                self.line(&format!("if ({cond}) {{ break; }}"));
            }
            Opcode::Continue => {
                let mut can_continue = false;
                for b in self.cf_stack.iter().rev() {
                    match b {
                        CfBlock::Loop => {
                            can_continue = true;
                            break;
                        }
                        CfBlock::Switch { .. } => {
                            return Err(DxbcError::EmitError(
                                "WGSL forbids continue targeting an outer loop from inside switch"
                                    .into(),
                            ));
                        }
                        CfBlock::If { .. } => {}
                    }
                }
                if !can_continue {
                    return Err(DxbcError::DecodeError("continue outside loop".into()));
                }
                self.line("continue;");
            }
            Opcode::ContinueC => {
                need_ops(ops, 1)?;
                let mut can_continue = false;
                for b in self.cf_stack.iter().rev() {
                    match b {
                        CfBlock::Loop => {
                            can_continue = true;
                            break;
                        }
                        CfBlock::Switch { .. } => {
                            return Err(DxbcError::EmitError(
                                "WGSL forbids continuec targeting an outer loop from inside switch"
                                    .into(),
                            ));
                        }
                        CfBlock::If { .. } => {}
                    }
                }
                if !can_continue {
                    return Err(DxbcError::DecodeError("continuec outside loop".into()));
                }
                let c = self.read_u32(&ops[0], 0);
                let cond = if inst.test_nonzero {
                    format!("({c} != 0u)")
                } else {
                    format!("({c} == 0u)")
                };
                self.line(&format!("if ({cond}) {{ continue; }}"));
            }
            Opcode::Switch => {
                need_ops(ops, 1)?;
                let c = self.read_u32(&ops[0], 0);
                self.line(&format!("switch ({c}) {{"));
                self.indent += 1;
                self.control_depth += 1;
                self.cf_stack.push(CfBlock::Switch {
                    in_case: false,
                    has_default: false,
                });
            }
            Opcode::Case => {
                need_ops(ops, 1)?;
                if ops[0].kind != OperandType::Immediate32 || ops[0].imm32.is_empty() {
                    return Err(DxbcError::DecodeError("switch case selector must be immediate".into()));
                }
                let was_in_case = match self.cf_stack.last_mut() {
                    Some(CfBlock::Switch { in_case, .. }) => {
                        let prev = *in_case;
                        *in_case = true;
                        prev
                    }
                    _ => return Err(DxbcError::DecodeError("case outside switch".into())),
                };
                if was_in_case {
                    self.indent = self.indent.saturating_sub(1);
                    self.line("}");
                }
                let val = ops[0].imm32[0];
                self.line(&format!("case {val}u: {{"));
                self.indent += 1;
            }
            Opcode::Default => {
                let was_in_case = match self.cf_stack.last_mut() {
                    Some(CfBlock::Switch {
                        in_case,
                        has_default,
                    }) => {
                        let prev = *in_case;
                        *in_case = true;
                        *has_default = true;
                        prev
                    }
                    _ => return Err(DxbcError::DecodeError("default outside switch".into())),
                };
                if was_in_case {
                    self.indent = self.indent.saturating_sub(1);
                    self.line("}");
                }
                self.line("default: {");
                self.indent += 1;
            }
            Opcode::EndSwitch => {
                let (in_case, has_default) = match self.cf_stack.pop() {
                    Some(CfBlock::Switch {
                        in_case,
                        has_default,
                    }) => (in_case, has_default),
                    _ => return Err(DxbcError::DecodeError("unmatched endswitch".into())),
                };
                if in_case {
                    self.indent = self.indent.saturating_sub(1);
                    self.line("}");
                }
                if !has_default {
                    self.line("default: {}");
                }
                self.indent = self.indent.saturating_sub(1);
                self.control_depth = self.control_depth.saturating_sub(1);
                self.line("}");
            }
            Opcode::Sync => {
                if self.prog.stage != ShaderStage::Compute || !self.cf_stack.is_empty() {
                    return Err(DxbcError::EmitError(
                        "WGSL barrier requires uniform top-level compute control flow".into(),
                    ));
                }
                if (inst.controls & 0x1) != 0 {
                    self.line("workgroupBarrier();");
                }
                if (inst.controls & 0x8) != 0 || (inst.controls & 0x2) != 0 {
                    self.line("storageBarrier();");
                }
                if (inst.controls & 0xB) == 0 {
                    self.line("workgroupBarrier();");
                }
            }
            Opcode::Mov => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let e = self.read_f32(&ops[1], i);
                        if sat {
                            self.write_f32(&ops[0], i, &e, true)?;
                        } else {
                            let u = self.read_u32(&ops[1], i);
                            self.write_u32(&ops[0], i, &u)?;
                        }
                    }
                }
            }
            Opcode::MovC => {
                need_ops(ops, 4)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let c = self.read_u32(&ops[1], i);
                        let a = self.read_u32(&ops[2], i);
                        let b = self.read_u32(&ops[3], i);
                        let expr = format!("select({b}, {a}, {c} != 0u)");
                        if sat {
                            self.write_f32(&ops[0], i, &format!("bitcast<f32>({expr})"), true)?;
                        } else {
                            self.write_u32(&ops[0], i, &expr)?;
                        }
                    }
                }
            }
            Opcode::Add | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                need_ops(ops, 3)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_f32(&ops[1], i);
                        let b = self.read_f32(&ops[2], i);
                        let e = match inst.opcode {
                            Opcode::Add => format!("(({a}) + ({b}))"),
                            Opcode::Mul => format!("(({a}) * ({b}))"),
                            Opcode::Div => format!("(({a}) / ({b}))"),
                            Opcode::Min => format!("min({a}, {b})"),
                            Opcode::Max => format!("max({a}, {b})"),
                            _ => unreachable!(),
                        };
                        self.write_f32(&ops[0], i, &e, sat)?;
                    }
                }
            }
            Opcode::Mad => {
                need_ops(ops, 4)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_f32(&ops[1], i);
                        let b = self.read_f32(&ops[2], i);
                        let c = self.read_f32(&ops[3], i);
                        self.write_f32(&ops[0], i, &format!("fma({a}, {b}, {c})"), sat)?;
                    }
                }
            }
            Opcode::Dp2 | Opcode::Dp3 | Opcode::Dp4 => {
                need_ops(ops, 3)?;
                let n = match inst.opcode {
                    Opcode::Dp2 => 2,
                    Opcode::Dp3 => 3,
                    _ => 4,
                };
                let mut terms = Vec::with_capacity(n);
                for k in 0..n {
                    terms.push(format!(
                        "(({}) * ({}))",
                        self.read_f32(&ops[1], k),
                        self.read_f32(&ops[2], k)
                    ));
                }
                let e = terms.join(" + ");
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        self.write_f32(&ops[0], i, &e, sat)?;
                    }
                }
            }
            Opcode::Sqrt | Opcode::Rsq | Opcode::Rcp | Opcode::Exp | Opcode::Log | Opcode::Frc
            | Opcode::RoundNe | Opcode::RoundNi | Opcode::RoundPi | Opcode::RoundZ => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_f32(&ops[1], i);
                        let e = match inst.opcode {
                            Opcode::Sqrt => format!("sqrt({a})"),
                            Opcode::Rsq => format!("inverseSqrt({a})"),
                            Opcode::Rcp => format!("(1.0 / ({a}))"),
                            Opcode::Exp => format!("exp2({a})"),
                            Opcode::Log => format!("log2({a})"),
                            Opcode::Frc => format!("fract({a})"),
                            Opcode::RoundNe => format!("round({a})"),
                            Opcode::RoundNi => format!("floor({a})"),
                            Opcode::RoundPi => format!("ceil({a})"),
                            Opcode::RoundZ => format!("trunc({a})"),
                            _ => unreachable!(),
                        };
                        self.write_f32(&ops[0], i, &e, sat)?;
                    }
                }
            }
            Opcode::F16ToF32 => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[1], i);
                        self.write_f32(
                            &ops[0],
                            i,
                            &format!("unpack2x16float(({a}) & 0xFFFFu).x"),
                            sat,
                        )?;
                    }
                }
            }
            Opcode::F32ToF16 => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_f32(&ops[1], i);
                        self.write_u32(
                            &ops[0],
                            i,
                            &format!("(pack2x16float(vec2<f32>({a}, 0.0)) & 0xFFFFu)"),
                        )?;
                    }
                }
            }
            Opcode::SinCos => {
                need_ops(ops, 3)?;
                let src = &ops[2];
                let m0 = ops[0].write_mask();
                let m1 = ops[1].write_mask();
                for i in 0..4 {
                    let a = self.read_f32(src, i);
                    if (m0 & (1 << i)) != 0 {
                        self.write_f32(&ops[0], i, &format!("sin({a})"), sat)?;
                    }
                    if (m1 & (1 << i)) != 0 {
                        self.write_f32(&ops[1], i, &format!("cos({a})"), sat)?;
                    }
                }
            }
            Opcode::Eq | Opcode::Ne | Opcode::Ge | Opcode::Lt => {
                need_ops(ops, 3)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_f32(&ops[1], i);
                        let b = self.read_f32(&ops[2], i);
                        let cmp = match inst.opcode {
                            Opcode::Eq => format!("({a}) == ({b})"),
                            Opcode::Ne => format!("({a}) != ({b})"),
                            Opcode::Ge => format!("({a}) >= ({b})"),
                            Opcode::Lt => format!("({a}) < ({b})"),
                            _ => unreachable!(),
                        };
                        self.write_u32(&ops[0], i, &format!("mt4_bmask({cmp})"))?;
                    }
                }
            }
            Opcode::IAdd | Opcode::And | Opcode::Or | Opcode::Xor | Opcode::IShl | Opcode::UShr
            | Opcode::UDiv | Opcode::UMin | Opcode::UMax => {
                need_ops(ops, 3)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[1], i);
                        let b = self.read_u32(&ops[2], i);
                        let e = match inst.opcode {
                            Opcode::IAdd => format!("(({a}) + ({b}))"),
                            Opcode::And => format!("(({a}) & ({b}))"),
                            Opcode::Or => format!("(({a}) | ({b}))"),
                            Opcode::Xor => format!("(({a}) ^ ({b}))"),
                            Opcode::IShl => format!("(({a}) << (({b}) & 31u))"),
                            Opcode::UShr => format!("(({a}) >> (({b}) & 31u))"),
                            Opcode::UDiv => format!("select(0xFFFFFFFFu, ({a}) / max({b}, 1u), ({b}) != 0u)"),
                            Opcode::UMin => format!("min({a}, {b})"),
                            Opcode::UMax => format!("max({a}, {b})"),
                            _ => unreachable!(),
                        };
                        self.write_u32(&ops[0], i, &e)?;
                    }
                }
            }
            Opcode::IShr | Opcode::IMin | Opcode::IMax => {
                need_ops(ops, 3)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_i32(&ops[1], i);
                        let b = self.read_i32(&ops[2], i);
                        let e = match inst.opcode {
                            Opcode::IShr => format!("bitcast<u32>(({a}) >> (bitcast<u32>({b}) & 31u))"),
                            Opcode::IMin => format!("bitcast<u32>(min({a}, {b}))"),
                            Opcode::IMax => format!("bitcast<u32>(max({a}, {b}))"),
                            _ => unreachable!(),
                        };
                        self.write_u32(&ops[0], i, &e)?;
                    }
                }
            }
            Opcode::Not | Opcode::INeg => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[1], i);
                        let e = match inst.opcode {
                            Opcode::Not => format!("(~({a}))"),
                            Opcode::INeg => format!("(0u - ({a}))"),
                            _ => unreachable!(),
                        };
                        self.write_u32(&ops[0], i, &e)?;
                    }
                }
            }
            Opcode::IEq | Opcode::INe | Opcode::UGe | Opcode::ULt | Opcode::IGe | Opcode::ILt => {
                need_ops(ops, 3)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let cmp = match inst.opcode {
                            Opcode::IEq => format!("({}) == ({})", self.read_u32(&ops[1], i), self.read_u32(&ops[2], i)),
                            Opcode::INe => format!("({}) != ({})", self.read_u32(&ops[1], i), self.read_u32(&ops[2], i)),
                            Opcode::UGe => format!("({}) >= ({})", self.read_u32(&ops[1], i), self.read_u32(&ops[2], i)),
                            Opcode::ULt => format!("({}) < ({})", self.read_u32(&ops[1], i), self.read_u32(&ops[2], i)),
                            Opcode::IGe => format!("({}) >= ({})", self.read_i32(&ops[1], i), self.read_i32(&ops[2], i)),
                            Opcode::ILt => format!("({}) < ({})", self.read_i32(&ops[1], i), self.read_i32(&ops[2], i)),
                            _ => unreachable!(),
                        };
                        self.write_u32(&ops[0], i, &format!("mt4_bmask({cmp})"))?;
                    }
                }
            }
            Opcode::IMul | Opcode::UMul => {
                need_ops(ops, 4)?;
                let mlo = ops[1].write_mask();
                for i in 0..4 {
                    if (mlo & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[2], i);
                        let b = self.read_u32(&ops[3], i);
                        self.write_u32(&ops[1], i, &format!("(({a}) * ({b}))"))?;
                    }
                }
            }
            Opcode::IMad | Opcode::UMad => {
                need_ops(ops, 4)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[1], i);
                        let b = self.read_u32(&ops[2], i);
                        let c = self.read_u32(&ops[3], i);
                        self.write_u32(&ops[0], i, &format!("(({a}) * ({b}) + ({c}))"))?;
                    }
                }
            }
            Opcode::FtoI | Opcode::FtoU | Opcode::ItoF | Opcode::UtoF => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        match inst.opcode {
                            Opcode::FtoI => {
                                let a = self.read_f32(&ops[1], i);
                                self.write_u32(&ops[0], i, &format!("mt4_ftoi({a})"))?;
                            }
                            Opcode::FtoU => {
                                let a = self.read_f32(&ops[1], i);
                                self.write_u32(&ops[0], i, &format!("mt4_ftou({a})"))?;
                            }
                            Opcode::ItoF => {
                                let a = self.read_i32(&ops[1], i);
                                self.write_f32(&ops[0], i, &format!("f32({a})"), sat)?;
                            }
                            Opcode::UtoF => {
                                let a = self.read_u32(&ops[1], i);
                                self.write_f32(&ops[0], i, &format!("f32({a})"), sat)?;
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            Opcode::UBfe | Opcode::IBfe => {
                need_ops(ops, 4)?;
                let fn_name = if inst.opcode == Opcode::UBfe { "mt4_ubfe" } else { "mt4_ibfe" };
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let w = self.read_u32(&ops[1], i);
                        let o = self.read_u32(&ops[2], i);
                        let v = self.read_u32(&ops[3], i);
                        self.write_u32(&ops[0], i, &format!("{fn_name}({w}, {o}, {v})"))?;
                    }
                }
            }
            Opcode::Bfi => {
                need_ops(ops, 5)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let w = self.read_u32(&ops[1], i);
                        let o = self.read_u32(&ops[2], i);
                        let ins = self.read_u32(&ops[3], i);
                        let base = self.read_u32(&ops[4], i);
                        self.write_u32(&ops[0], i, &format!("mt4_bfi({w}, {o}, {ins}, {base})"))?;
                    }
                }
            }
            Opcode::CountBits => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[1], i);
                        self.write_u32(&ops[0], i, &format!("countOneBits({a})"))?;
                    }
                }
            }
            Opcode::BfRev => {
                need_ops(ops, 2)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_u32(&ops[1], i);
                        self.write_u32(&ops[0], i, &format!("reverseBits({a})"))?;
                    }
                }
            }
            Opcode::DerivRtx | Opcode::DerivRtxCoarse | Opcode::DerivRtxFine
            | Opcode::DerivRty | Opcode::DerivRtyCoarse | Opcode::DerivRtyFine => {
                need_ops(ops, 2)?;
                let f = match inst.opcode {
                    Opcode::DerivRtx | Opcode::DerivRtxCoarse => "dpdx",
                    Opcode::DerivRtxFine => "dpdxFine",
                    Opcode::DerivRty | Opcode::DerivRtyCoarse => "dpdy",
                    _ => "dpdyFine",
                };
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let a = self.read_f32(&ops[1], i);
                        self.write_f32(&ops[0], i, &format!("{f}({a})"), sat)?;
                    }
                }
            }
            Opcode::LdRaw => {
                need_ops(ops, 3)?;
                let Some((name, is_atomic, _)) = self.buf_target(&ops[2]) else {
                    return Ok(());
                };
                let tgsm_words = if ops[2].kind == OperandType::ThreadGroupSharedMemory {
                    ops[2]
                        .indices
                        .first()
                        .and_then(|i| i.as_imm())
                        .and_then(|idx| self.prog.tgsms.iter().find(|t| t.index == idx))
                        .map(|t| (t.byte_size.max(4) as usize).div_ceil(4))
                } else {
                    None
                };
                let byte_off = self.read_u32(&ops[1], 0);
                let base_w = format!("(({byte_off}) >> 2u)");
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let expr = if let Some(max_w) = tgsm_words {
                            if let Some(imm) = ops[1].imm32.first().filter(|_| ops[1].kind == OperandType::Immediate32) {
                                let wi = (*imm as usize) / 4 + i;
                                if wi >= max_w {
                                    "0u".to_string()
                                } else if is_atomic {
                                    format!("atomicLoad(&{name}[{wi}u])")
                                } else {
                                    format!("{name}[{wi}u]")
                                }
                            } else {
                                let clamped = format!("min({base_w} + {i}u, {}u)", max_w - 1);
                                if is_atomic {
                                    format!("atomicLoad(&{name}[{clamped}])")
                                } else {
                                    format!("{name}[{clamped}]")
                                }
                            }
                        } else if is_atomic {
                            format!("atomicLoad(&{name}[{base_w} + {i}u])")
                        } else {
                            format!("{name}[{base_w} + {i}u]")
                        };
                        self.write_u32(&ops[0], i, &expr)?;
                    }
                }
            }
            Opcode::StoreRaw => {
                need_ops(ops, 3)?;
                let Some((name, is_atomic, _)) = self.buf_target(&ops[0]) else {
                    return Ok(());
                };
                let byte_off = self.read_u32(&ops[1], 0);
                let base_w = format!("(({byte_off}) >> 2u)");
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let val = self.read_u32(&ops[2], i);
                        if is_atomic {
                            self.line(&format!("atomicStore(&{name}[{base_w} + {i}u], {val});"));
                        } else {
                            self.line(&format!("{name}[{base_w} + {i}u] = {val};"));
                        }
                    }
                }
            }
            Opcode::LdStructured => {
                need_ops(ops, 4)?;
                let Some((name, is_atomic, byte_stride)) = self.buf_target(&ops[3]) else {
                    return Ok(());
                };
                let row = self.read_u32(&ops[1], 0);
                let off = self.read_u32(&ops[2], 0);
                let stride_w = byte_stride.max(4) / 4;
                let base_w = format!("(({row}) * {stride_w}u + (({off}) >> 2u))");
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let expr = if is_atomic {
                            format!("atomicLoad(&{name}[{base_w} + {i}u])")
                        } else {
                            format!("{name}[{base_w} + {i}u]")
                        };
                        self.write_u32(&ops[0], i, &expr)?;
                    }
                }
            }
            Opcode::StoreStructured => {
                need_ops(ops, 4)?;
                let Some((name, is_atomic, byte_stride)) = self.buf_target(&ops[0]) else {
                    return Ok(());
                };
                let row = self.read_u32(&ops[1], 0);
                let off = self.read_u32(&ops[2], 0);
                let stride_w = byte_stride.max(4) / 4;
                let base_w = format!("(({row}) * {stride_w}u + (({off}) >> 2u))");
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let val = self.read_u32(&ops[3], i);
                        if is_atomic {
                            self.line(&format!("atomicStore(&{name}[{base_w} + {i}u], {val});"));
                        } else {
                            self.line(&format!("{name}[{base_w} + {i}u] = {val};"));
                        }
                    }
                }
            }
            Opcode::ImmAtomicAlloc | Opcode::ImmAtomicConsume => {
                return Err(DxbcError::EmitError(
                    "WGSL backend does not support UAV counter operations".into(),
                ));
            }
            Opcode::AtomicIAdd | Opcode::AtomicAnd | Opcode::AtomicOr | Opcode::AtomicXor
            | Opcode::AtomicUMin | Opcode::AtomicUMax => {
                need_ops(ops, 3)?;
                let Some((name, is_atomic, _)) = self.buf_target(&ops[0]) else {
                    return Ok(());
                };
                if !is_atomic {
                    return Err(DxbcError::EmitError(
                        "WGSL backend does not support atomic operations on storage textures".into(),
                    ));
                }
                let byte_off = self.read_u32(&ops[1], 0);
                let val = self.read_u32(&ops[2], 0);
                let w = format!("(({byte_off}) >> 2u)");
                let f = match inst.opcode {
                    Opcode::AtomicIAdd => "atomicAdd",
                    Opcode::AtomicAnd => "atomicAnd",
                    Opcode::AtomicOr => "atomicOr",
                    Opcode::AtomicXor => "atomicXor",
                    Opcode::AtomicUMin => "atomicMin",
                    _ => "atomicMax",
                };
                let tmp = self.next_tmp("old");
                self.line(&format!("let {tmp} = {f}(&{name}[{w}], {val});"));
            }
            Opcode::AtomicCmpStore => {
                need_ops(ops, 4)?;
                let Some((name, is_atomic, _)) = self.buf_target(&ops[0]) else {
                    return Ok(());
                };
                if !is_atomic {
                    return Err(DxbcError::EmitError(
                        "WGSL backend does not support atomic operations on storage textures".into(),
                    ));
                }
                let byte_off = self.read_u32(&ops[1], 0);
                let cmp = self.read_u32(&ops[2], 0);
                let val = self.read_u32(&ops[3], 0);
                let w = format!("(({byte_off}) >> 2u)");
                let tmp = self.next_tmp("cas");
                self.line(&format!(
                    "let {tmp} = atomicCompareExchangeWeak(&{name}[{w}], {cmp}, {val}).old_value;"
                ));
            }
            Opcode::ImmAtomicIAdd | Opcode::ImmAtomicAnd | Opcode::ImmAtomicOr
            | Opcode::ImmAtomicXor | Opcode::ImmAtomicUMin | Opcode::ImmAtomicUMax
            | Opcode::ImmAtomicExch => {
                need_ops(ops, 4)?;
                let Some((name, is_atomic, _)) = self.buf_target(&ops[1]) else {
                    return Ok(());
                };
                if !is_atomic {
                    return Err(DxbcError::EmitError(
                        "WGSL backend does not support atomic operations on storage textures".into(),
                    ));
                }
                let byte_off = self.read_u32(&ops[2], 0);
                let val = self.read_u32(&ops[3], 0);
                let w = format!("(({byte_off}) >> 2u)");
                let f = match inst.opcode {
                    Opcode::ImmAtomicIAdd => "atomicAdd",
                    Opcode::ImmAtomicAnd => "atomicAnd",
                    Opcode::ImmAtomicOr => "atomicOr",
                    Opcode::ImmAtomicXor => "atomicXor",
                    Opcode::ImmAtomicUMin => "atomicMin",
                    Opcode::ImmAtomicUMax => "atomicMax",
                    _ => "atomicExchange",
                };
                let mask = ops[0].write_mask();
                if mask != 0 && ops[0].kind != OperandType::Null {
                    self.write_u32(&ops[0], 0, &format!("{f}(&{name}[{w}], {val})"))?;
                } else {
                    let tmp = self.next_tmp("old");
                    self.line(&format!("let {tmp} = {f}(&{name}[{w}], {val});"));
                }
            }
            Opcode::ImmAtomicCmpExch => {
                need_ops(ops, 5)?;
                let Some((name, is_atomic, _)) = self.buf_target(&ops[1]) else {
                    return Ok(());
                };
                if !is_atomic {
                    return Err(DxbcError::EmitError(
                        "WGSL backend does not support atomic operations on storage textures".into(),
                    ));
                }
                let byte_off = self.read_u32(&ops[2], 0);
                let cmp = self.read_u32(&ops[3], 0);
                let val = self.read_u32(&ops[4], 0);
                let w = format!("(({byte_off}) >> 2u)");
                let expr = format!(
                    "atomicCompareExchangeWeak(&{name}[{w}], {cmp}, {val}).old_value"
                );
                let mask = ops[0].write_mask();
                if mask != 0 && ops[0].kind != OperandType::Null {
                    self.write_u32(&ops[0], 0, &expr)?;
                } else {
                    let tmp = self.next_tmp("cas");
                    self.line(&format!("let {tmp} = {expr};"));
                }
            }
            Opcode::Sample | Opcode::SampleL | Opcode::SampleB => {
                need_ops(ops, if inst.opcode == Opcode::Sample { 4 } else { 5 })?;
                let Some(tex) = self.res_entry(&ops[2]).cloned() else {
                    return Ok(());
                };
                let Some(smp) = self.res_entry(&ops[3]).cloned() else {
                    return Ok(());
                };
                let coord = match tex.dim {
                    ResourceDim::Texture1D => self.read_f32(&ops[1], 0),
                    ResourceDim::Texture2DArray => format!(
                        "vec2<f32>({}, {}), i32(max(0.0, round({})))",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1),
                        self.read_f32(&ops[1], 2)
                    ),
                    ResourceDim::TextureCubeArray => format!(
                        "vec3<f32>({}, {}, {}), i32(max(0.0, round({})))",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1),
                        self.read_f32(&ops[1], 2),
                        self.read_f32(&ops[1], 3)
                    ),
                    ResourceDim::Texture3D | ResourceDim::TextureCube => format!(
                        "vec3<f32>({}, {}, {})",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1),
                        self.read_f32(&ops[1], 2)
                    ),
                    _ => format!(
                        "vec2<f32>({}, {})",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1)
                    ),
                };
                let call = if inst.opcode == Opcode::SampleL {
                    let lod = self.read_f32(&ops[4], 0);
                    format!("textureSampleLevel({}, {}, {coord}, {lod})", tex.name, smp.name)
                } else if self.control_depth > 0 || self.prog.stage != ShaderStage::Pixel {
                    format!("textureSampleLevel({}, {}, {coord}, 0.0)", tex.name, smp.name)
                } else if inst.opcode == Opcode::SampleB {
                    let bias = self.read_f32(&ops[4], 0);
                    format!("textureSampleBias({}, {}, {coord}, {bias})", tex.name, smp.name)
                } else {
                    format!("textureSample({}, {}, {coord})", tex.name, smp.name)
                };
                let tmp = self.next_tmp("smp");
                if tex.wgsl_kind == WgslBindingKind::DepthTexture {
                    self.line(&format!("let {tmp} = bitcast<vec4<u32>>(vec4<f32>({call}));"));
                } else {
                    self.line(&format!("let {tmp} = bitcast<vec4<u32>>({call});"));
                }
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let c = lane_ch(ops[2].swizzle_lane(i));
                        if sat {
                            self.write_f32(&ops[0], i, &format!("bitcast<f32>({tmp}.{c})"), true)?;
                        } else {
                            self.write_u32(&ops[0], i, &format!("{tmp}.{c}"))?;
                        }
                    }
                }
            }
            Opcode::SampleC | Opcode::SampleCLz => {
                need_ops(ops, 5)?;
                let Some(tex) = self.res_entry(&ops[2]).cloned() else {
                    return Ok(());
                };
                let Some(smp) = self.res_entry(&ops[3]).cloned() else {
                    return Ok(());
                };
                let coord = match tex.dim {
                    ResourceDim::Texture2DArray => format!(
                        "vec2<f32>({}, {}), i32(max(0.0, round({})))",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1),
                        self.read_f32(&ops[1], 2)
                    ),
                    ResourceDim::TextureCubeArray => format!(
                        "vec3<f32>({}, {}, {}), i32(max(0.0, round({})))",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1),
                        self.read_f32(&ops[1], 2),
                        self.read_f32(&ops[1], 3)
                    ),
                    ResourceDim::TextureCube => format!(
                        "vec3<f32>({}, {}, {})",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1),
                        self.read_f32(&ops[1], 2)
                    ),
                    _ => format!(
                        "vec2<f32>({}, {})",
                        self.read_f32(&ops[1], 0),
                        self.read_f32(&ops[1], 1)
                    ),
                };
                let cmp_ref = self.read_f32(&ops[4], 0);
                let call = if inst.opcode == Opcode::SampleCLz
                    || self.control_depth > 0
                    || self.prog.stage != ShaderStage::Pixel
                {
                    format!(
                        "textureSampleCompareLevel({}, {}, {coord}, {cmp_ref})",
                        tex.name, smp.name
                    )
                } else {
                    format!(
                        "textureSampleCompare({}, {}, {coord}, {cmp_ref})",
                        tex.name, smp.name
                    )
                };
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        self.write_f32(&ops[0], i, &call, sat)?;
                    }
                }
            }
            Opcode::Ld => {
                need_ops(ops, 3)?;
                let Some(tex) = self.res_entry(&ops[2]).cloned() else {
                    return Ok(());
                };
                if matches!(
                    tex.dim,
                    ResourceDim::Buffer | ResourceDim::RawBuffer | ResourceDim::StructuredBuffer
                ) {
                    let cx = self.read_u32(&ops[1], 0);
                    let tmp = self.next_tmp("ld");
                    if tex.wgsl_kind == WgslBindingKind::StorageBufferReadWrite && tex.is_atomic_buf {
                        self.line(&format!(
                            "let {tmp} = vec4<u32>(atomicLoad(&{}[{cx}]), 0u, 0u, 0u);",
                            tex.name
                        ));
                    } else {
                        self.line(&format!(
                            "let {tmp} = vec4<u32>({}[{cx}], 0u, 0u, 0u);",
                            tex.name
                        ));
                    }
                    let mask = ops[0].write_mask();
                    for i in 0..4 {
                        if (mask & (1 << i)) != 0 {
                            let c = lane_ch(ops[2].swizzle_lane(i));
                            self.write_u32(&ops[0], i, &format!("{tmp}.{c}"))?;
                        }
                    }
                    return Ok(());
                }
                let cx = self.read_i32(&ops[1], 0);
                let cy = self.read_i32(&ops[1], 1);
                let cz = self.read_i32(&ops[1], 2);
                let lod = self.read_i32(&ops[1], 3);
                let call = match tex.dim {
                    ResourceDim::Texture1D => {
                        format!("textureLoad({}, {cx}, {lod})", tex.name)
                    }
                    ResourceDim::Texture2D => {
                        format!("textureLoad({}, vec2<i32>({cx}, {cy}), {lod})", tex.name)
                    }
                    ResourceDim::Texture2DArray => {
                        format!("textureLoad({}, vec2<i32>({cx}, {cy}), {cz}, {lod})", tex.name)
                    }
                    ResourceDim::Texture3D => {
                        format!("textureLoad({}, vec3<i32>({cx}, {cy}, {cz}), {lod})", tex.name)
                    }
                    _ => {
                        format!("textureLoad({}, vec2<i32>({cx}, {cy}), {lod})", tex.name)
                    }
                };
                let tmp = self.next_tmp("ld");
                if tex.wgsl_kind == WgslBindingKind::DepthTexture {
                    self.line(&format!("let {tmp} = bitcast<vec4<u32>>(vec4<f32>({call}));"));
                } else {
                    self.line(&format!("let {tmp} = bitcast<vec4<u32>>({call});"));
                }
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let c = lane_ch(ops[2].swizzle_lane(i));
                        self.write_u32(&ops[0], i, &format!("{tmp}.{c}"))?;
                    }
                }
            }
            Opcode::LdUavTyped => {
                need_ops(ops, 3)?;
                let Some(tex) = self.res_entry(&ops[2]).cloned() else {
                    return Ok(());
                };
                if matches!(
                    tex.dim,
                    ResourceDim::Buffer | ResourceDim::RawBuffer | ResourceDim::StructuredBuffer
                ) {
                    let cx = self.read_u32(&ops[1], 0);
                    let tmp = self.next_tmp("uavld");
                    if tex.is_atomic_buf {
                        self.line(&format!(
                            "let {tmp} = vec4<u32>(atomicLoad(&{}[{cx}]), 0u, 0u, 0u);",
                            tex.name
                        ));
                    } else {
                        self.line(&format!(
                            "let {tmp} = vec4<u32>({}[{cx}], 0u, 0u, 0u);",
                            tex.name
                        ));
                    }
                    let mask = ops[0].write_mask();
                    for i in 0..4 {
                        if (mask & (1 << i)) != 0 {
                            let c = lane_ch(ops[2].swizzle_lane(i));
                            self.write_u32(&ops[0], i, &format!("{tmp}.{c}"))?;
                        }
                    }
                    return Ok(());
                }
                let cx = self.read_i32(&ops[1], 0);
                let cy = self.read_i32(&ops[1], 1);
                let cz = self.read_i32(&ops[1], 2);
                let call = match tex.dim {
                    ResourceDim::Texture1D => format!("textureLoad({}, {cx})", tex.name),
                    ResourceDim::Texture2DArray => {
                        format!("textureLoad({}, vec2<i32>({cx}, {cy}), {cz})", tex.name)
                    }
                    ResourceDim::Texture3D => {
                        format!("textureLoad({}, vec3<i32>({cx}, {cy}, {cz}))", tex.name)
                    }
                    _ => format!("textureLoad({}, vec2<i32>({cx}, {cy}))", tex.name),
                };
                let tmp = self.next_tmp("uavld");
                self.line(&format!("let {tmp} = bitcast<vec4<u32>>({call});"));
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let c = lane_ch(ops[2].swizzle_lane(i));
                        self.write_u32(&ops[0], i, &format!("{tmp}.{c}"))?;
                    }
                }
            }
            Opcode::ResInfo => {
                need_ops(ops, 3)?;
                let Some(tex) = self.res_entry(&ops[2]).cloned() else {
                    return Ok(());
                };
                let lod = self.read_u32(&ops[1], 0);
                let is_uav_storage = matches!(
                    tex.wgsl_kind,
                    WgslBindingKind::StorageTextureWrite | WgslBindingKind::StorageTextureReadWrite
                );
                let is_buf = matches!(
                    tex.dim,
                    ResourceDim::Buffer | ResourceDim::RawBuffer | ResourceDim::StructuredBuffer
                );
                let (w_expr, h_expr, d_expr, m_expr) = if is_buf {
                    (
                        format!("arrayLength(&{})", tex.name),
                        "0u".to_string(),
                        "0u".to_string(),
                        "1u".to_string(),
                    )
                } else {
                    let dims = if is_uav_storage {
                        format!("textureDimensions({})", tex.name)
                    } else {
                        format!("textureDimensions({}, {lod})", tex.name)
                    };
                    let levels = if is_uav_storage {
                        "1u".to_string()
                    } else {
                        format!("textureNumLevels({})", tex.name)
                    };
                    match tex.dim {
                        ResourceDim::Texture1D => (dims, "1u".to_string(), "1u".to_string(), levels),
                        ResourceDim::Texture2D | ResourceDim::TextureCube => {
                            let dtmp = self.next_tmp("rdim");
                            self.line(&format!("let {dtmp} = {dims};"));
                            (
                                format!("{dtmp}.x"),
                                format!("{dtmp}.y"),
                                if tex.dim == ResourceDim::TextureCube {
                                    "6u".to_string()
                                } else {
                                    "1u".to_string()
                                },
                                levels,
                            )
                        }
                        ResourceDim::Texture2DArray => {
                            let dtmp = self.next_tmp("rdim");
                            self.line(&format!("let {dtmp} = {dims};"));
                            (
                                format!("{dtmp}.x"),
                                format!("{dtmp}.y"),
                                format!("textureNumLayers({})", tex.name),
                                levels,
                            )
                        }
                        ResourceDim::Texture3D => {
                            let dtmp = self.next_tmp("rdim");
                            self.line(&format!("let {dtmp} = {dims};"));
                            (
                                format!("{dtmp}.x"),
                                format!("{dtmp}.y"),
                                format!("{dtmp}.z"),
                                levels,
                            )
                        }
                        _ => {
                            let dtmp = self.next_tmp("rdim");
                            self.line(&format!("let {dtmp} = {dims};"));
                            (
                                format!("{dtmp}.x"),
                                format!("{dtmp}.y"),
                                "1u".to_string(),
                                levels,
                            )
                        }
                    }
                };
                let is_uint_ret = (inst.controls & 0x2) != 0;
                let vals = [w_expr, h_expr, d_expr, m_expr];
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let lane = ops[2].swizzle_lane(i);
                        let v = &vals[lane.min(3)];
                        if is_uint_ret {
                            self.write_u32(&ops[0], i, v)?;
                        } else {
                            self.write_f32(&ops[0], i, &format!("f32({v})"), false)?;
                        }
                    }
                }
            }
            Opcode::BufInfo => {
                need_ops(ops, 2)?;
                let Some(buf) = self.res_entry(&ops[1]).cloned() else {
                    return Ok(());
                };
                let stride_w = (buf.byte_stride.max(4) / 4).max(1);
                let len_expr = if stride_w > 1 {
                    format!("(arrayLength(&{}) / {stride_w}u)", buf.name)
                } else {
                    format!("arrayLength(&{})", buf.name)
                };
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        self.write_u32(&ops[0], i, &len_expr)?;
                    }
                }
            }
            Opcode::SwapC => {
                need_ops(ops, 5)?;
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let cond = self.read_u32(&ops[2], i);
                        let a = self.read_u32(&ops[3], i);
                        let b = self.read_u32(&ops[4], i);
                        let ta = self.next_tmp("swpa");
                        let tb = self.next_tmp("swpb");
                        self.line(&format!("let {ta} = select({a}, {b}, ({cond}) != 0u);"));
                        self.line(&format!("let {tb} = select({b}, {a}, ({cond}) != 0u);"));
                        self.write_u32(&ops[0], i, &ta)?;
                        self.write_u32(&ops[1], i, &tb)?;
                    }
                }
            }
            Opcode::Gather4 | Opcode::Gather4C | Opcode::Gather4Po | Opcode::Gather4PoC => {
                let is_po = matches!(inst.opcode, Opcode::Gather4Po | Opcode::Gather4PoC);
                let is_cmp = matches!(inst.opcode, Opcode::Gather4C | Opcode::Gather4PoC);
                need_ops(ops, if is_po && is_cmp { 6 } else if is_po || is_cmp { 5 } else { 4 })?;
                let tex_idx = if is_po { 3 } else { 2 };
                let smp_idx = if is_po { 4 } else { 3 };
                let Some(tex) = self.res_entry(&ops[tex_idx]).cloned() else {
                    return Ok(());
                };
                let Some(smp) = self.res_entry(&ops[smp_idx]).cloned() else {
                    return Ok(());
                };
                let uv = format!(
                    "vec2<f32>({}, {})",
                    self.read_f32(&ops[1], 0),
                    self.read_f32(&ops[1], 1)
                );
                let comp = ops[smp_idx].swizzle_lane(0);
                let call = if is_cmp {
                    let cmp_ref = self.read_f32(&ops[smp_idx + 1], 0);
                    if is_po {
                        if ops[2].kind != OperandType::Immediate32 || ops[2].imm32.len() < 2 {
                            return Err(DxbcError::EmitError(
                                "WGSL textureGather offset must be a compile-time constant".into(),
                            ));
                        }
                        let ox = ops[2].imm32[ops[2].swizzle_lane(0).min(3)] as i32;
                        let oy = ops[2].imm32[ops[2].swizzle_lane(1).min(3)] as i32;
                        format!(
                            "textureGatherCompare({}, {}, {uv}, {cmp_ref}, vec2<i32>({ox}, {oy}))",
                            tex.name, smp.name
                        )
                    } else {
                        format!(
                            "textureGatherCompare({}, {}, {uv}, {cmp_ref})",
                            tex.name, smp.name
                        )
                    }
                } else if is_po {
                    if ops[2].kind != OperandType::Immediate32 || ops[2].imm32.len() < 2 {
                        return Err(DxbcError::EmitError(
                            "WGSL textureGather offset must be a compile-time constant".into(),
                        ));
                    }
                    let ox = ops[2].imm32[ops[2].swizzle_lane(0).min(3)] as i32;
                    let oy = ops[2].imm32[ops[2].swizzle_lane(1).min(3)] as i32;
                    format!(
                        "textureGather({comp}, {}, {}, {uv}, vec2<i32>({ox}, {oy}))",
                        tex.name, smp.name
                    )
                } else {
                    format!("textureGather({comp}, {}, {}, {uv})", tex.name, smp.name)
                };
                let tmp = self.next_tmp("g4");
                self.line(&format!("let {tmp} = bitcast<vec4<u32>>({call});"));
                let mask = ops[0].write_mask();
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        let c = lane_ch(ops[tex_idx].swizzle_lane(i));
                        self.write_u32(&ops[0], i, &format!("{tmp}.{c}"))?;
                    }
                }
            }
            Opcode::StoreUavTyped => {
                need_ops(ops, 3)?;
                let Some(tex) = self.res_entry(&ops[0]).cloned() else {
                    return Ok(());
                };
                if matches!(
                    tex.dim,
                    ResourceDim::Buffer | ResourceDim::RawBuffer | ResourceDim::StructuredBuffer
                ) {
                    let cx = self.read_u32(&ops[1], 0);
                    let val = self.read_u32(&ops[2], 0);
                    if tex.is_atomic_buf {
                        self.line(&format!("atomicStore(&{}[{cx}], {val});", tex.name));
                    } else {
                        self.line(&format!("{}[{cx}] = {val};", tex.name));
                    }
                    return Ok(());
                }
                let cx = self.read_i32(&ops[1], 0);
                let cy = self.read_i32(&ops[1], 1);
                let cz = self.read_i32(&ops[1], 2);
                let v = match tex.ret {
                    ReturnType::Uint => format!(
                        "vec4<u32>({}, {}, {}, {})",
                        self.read_u32(&ops[2], 0),
                        self.read_u32(&ops[2], 1),
                        self.read_u32(&ops[2], 2),
                        self.read_u32(&ops[2], 3)
                    ),
                    ReturnType::Sint => format!(
                        "vec4<i32>({}, {}, {}, {})",
                        self.read_i32(&ops[2], 0),
                        self.read_i32(&ops[2], 1),
                        self.read_i32(&ops[2], 2),
                        self.read_i32(&ops[2], 3)
                    ),
                    _ => format!(
                        "vec4<f32>({}, {}, {}, {})",
                        self.read_f32(&ops[2], 0),
                        self.read_f32(&ops[2], 1),
                        self.read_f32(&ops[2], 2),
                        self.read_f32(&ops[2], 3)
                    ),
                };
                let stmt = match tex.dim {
                    ResourceDim::Texture1D => format!("textureStore({}, {cx}, {v});", tex.name),
                    ResourceDim::Texture2DArray => {
                        format!("textureStore({}, vec2<i32>({cx}, {cy}), {cz}, {v});", tex.name)
                    }
                    ResourceDim::Texture3D => {
                        format!("textureStore({}, vec3<i32>({cx}, {cy}, {cz}), {v});", tex.name)
                    }
                    _ => format!("textureStore({}, vec2<i32>({cx}, {cy}), {v});", tex.name),
                };
                self.line(&stmt);
            }
            other => {
                return Err(DxbcError::EmitError(format!(
                    "WGSL backend does not yet support SM5 opcode {other:?}"
                )));
            }
        }
        Ok(())
    }
}
