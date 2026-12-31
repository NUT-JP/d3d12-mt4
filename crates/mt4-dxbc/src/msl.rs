//! Clean-room SM4.0 / SM5.0 / SM5.1 to Metal Shading Language 4 code generator.
//!
//! Emits MSL matching `mt4-core`'s Metal 4 bindless ABI:
//! - Top-level root argument buffer at `[[buffer(2)]]` (`4B` inline root constants, `8B` GPU VAs).
//! - 24-byte `IrDescriptorTableEntry` records (`{ gpu_va, texture_view_id, metadata }`).
//! - Static samplers bound directly at `[[sampler(shader_register)]]`.
//! - Vertex stage-in attributes starting at `[[attribute(11)]]`.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::container::{DxbcContainer, ShaderStage, SigComponentType, SigElement, SystemValue};
use crate::sm5::{
    CbDecl, Instruction, InterpMode, Opcode, Operand, OperandIndex, OperandModifier, OperandType,
    ResourceDecl, ResourceDim, ReturnType, SamplerDecl, Sm5Program, TgsmDecl,
};
use crate::{
    DescType, DxbcError, DxbcStageInAttr, DxbcTranslation, MslArgumentSpace, MslBindingModel,
    PixelShaderOptions, RootBindingPlan, RootParamBinding, RtvFormatClass, StageOutputVar,
    StandaloneDxbcTranslation, StandaloneMslBinding, StaticSamplerBinding, StreamOutputPlan,
    STAGE_IN_ATTRIBUTE_START_INDEX,
};

/// Shared MSL 4 StreamOutput ABI structs, primitive/index resolver, vertex attribute puller,
/// and bounds-checked SO buffer writer (reused by `mt4-dxil`).
pub const MT4_SO_MSL_HELPERS: &str = r#"
struct Mt4SoTarget {
    uint64_t buf_va;
    uint64_t buf_size;
    uint64_t base_offset;
    uint32_t stride;
    uint32_t max_verts;
};

struct Mt4SoVb {
    uint64_t va;
    uint32_t size;
    uint32_t stride;
};

struct Mt4SoDrawInfo {
    uint32_t total_verts;
    uint32_t emitted_per_inst;
    uint32_t start_vertex;
    uint32_t start_instance;
    uint32_t topology;
    uint32_t is_indexed;
    uint32_t ib_is_u16;
    uint32_t start_index;
    uint64_t ib_va;
    uint32_t ib_size;
    uint32_t strip_cut;
    uint64_t expanded_va;
    uint32_t use_expanded;
    uint32_t _pad0;
    Mt4SoTarget targets[4];
    Mt4SoVb vbs[16];
};

static inline uint mt4_so_load_u32(uint64_t addr) {
    const device uchar* p = reinterpret_cast<const device uchar*>(addr);
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

static inline uint mt4_so_load_u16(uint64_t addr) {
    const device uchar* p = reinterpret_cast<const device uchar*>(addr);
    return uint(p[0]) | (uint(p[1]) << 8u);
}

static inline uint mt4_so_resolve_vid(constant Mt4SoDrawInfo& so, uint out_v, thread uint& out_sv_vid) {
    if (so.use_expanded != 0u && so.expanded_va != 0ul) {
        uint idx_val = mt4_so_load_u32(so.expanded_va + uint64_t(out_v) * 4ul);
        out_sv_vid = idx_val;
        return uint(int(idx_val) + int(so.start_vertex));
    }
    uint raw_pos = out_v;
    if (so.topology == 3u) {
        uint seg = out_v >> 1u;
        raw_pos = seg + (out_v & 1u);
    } else if (so.topology == 5u) {
        uint tri = out_v / 3u;
        uint c = out_v % 3u;
        if ((tri & 1u) != 0u) {
            c = (c == 1u) ? 2u : ((c == 2u) ? 1u : 0u);
        }
        raw_pos = tri + c;
    }
    if (so.is_indexed != 0u) {
        uint ib_idx = so.start_index + raw_pos;
        uint idx_val = 0u;
        if (so.ib_va != 0ul) {
            if (so.ib_is_u16 != 0u) {
                uint64_t off = uint64_t(ib_idx) * 2ul;
                if (off + 2ul <= uint64_t(so.ib_size)) {
                    idx_val = mt4_so_load_u16(so.ib_va + off);
                }
            } else {
                uint64_t off = uint64_t(ib_idx) * 4ul;
                if (off + 4ul <= uint64_t(so.ib_size)) {
                    idx_val = mt4_so_load_u32(so.ib_va + off);
                }
            }
        }
        out_sv_vid = idx_val;
        return uint(int(idx_val) + int(so.start_vertex));
    }
    out_sv_vid = raw_pos;
    return so.start_vertex + raw_pos;
}

static inline float mt4_so_unpack_ufloat(uint bits, uint mbits) {
    uint exp = bits >> mbits;
    uint mant = bits & ((1u << mbits) - 1u);
    if (exp == 0x1Fu) return as_type<float>(0x7F800000u | (mant << (23u - mbits)));
    if (exp == 0u) return ldexp(float(mant), -14 - int(mbits));
    return as_type<float>(((exp + 112u) << 23u) | (mant << (23u - mbits)));
}

static inline uint4 mt4_so_pull_attr(constant Mt4SoVb& vb, uint vert_idx, uint elem_off, uint dxgi_fmt) {
    if (vb.va == 0ul) return uint4(0u);
    uint64_t base = uint64_t(vert_idx) * uint64_t(vb.stride) + uint64_t(elem_off);
    uint64_t lim = uint64_t(vb.size);
    const uint f1 = 0x3F800000u;
    switch (dxgi_fmt) {
        case 2u: case 3u: case 4u: {
            if (base + 16ul > lim) return uint4(0u);
            return uint4(mt4_so_load_u32(vb.va + base), mt4_so_load_u32(vb.va + base + 4ul),
                         mt4_so_load_u32(vb.va + base + 8ul), mt4_so_load_u32(vb.va + base + 12ul));
        }
        case 6u: case 7u: case 8u: {
            if (base + 12ul > lim) return uint4(0u);
            uint w = (dxgi_fmt == 6u) ? f1 : 1u;
            return uint4(mt4_so_load_u32(vb.va + base), mt4_so_load_u32(vb.va + base + 4ul),
                         mt4_so_load_u32(vb.va + base + 8ul), w);
        }
        case 16u: case 17u: case 18u: {
            if (base + 8ul > lim) return uint4(0u);
            uint w = (dxgi_fmt == 16u) ? f1 : 1u;
            return uint4(mt4_so_load_u32(vb.va + base), mt4_so_load_u32(vb.va + base + 4ul), 0u, w);
        }
        case 41u: case 42u: case 43u: {
            if (base + 4ul > lim) return uint4(0u);
            uint w = (dxgi_fmt == 41u) ? f1 : 1u;
            return uint4(mt4_so_load_u32(vb.va + base), 0u, 0u, w);
        }
        case 10u: case 11u: case 12u: case 13u: case 14u: {
            if (base + 8ul > lim) return uint4(0u);
            uint a = mt4_so_load_u16(vb.va + base);
            uint b = mt4_so_load_u16(vb.va + base + 2ul);
            uint c = mt4_so_load_u16(vb.va + base + 4ul);
            uint d = mt4_so_load_u16(vb.va + base + 6ul);
            if (dxgi_fmt == 10u) return as_type<uint4>(float4(float(as_type<half>(ushort(a))), float(as_type<half>(ushort(b))), float(as_type<half>(ushort(c))), float(as_type<half>(ushort(d)))));
            if (dxgi_fmt == 11u) return as_type<uint4>(float4(a, b, c, d) / 65535.0f);
            if (dxgi_fmt == 12u) return uint4(a, b, c, d);
            if (dxgi_fmt == 13u) return as_type<uint4>(clamp(float4(short(a), short(b), short(c), short(d)) / 32767.0f, -1.0f, 1.0f));
            return as_type<uint4>(int4(int(short(a)), int(short(b)), int(short(c)), int(short(d))));
        }
        case 34u: case 35u: case 36u: case 37u: case 38u: {
            if (base + 4ul > lim) return uint4(0u);
            uint a = mt4_so_load_u16(vb.va + base);
            uint b = mt4_so_load_u16(vb.va + base + 2ul);
            if (dxgi_fmt == 34u) return as_type<uint4>(float4(float(as_type<half>(ushort(a))), float(as_type<half>(ushort(b))), 0.0f, 1.0f));
            if (dxgi_fmt == 35u) return as_type<uint4>(float4(float(a) / 65535.0f, float(b) / 65535.0f, 0.0f, 1.0f));
            if (dxgi_fmt == 36u) return uint4(a, b, 0u, 1u);
            if (dxgi_fmt == 37u) return as_type<uint4>(float4(clamp(float(short(a)) / 32767.0f, -1.0f, 1.0f), clamp(float(short(b)) / 32767.0f, -1.0f, 1.0f), 0.0f, 1.0f));
            return as_type<uint4>(int4(int(short(a)), int(short(b)), 0, 1));
        }
        case 28u: case 30u: case 31u: case 32u: case 87u: {
            if (base + 4ul > lim) return uint4(0u);
            const device uchar* p = reinterpret_cast<const device uchar*>(vb.va + base);
            uint4 c = uint4(p[0], p[1], p[2], p[3]);
            if (dxgi_fmt == 87u) c = uint4(p[2], p[1], p[0], p[3]);
            if (dxgi_fmt == 28u || dxgi_fmt == 87u) return as_type<uint4>(float4(c) / 255.0f);
            if (dxgi_fmt == 30u) return c;
            if (dxgi_fmt == 31u) return as_type<uint4>(clamp(float4(char(p[0]), char(p[1]), char(p[2]), char(p[3])) / 127.0f, -1.0f, 1.0f));
            return as_type<uint4>(int4(int(char(p[0])), int(char(p[1])), int(char(p[2])), int(char(p[3]))));
        }
        case 49u: case 50u: case 51u: case 52u: {
            if (base + 2ul > lim) return uint4(0u);
            const device uchar* p = reinterpret_cast<const device uchar*>(vb.va + base);
            if (dxgi_fmt == 49u) return as_type<uint4>(float4(float(p[0]) / 255.0f, float(p[1]) / 255.0f, 0.0f, 1.0f));
            if (dxgi_fmt == 50u) return uint4(p[0], p[1], 0u, 1u);
            if (dxgi_fmt == 51u) return as_type<uint4>(float4(clamp(float(char(p[0])) / 127.0f, -1.0f, 1.0f), clamp(float(char(p[1])) / 127.0f, -1.0f, 1.0f), 0.0f, 1.0f));
            return as_type<uint4>(int4(int(char(p[0])), int(char(p[1])), 0, 1));
        }
        case 61u: case 62u: case 63u: case 64u: {
            if (base + 1ul > lim) return uint4(0u);
            uchar b0 = *reinterpret_cast<const device uchar*>(vb.va + base);
            if (dxgi_fmt == 61u) return as_type<uint4>(float4(float(b0) / 255.0f, 0.0f, 0.0f, 1.0f));
            if (dxgi_fmt == 62u) return uint4(b0, 0u, 0u, 1u);
            if (dxgi_fmt == 63u) return as_type<uint4>(float4(clamp(float(char(b0)) / 127.0f, -1.0f, 1.0f), 0.0f, 0.0f, 1.0f));
            return as_type<uint4>(int4(int(char(b0)), 0, 0, 1));
        }
        case 54u: case 56u: case 57u: case 58u: case 59u: {
            if (base + 2ul > lim) return uint4(0u);
            uint a = mt4_so_load_u16(vb.va + base);
            if (dxgi_fmt == 54u) return as_type<uint4>(float4(float(as_type<half>(ushort(a))), 0.0f, 0.0f, 1.0f));
            if (dxgi_fmt == 56u) return as_type<uint4>(float4(float(a) / 65535.0f, 0.0f, 0.0f, 1.0f));
            if (dxgi_fmt == 57u) return uint4(a, 0u, 0u, 1u);
            if (dxgi_fmt == 58u) return as_type<uint4>(float4(clamp(float(short(a)) / 32767.0f, -1.0f, 1.0f), 0.0f, 0.0f, 1.0f));
            return as_type<uint4>(int4(int(short(a)), 0, 0, 1));
        }
        case 26u: {
            if (base + 4ul > lim) return uint4(0u);
            uint w = mt4_so_load_u32(vb.va + base);
            float r = mt4_so_unpack_ufloat(w & 0x7FFu, 6u);
            float g = mt4_so_unpack_ufloat((w >> 11u) & 0x7FFu, 6u);
            float b = mt4_so_unpack_ufloat((w >> 22u) & 0x3FFu, 5u);
            return as_type<uint4>(float4(r, g, b, 1.0f));
        }
        case 67u: {
            if (base + 4ul > lim) return uint4(0u);
            uint w = mt4_so_load_u32(vb.va + base);
            int exp = int((w >> 27u) & 0x1Fu) - 24;
            float r = ldexp(float(w & 0x1FFu), exp);
            float g = ldexp(float((w >> 9u) & 0x1FFu), exp);
            float b = ldexp(float((w >> 18u) & 0x1FFu), exp);
            return as_type<uint4>(float4(r, g, b, 1.0f));
        }
        case 24u: case 25u: {
            if (base + 4ul > lim) return uint4(0u);
            uint w = mt4_so_load_u32(vb.va + base);
            uint r = w & 0x3FFu;
            uint g = (w >> 10u) & 0x3FFu;
            uint b = (w >> 20u) & 0x3FFu;
            uint a = (w >> 30u) & 0x3u;
            if (dxgi_fmt == 24u) return as_type<uint4>(float4(float(r) / 1023.0f, float(g) / 1023.0f, float(b) / 1023.0f, float(a) / 3.0f));
            return uint4(r, g, b, a);
        }
        default: {
            if (base + 4ul > lim) return uint4(0u);
            return uint4(mt4_so_load_u32(vb.va + base), 0u, 0u, f1);
        }
    }
}

static inline void mt4_so_write_u32(constant Mt4SoTarget& t, uint gid, uint field_byte_off, uint val) {
    if (t.buf_va == 0ul || gid >= t.max_verts) return;
    uint64_t off = t.base_offset + uint64_t(gid) * uint64_t(t.stride) + uint64_t(field_byte_off);
    if (off + 4ul > t.buf_size) return;
    device uchar* p = reinterpret_cast<device uchar*>(t.buf_va + off);
    p[0] = uchar(val & 0xFFu);
    p[1] = uchar((val >> 8u) & 0xFFu);
    p[2] = uchar((val >> 16u) & 0xFFu);
    p[3] = uchar((val >> 24u) & 0xFFu);
}
"#;

const OFFSET_APPEND: u32 = u32::MAX;
const D3D12_SHADER_VISIBILITY_ALL: u32 = 0;
const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
const D3D12_SHADER_VISIBILITY_HULL: u32 = 2;
const D3D12_SHADER_VISIBILITY_DOMAIN: u32 = 3;
const D3D12_SHADER_VISIBILITY_GEOMETRY: u32 = 4;
const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ResInfoReturnType {
    Float,
    RcpFloat,
    Uint,
}

impl ResInfoReturnType {
    fn from_controls(controls: u32) -> Self {
        match controls & 0x3 {
            1 => Self::RcpFloat,
            2 => Self::Uint,
            _ => Self::Float,
        }
    }
}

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

#[derive(Clone, Debug)]
struct StandaloneParamDecl {
    decl_str: String,
}

struct Emitter<'a> {
    container: &'a DxbcContainer,
    prog: &'a Sm5Program,
    params: Vec<ResolvedParam>,
    static_samplers: &'a [StaticSamplerBinding],
    so_plan: Option<&'a StreamOutputPlan>,
    ps_opts: Option<&'a PixelShaderOptions>,
    binding_model: MslBindingModel,
    standalone_params: Vec<StandaloneParamDecl>,
    standalone_bindings: Vec<StandaloneMslBinding>,
    standalone_map: BTreeMap<(DescType, u32, u32), BindingLoc>,
    stage_out_vars: Vec<StageOutputVar>,
    out: String,
    indent: usize,
    max_input_reg: usize,
    max_output_reg: usize,
    has_root_args: bool,
    ret_stmt: String,
}

#[derive(Copy, Clone, Debug, Ord, PartialOrd, Eq, PartialEq)]
struct RegKey(u32, u32);

struct StandaloneBindings {
    params: Vec<StandaloneParamDecl>,
    bindings: Vec<StandaloneMslBinding>,
    map: BTreeMap<(DescType, u32, u32), BindingLoc>,
}

fn build_standalone_dxbc_bindings(prog: &Sm5Program) -> Result<StandaloneBindings, DxbcError> {
    // Reject unbounded arrays, dynamic resource indexing, and UAV counters in standalone mode.
    for cb in &prog.cbuffers {
        if cb.upper_bound == u32::MAX || cb.upper_bound.saturating_sub(cb.lower_bound) >= 64 {
            return Err(DxbcError::EmitError(format!(
                "unbounded or overly large CBV range b{}..b{} not supported in standalone MSL mode",
                cb.lower_bound, cb.upper_bound
            )));
        }
    }
    for r in prog.srvs.iter().chain(prog.uavs.iter()) {
        if r.upper_bound == u32::MAX || r.upper_bound.saturating_sub(r.lower_bound) >= 64 {
            return Err(DxbcError::EmitError(format!(
                "unbounded or overly large resource range (space {}) not supported in standalone MSL mode",
                r.space
            )));
        }
    }
    for s in &prog.samplers {
        if s.upper_bound == u32::MAX || s.upper_bound.saturating_sub(s.lower_bound) >= 64 {
            return Err(DxbcError::EmitError(format!(
                "unbounded or overly large sampler range s{}..s{} not supported in standalone MSL mode",
                s.lower_bound, s.upper_bound
            )));
        }
    }

    let mut srv_uses_cmp: BTreeSet<RegKey> = BTreeSet::new();
    let mut srv_uses_non_cmp: BTreeSet<RegKey> = BTreeSet::new();
    let mut srv_uses_sample: BTreeSet<RegKey> = BTreeSet::new();

    for ins in &prog.instructions {
        if matches!(ins.opcode, Opcode::ImmAtomicAlloc | Opcode::ImmAtomicConsume) {
            return Err(DxbcError::EmitError(
                "UAV append/consume counters are not supported in standalone MSL mode".into(),
            ));
        }
        // Check for dynamic register indexing on CBV/SRV/UAV/Sampler operands.
        for op in &ins.operands {
            match op.kind {
                OperandType::ConstantBuffer
                    if prog.is_sm51()
                        && op.indices.len() == 3
                        && op.indices[1].as_imm().is_none() =>
                {
                    return Err(DxbcError::EmitError(
                        "dynamic CBV register indexing is not supported in standalone MSL mode"
                            .into(),
                    ));
                }
                OperandType::Resource | OperandType::UnorderedAccessView | OperandType::Sampler
                    if prog.is_sm51()
                        && op.indices.len() == 2
                        && op.indices[1].as_imm().is_none() =>
                {
                    return Err(DxbcError::EmitError(
                        "dynamic resource/sampler indexing is not supported in standalone MSL mode"
                            .into(),
                    ));
                }
                _ => {}
            }
        }

        let (is_sample_op, is_cmp, res_idx) = match ins.opcode {
            Opcode::Sample
            | Opcode::SampleL
            | Opcode::SampleB
            | Opcode::SampleD
            | Opcode::Gather4 => (true, false, Some(2)),
            Opcode::Gather4Po => (true, false, Some(3)),
            Opcode::SampleC | Opcode::SampleCLz | Opcode::Gather4C => (true, true, Some(2)),
            Opcode::Gather4PoC => (true, true, Some(3)),
            Opcode::Ld | Opcode::LdMs | Opcode::ResInfo => (false, false, Some(2)),
            _ => (false, false, None),
        };
        if let Some(ri) = res_idx {
            if let Some(op) = ins.operands.get(ri) {
                if op.kind == OperandType::Resource {
                    let id = op.indices.first().and_then(OperandIndex::as_imm);
                    let dyn_reg = if prog.is_sm51() && op.indices.len() == 2 {
                        op.indices[1].as_imm()
                    } else {
                        None
                    };
                    if let Some(id) = id {
                        if let Some(decl) = prog.srvs.iter().find(|d| d.id == id) {
                            let reg = dyn_reg.unwrap_or(decl.lower_bound);
                            let key = RegKey(decl.space, reg);
                            if is_cmp {
                                srv_uses_cmp.insert(key);
                            } else {
                                srv_uses_non_cmp.insert(key);
                            }
                            if is_sample_op {
                                srv_uses_sample.insert(key);
                            }
                        }
                    }
                }
            }
        }
    }

    if prog.stage == ShaderStage::Vertex && !prog.uavs.is_empty() {
        return Err(DxbcError::EmitError(
            "writable UAV resources in non-void vertex shader are unsupported in standalone MSL mode; use mt4-bindless mode".into(),
        ));
    }

    if let Some(key) = srv_uses_cmp.intersection(&srv_uses_non_cmp).next() {
        return Err(DxbcError::EmitError(format!(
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
    for cb in &prog.cbuffers {
        for r in cb.lower_bound..=cb.upper_bound {
            cbs.push((RegKey(cb.space, r), cb.size_vec4s));
        }
    }
    cbs.sort_by_key(|(k, _)| *k);
    cbs.dedup_by_key(|(k, _)| *k);
    for (RegKey(space, reg), size_vec4s) in cbs {
        if buf_slot > 30 {
            return Err(DxbcError::EmitError(
                "standalone MSL exceeds Metal's 31 buffer binding slots (0..=30); use mt4-bindless mode".into(),
            ));
        }
        let name = format!("cb_s{space}_b{reg}");
        let idx = buf_slot;
        buf_slot += 1;
        params.push(StandaloneParamDecl {
            decl_str: format!("const device uchar* {name} [[buffer({idx})]]"),
        });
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
                byte_len: size_vec4s.saturating_mul(16),
                bounded: size_vec4s > 0,
            },
        );
    }

    let mut srv_bufs: Vec<RegKey> = Vec::new();
    let mut srv_texs: Vec<(RegKey, &ResourceDecl)> = Vec::new();
    for r in &prog.srvs {
        for reg in r.lower_bound..=r.upper_bound {
            let key = RegKey(r.space, reg);
            if matches!(r.dim, ResourceDim::RawBuffer | ResourceDim::StructuredBuffer) {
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
            return Err(DxbcError::EmitError(
                "standalone MSL exceeds Metal's 31 buffer binding slots (0..=30); use mt4-bindless mode".into(),
            ));
        }
        let name = format!("srv_s{space}_t{reg}");
        let idx = buf_slot;
        buf_slot += 1;
        params.push(StandaloneParamDecl {
            decl_str: format!("const device uchar* {name} [[buffer({idx})]]"),
        });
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
    let mut uav_texs: Vec<(RegKey, &ResourceDecl)> = Vec::new();
    for r in &prog.uavs {
        for reg in r.lower_bound..=r.upper_bound {
            let key = RegKey(r.space, reg);
            if matches!(r.dim, ResourceDim::RawBuffer | ResourceDim::StructuredBuffer) {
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
            return Err(DxbcError::EmitError(
                "standalone MSL exceeds Metal's 31 buffer binding slots (0..=30); use mt4-bindless mode".into(),
            ));
        }
        let name = format!("uav_s{space}_u{reg}");
        let idx = buf_slot;
        buf_slot += 1;
        params.push(StandaloneParamDecl {
            decl_str: format!("device uchar* {name} [[buffer({idx})]]"),
        });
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
    for (key @ RegKey(space, reg), decl) in srv_texs {
        let is_cmp = srv_uses_cmp.contains(&key);
        let for_sample = srv_uses_sample.contains(&key);
        let tex_ty = msl_texture_type(decl.dim, decl.return_type, false, is_cmp, for_sample)?;
        let name = format!("srv_s{space}_t{reg}");
        let idx = tex_slot;
        tex_slot += 1;
        params.push(StandaloneParamDecl {
            decl_str: format!("{tex_ty} {name} [[texture({idx})]]"),
        });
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
            BindingLoc::StandaloneTexture {
                param_name: name,
            },
        );
    }

    uav_texs.sort_by_key(|(k, _)| *k);
    uav_texs.dedup_by_key(|(k, _)| *k);
    for (RegKey(space, reg), decl) in uav_texs {
        let tex_ty = msl_texture_type(decl.dim, decl.return_type, true, false, false)?;
        let name = format!("uav_s{space}_u{reg}");
        let idx = tex_slot;
        tex_slot += 1;
        params.push(StandaloneParamDecl {
            decl_str: format!("{tex_ty} {name} [[texture({idx})]]"),
        });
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
            BindingLoc::StandaloneTexture {
                param_name: name,
            },
        );
    }

    let mut samps: Vec<RegKey> = Vec::new();
    for s in &prog.samplers {
        for reg in s.lower_bound..=s.upper_bound {
            samps.push(RegKey(s.space, reg));
        }
    }
    samps.sort();
    samps.dedup();
    for RegKey(space, reg) in samps {
        let name = format!("samp_s{space}_s{reg}");
        let idx = samp_slot;
        samp_slot += 1;
        params.push(StandaloneParamDecl {
            decl_str: format!("sampler {name} [[sampler({idx})]]"),
        });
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

    Ok(StandaloneBindings {
        params,
        bindings,
        map,
    })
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
            } => {
                out.push(ResolvedParam::Constants32Bit {
                    param_idx,
                    visibility: *visibility,
                    shader_register: *shader_register,
                    register_space: *register_space,
                    num_32bit_values: *num_32bit_values,
                });
            }
            RootParamBinding::Descriptor {
                kind,
                shader_register,
                register_space,
                visibility,
            } => {
                out.push(ResolvedParam::Descriptor {
                    param_idx,
                    visibility: *visibility,
                    kind: *kind,
                    shader_register: *shader_register,
                    register_space: *register_space,
                });
            }
            RootParamBinding::DescriptorTable { ranges, visibility } => {
                let mut resolved = Vec::with_capacity(ranges.len());
                let mut running_offset = 0u32;
                for r in ranges {
                    let off = if r.offset_in_descriptors == OFFSET_APPEND {
                        running_offset
                    } else {
                        r.offset_in_descriptors
                    };
                    if r.num_descriptors == u32::MAX {
                        running_offset = u32::MAX;
                    } else {
                        running_offset = off.saturating_add(r.num_descriptors);
                    }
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
    container: &DxbcContainer,
    prog: &Sm5Program,
    root_plan: &RootBindingPlan,
    so_plan: Option<&StreamOutputPlan>,
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<DxbcTranslation, DxbcError> {
    let params = resolve_plan(root_plan);
    let max_input_reg = compute_max_reg(
        container.inputs.iter().map(|e| e.register),
        prog.inputs.iter().filter_map(|d| d.register),
    );
    let max_output_reg = compute_max_reg(
        container.outputs.iter().map(|e| e.register),
        prog.outputs.iter().filter_map(|d| d.register),
    );

    let has_root_args = params.iter().any(|p| match p {
        ResolvedParam::Constants32Bit {
            num_32bit_values, ..
        } => *num_32bit_values > 0,
        ResolvedParam::Descriptor { .. } | ResolvedParam::DescriptorTable { .. } => true,
    });

    let mut em = Emitter {
        container,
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
        out: String::with_capacity(4096),
        indent: 0,
        max_input_reg,
        max_output_reg,
        has_root_args,
        ret_stmt: "return;".to_string(),
    };

    let (entry_point, so_entry_point, stage_in_attributes) = em.emit_module()?;

    Ok(DxbcTranslation {
        msl_source: em.out,
        entry_point,
        so_entry_point,
        stage: prog.stage,
        stage_in_attributes,
        stage_out_vars: em.stage_out_vars,
        threads_per_threadgroup: prog.thread_group,
    })
}

pub fn emit_msl_standalone(
    container: &DxbcContainer,
    prog: &Sm5Program,
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<StandaloneDxbcTranslation, DxbcError> {
    let StandaloneBindings {
        params: standalone_params,
        bindings: standalone_bindings,
        map: standalone_map,
    } = build_standalone_dxbc_bindings(prog)?;
    let max_input_reg = compute_max_reg(
        container.inputs.iter().map(|e| e.register),
        prog.inputs.iter().filter_map(|d| d.register),
    );
    let max_output_reg = compute_max_reg(
        container.outputs.iter().map(|e| e.register),
        prog.outputs.iter().filter_map(|d| d.register),
    );

    let mut em = Emitter {
        container,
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
        out: String::with_capacity(4096),
        indent: 0,
        max_input_reg,
        max_output_reg,
        has_root_args: false,
        ret_stmt: "return;".to_string(),
    };

    let (entry_point, so_entry_point, stage_in_attributes) = em.emit_module()?;

    Ok(StandaloneDxbcTranslation {
        translation: DxbcTranslation {
            msl_source: em.out,
            entry_point,
            so_entry_point,
            stage: prog.stage,
            stage_in_attributes,
            stage_out_vars: em.stage_out_vars,
            threads_per_threadgroup: prog.thread_group,
        },
        bindings: em.standalone_bindings,
    })
}

fn compute_max_reg(
    sig_regs: impl Iterator<Item = u32>,
    decl_regs: impl Iterator<Item = u32>,
) -> usize {
    let mut count = 0usize;
    for r in sig_regs.chain(decl_regs) {
        // System-value signature elements (SV_Depth, SV_Coverage, SV_StencilRef, etc.) use
        // sentinel register 0xFFFF_FFFF and are stored in dedicated scalars, not v_reg/o_reg.
        if r < 64 {
            count = count.max(r as usize + 1);
        }
    }
    count
}

fn lane_char(lane: usize) -> char {
    match lane & 3 {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

fn msl_scalar_ty_for_ret(ret: ReturnType) -> &'static str {
    match ret {
        ReturnType::Uint => "uint",
        ReturnType::Sint => "int",
        _ => "float",
    }
}

fn msl_vec4_ty_for_sig(ty: SigComponentType) -> &'static str {
    match ty {
        SigComponentType::Uint32 => "uint4",
        SigComponentType::Sint32 => "int4",
        _ => "float4",
    }
}

fn sig_type_to_format_class(ty: SigComponentType) -> RtvFormatClass {
    match ty {
        SigComponentType::Uint32 => RtvFormatClass::Uint,
        SigComponentType::Sint32 => RtvFormatClass::Sint,
        _ => RtvFormatClass::Float,
    }
}

fn msl_vec4_ty_for_class(cls: RtvFormatClass) -> &'static str {
    match cls {
        RtvFormatClass::Uint => "uint4",
        RtvFormatClass::Sint => "int4",
        _ => "float4",
    }
}

fn msl_texture_type(
    dim: ResourceDim,
    ret: ReturnType,
    is_uav: bool,
    is_depth_cmp: bool,
    for_sample: bool,
) -> Result<String, DxbcError> {
    if is_depth_cmp {
        return match dim {
            ResourceDim::Texture2D => Ok("depth2d<float, access::sample>".into()),
            ResourceDim::Texture2DArray => Ok("depth2d_array<float, access::sample>".into()),
            ResourceDim::TextureCube => Ok("depthcube<float, access::sample>".into()),
            ResourceDim::TextureCubeArray => Ok("depthcube_array<float, access::sample>".into()),
            other => Err(DxbcError::EmitError(format!(
                "comparison sampling unsupported on {other:?}"
            ))),
        };
    }
    let elem = msl_scalar_ty_for_ret(ret);
    let access = if is_uav {
        "access::read_write"
    } else if matches!(
        dim,
        ResourceDim::Buffer | ResourceDim::Texture2DMS | ResourceDim::Texture2DMSArray
    ) {
        "access::read"
    } else if for_sample {
        "access::sample"
    } else if matches!(ret, ReturnType::Uint | ReturnType::Sint) {
        "access::read"
    } else {
        "access::sample"
    };
    let kind = match dim {
        ResourceDim::Buffer => "texture_buffer",
        ResourceDim::Texture1D => "texture1d",
        ResourceDim::Texture1DArray => "texture1d_array",
        ResourceDim::Texture2D => "texture2d",
        ResourceDim::Texture2DArray => "texture2d_array",
        ResourceDim::Texture2DMS => "texture2d_ms",
        ResourceDim::Texture2DMSArray => "texture2d_ms_array",
        ResourceDim::Texture3D => "texture3d",
        ResourceDim::TextureCube => "texturecube",
        ResourceDim::TextureCubeArray => "texturecube_array",
        other => {
            return Err(DxbcError::EmitError(format!(
                "expected texture/typed-buffer dimension, got {other:?}"
            )));
        }
    };
    Ok(format!("{kind}<{elem}, {access}>"))
}

impl<'a> Emitter<'a> {
    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn emit_preamble(&mut self) {
        if self
            .prog
            .instructions
            .iter()
            .any(|i| i.precise_mask != 0 || i.opcode == Opcode::Mad)
        {
            self.out.push_str("// MT4_PRECISE_MATH\n");
        }
        self.out.push_str(
            r#"#include <metal_stdlib>
using namespace metal;
"#,
        );
        if self.binding_model == MslBindingModel::Standalone {
            self.out.push_str(
                r#"
template <typename TexT>
struct Mt4DirectTexRef {
    TexT tex;
    uint64_t metadata;
};

struct Mt4DirectRawRef {
    uint64_t tex_id;
};
"#,
            );
        } else {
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
static inline float mt4_u2f(uint u) { return as_type<float>(u); }
static inline uint mt4_f2u(float f) { return as_type<uint>(f); }
static inline int mt4_u2i(uint u) { return as_type<int>(u); }
static inline uint mt4_i2u(int i) { return as_type<uint>(i); }
static inline uint mt4_bool(bool b) { return b ? 0xFFFFFFFFu : 0u; }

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

static inline uint mt4_udiv(uint a, uint b) { return (b == 0u) ? 0xFFFFFFFFu : (a / b); }
static inline uint mt4_urem(uint a, uint b) { return (b == 0u) ? 0xFFFFFFFFu : (a % b); }
static inline uint mt4_ishl(uint a, uint b) { return a << (b & 31u); }
static inline uint mt4_ushr(uint a, uint b) { return a >> (b & 31u); }
static inline uint mt4_ishr(int a, uint b) { return as_type<uint>(a >> (b & 31u)); }

static inline uint mt4_firstbit_hi(uint v) { return (v == 0u) ? 0xFFFFFFFFu : clz(v); }
static inline uint mt4_firstbit_lo(uint v) { return (v == 0u) ? 0xFFFFFFFFu : ctz(v); }
static inline uint mt4_firstbit_shi(int x) {
    uint v = (x < 0) ? ~uint(x) : uint(x);
    return (v == 0u) ? 0xFFFFFFFFu : clz(v);
}

static inline uint mt4_ubfe(uint w, uint o, uint v) {
    w &= 31u; o &= 31u;
    if (w == 0u) return 0u;
    if (w + o < 32u) return (v << (32u - (w + o))) >> (32u - w);
    return v >> o;
}

static inline uint mt4_ibfe(uint w, uint o, uint v) {
    w &= 31u; o &= 31u;
    if (w == 0u) return 0u;
    if (w + o < 32u) return as_type<uint>(as_type<int>(v << (32u - (w + o))) >> (32u - w));
    return as_type<uint>(as_type<int>(v) >> o);
}

static inline uint mt4_bfi(uint w, uint o, uint ins, uint base) {
    w &= 31u; o &= 31u;
    uint mask = (w == 0u) ? 0u : (((1u << w) - 1u) << o);
    return ((ins << o) & mask) | (base & ~mask);
}

static inline uint mt4_f32tof16(float f) {
    uint bits = as_type<uint>(f);
    uint sign = (bits >> 16u) & 0x8000u;
    uint exp = (bits >> 23u) & 0xFFu;
    uint mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        return sign | ((mant != 0u) ? 0x7E00u : 0x7C00u);
    }
    if (exp > 142u) {
        return sign | 0x7BFFu;
    }
    if (exp >= 113u) {
        return sign | ((exp - 112u) << 10u) | (mant >> 13u);
    }
    if (exp >= 103u) {
        uint sub = (0x00800000u | mant) >> (126u - exp);
        return sign | sub;
    }
    return sign;
}
static inline uint mt4_f16tof32(uint u) { return as_type<uint>(float(as_type<half>(ushort(u & 0xFFFFu)))); }

static inline float mt4_precise_mad(float a, float b, float c) {
#pragma clang fp contract(off)
    volatile float p = a * b;
    return p + c;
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

    fn emit_icb(&mut self) {
        if self.prog.icb.is_empty() {
            return;
        }
        let _ = writeln!(
            self.out,
            "\nconstant uint4 mt4_icb[{}] = {{",
            self.prog.icb.len()
        );
        for v in &self.prog.icb {
            let _ = writeln!(
                self.out,
                "    uint4(0x{:08x}u, 0x{:08x}u, 0x{:08x}u, 0x{:08x}u),",
                v[0], v[1], v[2], v[3]
            );
        }
        self.out.push_str("};\n");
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

    fn lookup_cb_decl(&self, id: u32) -> Option<&CbDecl> {
        self.prog.cbuffers.iter().find(|d| d.id == id)
    }

    fn lookup_srv_decl(&self, id: u32) -> Option<&ResourceDecl> {
        self.prog.srvs.iter().find(|d| d.id == id)
    }

    fn lookup_uav_decl(&self, id: u32) -> Option<&ResourceDecl> {
        self.prog.uavs.iter().find(|d| d.id == id)
    }

    fn lookup_sampler_decl(&self, id: u32) -> Option<&SamplerDecl> {
        self.prog.samplers.iter().find(|d| d.id == id)
    }

    fn lookup_tgsm_decl(&self, id: u32) -> Option<&TgsmDecl> {
        self.prog.tgsms.iter().find(|d| d.index == id)
    }

    fn emit_module(&mut self) -> Result<(String, Option<String>, Vec<DxbcStageInAttr>), DxbcError> {
        self.emit_preamble();
        self.emit_root_args_struct();
        self.emit_icb();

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
            other => Err(DxbcError::UnsupportedStage(other)),
        }
    }

    fn emit_binding_params(&self, params: &mut Vec<String>) {
        if self.binding_model == MslBindingModel::Standalone {
            for p in &self.standalone_params {
                params.push(p.decl_str.clone());
            }
            return;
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

    fn emit_local_regs(&mut self) {
        if self.prog.temp_count > 0 {
            for i in 0..self.prog.temp_count {
                self.line(&format!("uint4 r{i} = uint4(0u);"));
            }
        }
        for x in &self.prog.indexable_temps {
            let count = x.vec4_count.max(1);
            self.line(&format!("uint4 x{}[{count}] = {{ uint4(0u) }};", x.index));
        }
        if self.max_input_reg > 0 {
            self.line(&format!(
                "uint4 v_reg[{}] = {{ uint4(0u) }};",
                self.max_input_reg
            ));
        }
        if self.max_output_reg > 0 {
            self.line(&format!(
                "uint4 o_reg[{}] = {{ uint4(0u) }};",
                self.max_output_reg
            ));
        }
        for tg in &self.prog.tgsms {
            let words = tg.byte_size.div_ceil(4).max(1);
            self.line(&format!("threadgroup uint g{}[{words}];", tg.index));
        }
    }

    fn uses_operand_kind(&self, kind: OperandType) -> bool {
        fn scan_op(op: &Operand, kind: OperandType) -> bool {
            if op.kind == kind {
                return true;
            }
            for idx in &op.indices {
                match idx {
                    OperandIndex::Rel(sub) | OperandIndex::ImmPlusRel(_, sub) => {
                        if scan_op(sub, kind) {
                            return true;
                        }
                    }
                    OperandIndex::Imm(_) => {}
                }
            }
            false
        }
        if self.prog.inputs.iter().any(|d| d.kind == kind)
            || self.prog.outputs.iter().any(|d| d.kind == kind)
        {
            return true;
        }
        self.prog
            .instructions
            .iter()
            .any(|ins| ins.operands.iter().any(|op| scan_op(op, kind)))
    }

    fn emit_compute_entry(&mut self) -> Result<(), DxbcError> {
        let mut fn_params = Vec::new();
        self.emit_binding_params(&mut fn_params);
        if self.uses_operand_kind(OperandType::InputThreadId) {
            fn_params.push("uint3 v_tid [[thread_position_in_grid]]".to_string());
        }
        if self.uses_operand_kind(OperandType::InputThreadGroupId) {
            fn_params.push("uint3 v_tgid [[threadgroup_position_in_grid]]".to_string());
        }
        if self.uses_operand_kind(OperandType::InputThreadIdInGroup) {
            fn_params.push("uint3 v_gtid [[thread_position_in_threadgroup]]".to_string());
        }
        if self.uses_operand_kind(OperandType::InputThreadIdInGroupFlattened) {
            fn_params.push("uint v_gidx [[thread_index_in_threadgroup]]".to_string());
        }

        self.ret_stmt = "return;".to_string();
        self.out.push_str("\nkernel void main_cs(\n");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        self.emit_local_regs();
        self.emit_body()?;
        self.line("return;");
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_vertex_entry(&mut self) -> Result<(Vec<DxbcStageInAttr>, Option<String>), DxbcError> {
        let mut stage_in_attrs = Vec::new();
        let mut vs_in_fields: Vec<(usize, &SigElement, u32)> = Vec::new();
        let mut has_vertex_id = false;
        let mut has_instance_id = false;

        for elem in &self.container.inputs {
            match elem.system_value {
                SystemValue::VertexId => has_vertex_id = true,
                SystemValue::InstanceId => has_instance_id = true,
                _ => {
                    let k = vs_in_fields.len();
                    let base = if self.binding_model == MslBindingModel::Standalone {
                        0
                    } else {
                        STAGE_IN_ATTRIBUTE_START_INDEX
                    };
                    let attr_idx = base + k as u32;
                    stage_in_attrs.push(DxbcStageInAttr {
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
                let ty = msl_vec4_ty_for_sig(elem.component_type);
                let _ = writeln!(self.out, "    {ty} a{k} [[attribute({attr_idx})]];");
            }
            self.out.push_str("};\n");
        }

        self.out.push_str("\nstruct VsOut {\n");
        let mut has_pos_out = false;
        for (idx, elem) in self.container.outputs.iter().enumerate() {
            match elem.system_value {
                SystemValue::Position => {
                    has_pos_out = true;
                    self.out.push_str("    float4 pos [[position]];\n");
                }
                SystemValue::RenderTargetArrayIndex => {
                    self.out
                        .push_str("    uint rt_index [[render_target_array_index]];\n");
                    self.out
                        .push_str("    uint4 rt_index_v [[user(s_sv_rt_idx)]] [[flat]];\n");
                    self.stage_out_vars.push(StageOutputVar {
                        user_tag: "s_sv_rt_idx".to_string(),
                        format_class: RtvFormatClass::Uint,
                    });
                }
                SystemValue::ViewportArrayIndex => {
                    self.out
                        .push_str("    uint vp_index [[viewport_array_index]];\n");
                    self.out
                        .push_str("    uint4 vp_index_v [[user(s_sv_vp_idx)]] [[flat]];\n");
                    self.stage_out_vars.push(StageOutputVar {
                        user_tag: "s_sv_vp_idx".to_string(),
                        format_class: RtvFormatClass::Uint,
                    });
                }
                SystemValue::None | SystemValue::ClipDistance | SystemValue::CullDistance => {
                    let ty = msl_vec4_ty_for_sig(elem.component_type);
                    let tag = elem.msl_user_tag();
                    let flat = if matches!(
                        elem.component_type,
                        SigComponentType::Uint32 | SigComponentType::Sint32
                    ) {
                        " [[flat]]"
                    } else {
                        ""
                    };
                    let _ = writeln!(self.out, "    {ty} out_{idx} [[user({tag})]]{flat};");
                    self.stage_out_vars.push(StageOutputVar {
                        user_tag: tag,
                        format_class: sig_type_to_format_class(elem.component_type),
                    });
                }
                _ => {}
            }
        }
        if !has_pos_out {
            self.out.push_str("    float4 pos [[position]];\n");
        }
        self.out.push_str("};\n");

        if self.max_output_reg > 0 {
            self.out
                .push_str("\nstatic inline VsOut mt4_pack_vs_out(thread const uint4* o_reg) {\n");
            self.ret_stmt = "return mt4_pack_vs_out(o_reg);".to_string();
        } else {
            self.out.push_str("\nstatic inline VsOut mt4_pack_vs_out() {\n");
            self.ret_stmt = "return mt4_pack_vs_out();".to_string();
        }
        self.indent = 1;
        self.line("VsOut vs_out = {};");
        for (idx, elem) in self.container.outputs.iter().enumerate() {
            let reg = elem.register;
            if (reg as usize) >= self.max_output_reg {
                continue;
            }
            match elem.system_value {
                SystemValue::Position => {
                    self.line(&format!("vs_out.pos = as_type<float4>(o_reg[{reg}]);"));
                }
                SystemValue::RenderTargetArrayIndex => {
                    let lane = first_mask_lane(elem.mask);
                    self.line(&format!(
                        "vs_out.rt_index = o_reg[{reg}].{};",
                        lane_char(lane)
                    ));
                    self.line("vs_out.rt_index_v = uint4(vs_out.rt_index, 0u, 0u, 0u);");
                }
                SystemValue::ViewportArrayIndex => {
                    let lane = first_mask_lane(elem.mask);
                    self.line(&format!(
                        "vs_out.vp_index = o_reg[{reg}].{};",
                        lane_char(lane)
                    ));
                    self.line("vs_out.vp_index_v = uint4(vs_out.vp_index, 0u, 0u, 0u);");
                }
                SystemValue::None | SystemValue::ClipDistance | SystemValue::CullDistance => {
                    let cast = match elem.component_type {
                        SigComponentType::Uint32 => format!("o_reg[{reg}]"),
                        SigComponentType::Sint32 => format!("as_type<int4>(o_reg[{reg}])"),
                        _ => format!("as_type<float4>(o_reg[{reg}])"),
                    };
                    self.line(&format!("vs_out.out_{idx} = {cast};"));
                }
                _ => {}
            }
        }
        self.line("return vs_out;");
        self.indent = 0;
        self.out.push_str("}\n");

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

        self.out.push_str("\nvertex VsOut main_vs(\n");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        self.emit_local_regs();

        for (k, elem, _) in &vs_in_fields {
            let reg = elem.register;
            for lane in 0..4 {
                if (elem.mask & (1 << lane)) != 0 {
                    let lc = lane_char(lane);
                    let val = match elem.component_type {
                        SigComponentType::Uint32 => format!("in.a{k}.{lc}"),
                        SigComponentType::Sint32 => format!("mt4_i2u(in.a{k}.{lc})"),
                        _ => format!("mt4_f2u(in.a{k}.{lc})"),
                    };
                    self.line(&format!("v_reg[{reg}].{lc} = {val};"));
                }
            }
        }
        for elem in &self.container.inputs {
            let reg = elem.register;
            match elem.system_value {
                SystemValue::VertexId => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!(
                                "v_reg[{reg}].{} = (v_vid - v_base_vert);",
                                lane_char(lane)
                            ));
                        }
                    }
                }
                SystemValue::InstanceId => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!(
                                "v_reg[{reg}].{} = (v_iid - v_base_inst);",
                                lane_char(lane)
                            ));
                        }
                    }
                }
                _ => {}
            }
        }

        self.emit_body()?;

        let ret = self.ret_stmt.clone();
        self.line(&ret);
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
        vs_in_fields: &[(usize, &SigElement, u32)],
    ) -> Result<(), DxbcError> {
        self.out.push_str(MT4_SO_MSL_HELPERS);
        if self.max_output_reg > 0 {
            self.out.push_str(
                "\nstatic inline void mt4_write_so(thread const uint4* o_reg, constant Mt4SoDrawInfo& so, uint gid) {\n",
            );
            self.ret_stmt = "mt4_write_so(o_reg, so, gid); return;".to_string();
        } else {
            self.out.push_str(
                "\nstatic inline void mt4_write_so(constant Mt4SoDrawInfo& so, uint gid) {\n",
            );
            self.ret_stmt = "mt4_write_so(so, gid); return;".to_string();
        }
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
            if let Some(out_elem) = self.container.outputs.iter().find(|o| {
                o.semantic_name.eq_ignore_ascii_case(&entry.semantic_name)
                    && o.semantic_index == entry.semantic_index
            }) {
                let reg = out_elem.register;
                let base_lane = first_mask_lane(out_elem.mask);
                for c in 0..entry.component_count {
                    let lane = base_lane + (entry.start_component + c) as usize;
                    if lane < 4 && (reg as usize) < self.max_output_reg {
                        let off = field_off + (c as u32) * 4;
                        self.line(&format!(
                            "mt4_so_write_u32(so.targets[{slot}], gid, {off}u, o_reg[{reg}].{});",
                            lane_char(lane)
                        ));
                    }
                }
            }
        }
        self.indent = 0;
        self.out.push_str("}\n");

        let mut fn_params = Vec::new();
        if self.has_root_args {
            fn_params.push("constant Mt4RootArgs* root_args [[buffer(2)]]".to_string());
        }
        fn_params.push("constant Mt4SoDrawInfo& so [[buffer(3)]]".to_string());
        self.emit_static_sampler_params(&mut fn_params);
        fn_params.push("uint gid [[thread_position_in_grid]]".to_string());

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
        self.line("uint v_vid = sv_vid;");
        self.line("uint v_base_vert = 0u;");
        self.line("uint v_iid = inst;");
        self.line("uint v_base_inst = 0u;");
        self.line("(void)vb_vid; (void)v_vid; (void)v_base_vert; (void)v_iid; (void)v_base_inst;");
        self.emit_local_regs();

        for (_, elem, _) in vs_in_fields {
            if let Some(ve) = so_plan.input_elements.iter().find(|ie| {
                ie.semantic_name.eq_ignore_ascii_case(&elem.semantic_name)
                    && ie.semantic_index == elem.semantic_index
            }) {
                if ve.input_slot < 16 {
                    let reg = elem.register;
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
                        "v_reg[{reg}] = mt4_so_pull_attr(so.vbs[{}], {idx_expr}, {}u, {}u);",
                        ve.input_slot, ve.byte_offset, ve.format
                    ));
                }
            }
        }
        for elem in &self.container.inputs {
            let reg = elem.register;
            match elem.system_value {
                SystemValue::VertexId => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = sv_vid;", lane_char(lane)));
                        }
                    }
                }
                SystemValue::InstanceId => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = inst;", lane_char(lane)));
                        }
                    }
                }
                _ => {}
            }
        }

        self.emit_body()?;
        let ret = self.ret_stmt.clone();
        self.line(&ret);
        self.indent = 0;
        self.out.push_str("}\n");
        Ok(())
    }

    fn emit_pixel_entry(&mut self) -> Result<(), DxbcError> {
        let vs_outputs = self.ps_opts.and_then(|o| o.vs_outputs.as_deref());

        let mut ps_in_fields: Vec<(usize, &SigElement, InterpMode, RtvFormatClass, String)> =
            Vec::new();
        let mut has_pos_in = false;
        let mut has_ff_in = false;
        let mut has_prim_in = self.uses_operand_kind(OperandType::InputPrimitiveId);
        let mut has_sample_in = false;
        let mut has_rt_idx_in = false;
        let mut has_vp_idx_in = false;
        let mut has_cov_in = self.uses_operand_kind(OperandType::InputCoverageMask);

        for elem in &self.container.inputs {
            match elem.system_value {
                SystemValue::Position => has_pos_in = true,
                SystemValue::IsFrontFace => has_ff_in = true,
                SystemValue::PrimitiveId => has_prim_in = true,
                SystemValue::SampleIndex => has_sample_in = true,
                SystemValue::RenderTargetArrayIndex => has_rt_idx_in = true,
                SystemValue::ViewportArrayIndex => has_vp_idx_in = true,
                SystemValue::Coverage => has_cov_in = true,
                SystemValue::None | SystemValue::ClipDistance | SystemValue::CullDistance => {
                    let tag = elem.msl_user_tag();
                    let cls = if let Some(vs_vars) = vs_outputs {
                        match vs_vars.iter().find(|v| v.user_tag == tag) {
                            Some(v) => v.format_class,
                            None => continue,
                        }
                    } else {
                        sig_type_to_format_class(elem.component_type)
                    };
                    let interp = self
                        .prog
                        .inputs
                        .iter()
                        .find(|d| d.register == Some(elem.register) && (d.mask & elem.mask) != 0)
                        .map(|d| d.interp)
                        .unwrap_or(InterpMode::Linear);
                    let idx = ps_in_fields.len();
                    ps_in_fields.push((idx, elem, interp, cls, tag));
                }
                _ => {}
            }
        }
        let has_rt_idx_varying = has_rt_idx_in
            && vs_outputs.is_none_or(|vs| vs.iter().any(|o| o.user_tag == "s_sv_rt_idx"));
        let has_vp_idx_varying = has_vp_idx_in
            && vs_outputs.is_none_or(|vs| vs.iter().any(|o| o.user_tag == "s_sv_vp_idx"));
        let has_ps_in_struct = !ps_in_fields.is_empty() || has_rt_idx_varying || has_vp_idx_varying;

        if has_ps_in_struct {
            self.out.push_str("\nstruct PsIn {\n");
            for (idx, _elem, interp, cls, tag) in &ps_in_fields {
                let ty = msl_vec4_ty_for_class(*cls);
                let is_int = matches!(cls, RtvFormatClass::Uint | RtvFormatClass::Sint);
                let qual = if is_int || *interp == InterpMode::Constant {
                    " [[flat]]"
                } else {
                    match interp {
                        InterpMode::LinearCentroid => " [[centroid_perspective]]",
                        InterpMode::LinearNoPerspective => " [[center_no_perspective]]",
                        InterpMode::LinearNoPerspectiveCentroid => " [[centroid_no_perspective]]",
                        InterpMode::LinearSample => " [[sample_perspective]]",
                        InterpMode::LinearNoPerspectiveSample => " [[sample_no_perspective]]",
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

        let has_depth_out = self.uses_operand_kind(OperandType::OutputDepth)
            || self
                .container
                .outputs
                .iter()
                .any(|e| e.system_value == SystemValue::Depth);
        let has_depth_ge = self.uses_operand_kind(OperandType::OutputDepthGreaterEqual)
            || self
                .container
                .outputs
                .iter()
                .any(|e| e.system_value == SystemValue::DepthGreaterEqual);
        let has_depth_le = self.uses_operand_kind(OperandType::OutputDepthLessEqual)
            || self
                .container
                .outputs
                .iter()
                .any(|e| e.system_value == SystemValue::DepthLessEqual);
        let has_mask_out = self.uses_operand_kind(OperandType::OutputCoverageMask)
            || self
                .container
                .outputs
                .iter()
                .any(|e| e.system_value == SystemValue::Coverage);
        let has_stencil_out = self.uses_operand_kind(OperandType::OutputStencilRef)
            || self
                .container
                .outputs
                .iter()
                .any(|e| e.system_value == SystemValue::StencilRef);
        let color_outs: Vec<(&SigElement, RtvFormatClass)> = {
            let raw: Vec<&SigElement> = self
                .container
                .outputs
                .iter()
                .filter(|e| e.system_value == SystemValue::Target)
                .collect();
            let mut seen_rts = [false; 8];
            let mut kept = Vec::new();
            let dual_src = self.ps_opts.is_some_and(|o| o.dual_source_blending);
            for elem in raw {
                let rt = elem.semantic_index as usize;
                if rt >= 8 || seen_rts[rt] {
                    return Err(DxbcError::EmitError(format!(
                        "invalid or duplicate SV_Target{} in pixel shader output signature",
                        elem.semantic_index
                    )));
                }
                seen_rts[rt] = true;
                let cls_slot = if dual_src && rt == 1 { 0 } else { rt };
                let cls = match self.ps_opts.map(|o| o.rtv_formats[cls_slot]) {
                    Some(RtvFormatClass::Unused) => continue,
                    Some(RtvFormatClass::Float) => RtvFormatClass::Float,
                    Some(RtvFormatClass::Uint) => RtvFormatClass::Uint,
                    Some(RtvFormatClass::Sint) => RtvFormatClass::Sint,
                    Some(RtvFormatClass::Auto) | None => {
                        sig_type_to_format_class(elem.component_type)
                    }
                };
                kept.push((elem, cls));
            }
            kept
        };
        let has_ps_out = !color_outs.is_empty()
            || has_depth_out
            || has_depth_ge
            || has_depth_le
            || has_mask_out
            || has_stencil_out;

        let any_depth = has_depth_out || has_depth_ge || has_depth_le;
        let dual_src = self.ps_opts.is_some_and(|o| o.dual_source_blending);
        if has_ps_out {
            self.out.push_str("\nstruct PsOut {\n");
            for (elem, cls) in &color_outs {
                let ty = msl_vec4_ty_for_class(*cls);
                let rt = elem.semantic_index;
                if dual_src && rt == 0 {
                    let _ = writeln!(self.out, "    {ty} color{rt} [[color(0), index(0)]];");
                } else if dual_src && rt == 1 {
                    let _ = writeln!(self.out, "    {ty} color{rt} [[color(0), index(1)]];");
                } else {
                    let _ = writeln!(self.out, "    {ty} color{rt} [[color({rt})]];");
                }
            }
            if has_depth_out {
                self.out.push_str("    float depth [[depth(any)]];\n");
            } else if has_depth_ge {
                self.out.push_str("    float depth [[depth(greater)]];\n");
            } else if has_depth_le {
                self.out.push_str("    float depth [[depth(less)]];\n");
            }
            if has_mask_out {
                self.out.push_str("    uint sample_mask [[sample_mask]];\n");
            }
            if has_stencil_out {
                self.out.push_str("    uint stencil [[stencil]];\n");
            }
            self.out.push_str("};\n");

            let mut helper_params = Vec::new();
            let mut helper_args = Vec::new();
            if self.max_output_reg > 0 {
                helper_params.push("thread const uint4* o_reg");
                helper_args.push("o_reg");
            }
            if any_depth {
                helper_params.push("uint o_depth");
                helper_args.push("o_depth");
            }
            if has_mask_out {
                helper_params.push("uint o_mask");
                helper_args.push("o_mask");
            }
            if has_stencil_out {
                helper_params.push("uint o_stencil");
                helper_args.push("o_stencil");
            }
            let _ = writeln!(
                self.out,
                "\nstatic inline PsOut mt4_pack_ps_out({}) {{",
                helper_params.join(", ")
            );
            self.ret_stmt = format!("return mt4_pack_ps_out({});", helper_args.join(", "));
            self.indent = 1;
            self.line("PsOut ps_out = {};");
            for (elem, cls) in &color_outs {
                let reg = elem.register;
                if (reg as usize) >= self.max_output_reg {
                    continue;
                }
                let rt = elem.semantic_index;
                let cast = match cls {
                    RtvFormatClass::Uint => format!("o_reg[{reg}]"),
                    RtvFormatClass::Sint => format!("as_type<int4>(o_reg[{reg}])"),
                    _ => format!("as_type<float4>(o_reg[{reg}])"),
                };
                self.line(&format!("ps_out.color{rt} = {cast};"));
            }
            if any_depth {
                self.line("ps_out.depth = mt4_u2f(o_depth);");
            }
            if has_mask_out {
                self.line("ps_out.sample_mask = o_mask;");
            }
            if has_stencil_out {
                self.line("ps_out.stencil = o_stencil;");
            }
            self.line("return ps_out;");
            self.indent = 0;
            self.out.push_str("}\n");
        } else {
            self.ret_stmt = "return;".to_string();
        }

        let mut fn_params = Vec::new();
        if has_ps_in_struct {
            fn_params.push("PsIn in [[stage_in]]".to_string());
        }
        self.emit_binding_params(&mut fn_params);
        if has_pos_in {
            fn_params.push("float4 ps_pos [[position]]".to_string());
        }
        if has_ff_in {
            fn_params.push("bool ps_ff [[front_facing]]".to_string());
        }
        if has_prim_in {
            fn_params.push("uint v_prim [[primitive_id]]".to_string());
        }
        if has_sample_in {
            fn_params.push("uint ps_sample [[sample_id]]".to_string());
        }
        if has_cov_in {
            fn_params.push("uint v_cov [[sample_mask]]".to_string());
        }

        let ret_ty = if has_ps_out { "PsOut" } else { "void" };
        let _ = writeln!(self.out, "\nfragment {ret_ty} main_ps(");
        for (i, p) in fn_params.iter().enumerate() {
            let comma = if i + 1 < fn_params.len() { "," } else { "" };
            let _ = writeln!(self.out, "    {p}{comma}");
        }
        self.out.push_str(") {\n");
        self.indent = 1;
        self.emit_local_regs();
        if has_depth_out || has_depth_ge || has_depth_le {
            self.line("uint o_depth = 0u;");
        }
        if has_mask_out {
            self.line("uint o_mask = 0xFFFFFFFFu;");
        }
        if has_stencil_out {
            self.line("uint o_stencil = 0u;");
        }

        for (idx, elem, _, cls, _) in &ps_in_fields {
            let reg = elem.register;
            if (reg as usize) >= self.max_input_reg {
                continue;
            }
            for lane in 0..4 {
                if (elem.mask & (1 << lane)) != 0 {
                    let lc = lane_char(lane);
                    let val = match cls {
                        RtvFormatClass::Uint => format!("in.in_{idx}.{lc}"),
                        RtvFormatClass::Sint => format!("mt4_i2u(in.in_{idx}.{lc})"),
                        _ => format!("mt4_f2u(in.in_{idx}.{lc})"),
                    };
                    self.line(&format!("v_reg[{reg}].{lc} = {val};"));
                }
            }
        }
        for elem in &self.container.inputs {
            let reg = elem.register;
            if (reg as usize) >= self.max_input_reg {
                continue;
            }
            match elem.system_value {
                SystemValue::Position => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            let lc = lane_char(lane);
                            self.line(&format!("v_reg[{reg}].{lc} = mt4_f2u(ps_pos.{lc});"));
                        }
                    }
                }
                SystemValue::IsFrontFace => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!(
                                "v_reg[{reg}].{} = mt4_bool(ps_ff);",
                                lane_char(lane)
                            ));
                        }
                    }
                }
                SystemValue::PrimitiveId => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = v_prim;", lane_char(lane)));
                        }
                    }
                }
                SystemValue::SampleIndex => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = ps_sample;", lane_char(lane)));
                        }
                    }
                }
                SystemValue::RenderTargetArrayIndex => {
                    let src = if has_rt_idx_varying {
                        "in.ps_rt_idx_v.x"
                    } else {
                        "0u"
                    };
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = {src};", lane_char(lane)));
                        }
                    }
                }
                SystemValue::ViewportArrayIndex => {
                    let src = if has_vp_idx_varying {
                        "in.ps_vp_idx_v.x"
                    } else {
                        "0u"
                    };
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = {src};", lane_char(lane)));
                        }
                    }
                }
                SystemValue::Coverage => {
                    for lane in 0..4 {
                        if (elem.mask & (1 << lane)) != 0 {
                            self.line(&format!("v_reg[{reg}].{} = v_cov;", lane_char(lane)));
                        }
                    }
                }
                _ => {}
            }
        }

        self.emit_body()?;

        let ret = self.ret_stmt.clone();
        self.line(&ret);
        self.indent = 0;
        self.out.push_str("}\n");

        Ok(())
    }

    fn emit_body(&mut self) -> Result<(), DxbcError> {
        let instrs = self.prog.instructions.clone();
        for ins in &instrs {
            self.emit_instruction(ins)?;
        }
        Ok(())
    }

    fn eval_index(&self, idx: &OperandIndex) -> Result<String, DxbcError> {
        match idx {
            OperandIndex::Imm(v) => Ok(format!("{v}u")),
            OperandIndex::Rel(op) => {
                let lane = op.first_selected_lane();
                self.eval_u32(op, lane)
            }
            OperandIndex::ImmPlusRel(base, op) => {
                let lane = op.first_selected_lane();
                let rel = self.eval_u32(op, lane)?;
                Ok(format!("({base}u + ({rel}))"))
            }
        }
    }

    fn eval_cb_lane(&self, op: &Operand, lane: usize) -> Result<String, DxbcError> {
        let (cb_id, reg_expr_opt, vec_idx) = if self.prog.is_sm51() && op.indices.len() == 3 {
            let id = op.indices[0]
                .as_imm()
                .ok_or_else(|| DxbcError::EmitError("SM5.1 CB id must be immediate".into()))?;
            (id, Some(&op.indices[1]), &op.indices[2])
        } else if op.indices.len() >= 2 {
            let id = op.indices[0]
                .as_imm()
                .ok_or_else(|| DxbcError::EmitError("CB index must be immediate".into()))?;
            (id, None, &op.indices[1])
        } else {
            return Err(DxbcError::EmitError(
                "constant buffer operand missing index".into(),
            ));
        };

        let decl = self.lookup_cb_decl(cb_id);
        let (lookup_reg, space) = match decl {
            Some(d) => (d.lower_bound, d.space),
            None => (cb_id, 0),
        };
        let static_reg = reg_expr_opt
            .and_then(|i| i.as_imm())
            .unwrap_or(lookup_reg);
        let binding = self
            .find_binding(DescType::Cbv, static_reg, space)
            .or_else(|| self.find_binding(DescType::Cbv, lookup_reg, space))
            .ok_or_else(|| {
                DxbcError::EmitError(format!(
                    "constant buffer b{static_reg} (space {space}) not found in root signature"
                ))
            })?;

        let lc = lane_char(lane);
        match binding {
            BindingLoc::InlineConstants {
                param_idx,
                num_32bit_values,
            } => {
                if num_32bit_values == 0 {
                    return Ok("0u".to_string());
                }
                match vec_idx {
                    OperandIndex::Imm(v) => {
                        let w = (*v as u64) * 4 + (lane as u64);
                        if w < num_32bit_values as u64 {
                            Ok(format!("root_args->p{param_idx}[{w}]"))
                        } else {
                            Ok("0u".to_string())
                        }
                    }
                    _ => {
                        let vi = self.eval_index(vec_idx)?;
                        Ok(format!(
                            "((uint64_t({vi}) * 4ul + {lane}ul) < {num_32bit_values}ul ? root_args->p{param_idx}[uint({vi}) * 4u + {lane}u] : 0u)"
                        ))
                    }
                }
            }
            BindingLoc::RootDescriptor { param_idx } => {
                let vi = self.eval_index(vec_idx)?;
                Ok(format!(
                    "mt4_load_cb_u4(root_args->p{param_idx}, 0u, {vi}, false).{lc}"
                ))
            }
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot_expr = match reg_expr_opt {
                    Some(idx_op) => {
                        let re = self.eval_index(idx_op)?;
                        format!("({offset_in_descriptors}u + (({re}) - {base_register}u))")
                    }
                    None => format!(
                        "{}u",
                        offset_in_descriptors.saturating_add(lookup_reg.saturating_sub(base_register))
                    ),
                };
                let vi = self.eval_index(vec_idx)?;
                Ok(format!(
                    "mt4_load_cb_u4(reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot_expr}].gpu_va, uint(reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot_expr}].metadata & 0xFFFFFFFFul), {vi}, true).{lc}"
                ))
            }
            BindingLoc::StandaloneBuffer {
                param_name,
                byte_len,
                bounded,
            } => {
                let vi = self.eval_index(vec_idx)?;
                let b_str = if bounded { "true" } else { "false" };
                Ok(format!(
                    "mt4_load_cb_u4(reinterpret_cast<uint64_t>({param_name}), {byte_len}u, {vi}, {b_str}).{lc}"
                ))
            }
            BindingLoc::StaticSampler { .. }
            | BindingLoc::StandaloneTexture { .. }
            | BindingLoc::StandaloneSampler { .. } => unreachable!(),
        }
    }

    fn eval_u32(&self, op: &Operand, lane: usize) -> Result<String, DxbcError> {
        let src_lane = op.swizzle_lane(lane);
        let lc = lane_char(src_lane);
        match op.kind {
            OperandType::Temp => {
                let idx = op.indices.first().and_then(OperandIndex::as_imm).ok_or_else(|| {
                    DxbcError::EmitError("temp register missing immediate index".into())
                })?;
                if idx >= self.prog.temp_count {
                    return Err(DxbcError::EmitError(format!(
                        "temp register r{idx} exceeds dcl_temps {}",
                        self.prog.temp_count
                    )));
                }
                Ok(format!("r{idx}.{lc}"))
            }
            OperandType::IndexableTemp => {
                let arr = op
                    .indices
                    .first()
                    .and_then(OperandIndex::as_imm)
                    .ok_or_else(|| {
                        DxbcError::EmitError("indexable temp missing immediate array id".into())
                    })?;
                let idx1 = op.indices.get(1).ok_or_else(|| {
                    DxbcError::EmitError("indexable temp missing element index".into())
                })?;
                let decl = self
                    .prog
                    .indexable_temps
                    .iter()
                    .find(|x| x.index == arr)
                    .ok_or_else(|| {
                        DxbcError::EmitError(format!("undeclared indexable temp x{arr}"))
                    })?;
                let elem = self.eval_index(idx1)?;
                let max_n = decl.vec4_count.max(1);
                Ok(format!("x{arr}[min(uint({elem}), {}u)].{lc}", max_n - 1))
            }
            OperandType::Input => {
                if self.max_input_reg == 0 {
                    return Err(DxbcError::EmitError(
                        "shader reads input register without any declared inputs".into(),
                    ));
                }
                let first = op.indices.first().ok_or_else(|| {
                    DxbcError::EmitError("input register missing index".into())
                })?;
                if let Some(imm) = first.as_imm() {
                    if (imm as usize) >= self.max_input_reg {
                        return Err(DxbcError::EmitError(format!(
                            "input register v{imm} exceeds declared input count {}",
                            self.max_input_reg
                        )));
                    }
                }
                let idx = self.eval_index(first)?;
                Ok(format!("v_reg[min(uint({idx}), {}u)].{lc}", self.max_input_reg - 1))
            }
            OperandType::Output => {
                if self.max_output_reg == 0 {
                    return Err(DxbcError::EmitError(
                        "shader reads output register without any declared outputs".into(),
                    ));
                }
                let first = op.indices.first().ok_or_else(|| {
                    DxbcError::EmitError("output register missing index".into())
                })?;
                if let Some(imm) = first.as_imm() {
                    if (imm as usize) >= self.max_output_reg {
                        return Err(DxbcError::EmitError(format!(
                            "output register o{imm} exceeds declared output count {}",
                            self.max_output_reg
                        )));
                    }
                }
                let idx = self.eval_index(first)?;
                Ok(format!("o_reg[min(uint({idx}), {}u)].{lc}", self.max_output_reg - 1))
            }
            OperandType::Immediate32 => Ok(format!("0x{:08x}u", op.imm32[src_lane])),
            OperandType::ConstantBuffer => self.eval_cb_lane(op, src_lane),
            OperandType::ImmediateConstantBuffer => {
                if self.prog.icb.is_empty() {
                    return Err(DxbcError::EmitError(
                        "shader references immediate constant buffer without declaration".into(),
                    ));
                }
                let idx = self.eval_index(op.indices.first().ok_or_else(|| {
                    DxbcError::EmitError("ICB missing index".into())
                })?)?;
                let max_n = self.prog.icb.len() - 1;
                Ok(format!("mt4_icb[min(uint({idx}), {max_n}u)].{lc}"))
            }
            OperandType::InputThreadId => {
                if src_lane < 3 {
                    Ok(format!("v_tid.{lc}"))
                } else {
                    Ok("0u".into())
                }
            }
            OperandType::InputThreadGroupId => {
                if src_lane < 3 {
                    Ok(format!("v_tgid.{lc}"))
                } else {
                    Ok("0u".into())
                }
            }
            OperandType::InputThreadIdInGroup => {
                if src_lane < 3 {
                    Ok(format!("v_gtid.{lc}"))
                } else {
                    Ok("0u".into())
                }
            }
            OperandType::InputThreadIdInGroupFlattened => Ok("v_gidx".into()),
            OperandType::InputPrimitiveId => Ok("v_prim".into()),
            OperandType::InputCoverageMask => Ok("v_cov".into()),
            other => Err(DxbcError::EmitError(format!(
                "unsupported source operand type {other:?}"
            ))),
        }
    }

    fn eval_f32(&self, op: &Operand, lane: usize) -> Result<String, DxbcError> {
        let raw = self.eval_u32(op, lane)?;
        let base = format!("mt4_u2f({raw})");
        Ok(match op.modifier {
            OperandModifier::None => base,
            OperandModifier::Neg => format!("(-({base}))"),
            OperandModifier::Abs => format!("fabs({base})"),
            OperandModifier::AbsNeg => format!("(-fabs({base}))"),
        })
    }

    fn eval_i32(&self, op: &Operand, lane: usize) -> Result<String, DxbcError> {
        let raw = self.eval_u32(op, lane)?;
        let base = format!("mt4_u2i({raw})");
        Ok(match op.modifier {
            OperandModifier::None => base,
            OperandModifier::Neg => format!("(-({base}))"),
            OperandModifier::Abs => format!("abs({base})"),
            OperandModifier::AbsNeg => format!("(-abs({base}))"),
        })
    }

    fn eval_u32_with_int_mod(&self, op: &Operand, lane: usize) -> Result<String, DxbcError> {
        match op.modifier {
            OperandModifier::None => self.eval_u32(op, lane),
            _ => Ok(format!("mt4_i2u({})", self.eval_i32(op, lane)?)),
        }
    }

    fn emit_store_dst(&mut self, dst: &Operand, val_vec4_expr: &str) -> Result<(), DxbcError> {
        if dst.kind == OperandType::Null {
            return Ok(());
        }
        match dst.kind {
            OperandType::OutputDepth
            | OperandType::OutputDepthGreaterEqual
            | OperandType::OutputDepthLessEqual => {
                self.line(&format!("o_depth = ({val_vec4_expr}).x;"));
                return Ok(());
            }
            OperandType::OutputCoverageMask => {
                self.line(&format!("o_mask = ({val_vec4_expr}).x;"));
                return Ok(());
            }
            OperandType::OutputStencilRef => {
                self.line(&format!("o_stencil = ({val_vec4_expr}).x;"));
                return Ok(());
            }
            _ => {}
        }

        let mask = dst.write_mask();
        let target = match dst.kind {
            OperandType::Temp => {
                let idx = dst.indices.first().and_then(OperandIndex::as_imm).ok_or_else(|| {
                    DxbcError::EmitError("dst temp missing index".into())
                })?;
                if idx >= self.prog.temp_count {
                    return Err(DxbcError::EmitError(format!(
                        "dst temp register r{idx} exceeds dcl_temps {}",
                        self.prog.temp_count
                    )));
                }
                format!("r{idx}")
            }
            OperandType::IndexableTemp => {
                let arr = dst
                    .indices
                    .first()
                    .and_then(OperandIndex::as_imm)
                    .ok_or_else(|| {
                        DxbcError::EmitError("dst indexable temp missing immediate array id".into())
                    })?;
                let idx1 = dst.indices.get(1).ok_or_else(|| {
                    DxbcError::EmitError("dst indexable temp missing element index".into())
                })?;
                let decl = self
                    .prog
                    .indexable_temps
                    .iter()
                    .find(|x| x.index == arr)
                    .ok_or_else(|| {
                        DxbcError::EmitError(format!("undeclared dst indexable temp x{arr}"))
                    })?;
                let elem = self.eval_index(idx1)?;
                let max_n = decl.vec4_count.max(1);
                format!("x{arr}[min(uint({elem}), {}u)]", max_n - 1)
            }
            OperandType::Output => {
                if self.max_output_reg == 0 {
                    return Err(DxbcError::EmitError(
                        "shader writes output register without any declared outputs".into(),
                    ));
                }
                let first = dst.indices.first().ok_or_else(|| {
                    DxbcError::EmitError("dst output missing index".into())
                })?;
                if let Some(imm) = first.as_imm() {
                    if (imm as usize) >= self.max_output_reg {
                        return Err(DxbcError::EmitError(format!(
                            "dst output register o{imm} exceeds declared output count {}",
                            self.max_output_reg
                        )));
                    }
                }
                let idx = self.eval_index(first)?;
                format!("o_reg[min(uint({idx}), {}u)]", self.max_output_reg - 1)
            }
            other => {
                return Err(DxbcError::EmitError(format!(
                    "unsupported destination operand type {other:?}"
                )));
            }
        };

        if mask == 0xF {
            self.line(&format!("{target} = {val_vec4_expr};"));
        } else {
            for lane in 0..4 {
                if (mask & (1 << lane)) != 0 {
                    let lc = lane_char(lane);
                    self.line(&format!("{target}.{lc} = ({val_vec4_expr}).{lc};"));
                }
            }
        }
        Ok(())
    }

    fn emit_lane_alu<F>(&mut self, dst: &Operand, saturate: bool, mut lane_fn: F) -> Result<(), DxbcError>
    where
        F: FnMut(&Self, usize) -> Result<String, DxbcError>,
    {
        if dst.kind == OperandType::Null {
            return Ok(());
        }
        let mask = dst.write_mask();
        self.line("{");
        self.indent += 1;
        self.line("uint4 _t = uint4(0u);");
        for lane in 0..4 {
            if (mask & (1 << lane)) != 0 {
                let expr = lane_fn(self, lane)?;
                let final_expr = if saturate {
                    format!("mt4_f2u(saturate(mt4_u2f({expr})))")
                } else {
                    expr
                };
                self.line(&format!("_t.{} = {final_expr};", lane_char(lane)));
            }
        }
        self.emit_store_dst(dst, "_t")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_float_alu<F>(&mut self, dst: &Operand, saturate: bool, mut lane_fn: F) -> Result<(), DxbcError>
    where
        F: FnMut(&Self, usize) -> Result<String, DxbcError>,
    {
        self.emit_lane_alu(dst, false, |em, lane| {
            let f = lane_fn(em, lane)?;
            if saturate {
                Ok(format!("mt4_f2u(saturate({f}))"))
            } else {
                Ok(format!("mt4_f2u({f})"))
            }
        })
    }

    fn resolve_resource_binding(
        &self,
        op: &Operand,
    ) -> Result<(ResourceDecl, BindingLoc, Option<String>), DxbcError> {
        let is_uav = op.kind == OperandType::UnorderedAccessView;
        let desc_kind = if is_uav { DescType::Uav } else { DescType::Srv };
        let (id, reg_expr_opt) = if self.prog.is_sm51() && op.indices.len() == 2 {
            let id = op.indices[0]
                .as_imm()
                .ok_or_else(|| DxbcError::EmitError("SM5.1 resource id must be immediate".into()))?;
            (id, Some(&op.indices[1]))
        } else {
            let id = op.indices.first().and_then(OperandIndex::as_imm).ok_or_else(|| {
                DxbcError::EmitError("resource operand missing immediate index".into())
            })?;
            (id, None)
        };
        let decl = if is_uav {
            self.lookup_uav_decl(id)
        } else {
            self.lookup_srv_decl(id)
        }
        .cloned()
        .ok_or_else(|| {
            DxbcError::EmitError(format!(
                "undeclared {} resource id {id}",
                if is_uav { "UAV" } else { "SRV" }
            ))
        })?;

        let static_reg = reg_expr_opt
            .and_then(|i| i.as_imm())
            .unwrap_or(decl.lower_bound);
        let binding = self
            .find_binding(desc_kind, static_reg, decl.space)
            .or_else(|| self.find_binding(desc_kind, decl.lower_bound, decl.space))
            .ok_or_else(|| {
                DxbcError::EmitError(format!(
                    "{desc_kind:?} register {static_reg} (space {}) not in root signature",
                    decl.space
                ))
            })?;
        let dyn_reg = match reg_expr_opt {
            Some(idx) => Some(self.eval_index(idx)?),
            None => None,
        };
        Ok((decl, binding, dyn_reg))
    }

    fn resolve_sampler_expr(&self, op: &Operand) -> Result<String, DxbcError> {
        let (id, reg_expr_opt) = if self.prog.is_sm51() && op.indices.len() == 2 {
            let id = op.indices[0]
                .as_imm()
                .ok_or_else(|| DxbcError::EmitError("SM5.1 sampler id must be immediate".into()))?;
            (id, Some(&op.indices[1]))
        } else {
            let id = op.indices.first().and_then(OperandIndex::as_imm).ok_or_else(|| {
                DxbcError::EmitError("sampler operand missing immediate index".into())
            })?;
            (id, None)
        };
        let decl: Option<&SamplerDecl> = self.lookup_sampler_decl(id);
        let (lookup_reg, space) = match decl {
            Some(d) => (d.lower_bound, d.space),
            None => (id, 0),
        };
        let static_reg = reg_expr_opt
            .and_then(|i| i.as_imm())
            .unwrap_or(lookup_reg);
        let binding = self
            .find_binding(DescType::Sampler, static_reg, space)
            .or_else(|| self.find_binding(DescType::Sampler, lookup_reg, space))
            .ok_or_else(|| {
                DxbcError::EmitError(format!(
                    "sampler s{static_reg} (space {space}) not in root signature"
                ))
            })?;

        match binding {
            BindingLoc::StaticSampler { metal_slot } => Ok(format!("mt4_static_s{metal_slot}")),
            BindingLoc::StandaloneSampler { param_name } => Ok(param_name),
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot_expr = match reg_expr_opt {
                    Some(idx) => {
                        let re = self.eval_index(idx)?;
                        format!("({offset_in_descriptors}u + (({re}) - {base_register}u))")
                    }
                    None => format!(
                        "{}u",
                        offset_in_descriptors
                            .saturating_add(lookup_reg.saturating_sub(base_register))
                    ),
                };
                Ok(format!(
                    "reinterpret_cast<const device Mt4SamplerEntry*>(root_args->p{param_idx})[{slot_expr}].samp"
                ))
            }
            _ => Err(DxbcError::EmitError("invalid sampler binding location".into())),
        }
    }

    fn slot_expr_for_table(
        offset_in_descriptors: u32,
        base_register: u32,
        decl_lower: u32,
        dyn_reg: &Option<String>,
    ) -> String {
        match dyn_reg {
            Some(re) => format!("({offset_in_descriptors}u + (({re}) - {base_register}u))"),
            None => format!(
                "{}u",
                offset_in_descriptors.saturating_add(decl_lower.saturating_sub(base_register))
            ),
        }
    }

    fn emit_buf_va_and_len(&mut self, res_op: &Operand) -> Result<ResourceDecl, DxbcError> {
        let (decl, binding, dyn_reg) = self.resolve_resource_binding(res_op)?;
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
                let slot = Self::slot_expr_for_table(
                    offset_in_descriptors,
                    base_register,
                    decl.lower_bound,
                    &dyn_reg,
                );
                self.line(&format!(
                    "const device Mt4BufDescEntry& _de = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}];"
                ));
                self.line("uint64_t _va = _de.gpu_va;");
                self.line("uint _blen = uint(_de.metadata & 0xFFFFFFFFul);");
                self.line("bool _bounded = true;");
            }
            _ => {
                return Err(DxbcError::EmitError(
                    "buffer resource bound to non-buffer root param".into(),
                ));
            }
        }
        Ok(decl)
    }

    fn apply_resource_swizzle(res_op: &Operand, vec_expr: &str) -> String {
        let c0 = lane_char(res_op.swizzle_lane(0));
        let c1 = lane_char(res_op.swizzle_lane(1));
        let c2 = lane_char(res_op.swizzle_lane(2));
        let c3 = lane_char(res_op.swizzle_lane(3));
        format!("uint4(({vec_expr}).{c0}, ({vec_expr}).{c1}, ({vec_expr}).{c2}, ({vec_expr}).{c3})")
    }

    fn emit_instruction(&mut self, ins: &Instruction) -> Result<(), DxbcError> {
        let ops = &ins.operands;
        let min_ops = match ins.opcode {
            Opcode::Nop
            | Opcode::Else
            | Opcode::EndIf
            | Opcode::Loop
            | Opcode::EndLoop
            | Opcode::Break
            | Opcode::Continue
            | Opcode::Default
            | Opcode::EndSwitch
            | Opcode::Ret
            | Opcode::Sync => 0,
            Opcode::If
            | Opcode::BreakC
            | Opcode::ContinueC
            | Opcode::Switch
            | Opcode::Case
            | Opcode::Discard
            | Opcode::RetC => 1,
            Opcode::Mov
            | Opcode::Sqrt
            | Opcode::Rsq
            | Opcode::Rcp
            | Opcode::Exp
            | Opcode::Log
            | Opcode::Frc
            | Opcode::RoundNe
            | Opcode::RoundNi
            | Opcode::RoundPi
            | Opcode::RoundZ
            | Opcode::DerivRtx
            | Opcode::DerivRtxCoarse
            | Opcode::DerivRtxFine
            | Opcode::DerivRty
            | Opcode::DerivRtyCoarse
            | Opcode::DerivRtyFine
            | Opcode::FtoI
            | Opcode::FtoU
            | Opcode::ItoF
            | Opcode::UtoF
            | Opcode::F32ToF16
            | Opcode::F16ToF32
            | Opcode::INeg
            | Opcode::Not
            | Opcode::CountBits
            | Opcode::FirstBitHi
            | Opcode::FirstBitLo
            | Opcode::FirstBitShi
            | Opcode::BfRev
            | Opcode::BufInfo
            | Opcode::ImmAtomicAlloc
            | Opcode::ImmAtomicConsume => 2,
            Opcode::Add
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Min
            | Opcode::Max
            | Opcode::Dp2
            | Opcode::Dp3
            | Opcode::Dp4
            | Opcode::SinCos
            | Opcode::Eq
            | Opcode::Ne
            | Opcode::Lt
            | Opcode::Ge
            | Opcode::IAdd
            | Opcode::IMax
            | Opcode::IMin
            | Opcode::UMax
            | Opcode::UMin
            | Opcode::IEq
            | Opcode::INe
            | Opcode::IGe
            | Opcode::ILt
            | Opcode::UGe
            | Opcode::ULt
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::IShl
            | Opcode::IShr
            | Opcode::UShr
            | Opcode::LdRaw
            | Opcode::StoreRaw
            | Opcode::Ld
            | Opcode::LdUavTyped
            | Opcode::StoreUavTyped
            | Opcode::ResInfo
            | Opcode::AtomicAnd
            | Opcode::AtomicOr
            | Opcode::AtomicXor
            | Opcode::AtomicIAdd
            | Opcode::AtomicIMax
            | Opcode::AtomicIMin
            | Opcode::AtomicUMax
            | Opcode::AtomicUMin
            | Opcode::SamplePos => 3,
            Opcode::SampleInfo => 2,
            Opcode::MovC
            | Opcode::Mad
            | Opcode::IMad
            | Opcode::UMad
            | Opcode::Msad
            | Opcode::UBfe
            | Opcode::IBfe
            | Opcode::IMul
            | Opcode::UMul
            | Opcode::UDiv
            | Opcode::UAddC
            | Opcode::USubB
            | Opcode::LdStructured
            | Opcode::StoreStructured
            | Opcode::LdMs
            | Opcode::Sample
            | Opcode::Gather4
            | Opcode::Gather4Po
            | Opcode::AtomicCmpStore
            | Opcode::ImmAtomicIAdd
            | Opcode::ImmAtomicAnd
            | Opcode::ImmAtomicOr
            | Opcode::ImmAtomicXor
            | Opcode::ImmAtomicExch
            | Opcode::ImmAtomicIMax
            | Opcode::ImmAtomicIMin
            | Opcode::ImmAtomicUMax
            | Opcode::ImmAtomicUMin => 4,
            Opcode::Bfi
            | Opcode::SwapC
            | Opcode::SampleL
            | Opcode::SampleB
            | Opcode::SampleC
            | Opcode::SampleCLz
            | Opcode::Gather4C
            | Opcode::Gather4PoC
            | Opcode::ImmAtomicCmpExch => 5,
            Opcode::SampleD => 6,
            _ => 0,
        };
        if ops.len() < min_ops {
            return Err(DxbcError::EmitError(format!(
                "opcode {:?} requires at least {min_ops} operands, got {}",
                ins.opcode,
                ops.len()
            )));
        }
        match ins.opcode {
            Opcode::Nop => {}
            Opcode::Mov => {
                let (dst, s0) = (&ops[0], &ops[1]);
                if s0.modifier == OperandModifier::None && !ins.saturate {
                    self.emit_lane_alu(dst, false, |em, l| em.eval_u32(s0, l))?;
                } else {
                    self.emit_float_alu(dst, ins.saturate, |em, l| em.eval_f32(s0, l))?;
                }
            }
            Opcode::MovC => {
                let (dst, cond, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3]);
                let need_f = s0.modifier != OperandModifier::None
                    || s1.modifier != OperandModifier::None
                    || ins.saturate;
                if !need_f {
                    self.emit_lane_alu(dst, false, |em, l| {
                        let c = if cond.modifier == OperandModifier::None {
                            em.eval_u32(cond, l)?
                        } else {
                            format!("mt4_f2u({})", em.eval_f32(cond, l)?)
                        };
                        let a = em.eval_u32(s0, l)?;
                        let b = em.eval_u32(s1, l)?;
                        Ok(format!("((({c}) != 0u) ? ({a}) : ({b}))"))
                    })?;
                } else {
                    self.emit_float_alu(dst, ins.saturate, |em, l| {
                        let c = if cond.modifier == OperandModifier::None {
                            em.eval_u32(cond, l)?
                        } else {
                            format!("mt4_f2u({})", em.eval_f32(cond, l)?)
                        };
                        let a = em.eval_f32(s0, l)?;
                        let b = em.eval_f32(s1, l)?;
                        Ok(format!("((({c}) != 0u) ? ({a}) : ({b}))"))
                    })?;
                }
            }
            Opcode::Add => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("({} + {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Mul => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("({} * {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Div => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("({} / {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Mad => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    let a = em.eval_f32(&ops[1], l)?;
                    let b = em.eval_f32(&ops[2], l)?;
                    let c = em.eval_f32(&ops[3], l)?;
                    Ok(format!("mt4_precise_mad({a}, {b}, {c})"))
                })?;
            }
            Opcode::Min => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("fmin({}, {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Max => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("fmax({}, {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Dp2 | Opcode::Dp3 | Opcode::Dp4 => {
                let n = match ins.opcode {
                    Opcode::Dp2 => 2,
                    Opcode::Dp3 => 3,
                    _ => 4,
                };
                let mut terms = Vec::with_capacity(n);
                for k in 0..n {
                    terms.push(format!(
                        "({} * {})",
                        self.eval_f32(&ops[1], k)?,
                        self.eval_f32(&ops[2], k)?
                    ));
                }
                let dot = format!("({})", terms.join(" + "));
                self.emit_float_alu(&ops[0], ins.saturate, |_, _| Ok(dot.clone()))?;
            }
            Opcode::Sqrt => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("sqrt({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::Rsq => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("rsqrt({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::Rcp => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("(1.0f / ({}))", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::Exp => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("exp2({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::Log => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("log2({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::Frc => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("fract({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::RoundNe => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("rint({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::RoundNi => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("floor({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::RoundPi => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("ceil({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::RoundZ => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("trunc({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::DerivRtx | Opcode::DerivRtxCoarse | Opcode::DerivRtxFine => {
                if self.prog.stage != ShaderStage::Pixel {
                    return Err(DxbcError::EmitError(
                        "deriv_rtx is only valid in pixel shaders".into(),
                    ));
                }
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("dfdx({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::DerivRty | Opcode::DerivRtyCoarse | Opcode::DerivRtyFine => {
                if self.prog.stage != ShaderStage::Pixel {
                    return Err(DxbcError::EmitError(
                        "deriv_rty is only valid in pixel shaders".into(),
                    ));
                }
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("dfdy({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::SinCos => {
                let (dst_s, dst_c, src) = (&ops[0], &ops[1], &ops[2]);
                let mask = dst_s.write_mask() | dst_c.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _ts = uint4(0u); uint4 _tc = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let v = self.eval_f32(src, l)?;
                        let lc = lane_char(l);
                        if (dst_s.write_mask() & (1 << l)) != 0 {
                            self.line(&format!("_ts.{lc} = mt4_f2u(sin({v}));"));
                        }
                        if (dst_c.write_mask() & (1 << l)) != 0 {
                            self.line(&format!("_tc.{lc} = mt4_f2u(cos({v}));"));
                        }
                    }
                }
                self.emit_store_dst(dst_s, "_ts")?;
                self.emit_store_dst(dst_c, "_tc")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::Eq => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_bool({} == {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Ne => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_bool({} != {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Lt => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_bool({} < {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::Ge => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_bool({} >= {})", em.eval_f32(&ops[1], l)?, em.eval_f32(&ops[2], l)?))
                })?;
            }
            Opcode::FtoI => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_ftoi({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::FtoU => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_ftou({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::ItoF => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("float({})", em.eval_i32(&ops[1], l)?))
                })?;
            }
            Opcode::UtoF => {
                self.emit_float_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("float({})", em.eval_u32(&ops[1], l)?))
                })?;
            }
            Opcode::F32ToF16 => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_f32tof16({})", em.eval_f32(&ops[1], l)?))
                })?;
            }
            Opcode::F16ToF32 => {
                self.emit_lane_alu(&ops[0], ins.saturate, |em, l| {
                    Ok(format!("mt4_f16tof32({})", em.eval_u32(&ops[1], l)?))
                })?;
            }
            Opcode::IAdd => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_i2u(({}) + ({}))",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_i32(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::INeg => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_i2u(-({}))", em.eval_i32(&ops[1], l)?))
                })?;
            }
            Opcode::IMad => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_i2u((({}) * ({})) + ({}))",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_i32(&ops[2], l)?,
                        em.eval_i32(&ops[3], l)?
                    ))
                })?;
            }
            Opcode::UMad => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "((({}) * ({})) + ({}))",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?,
                        em.eval_u32_with_int_mod(&ops[3], l)?
                    ))
                })?;
            }
            Opcode::IMax => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_i2u(max({}, {}))", em.eval_i32(&ops[1], l)?, em.eval_i32(&ops[2], l)?))
                })?;
            }
            Opcode::IMin => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_i2u(min({}, {}))", em.eval_i32(&ops[1], l)?, em.eval_i32(&ops[2], l)?))
                })?;
            }
            Opcode::UMax => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "max({}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::UMin => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "min({}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::IEq => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bool({} == {})",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_i32(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::INe => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bool({} != {})",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_i32(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::IGe => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bool({} >= {})",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_i32(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::ILt => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bool({} < {})",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_i32(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::UGe => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bool({} >= {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::ULt => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bool({} < {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::And => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "({} & {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::Or => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "({} | {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::Xor => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "({} ^ {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::Not => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("(~({}))", em.eval_u32_with_int_mod(&ops[1], l)?))
                })?;
            }
            Opcode::IShl => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_ishl({}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::IShr => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_ishr({}, {})",
                        em.eval_i32(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::UShr => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_ushr({}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?
                    ))
                })?;
            }
            Opcode::CountBits => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("popcount({})", em.eval_u32_with_int_mod(&ops[1], l)?))
                })?;
            }
            Opcode::FirstBitHi => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_firstbit_hi({})",
                        em.eval_u32_with_int_mod(&ops[1], l)?
                    ))
                })?;
            }
            Opcode::FirstBitLo => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_firstbit_lo({})",
                        em.eval_u32_with_int_mod(&ops[1], l)?
                    ))
                })?;
            }
            Opcode::FirstBitShi => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!("mt4_firstbit_shi({})", em.eval_i32(&ops[1], l)?))
                })?;
            }
            Opcode::UBfe => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_ubfe({}, {}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?,
                        em.eval_u32_with_int_mod(&ops[3], l)?
                    ))
                })?;
            }
            Opcode::IBfe => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_ibfe({}, {}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?,
                        em.eval_u32_with_int_mod(&ops[3], l)?
                    ))
                })?;
            }
            Opcode::Bfi => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_bfi({}, {}, {}, {})",
                        em.eval_u32_with_int_mod(&ops[1], l)?,
                        em.eval_u32_with_int_mod(&ops[2], l)?,
                        em.eval_u32_with_int_mod(&ops[3], l)?,
                        em.eval_u32_with_int_mod(&ops[4], l)?
                    ))
                })?;
            }
            Opcode::BfRev => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "reverse_bits({})",
                        em.eval_u32_with_int_mod(&ops[1], l)?
                    ))
                })?;
            }
            Opcode::IMul => {
                let (dst_hi, dst_lo, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3]);
                let mask = dst_hi.write_mask() | dst_lo.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _thi = uint4(0u); uint4 _tlo = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let a = self.eval_i32(s0, l)?;
                        let b = self.eval_i32(s1, l)?;
                        let lc = lane_char(l);
                        if dst_hi.kind != OperandType::Null && (dst_hi.write_mask() & (1 << l)) != 0
                        {
                            self.line(&format!("_thi.{lc} = mt4_i2u(mulhi({a}, {b}));"));
                        }
                        if dst_lo.kind != OperandType::Null && (dst_lo.write_mask() & (1 << l)) != 0
                        {
                            self.line(&format!("_tlo.{lc} = mt4_i2u(({a}) * ({b}));"));
                        }
                    }
                }
                self.emit_store_dst(dst_hi, "_thi")?;
                self.emit_store_dst(dst_lo, "_tlo")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::UMul => {
                let (dst_hi, dst_lo, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3]);
                let mask = dst_hi.write_mask() | dst_lo.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _thi = uint4(0u); uint4 _tlo = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let a = self.eval_u32_with_int_mod(s0, l)?;
                        let b = self.eval_u32_with_int_mod(s1, l)?;
                        let lc = lane_char(l);
                        if dst_hi.kind != OperandType::Null && (dst_hi.write_mask() & (1 << l)) != 0
                        {
                            self.line(&format!("_thi.{lc} = mulhi({a}, {b});"));
                        }
                        if dst_lo.kind != OperandType::Null && (dst_lo.write_mask() & (1 << l)) != 0
                        {
                            self.line(&format!("_tlo.{lc} = ({a}) * ({b});"));
                        }
                    }
                }
                self.emit_store_dst(dst_hi, "_thi")?;
                self.emit_store_dst(dst_lo, "_tlo")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::UDiv => {
                let (dst_q, dst_r, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3]);
                let mask = dst_q.write_mask() | dst_r.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _tq = uint4(0u); uint4 _tr = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let a = self.eval_u32_with_int_mod(s0, l)?;
                        let b = self.eval_u32_with_int_mod(s1, l)?;
                        let lc = lane_char(l);
                        if dst_q.kind != OperandType::Null && (dst_q.write_mask() & (1 << l)) != 0 {
                            self.line(&format!("_tq.{lc} = mt4_udiv({a}, {b});"));
                        }
                        if dst_r.kind != OperandType::Null && (dst_r.write_mask() & (1 << l)) != 0 {
                            self.line(&format!("_tr.{lc} = mt4_urem({a}, {b});"));
                        }
                    }
                }
                self.emit_store_dst(dst_q, "_tq")?;
                self.emit_store_dst(dst_r, "_tr")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::UAddC => {
                let (dst_sum, dst_carry, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3]);
                let mask = dst_sum.write_mask() | dst_carry.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _ts = uint4(0u); uint4 _tc = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let a = self.eval_u32_with_int_mod(s0, l)?;
                        let b = self.eval_u32_with_int_mod(s1, l)?;
                        let lc = lane_char(l);
                        self.line(&format!("uint _a{l} = {a}; uint _b{l} = {b}; uint _s{l} = _a{l} + _b{l};"));
                        self.line(&format!("_ts.{lc} = _s{l}; _tc.{lc} = (_s{l} < _a{l}) ? 1u : 0u;"));
                    }
                }
                self.emit_store_dst(dst_sum, "_ts")?;
                self.emit_store_dst(dst_carry, "_tc")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::USubB => {
                let (dst_diff, dst_borrow, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3]);
                let mask = dst_diff.write_mask() | dst_borrow.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _td = uint4(0u); uint4 _tb = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let a = self.eval_u32_with_int_mod(s0, l)?;
                        let b = self.eval_u32_with_int_mod(s1, l)?;
                        let lc = lane_char(l);
                        self.line(&format!("uint _a{l} = {a}; uint _b{l} = {b};"));
                        self.line(&format!("_td.{lc} = _a{l} - _b{l}; _tb.{lc} = (_a{l} < _b{l}) ? 1u : 0u;"));
                    }
                }
                self.emit_store_dst(dst_diff, "_td")?;
                self.emit_store_dst(dst_borrow, "_tb")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::SwapC => {
                let (d0, d1, cond, s0, s1) = (&ops[0], &ops[1], &ops[2], &ops[3], &ops[4]);
                let mask = d0.write_mask() | d1.write_mask();
                self.line("{");
                self.indent += 1;
                self.line("uint4 _t0 = uint4(0u); uint4 _t1 = uint4(0u);");
                for l in 0..4 {
                    if (mask & (1 << l)) != 0 {
                        let c = self.eval_u32(cond, l)?;
                        let a = self.eval_u32(s0, l)?;
                        let b = self.eval_u32(s1, l)?;
                        let lc = lane_char(l);
                        self.line(&format!("_t0.{lc} = (({c}) != 0u) ? ({b}) : ({a});"));
                        self.line(&format!("_t1.{lc} = (({c}) != 0u) ? ({a}) : ({b});"));
                    }
                }
                self.emit_store_dst(d0, "_t0")?;
                self.emit_store_dst(d1, "_t1")?;
                self.indent -= 1;
                self.line("}");
            }
            Opcode::If => {
                let c = self.eval_u32(&ops[0], ops[0].first_selected_lane())?;
                let cmp = if ins.test_nonzero { "!= 0u" } else { "== 0u" };
                self.line(&format!("if (({c}) {cmp}) {{"));
                self.indent += 1;
            }
            Opcode::Else => {
                self.indent = self.indent.saturating_sub(1);
                self.line("} else {");
                self.indent += 1;
            }
            Opcode::EndIf | Opcode::EndLoop | Opcode::EndSwitch => {
                self.indent = self.indent.saturating_sub(1);
                self.line("}");
            }
            Opcode::Loop => {
                self.line("while (true) {");
                self.indent += 1;
            }
            Opcode::Break => self.line("break;"),
            Opcode::BreakC => {
                let c = self.eval_u32(&ops[0], ops[0].first_selected_lane())?;
                let cmp = if ins.test_nonzero { "!= 0u" } else { "== 0u" };
                self.line(&format!("if (({c}) {cmp}) break;"));
            }
            Opcode::Continue => self.line("continue;"),
            Opcode::ContinueC => {
                let c = self.eval_u32(&ops[0], ops[0].first_selected_lane())?;
                let cmp = if ins.test_nonzero { "!= 0u" } else { "== 0u" };
                self.line(&format!("if (({c}) {cmp}) continue;"));
            }
            Opcode::Switch => {
                let c = self.eval_u32(&ops[0], ops[0].first_selected_lane())?;
                self.line(&format!("switch ({c}) {{"));
                self.indent += 1;
            }
            Opcode::Case => {
                let v = ops[0].imm32[0];
                self.line(&format!("case 0x{v:08x}u:"));
            }
            Opcode::Default => self.line("default:"),
            Opcode::Discard => {
                if self.prog.stage != ShaderStage::Pixel {
                    return Err(DxbcError::EmitError(
                        "discard is only valid in pixel shaders".into(),
                    ));
                }
                let c = self.eval_u32(&ops[0], ops[0].first_selected_lane())?;
                let cmp = if ins.test_nonzero { "!= 0u" } else { "== 0u" };
                self.line(&format!("if (({c}) {cmp}) discard_fragment();"));
            }
            Opcode::Ret => {
                let ret = self.ret_stmt.clone();
                self.line(&ret);
            }
            Opcode::RetC => {
                let c = self.eval_u32(&ops[0], ops[0].first_selected_lane())?;
                let cmp = if ins.test_nonzero { "!= 0u" } else { "== 0u" };
                let ret = self.ret_stmt.clone();
                self.line(&format!("if (({c}) {cmp}) {ret}"));
            }
            Opcode::Sync => {
                let sync_threads = (ins.controls & 1) != 0;
                let sync_tgsm = (ins.controls & 2) != 0;
                let sync_uav = (ins.controls & 12) != 0;
                let flags = match (sync_tgsm, sync_uav) {
                    (true, true) => "mem_flags::mem_device | mem_flags::mem_threadgroup",
                    (false, true) => "mem_flags::mem_device",
                    (true, false) => "mem_flags::mem_threadgroup",
                    (false, false) => "mem_flags::mem_none",
                };
                if sync_threads {
                    self.line(&format!("threadgroup_barrier({flags});"));
                } else if sync_uav {
                    self.line(
                        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);",
                    );
                } else if sync_tgsm {
                    self.line(
                        "atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);",
                    );
                }
            }
            Opcode::LdRaw => self.emit_ld_raw(ops)?,
            Opcode::StoreRaw => self.emit_store_raw(ops)?,
            Opcode::LdStructured => self.emit_ld_structured(ops)?,
            Opcode::StoreStructured => self.emit_store_structured(ops)?,
            Opcode::Ld | Opcode::LdMs | Opcode::LdUavTyped => {
                self.emit_tex_load(ins.opcode, ops, ins.sample_offset)?;
            }
            Opcode::StoreUavTyped => self.emit_store_uav_typed(ops)?,
            Opcode::Sample
            | Opcode::SampleL
            | Opcode::SampleB
            | Opcode::SampleD
            | Opcode::SampleC
            | Opcode::SampleCLz
            | Opcode::Gather4
            | Opcode::Gather4C
            | Opcode::Gather4Po
            | Opcode::Gather4PoC => {
                self.emit_tex_sample(ins.opcode, ops, ins.sample_offset)?;
            }
            Opcode::Msad => {
                self.emit_lane_alu(&ops[0], false, |em, l| {
                    Ok(format!(
                        "mt4_msad4({}, {}, {})",
                        em.eval_u32(&ops[1], l)?,
                        em.eval_u32(&ops[2], l)?,
                        em.eval_u32(&ops[3], l)?
                    ))
                })?;
            }
            Opcode::SampleInfo => self.emit_sample_info(ops, ins.controls)?,
            Opcode::SamplePos => self.emit_sample_pos(ops)?,
            Opcode::ResInfo => self.emit_resinfo(ops, ins.controls)?,
            Opcode::BufInfo => self.emit_bufinfo(ops)?,
            Opcode::ImmAtomicAlloc | Opcode::ImmAtomicConsume => {
                self.emit_uav_counter(ins.opcode, ops)?;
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
                self.emit_atomic(ins.opcode, ops)?;
            }
            other => {
                return Err(DxbcError::EmitError(format!(
                    "SM5 opcode {other:?} is not yet lowered to MSL"
                )));
            }
        }
        Ok(())
    }

    fn emit_ld_raw(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (dst, addr_op, res_op) = (&ops[0], &ops[1], &ops[2]);
        let byte_off = self.eval_u32(addr_op, 0)?;
        self.line("{");
        self.indent += 1;
        self.line(&format!("uint _off = {byte_off};"));
        self.line("uint4 _raw = uint4(0u);");
        if res_op.kind == OperandType::ThreadGroupSharedMemory {
            let tg_id = res_op
                .indices
                .first()
                .and_then(OperandIndex::as_imm)
                .ok_or_else(|| DxbcError::EmitError("TGSM operand missing index".into()))?;
            let decl = self.lookup_tgsm_decl(tg_id).ok_or_else(|| {
                DxbcError::EmitError(format!("undeclared TGSM g{tg_id}"))
            })?;
            let max_words = decl.byte_size.div_ceil(4).max(1) as u64;
            for l in 0..4 {
                let lc = lane_char(l);
                self.line(&format!(
                    "if (((uint64_t(_off) >> 2ul) + {l}ul) < {max_words}ul) _raw.{lc} = g{tg_id}[(_off >> 2u) + {l}u];"
                ));
            }
        } else {
            let _ = self.emit_buf_va_and_len(res_op)?;
            for l in 0..4 {
                let lc = lane_char(l);
                let byte_delta = (l as u64) * 4;
                self.line(&format!(
                    "_raw.{lc} = mt4_load_buf_u32(_va, _blen, uint64_t(_off) + {byte_delta}ul, _bounded);"
                ));
            }
        }
        let swizzled = Self::apply_resource_swizzle(res_op, "_raw");
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_store_raw(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (res_op, addr_op, val_op) = (&ops[0], &ops[1], &ops[2]);
        let byte_off = self.eval_u32(addr_op, 0)?;
        let mask = res_op.write_mask();
        self.line("{");
        self.indent += 1;
        self.line(&format!("uint _off = {byte_off};"));
        let mut vals = [String::new(), String::new(), String::new(), String::new()];
        for (l, slot) in vals.iter_mut().enumerate() {
            if (mask & (1 << l)) != 0 {
                *slot = self.eval_u32(val_op, l)?;
            }
        }
        if res_op.kind == OperandType::ThreadGroupSharedMemory {
            let tg_id = res_op
                .indices
                .first()
                .and_then(OperandIndex::as_imm)
                .ok_or_else(|| DxbcError::EmitError("TGSM operand missing index".into()))?;
            let decl = self.lookup_tgsm_decl(tg_id).ok_or_else(|| {
                DxbcError::EmitError(format!("undeclared TGSM g{tg_id}"))
            })?;
            let max_words = decl.byte_size.div_ceil(4).max(1) as u64;
            for (l, v) in vals.iter().enumerate() {
                if !v.is_empty() {
                    self.line(&format!(
                        "if (((uint64_t(_off) >> 2ul) + {l}ul) < {max_words}ul) g{tg_id}[(_off >> 2u) + {l}u] = {v};"
                    ));
                }
            }
        } else {
            let _ = self.emit_buf_va_and_len(res_op)?;
            for (l, v) in vals.iter().enumerate() {
                if !v.is_empty() {
                    let byte_delta = (l as u64) * 4;
                    self.line(&format!(
                        "mt4_store_buf_u32(_va, _blen, uint64_t(_off) + {byte_delta}ul, {v}, _bounded);"
                    ));
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_ld_structured(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (dst, idx_op, off_op, res_op) = (&ops[0], &ops[1], &ops[2], &ops[3]);
        let struct_idx = self.eval_u32(idx_op, 0)?;
        let byte_off = self.eval_u32(off_op, 0)?;
        self.line("{");
        self.indent += 1;
        self.line(&format!("uint _sidx = {struct_idx}; uint _boff = {byte_off};"));
        self.line("uint4 _raw = uint4(0u);");
        if res_op.kind == OperandType::ThreadGroupSharedMemory {
            let tg_id = res_op
                .indices
                .first()
                .and_then(OperandIndex::as_imm)
                .ok_or_else(|| DxbcError::EmitError("TGSM operand missing index".into()))?;
            let decl = self.lookup_tgsm_decl(tg_id).ok_or_else(|| {
                DxbcError::EmitError(format!("undeclared TGSM g{tg_id}"))
            })?;
            let stride = decl.byte_stride as u64;
            let max_words = decl.byte_size.div_ceil(4).max(1) as u64;
            self.line(&format!(
                "uint64_t _base = (uint64_t(_sidx) * {stride}ul + uint64_t(_boff)) >> 2ul;"
            ));
            for l in 0..4 {
                let lc = lane_char(l);
                self.line(&format!(
                    "if ((_base + {l}ul) < {max_words}ul) _raw.{lc} = g{tg_id}[uint(_base) + {l}u];"
                ));
            }
        } else {
            let decl = self.emit_buf_va_and_len(res_op)?;
            let stride = decl.byte_stride as u64;
            self.line(&format!(
                "uint64_t _base = uint64_t(_sidx) * {stride}ul + uint64_t(_boff);"
            ));
            for l in 0..4 {
                let lc = lane_char(l);
                let byte_delta = (l as u64) * 4;
                self.line(&format!(
                    "_raw.{lc} = mt4_load_buf_u32(_va, _blen, _base + {byte_delta}ul, _bounded);"
                ));
            }
        }
        let swizzled = Self::apply_resource_swizzle(res_op, "_raw");
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_store_structured(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (res_op, idx_op, off_op, val_op) = (&ops[0], &ops[1], &ops[2], &ops[3]);
        let struct_idx = self.eval_u32(idx_op, 0)?;
        let byte_off = self.eval_u32(off_op, 0)?;
        let mask = res_op.write_mask();
        self.line("{");
        self.indent += 1;
        self.line(&format!("uint _sidx = {struct_idx}; uint _boff = {byte_off};"));
        let mut vals = [String::new(), String::new(), String::new(), String::new()];
        for (l, slot) in vals.iter_mut().enumerate() {
            if (mask & (1 << l)) != 0 {
                *slot = self.eval_u32(val_op, l)?;
            }
        }
        if res_op.kind == OperandType::ThreadGroupSharedMemory {
            let tg_id = res_op
                .indices
                .first()
                .and_then(OperandIndex::as_imm)
                .ok_or_else(|| DxbcError::EmitError("TGSM operand missing index".into()))?;
            let decl = self.lookup_tgsm_decl(tg_id).ok_or_else(|| {
                DxbcError::EmitError(format!("undeclared TGSM g{tg_id}"))
            })?;
            let stride = decl.byte_stride as u64;
            let max_words = decl.byte_size.div_ceil(4).max(1) as u64;
            self.line(&format!(
                "uint64_t _base = (uint64_t(_sidx) * {stride}ul + uint64_t(_boff)) >> 2ul;"
            ));
            for (l, v) in vals.iter().enumerate() {
                if !v.is_empty() {
                    self.line(&format!(
                        "if ((_base + {l}ul) < {max_words}ul) g{tg_id}[uint(_base) + {l}u] = {v};"
                    ));
                }
            }
        } else {
            let decl = self.emit_buf_va_and_len(res_op)?;
            let stride = decl.byte_stride as u64;
            self.line(&format!(
                "uint64_t _base = uint64_t(_sidx) * {stride}ul + uint64_t(_boff);"
            ));
            for (l, v) in vals.iter().enumerate() {
                if !v.is_empty() {
                    let byte_delta = (l as u64) * 4;
                    self.line(&format!(
                        "mt4_store_buf_u32(_va, _blen, _base + {byte_delta}ul, {v}, _bounded);"
                    ));
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_tex_entry_binding(
        &mut self,
        res_op: &Operand,
        is_depth_cmp: bool,
        for_sample: bool,
    ) -> Result<ResourceDecl, DxbcError> {
        let (decl, binding, dyn_reg) = self.resolve_resource_binding(res_op)?;
        let tex_ty =
            msl_texture_type(decl.dim, decl.return_type, decl.is_uav, is_depth_cmp, for_sample)?;
        match binding {
            BindingLoc::TableEntry {
                param_idx,
                offset_in_descriptors,
                base_register,
            } => {
                let slot = Self::slot_expr_for_table(
                    offset_in_descriptors,
                    base_register,
                    decl.lower_bound,
                    &dyn_reg,
                );
                self.line(&format!(
                    "const device Mt4TexDescEntry<{tex_ty}>& _te = reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(root_args->p{param_idx})[{slot}];"
                ));
                self.line(&format!(
                    "const device Mt4BufDescEntry& _te_raw = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}];"
                ));
            }
            BindingLoc::StandaloneTexture { param_name } => {
                self.line(&format!(
                    "Mt4DirectTexRef<{tex_ty}> _te = {{ {param_name}, 0ul }};"
                ));
                self.line(&format!(
                    "Mt4DirectRawRef _te_raw = {{ is_null_texture({param_name}) ? 0ul : 1ul }};"
                ));
            }
            _ => {
                return Err(DxbcError::EmitError(
                    "texture/typed-buffer resource must be bound in a descriptor table".into(),
                ));
            }
        }
        Ok(decl)
    }

    fn emit_tex_load(
        &mut self,
        opcode: Opcode,
        ops: &[Operand],
        offset: [i8; 3],
    ) -> Result<(), DxbcError> {
        let (dst, addr_op, res_op) = (&ops[0], &ops[1], &ops[2]);
        let has_mip = opcode == Opcode::Ld;
        let is_ms = opcode == Opcode::LdMs;

        self.line("{");
        self.indent += 1;
        let decl = self.emit_tex_entry_binding(res_op, false, false)?;
        let cx = self.eval_i32(addr_op, 0)?;
        let cy = self.eval_i32(addr_op, 1)?;
        let cz = self.eval_i32(addr_op, 2)?;
        let cw = self.eval_u32(addr_op, 3)?;
        let ox = offset[0] as i32;
        let oy = offset[1] as i32;
        let oz = offset[2] as i32;

        self.line("uint4 _raw = uint4(0u);");
        self.line("if (_te_raw.tex_id != 0ul) {");
        self.indent += 1;
        match decl.dim {
            ResourceDim::Buffer => {
                self.line("uint _pad = uint((_te.metadata >> 32) & 0xFFFFul);");
                self.line(&format!("int64_t _ix = int64_t({cx}) + int64_t({ox}) + int64_t(_pad);"));
                self.line("if (_ix >= 0l && uint64_t(_ix) < uint64_t(_te.tex.get_width())) {");
                self.line("    _raw = mt4_pack_texel(_te.tex.read(uint(_ix)));");
                self.line("}");
            }
            ResourceDim::Texture1D => {
                self.line(&format!("uint _ix = uint(({cx}) + {ox});"));
                if has_mip {
                    self.line(&format!("uint _mip = {cw};"));
                    self.line("if (_mip < _te.tex.get_num_mip_levels() && _ix < _te.tex.get_width()) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(_ix));");
                    self.line("}");
                } else {
                    self.line("if (_ix < _te.tex.get_width()) _raw = mt4_pack_texel(_te.tex.read(_ix));");
                }
            }
            ResourceDim::Texture1DArray => {
                self.line(&format!("uint _ix = uint(({cx}) + {ox}); uint _sl = uint({cy});"));
                self.line("if (_ix < _te.tex.get_width() && _sl < _te.tex.get_array_size()) {");
                self.line("    _raw = mt4_pack_texel(_te.tex.read(_ix, _sl));");
                self.line("}");
            }
            ResourceDim::Texture2D => {
                self.line(&format!(
                    "uint _ix = uint(({cx}) + {ox}); uint _iy = uint(({cy}) + {oy});"
                ));
                if has_mip {
                    self.line(&format!("uint _mip = {cw};"));
                    self.line("if (_mip < _te.tex.get_num_mip_levels() && _ix < _te.tex.get_width(_mip) && _iy < _te.tex.get_height(_mip)) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(uint2(_ix, _iy), _mip));");
                    self.line("}");
                } else {
                    self.line("if (_ix < _te.tex.get_width() && _iy < _te.tex.get_height()) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(uint2(_ix, _iy)));");
                    self.line("}");
                }
            }
            ResourceDim::Texture2DArray => {
                self.line(&format!(
                    "uint _ix = uint(({cx}) + {ox}); uint _iy = uint(({cy}) + {oy}); uint _sl = uint({cz});"
                ));
                if has_mip {
                    self.line(&format!("uint _mip = {cw};"));
                    self.line("if (_mip < _te.tex.get_num_mip_levels() && _sl < _te.tex.get_array_size() && _ix < _te.tex.get_width(_mip) && _iy < _te.tex.get_height(_mip)) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(uint2(_ix, _iy), _sl, _mip));");
                    self.line("}");
                } else {
                    self.line("if (_sl < _te.tex.get_array_size() && _ix < _te.tex.get_width() && _iy < _te.tex.get_height()) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(uint2(_ix, _iy), _sl));");
                    self.line("}");
                }
            }
            ResourceDim::Texture2DMS if is_ms => {
                let samp = self.eval_u32(&ops[3], 0)?;
                self.line(&format!(
                    "uint _ix = uint(({cx}) + {ox}); uint _iy = uint(({cy}) + {oy}); uint _si = {samp};"
                ));
                self.line("if (_ix < _te.tex.get_width() && _iy < _te.tex.get_height() && _si < _te.tex.get_num_samples()) {");
                self.line("    _raw = mt4_pack_texel(_te.tex.read(uint2(_ix, _iy), _si));");
                self.line("}");
            }
            ResourceDim::Texture2DMSArray if is_ms => {
                let samp = self.eval_u32(&ops[3], 0)?;
                self.line(&format!(
                    "uint _ix = uint(({cx}) + {ox}); uint _iy = uint(({cy}) + {oy}); uint _sl = uint({cz}); uint _si = {samp};"
                ));
                self.line("if (_sl < _te.tex.get_array_size() && _ix < _te.tex.get_width() && _iy < _te.tex.get_height() && _si < _te.tex.get_num_samples()) {");
                self.line("    _raw = mt4_pack_texel(_te.tex.read(uint2(_ix, _iy), _sl, _si));");
                self.line("}");
            }
            ResourceDim::Texture3D => {
                self.line(&format!(
                    "uint _ix = uint(({cx}) + {ox}); uint _iy = uint(({cy}) + {oy}); uint _iz = uint(({cz}) + {oz});"
                ));
                if has_mip {
                    self.line(&format!("uint _mip = {cw};"));
                    self.line("if (_mip < _te.tex.get_num_mip_levels() && _ix < _te.tex.get_width(_mip) && _iy < _te.tex.get_height(_mip) && _iz < _te.tex.get_depth(_mip)) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(uint3(_ix, _iy, _iz), _mip));");
                    self.line("}");
                } else {
                    self.line("if (_ix < _te.tex.get_width() && _iy < _te.tex.get_height() && _iz < _te.tex.get_depth()) {");
                    self.line("    _raw = mt4_pack_texel(_te.tex.read(uint3(_ix, _iy, _iz)));");
                    self.line("}");
                }
            }
            other => {
                return Err(DxbcError::EmitError(format!(
                    "texture load unsupported on {other:?}"
                )));
            }
        }
        self.indent -= 1;
        self.line("}");
        let swizzled = Self::apply_resource_swizzle(res_op, "_raw");
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_store_uav_typed(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (res_op, addr_op, val_op) = (&ops[0], &ops[1], &ops[2]);
        self.line("{");
        self.indent += 1;
        let decl = self.emit_tex_entry_binding(res_op, false, false)?;
        let vx = self.eval_u32(val_op, 0)?;
        let vy = self.eval_u32(val_op, 1)?;
        let vz = self.eval_u32(val_op, 2)?;
        let vw = self.eval_u32(val_op, 3)?;
        self.line(&format!("uint4 _val_u = uint4({vx}, {vy}, {vz}, {vw});"));
        let typed_val = match decl.return_type {
            ReturnType::Uint => "_val_u",
            ReturnType::Sint => "as_type<int4>(_val_u)",
            _ => "as_type<float4>(_val_u)",
        };
        let cx = self.eval_u32(addr_op, 0)?;
        let cy = self.eval_u32(addr_op, 1)?;
        let cz = self.eval_u32(addr_op, 2)?;

        self.line("if (_te_raw.tex_id != 0ul) {");
        self.indent += 1;
        match decl.dim {
            ResourceDim::Buffer => {
                self.line("uint _pad = uint((_te.metadata >> 32) & 0xFFFFul);");
                self.line(&format!("uint64_t _ix = uint64_t({cx}) + uint64_t(_pad);"));
                self.line(&format!(
                    "if (_ix < uint64_t(_te.tex.get_width())) _te.tex.write({typed_val}, uint(_ix));"
                ));
            }
            ResourceDim::Texture1D => {
                self.line(&format!("uint _ix = {cx};"));
                self.line(&format!("if (_ix < _te.tex.get_width()) _te.tex.write({typed_val}, _ix);"));
            }
            ResourceDim::Texture1DArray => {
                self.line(&format!("uint _ix = {cx}; uint _sl = {cy};"));
                self.line(&format!(
                    "if (_ix < _te.tex.get_width() && _sl < _te.tex.get_array_size()) _te.tex.write({typed_val}, _ix, _sl);"
                ));
            }
            ResourceDim::Texture2D => {
                self.line(&format!("uint _ix = {cx}; uint _iy = {cy};"));
                self.line(&format!(
                    "if (_ix < _te.tex.get_width() && _iy < _te.tex.get_height()) _te.tex.write({typed_val}, uint2(_ix, _iy));"
                ));
            }
            ResourceDim::Texture2DArray => {
                self.line(&format!("uint _ix = {cx}; uint _iy = {cy}; uint _sl = {cz};"));
                self.line(&format!(
                    "if (_sl < _te.tex.get_array_size() && _ix < _te.tex.get_width() && _iy < _te.tex.get_height()) _te.tex.write({typed_val}, uint2(_ix, _iy), _sl);"
                ));
            }
            ResourceDim::Texture3D => {
                self.line(&format!("uint _ix = {cx}; uint _iy = {cy}; uint _iz = {cz};"));
                self.line(&format!(
                    "if (_ix < _te.tex.get_width() && _iy < _te.tex.get_height() && _iz < _te.tex.get_depth()) _te.tex.write({typed_val}, uint3(_ix, _iy, _iz));"
                ));
            }
            other => {
                return Err(DxbcError::EmitError(format!(
                    "store_uav_typed unsupported on {other:?}"
                )));
            }
        }
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_tex_sample(
        &mut self,
        opcode: Opcode,
        ops: &[Operand],
        offset: [i8; 3],
    ) -> Result<(), DxbcError> {
        let is_po = matches!(opcode, Opcode::Gather4Po | Opcode::Gather4PoC);
        let (dst, addr_op, res_op, samp_op) = if is_po {
            (&ops[0], &ops[1], &ops[3], &ops[4])
        } else {
            (&ops[0], &ops[1], &ops[2], &ops[3])
        };
        let is_cmp = matches!(
            opcode,
            Opcode::SampleC | Opcode::SampleCLz | Opcode::Gather4C | Opcode::Gather4PoC
        );
        let is_gather = matches!(
            opcode,
            Opcode::Gather4 | Opcode::Gather4C | Opcode::Gather4Po | Opcode::Gather4PoC
        );

        self.line("{");
        self.indent += 1;
        let decl = self.emit_tex_entry_binding(res_op, is_cmp, true)?;
        let samp_expr = self.resolve_sampler_expr(samp_op)?;
        let u = self.eval_f32(addr_op, 0)?;
        let v = self.eval_f32(addr_op, 1)?;
        let w = self.eval_f32(addr_op, 2)?;
        let a3 = self.eval_f32(addr_op, 3)?;
        let has_off = offset != [0, 0, 0];

        let mut args: Vec<String> = vec![samp_expr];
        match decl.dim {
            ResourceDim::Texture1D => args.push(u),
            ResourceDim::Texture1DArray => {
                args.push(u);
                args.push(format!("uint(max(0.0f, floor(({v}) + 0.5f)))"));
            }
            ResourceDim::Texture2D => {
                if is_po {
                    let ox = self.eval_i32(&ops[2], 0)?;
                    let oy = self.eval_i32(&ops[2], 1)?;
                    args.push(format!(
                        "(float2({u}, {v}) + float2(float({ox}) / float(max(_te.tex.get_width(), 1u)), float({oy}) / float(max(_te.tex.get_height(), 1u))))"
                    ));
                } else {
                    args.push(format!("float2({u}, {v})"));
                }
            }
            ResourceDim::Texture2DArray => {
                if is_po {
                    let ox = self.eval_i32(&ops[2], 0)?;
                    let oy = self.eval_i32(&ops[2], 1)?;
                    args.push(format!(
                        "(float2({u}, {v}) + float2(float({ox}) / float(max(_te.tex.get_width(), 1u)), float({oy}) / float(max(_te.tex.get_height(), 1u))))"
                    ));
                } else {
                    args.push(format!("float2({u}, {v})"));
                }
                args.push(format!("uint(max(0.0f, floor(({w}) + 0.5f)))"));
            }
            ResourceDim::Texture3D => args.push(format!("float3({u}, {v}, {w})")),
            ResourceDim::TextureCube => args.push(format!("float3({u}, {v}, {w})")),
            ResourceDim::TextureCubeArray => {
                args.push(format!("float3({u}, {v}, {w})"));
                args.push(format!("uint(max(0.0f, floor(({a3}) + 0.5f)))"));
            }
            other => {
                return Err(DxbcError::EmitError(format!(
                    "sampling unsupported on {other:?}"
                )));
            }
        }

        if is_cmp {
            let cmp_op = if is_po { &ops[5] } else { &ops[4] };
            let ref_val = self.eval_f32(cmp_op, cmp_op.first_selected_lane())?;
            args.push(ref_val);
        }

        let is_1d = matches!(decl.dim, ResourceDim::Texture1D | ResourceDim::Texture1DArray);
        match opcode {
            Opcode::SampleL if !is_1d => {
                let lod = self.eval_f32(&ops[4], ops[4].first_selected_lane())?;
                args.push(format!("level({lod})"));
            }
            Opcode::SampleB if !is_1d => {
                let bias = self.eval_f32(&ops[4], ops[4].first_selected_lane())?;
                args.push(format!("bias({bias})"));
            }
            Opcode::SampleCLz if !is_1d => {
                args.push("level(0.0f)".to_string());
            }
            Opcode::SampleD => {
                let ddx_op = &ops[4];
                let ddy_op = &ops[5];
                let grad = match decl.dim {
                    ResourceDim::Texture2D | ResourceDim::Texture2DArray => format!(
                        "gradient2d(float2({}, {}), float2({}, {}))",
                        self.eval_f32(ddx_op, 0)?,
                        self.eval_f32(ddx_op, 1)?,
                        self.eval_f32(ddy_op, 0)?,
                        self.eval_f32(ddy_op, 1)?
                    ),
                    ResourceDim::Texture3D => format!(
                        "gradient3d(float3({}, {}, {}), float3({}, {}, {}))",
                        self.eval_f32(ddx_op, 0)?,
                        self.eval_f32(ddx_op, 1)?,
                        self.eval_f32(ddx_op, 2)?,
                        self.eval_f32(ddy_op, 0)?,
                        self.eval_f32(ddy_op, 1)?,
                        self.eval_f32(ddy_op, 2)?
                    ),
                    ResourceDim::TextureCube | ResourceDim::TextureCubeArray => format!(
                        "gradientcube(float3({}, {}, {}), float3({}, {}, {}))",
                        self.eval_f32(ddx_op, 0)?,
                        self.eval_f32(ddx_op, 1)?,
                        self.eval_f32(ddx_op, 2)?,
                        self.eval_f32(ddy_op, 0)?,
                        self.eval_f32(ddy_op, 1)?,
                        self.eval_f32(ddy_op, 2)?
                    ),
                    _ => {
                        return Err(DxbcError::EmitError(
                            "sample_d unsupported on 1D texture".into(),
                        ));
                    }
                };
                args.push(grad);
            }
            _ => {}
        }

        let need_2d_off = has_off
            || (is_gather
                && !is_cmp
                && matches!(decl.dim, ResourceDim::Texture2D | ResourceDim::Texture2DArray));
        if need_2d_off && !matches!(decl.dim, ResourceDim::TextureCube | ResourceDim::TextureCubeArray)
        {
            match decl.dim {
                ResourceDim::Texture2D | ResourceDim::Texture2DArray => {
                    args.push(format!("int2({}, {})", offset[0], offset[1]));
                }
                ResourceDim::Texture3D if has_off => {
                    args.push(format!("int3({}, {}, {})", offset[0], offset[1], offset[2]));
                }
                _ => {}
            }
        }

        if is_gather && !is_cmp {
            let comp = match samp_op.first_selected_lane() {
                0 => "component::x",
                1 => "component::y",
                2 => "component::z",
                _ => "component::w",
            };
            args.push(comp.to_string());
        }

        let method = if is_gather && is_cmp {
            "gather_compare"
        } else if is_gather {
            "gather"
        } else if is_cmp {
            "sample_compare"
        } else {
            "sample"
        };

        self.line("uint4 _raw = uint4(0u);");
        self.line("if (_te_raw.tex_id != 0ul) {");
        if is_cmp && !is_gather {
            self.line(&format!(
                "    float _c = _te.tex.{method}({});",
                args.join(", ")
            ));
            self.line("    _raw = as_type<uint4>(float4(_c, _c, _c, _c));");
        } else {
            self.line(&format!(
                "    _raw = mt4_pack_texel(_te.tex.{method}({}));",
                args.join(", ")
            ));
        }
        self.line("}");
        let swizzled = Self::apply_resource_swizzle(res_op, "_raw");
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_sample_info(&mut self, ops: &[Operand], controls: u32) -> Result<(), DxbcError> {
        let (dst, src_op) = (&ops[0], &ops[1]);
        let ret_uint = (controls & 1) != 0;
        self.line("{");
        self.indent += 1;
        self.line("uint _sc = 1u;");
        if src_op.kind == OperandType::Rasterizer {
            let sc = self.ps_opts.map_or(1, |o| o.sample_count.max(1));
            self.line(&format!("_sc = {sc}u;"));
        } else {
            let decl = self.emit_tex_entry_binding(src_op, false, false)?;
            self.line("if (_te_raw.tex_id != 0ul) {");
            if matches!(
                decl.dim,
                ResourceDim::Texture2DMS | ResourceDim::Texture2DMSArray
            ) {
                self.line("    _sc = _te.tex.get_num_samples();");
            } else {
                self.line("    _sc = 1u;");
            }
            self.line("} else { _sc = 0u; }");
        }
        let val_expr = if ret_uint {
            "uint4(_sc, 0u, 0u, 0u)"
        } else {
            "as_type<uint4>(float4(float(_sc), 0.0f, 0.0f, 0.0f))"
        };
        let swizzled = Self::apply_resource_swizzle(src_op, val_expr);
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_sample_pos(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (dst, src_op, idx_op) = (&ops[0], &ops[1], &ops[2]);
        let idx = self.eval_u32(idx_op, idx_op.first_selected_lane())?;
        self.line("{");
        self.indent += 1;
        self.line("uint _sc = 1u;");
        if src_op.kind == OperandType::Rasterizer {
            let sc = self.ps_opts.map_or(1, |o| o.sample_count.max(1));
            self.line(&format!("_sc = {sc}u;"));
        } else {
            let decl = self.emit_tex_entry_binding(src_op, false, false)?;
            self.line("if (_te_raw.tex_id != 0ul) {");
            if matches!(
                decl.dim,
                ResourceDim::Texture2DMS | ResourceDim::Texture2DMSArray
            ) {
                self.line("    _sc = _te.tex.get_num_samples();");
            } else {
                self.line("    _sc = 1u;");
            }
            self.line("} else { _sc = 0u; }");
        }
        self.line(&format!("float2 _sp = mt4_sample_pos(_sc, {idx});"));
        let swizzled =
            Self::apply_resource_swizzle(src_op, "as_type<uint4>(float4(_sp.x, _sp.y, 0.0f, 0.0f))");
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_resinfo(&mut self, ops: &[Operand], controls: u32) -> Result<(), DxbcError> {
        let (dst, mip_op, res_op) = (&ops[0], &ops[1], &ops[2]);
        let ret_mode = ResInfoReturnType::from_controls(controls);
        self.line("{");
        self.indent += 1;
        let decl = self.emit_tex_entry_binding(res_op, false, false)?;
        let mip = self.eval_u32(mip_op, mip_op.first_selected_lane())?;
        self.line(&format!("uint _mip = {mip};"));
        self.line("uint4 _dims = uint4(0u);");
        self.line("if (_te_raw.tex_id != 0ul) {");
        self.indent += 1;
        match decl.dim {
            ResourceDim::Buffer => {
                self.line("uint _pad = uint((_te.metadata >> 32) & 0xFFFFul);");
                self.line("uint _w = _te.tex.get_width();");
                self.line("_dims.x = (_w > _pad) ? (_w - _pad) : 0u;");
            }
            ResourceDim::Texture1D => {
                self.line("_dims.w = 1u;");
                self.line("if (_mip == 0u) _dims.x = _te.tex.get_width();");
            }
            ResourceDim::Texture1DArray => {
                self.line("_dims.w = 1u;");
                self.line("if (_mip == 0u) { _dims.x = _te.tex.get_width(); _dims.y = _te.tex.get_array_size(); }");
            }
            ResourceDim::Texture2D | ResourceDim::TextureCube => {
                self.line("uint _nm = _te.tex.get_num_mip_levels();");
                self.line("_dims.w = _nm;");
                self.line("if (_mip < _nm) { _dims.x = _te.tex.get_width(_mip); _dims.y = _te.tex.get_height(_mip); }");
            }
            ResourceDim::Texture2DArray | ResourceDim::TextureCubeArray => {
                self.line("uint _nm = _te.tex.get_num_mip_levels();");
                self.line("_dims.w = _nm;");
                self.line("if (_mip < _nm) { _dims.x = _te.tex.get_width(_mip); _dims.y = _te.tex.get_height(_mip); _dims.z = _te.tex.get_array_size(); }");
            }
            ResourceDim::Texture2DMS => {
                self.line("_dims.x = _te.tex.get_width(); _dims.y = _te.tex.get_height(); _dims.w = _te.tex.get_num_samples();");
            }
            ResourceDim::Texture2DMSArray => {
                self.line("_dims.x = _te.tex.get_width(); _dims.y = _te.tex.get_height(); _dims.z = _te.tex.get_array_size(); _dims.w = _te.tex.get_num_samples();");
            }
            ResourceDim::Texture3D => {
                self.line("uint _nm = _te.tex.get_num_mip_levels();");
                self.line("_dims.w = _nm;");
                self.line("if (_mip < _nm) { _dims.x = _te.tex.get_width(_mip); _dims.y = _te.tex.get_height(_mip); _dims.z = _te.tex.get_depth(_mip); }");
            }
            _ => {}
        }
        self.indent -= 1;
        self.line("}");
        match ret_mode {
            ResInfoReturnType::Uint => self.line("uint4 _raw = _dims;"),
            ResInfoReturnType::RcpFloat => self.line(
                "uint4 _raw = as_type<uint4>(float4(_dims.x ? 1.0f/float(_dims.x) : 0.0f, _dims.y ? 1.0f/float(_dims.y) : 0.0f, _dims.z ? 1.0f/float(_dims.z) : 0.0f, float(_dims.w)));",
            ),
            ResInfoReturnType::Float => self.line("uint4 _raw = as_type<uint4>(float4(_dims));"),
        }
        let swizzled = Self::apply_resource_swizzle(res_op, "_raw");
        self.emit_store_dst(dst, &swizzled)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_bufinfo(&mut self, ops: &[Operand]) -> Result<(), DxbcError> {
        let (dst, res_op) = (&ops[0], &ops[1]);
        let (decl_peek, _, _) = self.resolve_resource_binding(res_op)?;
        self.line("{");
        self.indent += 1;
        if decl_peek.dim == ResourceDim::Buffer {
            let _ = self.emit_tex_entry_binding(res_op, false, false)?;
            self.line("uint _cnt = 0u;");
            self.line("if (_te_raw.tex_id != 0ul) {");
            self.line("    uint _pad = uint((_te.metadata >> 32) & 0xFFFFul);");
            self.line("    uint _w = _te.tex.get_width();");
            self.line("    _cnt = (_w > _pad) ? (_w - _pad) : 0u;");
            self.line("}");
        } else {
            let decl = self.emit_buf_va_and_len(res_op)?;
            match decl.dim {
                ResourceDim::RawBuffer => {
                    self.line("uint _cnt = _blen;");
                }
                ResourceDim::StructuredBuffer => {
                    let stride = decl.byte_stride.max(1);
                    self.line(&format!("uint _cnt = _blen / {stride}u;"));
                }
                _ => {
                    self.line("uint _cnt = 0u;");
                }
            }
        }
        self.line("uint4 _raw = uint4(_cnt, _cnt, _cnt, _cnt);");
        self.emit_store_dst(dst, "_raw")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_uav_counter(&mut self, opcode: Opcode, ops: &[Operand]) -> Result<(), DxbcError> {
        let (dst, res_op) = (&ops[0], &ops[1]);
        let (decl, binding, dyn_reg) = self.resolve_resource_binding(res_op)?;
        self.line("{");
        self.indent += 1;
        self.line("uint _cnt = 0u;");
        if let BindingLoc::TableEntry {
            param_idx,
            offset_in_descriptors,
            base_register,
        } = binding
        {
            let slot = Self::slot_expr_for_table(
                offset_in_descriptors,
                base_register,
                decl.lower_bound,
                &dyn_reg,
            );
            self.line(&format!(
                "uint64_t _cva = reinterpret_cast<const device Mt4BufDescEntry*>(root_args->p{param_idx})[{slot}].tex_id;"
            ));
            self.line("if (_cva != 0ul) {");
            self.indent += 1;
            if opcode == Opcode::ImmAtomicAlloc {
                self.line("_cnt = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(_cva), 1u, memory_order_relaxed);");
            } else {
                self.line("_cnt = atomic_fetch_sub_explicit(reinterpret_cast<device atomic_uint*>(_cva), 1u, memory_order_relaxed) - 1u;");
            }
            self.indent -= 1;
            self.line("}");
        }
        self.emit_store_dst(dst, "uint4(_cnt, _cnt, _cnt, _cnt)")?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_atomic(&mut self, opcode: Opcode, ops: &[Operand]) -> Result<(), DxbcError> {
        let is_imm = matches!(
            opcode,
            Opcode::ImmAtomicIAdd
                | Opcode::ImmAtomicAnd
                | Opcode::ImmAtomicOr
                | Opcode::ImmAtomicXor
                | Opcode::ImmAtomicExch
                | Opcode::ImmAtomicCmpExch
                | Opcode::ImmAtomicIMax
                | Opcode::ImmAtomicIMin
                | Opcode::ImmAtomicUMax
                | Opcode::ImmAtomicUMin
        );
        let is_cmp = matches!(opcode, Opcode::AtomicCmpStore | Opcode::ImmAtomicCmpExch);
        let is_signed = matches!(
            opcode,
            Opcode::AtomicIMax
                | Opcode::AtomicIMin
                | Opcode::ImmAtomicIMax
                | Opcode::ImmAtomicIMin
        );

        let (prev_dst, res_op, addr_op, cmp_op, val_op) = if is_imm {
            if is_cmp {
                (Some(&ops[0]), &ops[1], &ops[2], Some(&ops[3]), &ops[4])
            } else {
                (Some(&ops[0]), &ops[1], &ops[2], None, &ops[3])
            }
        } else if is_cmp {
            (None, &ops[0], &ops[1], Some(&ops[2]), &ops[3])
        } else {
            (None, &ops[0], &ops[1], None, &ops[2])
        };

        let val_expr = self.eval_u32(val_op, 0)?;
        let cmp_expr = match cmp_op {
            Some(c) => Some(self.eval_u32(c, 0)?),
            None => None,
        };
        let a0 = self.eval_u32(addr_op, 0)?;
        let a1 = self.eval_u32(addr_op, 1)?;

        self.line("{");
        self.indent += 1;
        self.line("uint _old = 0u;");
        self.line(&format!("uint _aval = {val_expr};"));
        if let Some(ce) = &cmp_expr {
            self.line(&format!("uint _acmp = {ce};"));
        }

        let atomic_ty = if is_signed { "atomic_int" } else { "atomic_uint" };

        if res_op.kind == OperandType::ThreadGroupSharedMemory {
            let tg_id = res_op
                .indices
                .first()
                .and_then(OperandIndex::as_imm)
                .ok_or_else(|| DxbcError::EmitError("TGSM atomic operand missing index".into()))?;
            let decl = self.lookup_tgsm_decl(tg_id).ok_or_else(|| {
                DxbcError::EmitError(format!("undeclared TGSM g{tg_id}"))
            })?;
            let max_words = decl.byte_size.div_ceil(4).max(1) as u64;
            if decl.is_structured {
                let stride = decl.byte_stride as u64;
                self.line(&format!(
                    "uint64_t _wi = (uint64_t({a0}) * {stride}ul + uint64_t({a1})) >> 2ul;"
                ));
            } else {
                self.line(&format!("uint64_t _wi = uint64_t({a0}) >> 2ul;"));
            }
            self.line(&format!("if (_wi < {max_words}ul) {{"));
            self.indent += 1;
            self.line(&format!(
                "threadgroup {atomic_ty}* _ap = reinterpret_cast<threadgroup {atomic_ty}*>(&g{tg_id}[uint(_wi)]);"
            ));
            self.emit_atomic_call(opcode, is_signed);
            self.indent -= 1;
            self.line("}");
        } else {
            let (decl, binding, dyn_reg) = self.resolve_resource_binding(res_op)?;
            if matches!(
                decl.dim,
                ResourceDim::Texture1D
                    | ResourceDim::Texture1DArray
                    | ResourceDim::Texture2D
                    | ResourceDim::Texture2DArray
                    | ResourceDim::Texture3D
            ) {
                let a2 = self.eval_u32(addr_op, 2)?;
                let ret_ty = if is_signed {
                    ReturnType::Sint
                } else {
                    ReturnType::Uint
                };
                let tex_ty = msl_texture_type(decl.dim, ret_ty, true, false, false)?;
                match binding {
                    BindingLoc::TableEntry {
                        param_idx,
                        offset_in_descriptors,
                        base_register,
                    } => {
                        let slot = Self::slot_expr_for_table(
                            offset_in_descriptors,
                            base_register,
                            decl.lower_bound,
                            &dyn_reg,
                        );
                        self.line(&format!(
                            "auto _tex = reinterpret_cast<const device Mt4TexDescEntry<{tex_ty}>*>(root_args->p{param_idx})[{slot}].tex;"
                        ));
                    }
                    BindingLoc::StandaloneTexture { param_name } => {
                        self.line(&format!("auto _tex = {param_name};"));
                    }
                    _ => {
                        return Err(DxbcError::EmitError(
                            "texture UAV atomic requires descriptor table binding".into(),
                        ));
                    }
                }
                let (coord_arg, bounds_cond) = match decl.dim {
                    ResourceDim::Texture1D => (
                        a0.clone(),
                        format!("(({a0}) < _tex.get_width())"),
                    ),
                    ResourceDim::Texture1DArray => (
                        format!("{a0}, {a1}"),
                        format!("(({a0}) < _tex.get_width() && ({a1}) < _tex.get_array_size())"),
                    ),
                    ResourceDim::Texture2D => (
                        format!("uint2({a0}, {a1})"),
                        format!("(({a0}) < _tex.get_width() && ({a1}) < _tex.get_height())"),
                    ),
                    ResourceDim::Texture2DArray => (
                        format!("uint2({a0}, {a1}), {a2}"),
                        format!("(({a0}) < _tex.get_width() && ({a1}) < _tex.get_height() && ({a2}) < _tex.get_array_size())"),
                    ),
                    ResourceDim::Texture3D => (
                        format!("uint3({a0}, {a1}, {a2})"),
                        format!("(({a0}) < _tex.get_width() && ({a1}) < _tex.get_height() && ({a2}) < _tex.get_depth())"),
                    ),
                    _ => unreachable!(),
                };
                let tex_is_signed = is_signed
                    || (self.binding_model == MslBindingModel::Standalone
                        && decl.return_type == ReturnType::Sint);
                let v4_expr = if tex_is_signed {
                    "int4(as_type<int>(_aval), 0, 0, 0)"
                } else {
                    "uint4(_aval, 0u, 0u, 0u)"
                };
                self.line(&format!("if ({bounds_cond}) {{"));
                self.indent += 1;
                if is_cmp {
                    if tex_is_signed {
                        self.line("int4 _exp4 = int4(as_type<int>(_acmp), 0, 0, 0);");
                        self.line(&format!(
                            "_tex.atomic_compare_exchange_weak({coord_arg}, &_exp4, int4(as_type<int>(_aval), 0, 0, 0));"
                        ));
                        self.line("_old = as_type<uint>(_exp4.x);");
                    } else {
                        self.line("uint4 _exp4 = uint4(_acmp, 0u, 0u, 0u);");
                        self.line(&format!(
                            "_tex.atomic_compare_exchange_weak({coord_arg}, &_exp4, uint4(_aval, 0u, 0u, 0u));"
                        ));
                        self.line("_old = _exp4.x;");
                    }
                } else {
                    let fn_name = match opcode {
                        Opcode::AtomicIAdd | Opcode::ImmAtomicIAdd => "atomic_fetch_add",
                        Opcode::AtomicAnd | Opcode::ImmAtomicAnd => "atomic_fetch_and",
                        Opcode::AtomicOr | Opcode::ImmAtomicOr => "atomic_fetch_or",
                        Opcode::AtomicXor | Opcode::ImmAtomicXor => "atomic_fetch_xor",
                        Opcode::ImmAtomicExch => "atomic_exchange",
                        Opcode::AtomicUMax
                        | Opcode::ImmAtomicUMax
                        | Opcode::AtomicIMax
                        | Opcode::ImmAtomicIMax => "atomic_fetch_max",
                        Opcode::AtomicUMin
                        | Opcode::ImmAtomicUMin
                        | Opcode::AtomicIMin
                        | Opcode::ImmAtomicIMin => "atomic_fetch_min",
                        other => {
                            return Err(DxbcError::EmitError(format!(
                                "unsupported texture atomic {other:?}"
                            )));
                        }
                    };
                    if tex_is_signed {
                        self.line(&format!(
                            "_old = as_type<uint>(_tex.{fn_name}({coord_arg}, {v4_expr}).x);"
                        ));
                    } else {
                        self.line(&format!("_old = _tex.{fn_name}({coord_arg}, {v4_expr}).x;"));
                    }
                }
                self.indent -= 1;
                self.line("}");
            } else {
                let decl = self.emit_buf_va_and_len(res_op)?;
                match decl.dim {
                    ResourceDim::RawBuffer => {
                        self.line(&format!("uint64_t _boff = uint64_t({a0});"));
                    }
                    ResourceDim::StructuredBuffer => {
                        let stride = decl.byte_stride as u64;
                        self.line(&format!(
                            "uint64_t _boff = uint64_t({a0}) * {stride}ul + uint64_t({a1});"
                        ));
                    }
                    ResourceDim::Buffer => {
                        self.line(&format!("uint64_t _boff = uint64_t({a0}) * 4ul;"));
                    }
                    other => {
                        return Err(DxbcError::EmitError(format!(
                            "atomic operations on {other:?} textures not yet lowered"
                        )));
                    }
                }
                self.line("if (_va != 0ul && (!_bounded || (_boff + 4ul <= uint64_t(_blen)))) {");
                self.indent += 1;
                self.line(&format!(
                    "device {atomic_ty}* _ap = reinterpret_cast<device {atomic_ty}*>(_va + _boff);"
                ));
                self.emit_atomic_call(opcode, is_signed);
                self.indent -= 1;
                self.line("}");
            }
        }

        if let Some(pdst) = prev_dst {
            self.emit_store_dst(pdst, "uint4(_old, _old, _old, _old)")?;
        } else {
            self.line("(void)_old;");
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_atomic_call(&mut self, opcode: Opcode, is_signed: bool) {
        let mo = "memory_order_relaxed";
        match opcode {
            Opcode::AtomicIAdd | Opcode::ImmAtomicIAdd => {
                self.line(&format!("_old = atomic_fetch_add_explicit(_ap, _aval, {mo});"));
            }
            Opcode::AtomicAnd | Opcode::ImmAtomicAnd => {
                self.line(&format!("_old = atomic_fetch_and_explicit(_ap, _aval, {mo});"));
            }
            Opcode::AtomicOr | Opcode::ImmAtomicOr => {
                self.line(&format!("_old = atomic_fetch_or_explicit(_ap, _aval, {mo});"));
            }
            Opcode::AtomicXor | Opcode::ImmAtomicXor => {
                self.line(&format!("_old = atomic_fetch_xor_explicit(_ap, _aval, {mo});"));
            }
            Opcode::ImmAtomicExch => {
                self.line(&format!("_old = atomic_exchange_explicit(_ap, _aval, {mo});"));
            }
            Opcode::AtomicUMax | Opcode::ImmAtomicUMax => {
                self.line(&format!("_old = atomic_fetch_max_explicit(_ap, _aval, {mo});"));
            }
            Opcode::AtomicUMin | Opcode::ImmAtomicUMin => {
                self.line(&format!("_old = atomic_fetch_min_explicit(_ap, _aval, {mo});"));
            }
            Opcode::AtomicIMax | Opcode::ImmAtomicIMax if is_signed => {
                self.line(&format!(
                    "_old = as_type<uint>(atomic_fetch_max_explicit(_ap, as_type<int>(_aval), {mo}));"
                ));
            }
            Opcode::AtomicIMin | Opcode::ImmAtomicIMin if is_signed => {
                self.line(&format!(
                    "_old = as_type<uint>(atomic_fetch_min_explicit(_ap, as_type<int>(_aval), {mo}));"
                ));
            }
            Opcode::AtomicCmpStore | Opcode::ImmAtomicCmpExch => {
                self.line("uint _exp = _acmp;");
                self.line(&format!(
                    "while (!atomic_compare_exchange_weak_explicit(_ap, &_exp, _aval, {mo}, {mo}) && _exp == _acmp) {{}}"
                ));
                self.line("_old = _exp;");
            }
            _ => {}
        }
    }
}

fn first_mask_lane(mask: u8) -> usize {
    for l in 0..4 {
        if (mask & (1 << l)) != 0 {
            return l;
        }
    }
    0
}
