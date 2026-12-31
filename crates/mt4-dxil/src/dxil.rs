//! Clean-room DXIL container (DXBC `DXIL`/`ILDB` wrapper) and DXIL metadata model.

use crate::ir::{ConstVal, FunctionBody, LlvmModule, MdNode};
use crate::{DxilError, ShaderStage};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DxilCompType {
    Invalid,
    I1,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F16,
    F32,
    F64,
    SNormF16,
    UNormF16,
    SNormF32,
    UNormF32,
    SNormF64,
    UNormF64,
}

impl DxilCompType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::I1,
            2 => Self::I16,
            3 => Self::U16,
            4 => Self::I32,
            5 => Self::U32,
            6 => Self::I64,
            7 => Self::U64,
            8 => Self::F16,
            9 => Self::F32,
            10 => Self::F64,
            11 => Self::SNormF16,
            12 => Self::UNormF16,
            13 => Self::SNormF32,
            14 => Self::UNormF32,
            15 => Self::SNormF64,
            16 => Self::UNormF64,
            _ => Self::Invalid,
        }
    }

    pub fn is_uint(self) -> bool {
        matches!(self, Self::U16 | Self::U32 | Self::U64 | Self::I1)
    }

    pub fn is_sint(self) -> bool {
        matches!(self, Self::I16 | Self::I32 | Self::I64)
    }

    pub fn is_float(self) -> bool {
        matches!(
            self,
            Self::F16
                | Self::F32
                | Self::F64
                | Self::SNormF16
                | Self::UNormF16
                | Self::SNormF32
                | Self::UNormF32
                | Self::SNormF64
                | Self::UNormF64
        )
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum DxilResourceClass {
    Srv = 0,
    Uav = 1,
    Cbv = 2,
    Sampler = 3,
}

impl DxilResourceClass {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Srv),
            1 => Some(Self::Uav),
            2 => Some(Self::Cbv),
            3 => Some(Self::Sampler),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DxilResourceShape {
    Invalid = 0,
    Texture1D = 1,
    Texture2D = 2,
    Texture2DMS = 3,
    Texture3D = 4,
    TextureCube = 5,
    Texture1DArray = 6,
    Texture2DArray = 7,
    Texture2DMSArray = 8,
    TextureCubeArray = 9,
    TypedBuffer = 10,
    RawBuffer = 11,
    StructuredBuffer = 12,
    CBuffer = 13,
    Sampler = 14,
    TBuffer = 15,
    RTAccelerationStructure = 16,
    FeedbackTexture2D = 17,
    FeedbackTexture2DArray = 18,
}

impl DxilResourceShape {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Texture1D,
            2 => Self::Texture2D,
            3 => Self::Texture2DMS,
            4 => Self::Texture3D,
            5 => Self::TextureCube,
            6 => Self::Texture1DArray,
            7 => Self::Texture2DArray,
            8 => Self::Texture2DMSArray,
            9 => Self::TextureCubeArray,
            10 => Self::TypedBuffer,
            11 => Self::RawBuffer,
            12 => Self::StructuredBuffer,
            13 => Self::CBuffer,
            14 => Self::Sampler,
            15 => Self::TBuffer,
            16 => Self::RTAccelerationStructure,
            17 => Self::FeedbackTexture2D,
            18 => Self::FeedbackTexture2DArray,
            _ => Self::Invalid,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DxilSemanticKind {
    Arbitrary = 0,
    VertexId = 1,
    InstanceId = 2,
    Position = 3,
    RenderTargetArrayIndex = 4,
    ViewportArrayIndex = 5,
    ClipDistance = 6,
    CullDistance = 7,
    OutputControlPointId = 8,
    DomainLocation = 9,
    PrimitiveId = 10,
    GsInstanceId = 11,
    SampleIndex = 12,
    IsFrontFace = 13,
    Coverage = 14,
    InnerCoverage = 15,
    Target = 16,
    Depth = 17,
    DepthLessEqual = 18,
    DepthGreaterEqual = 19,
    StencilRef = 20,
    DispatchThreadId = 21,
    GroupId = 22,
    GroupIndex = 23,
    GroupThreadId = 24,
    Other = 255,
}

impl DxilSemanticKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Arbitrary,
            1 => Self::VertexId,
            2 => Self::InstanceId,
            3 => Self::Position,
            4 => Self::RenderTargetArrayIndex,
            5 => Self::ViewportArrayIndex,
            6 => Self::ClipDistance,
            7 => Self::CullDistance,
            8 => Self::OutputControlPointId,
            9 => Self::DomainLocation,
            10 => Self::PrimitiveId,
            11 => Self::GsInstanceId,
            12 => Self::SampleIndex,
            13 => Self::IsFrontFace,
            14 => Self::Coverage,
            15 => Self::InnerCoverage,
            16 => Self::Target,
            17 => Self::Depth,
            18 => Self::DepthLessEqual,
            19 => Self::DepthGreaterEqual,
            20 => Self::StencilRef,
            21 => Self::DispatchThreadId,
            22 => Self::GroupId,
            23 => Self::GroupIndex,
            24 => Self::GroupThreadId,
            _ => Self::Other,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DxilInterpMode {
    Undefined = 0,
    Constant = 1,
    Linear = 2,
    LinearCentroid = 3,
    LinearNoperspective = 4,
    LinearNoperspectiveCentroid = 5,
    LinearSample = 6,
    LinearNoperspectiveSample = 7,
}

impl DxilInterpMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Constant,
            2 => Self::Linear,
            3 => Self::LinearCentroid,
            4 => Self::LinearNoperspective,
            5 => Self::LinearNoperspectiveCentroid,
            6 => Self::LinearSample,
            7 => Self::LinearNoperspectiveSample,
            _ => Self::Undefined,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxilSigElement {
    pub sig_id: u32,
    pub semantic_name: String,
    pub semantic_index: u32,
    pub comp_type: DxilCompType,
    pub semantic_kind: DxilSemanticKind,
    pub interp_mode: DxilInterpMode,
    pub rows: u32,
    pub cols: u32,
    pub start_row: i32,
    pub start_col: i32,
}

impl DxilSigElement {
    pub fn canonical_name(&self) -> String {
        format!(
            "{}{}",
            self.semantic_name.to_ascii_lowercase(),
            self.semantic_index
        )
    }

    pub fn msl_user_tag(&self) -> String {
        let mut out = String::from("s_");
        for ch in self.semantic_name.chars() {
            if ch.is_ascii_alphanumeric() {
                out.push(ch.to_ascii_lowercase());
            } else {
                out.push('_');
            }
        }
        out.push('_');
        out.push_str(&self.semantic_index.to_string());
        out
    }
}

#[derive(Clone, Debug)]
pub struct DxilResource {
    pub class: DxilResourceClass,
    pub record_id: u32,
    pub name: String,
    pub space: u32,
    pub lower_bound: u32,
    pub range_size: u32,
    pub shape: DxilResourceShape,
    pub comp_type: DxilCompType,
    pub struct_stride: u32,
    pub cb_size_bytes: u32,
    pub sample_count: u32,
    pub globally_coherent: bool,
    pub has_counter: bool,
    pub is_comparison_sampler: bool,
}

#[derive(Clone, Debug)]
pub struct DxilContainer {
    bitcode: Vec<u8>,
    pub header_stage: Option<ShaderStage>,
    pub shader_model: (u32, u32),
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, DxilError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| DxilError::InvalidContainer(format!("truncated u32 at {off}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn stage_from_program_kind(kind: u32) -> Option<ShaderStage> {
    match kind {
        0 => Some(ShaderStage::Pixel),
        1 => Some(ShaderStage::Vertex),
        2 => Some(ShaderStage::Geometry),
        3 => Some(ShaderStage::Hull),
        4 => Some(ShaderStage::Domain),
        5 => Some(ShaderStage::Compute),
        6..=12 => Some(ShaderStage::Library),
        13 => Some(ShaderStage::Mesh),
        14 => Some(ShaderStage::Amplification),
        _ => None,
    }
}

fn stage_from_model_str(s: &str) -> Option<ShaderStage> {
    match s {
        "ps" => Some(ShaderStage::Pixel),
        "vs" => Some(ShaderStage::Vertex),
        "gs" => Some(ShaderStage::Geometry),
        "hs" => Some(ShaderStage::Hull),
        "ds" => Some(ShaderStage::Domain),
        "cs" => Some(ShaderStage::Compute),
        "lib" => Some(ShaderStage::Library),
        "ms" => Some(ShaderStage::Mesh),
        "as" => Some(ShaderStage::Amplification),
        _ => None,
    }
}

const DXIL_NUM_THREADS_TAG: u64 = 4;
const DXIL_WAVE_SIZE_TAG: u64 = 23;
const APPLE_SILICON_SIMD_WIDTH: u64 = 32;

fn validate_wave_size_range(min_ws: u64, max_ws: u64) -> Result<(), DxilError> {
    if (min_ws != 0 && APPLE_SILICON_SIMD_WIDTH < min_ws)
        || (max_ws != 0 && APPLE_SILICON_SIMD_WIDTH > max_ws)
    {
        return Err(DxilError::UnsupportedOp(format!(
            "requested wave size {min_ws}..={max_ws} is unsupported on {APPLE_SILICON_SIMD_WIDTH}-wide SIMD hardware"
        )));
    }
    Ok(())
}

impl DxilContainer {
    pub fn parse(bytes: &[u8]) -> Result<Self, DxilError> {
        if bytes.len() >= 4
            && (&bytes[0..4] == b"BC\xc0\xde" || bytes[0..4] == 0x0B17_C0DEu32.to_le_bytes())
        {
            return Ok(Self {
                bitcode: bytes.to_vec(),
                header_stage: None,
                shader_model: (6, 0),
            });
        }

        if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
            return Err(DxilError::InvalidContainer(
                "expected DXBC container or raw LLVM 3.7 bitcode".into(),
            ));
        }

        let total_size = read_u32(bytes, 24)? as usize;
        if total_size > bytes.len() {
            return Err(DxilError::InvalidContainer(format!(
                "DXBC declared size {total_size} exceeds buffer {}",
                bytes.len()
            )));
        }
        let chunk_count = read_u32(bytes, 28)? as usize;
        let offsets_end = 32usize
            .checked_add(chunk_count.checked_mul(4).ok_or_else(|| {
                DxilError::InvalidContainer("chunk count overflow".into())
            })?)
            .ok_or_else(|| DxilError::InvalidContainer("chunk table overflow".into()))?;
        if offsets_end > bytes.len() {
            return Err(DxilError::InvalidContainer("chunk offset table truncated".into()));
        }

        let mut dxil_payload: Option<&[u8]> = None;
        let mut ildb_payload: Option<&[u8]> = None;

        for i in 0..chunk_count {
            let chunk_off = read_u32(bytes, 32 + i * 4)? as usize;
            if chunk_off + 8 > bytes.len() {
                return Err(DxilError::InvalidContainer(format!(
                    "chunk {i} header out of bounds"
                )));
            }
            let fourcc = &bytes[chunk_off..chunk_off + 4];
            let chunk_size = read_u32(bytes, chunk_off + 4)? as usize;
            let start = chunk_off + 8;
            let end = start
                .checked_add(chunk_size)
                .ok_or_else(|| DxilError::InvalidContainer("chunk size overflow".into()))?;
            if end > bytes.len() {
                return Err(DxilError::InvalidContainer(format!(
                    "chunk {i} payload out of bounds"
                )));
            }
            match fourcc {
                b"DXIL" => dxil_payload = Some(&bytes[start..end]),
                b"ILDB" => ildb_payload = Some(&bytes[start..end]),
                b"PSV0" => {
                    let psv = &bytes[start..end];
                    if psv.len() >= 28 {
                        let info_sz = read_u32(psv, 0)?;
                        if info_sz >= 24 {
                            let min_ws = read_u32(psv, 20)? as u64;
                            let max_ws = read_u32(psv, 24)? as u64;
                            validate_wave_size_range(min_ws, max_ws)?;
                        }
                    }
                }
                _ => {}
            }
        }

        let payload = dxil_payload.or(ildb_payload).ok_or_else(|| {
            DxilError::InvalidContainer("DXBC container missing DXIL/ILDB chunk".into())
        })?;
        if payload.len() < 24 {
            return Err(DxilError::InvalidContainer(
                "DXIL program header shorter than 24 bytes".into(),
            ));
        }

        let prog_ver = read_u32(payload, 0)?;
        let kind = (prog_ver >> 16) & 0xFFFF;
        let major = (prog_ver >> 4) & 0xF;
        let minor = prog_ver & 0xF;
        if &payload[8..12] != b"DXIL" {
            return Err(DxilError::InvalidContainer(
                "DXIL program header missing inner 'DXIL' magic".into(),
            ));
        }
        let bitcode_off = read_u32(payload, 16)? as usize;
        let bitcode_size = read_u32(payload, 20)? as usize;
        let bc_start = 8usize
            .checked_add(bitcode_off)
            .ok_or_else(|| DxilError::InvalidContainer("bitcode_offset overflow".into()))?;
        let bc_end = bc_start
            .checked_add(bitcode_size)
            .ok_or_else(|| DxilError::InvalidContainer("bitcode_size overflow".into()))?;
        if bc_end > payload.len() {
            return Err(DxilError::InvalidContainer(format!(
                "DXIL bitcode range [{bc_start}..{bc_end}) exceeds chunk len {}",
                payload.len()
            )));
        }

        Ok(Self {
            bitcode: payload[bc_start..bc_end].to_vec(),
            header_stage: stage_from_program_kind(kind),
            shader_model: (major, minor),
        })
    }

    pub fn bitcode(&self) -> &[u8] {
        &self.bitcode
    }
}

pub struct DxilProgram<'a> {
    pub module: &'a LlvmModule,
    pub stage: ShaderStage,
    pub shader_model: (u32, u32),
    pub entry_name: String,
    pub entry_body_idx: usize,
    pub threads_per_threadgroup: [u32; 3],
    pub inputs: Vec<DxilSigElement>,
    pub outputs: Vec<DxilSigElement>,
    pub srvs: Vec<DxilResource>,
    pub uavs: Vec<DxilResource>,
    pub cbvs: Vec<DxilResource>,
    pub samplers: Vec<DxilResource>,
}

impl<'a> DxilProgram<'a> {
    pub fn entry_body(&self) -> &'a FunctionBody {
        &self.module.bodies[self.entry_body_idx]
    }

    pub fn from_module(
        container: &DxilContainer,
        module: &'a LlvmModule,
    ) -> Result<Self, DxilError> {
        let mut stage = container.header_stage;
        let mut shader_model = container.shader_model;

        if let Some(sm_ids) = module.named_metadata.get("dx.shaderModel") {
            if let Some(&md_id) = sm_ids.first() {
                if let Some(MdNode::Tuple(elems)) = module.metadata.get(md_id) {
                    if let Some(Some(s_id)) = elems.first() {
                        if let Some(MdNode::String(s)) = module.metadata.get(*s_id) {
                            if let Some(st) = stage_from_model_str(s) {
                                stage = Some(st);
                            }
                        }
                    }
                    if let Some(maj) = elems.get(1).and_then(|o| *o).and_then(|id| md_const_u64(module, id)) {
                        shader_model.0 = maj as u32;
                    }
                    if let Some(min) = elems.get(2).and_then(|o| *o).and_then(|id| md_const_u64(module, id)) {
                        shader_model.1 = min as u32;
                    }
                }
            }
        }

        let stage = stage.ok_or_else(|| {
            DxilError::InvalidContainer("unable to determine DXIL shader stage".into())
        })?;
        if !matches!(stage, ShaderStage::Compute | ShaderStage::Vertex | ShaderStage::Pixel) {
            return Err(DxilError::UnsupportedStage(stage));
        }

        let mut entry_name = String::from("main");
        let mut entry_fn_vid: Option<usize> = None;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut threads_per_threadgroup = [1u32, 1, 1];
        let mut res_tuple_id: Option<usize> = None;

        if let Some(ep_ids) = module.named_metadata.get("dx.entryPoints") {
            if let Some(&ep_md_id) = ep_ids.first() {
                if let Some(MdNode::Tuple(elems)) = module.metadata.get(ep_md_id) {
                    if let Some(Some(fn_md)) = elems.first() {
                        if let Some(MdNode::Value(_, vid)) = module.metadata.get(*fn_md) {
                            entry_fn_vid = Some(*vid);
                        }
                    }
                    if let Some(Some(name_md)) = elems.get(1) {
                        if let Some(MdNode::String(s)) = module.metadata.get(*name_md) {
                            if !s.is_empty() {
                                entry_name = s.clone();
                            }
                        }
                    }
                    if let Some(Some(sig_md)) = elems.get(2) {
                        if let Some(MdNode::Tuple(sig_lists)) = module.metadata.get(*sig_md) {
                            if let Some(Some(in_md)) = sig_lists.first() {
                                inputs = parse_sig_list(module, *in_md);
                            }
                            if let Some(Some(out_md)) = sig_lists.get(1) {
                                outputs = parse_sig_list(module, *out_md);
                            }
                        }
                    }
                    if let Some(Some(rmd)) = elems.get(3) {
                        res_tuple_id = Some(*rmd);
                    }
                    if let Some(Some(props_md)) = elems.get(4) {
                        if let Some(MdNode::Tuple(kv)) = module.metadata.get(*props_md) {
                            let mut i = 0usize;
                            while i + 1 < kv.len() {
                                let tag = kv[i].and_then(|id| md_const_u64(module, id));
                                if tag == Some(DXIL_NUM_THREADS_TAG) {
                                    if let Some(nt_id) = kv[i + 1] {
                                        if let Some(MdNode::Tuple(nt)) = module.metadata.get(nt_id)
                                        {
                                            let parse_dim = |idx: usize| -> Result<u32, DxilError> {
                                                let v = nt
                                                    .get(idx)
                                                    .and_then(|o| *o)
                                                    .and_then(|id| md_const_u64(module, id))
                                                    .unwrap_or(1);
                                                if v == 0 || v > u32::MAX as u64 {
                                                    return Err(DxilError::IrDecodeError(format!(
                                                        "invalid numthreads dimension {v}"
                                                    )));
                                                }
                                                Ok(v as u32)
                                            };
                                            threads_per_threadgroup =
                                                [parse_dim(0)?, parse_dim(1)?, parse_dim(2)?];
                                        }
                                    }
                                } else if tag == Some(DXIL_WAVE_SIZE_TAG) {
                                    if let Some(ws_id) = kv[i + 1] {
                                        let (min_ws, max_ws) = match module.metadata.get(ws_id) {
                                            Some(MdNode::Tuple(ws)) => {
                                                let min_v = ws
                                                    .first()
                                                    .and_then(|o| *o)
                                                    .and_then(|id| md_const_u64(module, id))
                                                    .unwrap_or(0);
                                                let max_v = ws
                                                    .get(1)
                                                    .and_then(|o| *o)
                                                    .and_then(|id| md_const_u64(module, id))
                                                    .unwrap_or(min_v);
                                                (min_v, max_v)
                                            }
                                            _ => {
                                                let v = md_const_u64(module, ws_id).unwrap_or(0);
                                                (v, v)
                                            }
                                        };
                                        validate_wave_size_range(min_ws, max_ws)?;
                                    }
                                }
                                i += 2;
                            }
                        }
                    }
                }
            }
        }

        if res_tuple_id.is_none() {
            res_tuple_id = module
                .named_metadata
                .get("dx.resources")
                .and_then(|v| v.first().copied());
        }

        let mut srvs = Vec::new();
        let mut uavs = Vec::new();
        let mut cbvs = Vec::new();
        let mut samplers = Vec::new();

        if let Some(rmd) = res_tuple_id {
            if let Some(MdNode::Tuple(lists)) = module.metadata.get(rmd) {
                if let Some(Some(id)) = lists.first() {
                    srvs = parse_resource_list(module, *id, DxilResourceClass::Srv);
                }
                if let Some(Some(id)) = lists.get(1) {
                    uavs = parse_resource_list(module, *id, DxilResourceClass::Uav);
                }
                if let Some(Some(id)) = lists.get(2) {
                    cbvs = parse_resource_list(module, *id, DxilResourceClass::Cbv);
                }
                if let Some(Some(id)) = lists.get(3) {
                    samplers = parse_resource_list(module, *id, DxilResourceClass::Sampler);
                }
            }
        }

        let entry_body_idx = entry_fn_vid
            .and_then(|vid| {
                module
                    .bodies
                    .iter()
                    .position(|b| module.functions[b.decl_idx].value_id == vid)
            })
            .or_else(|| {
                module
                    .bodies
                    .iter()
                    .position(|b| module.functions[b.decl_idx].name == entry_name)
            })
            .or_else(|| (!module.bodies.is_empty()).then_some(0))
            .ok_or_else(|| {
                DxilError::IrDecodeError("DXIL module contains no defined entry function".into())
            })?;

        Ok(Self {
            module,
            stage,
            shader_model,
            entry_name,
            entry_body_idx,
            threads_per_threadgroup,
            inputs,
            outputs,
            srvs,
            uavs,
            cbvs,
            samplers,
        })
    }

    pub fn find_resource(&self, class: DxilResourceClass, record_id: u32) -> Option<&DxilResource> {
        let slice = match class {
            DxilResourceClass::Srv => &self.srvs,
            DxilResourceClass::Uav => &self.uavs,
            DxilResourceClass::Cbv => &self.cbvs,
            DxilResourceClass::Sampler => &self.samplers,
        };
        slice.iter().find(|r| r.record_id == record_id)
    }

    pub fn find_resource_by_binding(
        &self,
        class: DxilResourceClass,
        space: u32,
        reg: u32,
    ) -> Option<&DxilResource> {
        let slice = match class {
            DxilResourceClass::Srv => &self.srvs,
            DxilResourceClass::Uav => &self.uavs,
            DxilResourceClass::Cbv => &self.cbvs,
            DxilResourceClass::Sampler => &self.samplers,
        };
        slice.iter().find(|r| {
            r.space == space
                && reg >= r.lower_bound
                && (r.range_size == u32::MAX || reg < r.lower_bound.saturating_add(r.range_size))
        })
    }
}

fn md_const_u64(module: &LlvmModule, md_id: usize) -> Option<u64> {
    match module.metadata.get(md_id)? {
        MdNode::Value(_, vid) => match module.global_consts.get(vid)? {
            ConstVal::Int(_, v) => Some(*v),
            ConstVal::Null(_) => Some(0),
            _ => None,
        },
        _ => None,
    }
}

fn md_const_i32(module: &LlvmModule, md_id: usize) -> Option<i32> {
    md_const_u64(module, md_id).map(|v| v as i32)
}

fn md_str(module: &LlvmModule, md_id: usize) -> Option<&str> {
    match module.metadata.get(md_id)? {
        MdNode::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn parse_sig_list(module: &LlvmModule, list_md_id: usize) -> Vec<DxilSigElement> {
    let Some(MdNode::Tuple(items)) = module.metadata.get(list_md_id) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item_id in items.iter().flatten() {
        let Some(MdNode::Tuple(f)) = module.metadata.get(*item_id) else {
            continue;
        };
        let sig_id = f.first().and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32;
        let semantic_name = f
            .get(1)
            .and_then(|o| *o)
            .and_then(|id| md_str(module, id))
            .unwrap_or("")
            .to_string();
        let comp_type = DxilCompType::from_u32(
            f.get(2).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(9) as u32,
        );
        let semantic_kind = DxilSemanticKind::from_u32(
            f.get(3).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32,
        );
        let semantic_index = f
            .get(4)
            .and_then(|o| *o)
            .and_then(|id| match module.metadata.get(id) {
                Some(MdNode::Tuple(idxs)) => idxs
                    .first()
                    .and_then(|o| *o)
                    .and_then(|i2| md_const_u64(module, i2)),
                _ => md_const_u64(module, id),
            })
            .unwrap_or(0) as u32;
        let interp_mode = DxilInterpMode::from_u32(
            f.get(5).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(2) as u32,
        );
        let rows = f.get(6).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(1) as u32;
        let cols = f.get(7).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(4) as u32;
        let start_row = f.get(8).and_then(|o| *o).and_then(|id| md_const_i32(module, id)).unwrap_or(-1);
        let start_col = f.get(9).and_then(|o| *o).and_then(|id| md_const_i32(module, id)).unwrap_or(-1);

        out.push(DxilSigElement {
            sig_id,
            semantic_name,
            semantic_index,
            comp_type,
            semantic_kind,
            interp_mode,
            rows,
            cols,
            start_row,
            start_col,
        });
    }
    out
}

fn parse_resource_tags(module: &LlvmModule, tags_md_id: usize) -> (DxilCompType, u32) {
    let mut comp_type = DxilCompType::F32;
    let mut struct_stride = 0u32;
    if let Some(MdNode::Tuple(kv)) = module.metadata.get(tags_md_id) {
        let mut i = 0usize;
        while i + 1 < kv.len() {
            let tag = kv[i].and_then(|id| md_const_u64(module, id));
            let val = kv[i + 1].and_then(|id| md_const_u64(module, id));
            if let (Some(t), Some(v)) = (tag, val) {
                match t {
                    0 => comp_type = DxilCompType::from_u32(v as u32),
                    1 => struct_stride = v as u32,
                    _ => {}
                }
            }
            i += 2;
        }
    }
    (comp_type, struct_stride)
}

fn parse_resource_list(
    module: &LlvmModule,
    list_md_id: usize,
    class: DxilResourceClass,
) -> Vec<DxilResource> {
    let Some(MdNode::Tuple(items)) = module.metadata.get(list_md_id) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item_id in items.iter().flatten() {
        let Some(MdNode::Tuple(f)) = module.metadata.get(*item_id) else {
            continue;
        };
        let record_id = f.first().and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32;
        let name = f
            .get(2)
            .and_then(|o| *o)
            .and_then(|id| md_str(module, id))
            .unwrap_or("")
            .to_string();
        let space = f.get(3).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32;
        let lower_bound = f.get(4).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32;
        let range_size = f.get(5).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(1) as u32;

        match class {
            DxilResourceClass::Srv => {
                let shape = DxilResourceShape::from_u32(
                    f.get(6).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32,
                );
                let sample_count = f.get(7).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32;
                let (comp_type, struct_stride) = f
                    .get(8)
                    .and_then(|o| *o)
                    .map(|id| parse_resource_tags(module, id))
                    .unwrap_or((DxilCompType::F32, 0));
                out.push(DxilResource {
                    class,
                    record_id,
                    name,
                    space,
                    lower_bound,
                    range_size,
                    shape,
                    comp_type,
                    struct_stride,
                    cb_size_bytes: 0,
                    sample_count,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: false,
                });
            }
            DxilResourceClass::Uav => {
                let shape = DxilResourceShape::from_u32(
                    f.get(6).and_then(|o| *o).and_then(|id| md_const_u64(module, id)).unwrap_or(0) as u32,
                );
                let globally_coherent = f
                    .get(7)
                    .and_then(|o| *o)
                    .and_then(|id| md_const_u64(module, id))
                    .unwrap_or(0)
                    != 0;
                let has_counter = f
                    .get(8)
                    .and_then(|o| *o)
                    .and_then(|id| md_const_u64(module, id))
                    .unwrap_or(0)
                    != 0;
                let (comp_type, struct_stride) = f
                    .get(10)
                    .and_then(|o| *o)
                    .map(|id| parse_resource_tags(module, id))
                    .unwrap_or((DxilCompType::U32, 0));
                out.push(DxilResource {
                    class,
                    record_id,
                    name,
                    space,
                    lower_bound,
                    range_size,
                    shape,
                    comp_type,
                    struct_stride,
                    cb_size_bytes: 0,
                    sample_count: 0,
                    globally_coherent,
                    has_counter,
                    is_comparison_sampler: false,
                });
            }
            DxilResourceClass::Cbv => {
                let cb_size_bytes = f
                    .get(6)
                    .and_then(|o| *o)
                    .and_then(|id| md_const_u64(module, id))
                    .unwrap_or(0) as u32;
                out.push(DxilResource {
                    class,
                    record_id,
                    name,
                    space,
                    lower_bound,
                    range_size,
                    shape: DxilResourceShape::CBuffer,
                    comp_type: DxilCompType::U32,
                    struct_stride: 0,
                    cb_size_bytes,
                    sample_count: 0,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: false,
                });
            }
            DxilResourceClass::Sampler => {
                let sampler_kind = f
                    .get(6)
                    .and_then(|o| *o)
                    .and_then(|id| md_const_u64(module, id))
                    .unwrap_or(0);
                out.push(DxilResource {
                    class,
                    record_id,
                    name,
                    space,
                    lower_bound,
                    range_size,
                    shape: DxilResourceShape::Sampler,
                    comp_type: DxilCompType::Invalid,
                    struct_stride: 0,
                    cb_size_bytes: 0,
                    sample_count: 0,
                    globally_coherent: false,
                    has_counter: false,
                    is_comparison_sampler: sampler_kind == 1,
                });
            }
        }
    }
    out
}
