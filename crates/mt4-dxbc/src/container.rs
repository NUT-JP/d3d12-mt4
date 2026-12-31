//! Clean-room DXBC FourCC container and input/output signature parser.

use crate::DxbcError;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ShaderStage {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
    Library,
    Mesh,
    Amplification,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SigComponentType {
    Unknown = 0,
    Uint32 = 1,
    Sint32 = 2,
    Float32 = 3,
}

impl SigComponentType {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Uint32,
            2 => Self::Sint32,
            3 => Self::Float32,
            _ => Self::Unknown,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SystemValue {
    None,
    Position,
    ClipDistance,
    CullDistance,
    RenderTargetArrayIndex,
    ViewportArrayIndex,
    VertexId,
    PrimitiveId,
    InstanceId,
    IsFrontFace,
    SampleIndex,
    Target,
    Depth,
    Coverage,
    DepthGreaterEqual,
    DepthLessEqual,
    StencilRef,
    Other(u32),
}

impl SystemValue {
    fn from_u32_and_name(v: u32, semantic_name: &str) -> Self {
        match v {
            1 => Self::Position,
            2 => Self::ClipDistance,
            3 => Self::CullDistance,
            4 => Self::RenderTargetArrayIndex,
            5 => Self::ViewportArrayIndex,
            6 => Self::VertexId,
            7 => Self::PrimitiveId,
            8 => Self::InstanceId,
            9 => Self::IsFrontFace,
            10 => Self::SampleIndex,
            64 => Self::Target,
            65 => Self::Depth,
            66 => Self::Coverage,
            67 => Self::DepthGreaterEqual,
            68 => Self::DepthLessEqual,
            69 => Self::StencilRef,
            0 => Self::from_semantic_name(semantic_name),
            other => Self::Other(other),
        }
    }

    fn from_semantic_name(name: &str) -> Self {
        if name.eq_ignore_ascii_case("SV_Target") {
            Self::Target
        } else if name.eq_ignore_ascii_case("SV_Position") {
            Self::Position
        } else if name.eq_ignore_ascii_case("SV_Depth") {
            Self::Depth
        } else if name.eq_ignore_ascii_case("SV_DepthGreaterEqual") {
            Self::DepthGreaterEqual
        } else if name.eq_ignore_ascii_case("SV_DepthLessEqual") {
            Self::DepthLessEqual
        } else if name.eq_ignore_ascii_case("SV_Coverage") {
            Self::Coverage
        } else if name.eq_ignore_ascii_case("SV_IsFrontFace") {
            Self::IsFrontFace
        } else if name.eq_ignore_ascii_case("SV_VertexID") {
            Self::VertexId
        } else if name.eq_ignore_ascii_case("SV_InstanceID") {
            Self::InstanceId
        } else if name.eq_ignore_ascii_case("SV_PrimitiveID") {
            Self::PrimitiveId
        } else if name.eq_ignore_ascii_case("SV_SampleIndex") {
            Self::SampleIndex
        } else if name.eq_ignore_ascii_case("SV_RenderTargetArrayIndex") {
            Self::RenderTargetArrayIndex
        } else if name.eq_ignore_ascii_case("SV_ViewportArrayIndex") {
            Self::ViewportArrayIndex
        } else if name.eq_ignore_ascii_case("SV_ClipDistance") {
            Self::ClipDistance
        } else if name.eq_ignore_ascii_case("SV_CullDistance") {
            Self::CullDistance
        } else if name.eq_ignore_ascii_case("SV_StencilRef") {
            Self::StencilRef
        } else {
            Self::None
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SigElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value: SystemValue,
    pub component_type: SigComponentType,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
    pub stream: u32,
}

impl SigElement {
    /// Canonical lowercase semantic+index identifier matching `mt4-core` input layout lookup.
    pub fn canonical_name(&self) -> String {
        format!(
            "{}{}",
            self.semantic_name.to_ascii_lowercase(),
            self.semantic_index
        )
    }

    /// Valid C/MSL identifier suffix for `[[user(...)]]` inter-stage matching.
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
pub struct DxbcContainer {
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    shader_words: Vec<u32>,
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, DxbcError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| DxbcError::InvalidContainer(format!("truncated u32 at offset {off}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_cstr(bytes: &[u8], off: usize) -> Result<String, DxbcError> {
    if off >= bytes.len() {
        return Err(DxbcError::InvalidContainer(format!(
            "string offset {off} out of chunk bounds {}",
            bytes.len()
        )));
    }
    let slice = &bytes[off..];
    let end = slice
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| DxbcError::InvalidContainer("unterminated signature semantic string".into()))?;
    core::str::from_utf8(&slice[..end])
        .map(|s| s.to_string())
        .map_err(|_| DxbcError::InvalidContainer("non-UTF8 semantic string".into()))
}

fn parse_signature_chunk(chunk: &[u8], has_stream: bool, has_min_precision: bool) -> Result<Vec<SigElement>, DxbcError> {
    if chunk.len() < 8 {
        return Err(DxbcError::InvalidContainer("signature chunk < 8 bytes".into()));
    }
    let elem_count = read_u32(chunk, 0)? as usize;
    let elem_size = match (has_stream, has_min_precision) {
        (true, true) => 32usize,
        (true, false) => 28usize,
        (false, _) => 24usize,
    };
    let table_bytes = elem_count
        .checked_mul(elem_size)
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| DxbcError::InvalidContainer("signature element table overflow".into()))?;
    if table_bytes > chunk.len() {
        return Err(DxbcError::InvalidContainer(format!(
            "signature chunk truncated: need {table_bytes} bytes, have {}",
            chunk.len()
        )));
    }

    let mut out = Vec::with_capacity(elem_count);
    for i in 0..elem_count {
        let mut cur = 8 + i * elem_size;
        let stream = if has_stream {
            let v = read_u32(chunk, cur)?;
            cur += 4;
            v
        } else {
            0
        };
        let name_off = read_u32(chunk, cur)? as usize;
        let semantic_index = read_u32(chunk, cur + 4)?;
        let sys_val = read_u32(chunk, cur + 8)?;
        let comp_ty = read_u32(chunk, cur + 12)?;
        let register = read_u32(chunk, cur + 16)?;
        let mask_word = read_u32(chunk, cur + 20)?;
        let mask = (mask_word & 0xFF) as u8;
        let rw_mask = ((mask_word >> 8) & 0xFF) as u8;
        let semantic_name = read_cstr(chunk, name_off)?;
        let system_value = SystemValue::from_u32_and_name(sys_val, &semantic_name);
        out.push(SigElement {
            semantic_name,
            semantic_index,
            system_value,
            component_type: SigComponentType::from_u32(comp_ty),
            register,
            mask,
            rw_mask,
            stream,
        });
    }
    Ok(out)
}

impl DxbcContainer {
    pub fn parse(bytes: &[u8]) -> Result<Self, DxbcError> {
        if bytes.len() < 32 {
            return Err(DxbcError::InvalidContainer("blob shorter than 32-byte DXBC header".into()));
        }
        if &bytes[0..4] != b"DXBC" {
            return Err(DxbcError::InvalidContainer("missing DXBC magic".into()));
        }
        let total_size = read_u32(bytes, 24)? as usize;
        if total_size > bytes.len() {
            return Err(DxbcError::InvalidContainer(format!(
                "DXBC declared size {total_size} exceeds buffer len {}",
                bytes.len()
            )));
        }
        let chunk_count = read_u32(bytes, 28)? as usize;
        let offsets_end = 32usize
            .checked_add(chunk_count.checked_mul(4).ok_or_else(|| {
                DxbcError::InvalidContainer("chunk count overflow".into())
            })?)
            .ok_or_else(|| DxbcError::InvalidContainer("chunk offset table overflow".into()))?;
        if offsets_end > bytes.len() {
            return Err(DxbcError::InvalidContainer("chunk offset table truncated".into()));
        }

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut shader_bytes: Option<&[u8]> = None;
        let mut saw_dxil = false;
        let mut saw_non_shader_meta = false;

        for i in 0..chunk_count {
            let chunk_off = read_u32(bytes, 32 + i * 4)? as usize;
            if chunk_off + 8 > bytes.len() {
                return Err(DxbcError::InvalidContainer(format!(
                    "chunk {i} header out of bounds at {chunk_off}"
                )));
            }
            let fourcc = &bytes[chunk_off..chunk_off + 4];
            let chunk_size = read_u32(bytes, chunk_off + 4)? as usize;
            let payload_start = chunk_off + 8;
            let payload_end = payload_start
                .checked_add(chunk_size)
                .ok_or_else(|| DxbcError::InvalidContainer("chunk size overflow".into()))?;
            if payload_end > bytes.len() {
                return Err(DxbcError::InvalidContainer(format!(
                    "chunk {i} payload [{payload_start}..{payload_end}) exceeds blob len {}",
                    bytes.len()
                )));
            }
            let payload = &bytes[payload_start..payload_end];
            match fourcc {
                b"ISGN" => inputs = parse_signature_chunk(payload, false, false)?,
                b"ISG1" => inputs = parse_signature_chunk(payload, true, true)?,
                b"OSGN" => outputs = parse_signature_chunk(payload, false, false)?,
                b"OSG5" => outputs = parse_signature_chunk(payload, true, false)?,
                b"OSG1" => outputs = parse_signature_chunk(payload, true, true)?,
                b"SHEX" | b"SHDR" => shader_bytes = Some(payload),
                b"DXIL" | b"ILDB" => saw_dxil = true,
                b"RTS0" | b"RDEF" | b"STAT" | b"SFI0" | b"PRIV" => saw_non_shader_meta = true,
                _ => {}
            }
        }

        let Some(sb) = shader_bytes else {
            if saw_dxil {
                return Err(DxbcError::DxilNotSupported);
            }
            if saw_non_shader_meta {
                return Err(DxbcError::InvalidContainer(
                    "DXBC container has no shader bytecode chunk (root-signature or reflection-only blob)".into(),
                ));
            }
            return Err(DxbcError::InvalidContainer(
                "DXBC container missing SHDR/SHEX bytecode chunk".into(),
            ));
        };
        if sb.len() < 8 || !sb.len().is_multiple_of(4) {
            return Err(DxbcError::InvalidContainer(format!(
                "invalid SHDR/SHEX byte length {}",
                sb.len()
            )));
        }
        let mut shader_words = Vec::with_capacity(sb.len() / 4);
        for chunk in sb.chunks_exact(4) {
            shader_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        Ok(Self {
            inputs,
            outputs,
            shader_words,
        })
    }

    pub fn shader_words(&self) -> &[u32] {
        &self.shader_words
    }
}
