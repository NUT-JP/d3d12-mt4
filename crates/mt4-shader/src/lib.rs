//! Shader translation interface (`DirectMslTranslator`, pure-Rust `DxbcMslTranslator` & `DxilMslTranslator`, and optional `MetalIrConverterTranslator`).

pub mod dxbc;
pub mod dxil;
pub mod irconverter;
pub mod sha256;

use core::fmt;

pub use dxbc::DxbcMslTranslator;
pub use dxil::DxilMslTranslator;
pub use irconverter::{
    is_dxil_container, CompositeTranslator, MetalIrConverterTranslator, ShaderBackendPref,
    IR_STAGE_IN_ATTRIBUTE_START_INDEX,
};
pub use mt4_dxbc::{
    PixelShaderOptions, RtvFormatClass, StageOutputVar, StreamOutputEntry, StreamOutputPlan,
    StreamOutputVertexElem,
};
pub use sha256::{sha256 as hash_sha256, Sha256};

/// Magic prefix for tagged MSL test/bring-up shader containers:
/// `"MT4M"` + `u32_le entry_len` + `entry_utf8` + `msl_utf8`.
pub const MAGIC_MT4M: &[u8; 4] = b"MT4M";

/// Magic prefix for tagged precompiled AIR metallib containers:
/// `"MT4A"` + `u32_le entry_len` + `entry_utf8` + `metallib_bytes`.
pub const MAGIC_MT4A: &[u8; 4] = b"MT4A";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RootDescriptorType {
    Srv = 0,
    Uav = 1,
    Cbv = 2,
    Sampler = 3,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RootDescriptorRange {
    pub range_type: RootDescriptorType,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
    pub flags: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RootParameter {
    DescriptorTable {
        ranges: Vec<RootDescriptorRange>,
        visibility: u32,
    },
    Constants32Bit {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
        visibility: u32,
    },
    Descriptor {
        kind: RootDescriptorType,
        shader_register: u32,
        register_space: u32,
        flags: u32,
        visibility: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct StaticSamplerDesc {
    pub filter: u32,
    pub addr_u: u32,
    pub addr_v: u32,
    pub addr_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RootSignatureLayout {
    pub params: Vec<RootParameter>,
    pub static_samplers: Vec<StaticSamplerDesc>,
    pub flags: u32,
}

#[derive(Copy, Clone, Debug)]
pub enum ShaderBytecode<'a> {
    Dxil(&'a [u8]),
    Dxbc(&'a [u8]),
    MslSource(&'a str),
    PrecompiledAir(&'a [u8]),
}

/// D3D12 `D3D12_INPUT_ELEMENT_DESC` equivalent passed to [`ShaderTranslator::translate_graphics_vs`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VertexInputDesc {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

/// Vertex stage-in attribute mapping emitted by `IRShaderReflection` for DXBC/DXIL vertex shaders.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageInAttribute {
    /// Lowercase semantic name + index from IRShaderReflection (e.g. `"position0"`, `"texcoord0"`).
    pub name: String,
    /// Metal `[[attribute(index)]]` location index (`kIRStageInAttributeStartIndex + raw_index`).
    pub attribute_index: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranslatedShader {
    pub metallib: Vec<u8>,
    pub msl_source: Option<String>,
    pub entry_point: String,
    pub so_entry_point: Option<String>,
    pub content_hash: [u8; 32],
    pub stage_in_attributes: Vec<StageInAttribute>,
    pub stage_out_vars: Vec<StageOutputVar>,
    pub threads_per_threadgroup: [u32; 3],
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum ShaderError {
    InvalidBlob(String),
    InvalidUtf8(&'static str),
    UnsupportedBytecode(&'static str),
    LibraryUnavailable(String),
    TranslationFailed(String),
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlob(msg) => write!(f, "invalid shader blob: {msg}"),
            Self::InvalidUtf8(what) => write!(f, "invalid UTF-8 in {what}"),
            Self::UnsupportedBytecode(msg) => write!(f, "unsupported shader bytecode: {msg}"),
            Self::LibraryUnavailable(msg) => write!(f, "shader converter library unavailable: {msg}"),
            Self::TranslationFailed(msg) => write!(f, "shader translation failed: {msg}"),
        }
    }
}

impl std::error::Error for ShaderError {}

pub trait ShaderTranslator: Send + Sync {
    fn translate(
        &self,
        input: ShaderBytecode<'_>,
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError>;

    /// Classifies raw `D3D12_SHADER_BYTECODE` bytes and translates them.
    fn translate_blob(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
            if is_dxil_container(bytes) {
                return self.translate(ShaderBytecode::Dxil(bytes), root_sig);
            }
            return self.translate(ShaderBytecode::Dxbc(bytes), root_sig);
        }
        if is_dxil_container(bytes) {
            return self.translate(ShaderBytecode::Dxil(bytes), root_sig);
        }
        if bytes.len() >= 4 && (&bytes[0..4] == b"MTLB" || &bytes[0..4] == MAGIC_MT4A) {
            return self.translate(ShaderBytecode::PrecompiledAir(bytes), root_sig);
        }
        if let Ok(src) = core::str::from_utf8(bytes) {
            if !src.trim().is_empty() {
                return self.translate(ShaderBytecode::MslSource(src), root_sig);
            }
        }
        Err(ShaderError::InvalidBlob(
            "unrecognized shader bytecode format".into(),
        ))
    }

    /// Translates a graphics vertex shader with its D3D12 `InputLayout` elements.
    ///
    /// Default implementation delegates to [`ShaderTranslator::translate_blob`] for backwards
    /// compatibility with existing `ShaderTranslator` implementations.
    fn translate_graphics_vs(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _input_elements: &[VertexInputDesc],
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_blob(bytes, root_sig)
    }

    /// Translates a graphics vertex shader with optional StreamOutput compute entry point.
    fn translate_graphics_vs_with_so(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        input_elements: &[VertexInputDesc],
        _so_plan: Option<&StreamOutputPlan>,
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_graphics_vs(bytes, root_sig, input_elements)
    }

    /// Translates a graphics pixel shader with RTV format-class, sample-count, and VS-output metadata.
    fn translate_graphics_ps(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _ps_opts: Option<&PixelShaderOptions>,
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_blob(bytes, root_sig)
    }
}

/// Phase 1 translator supporting `MslSource`, `PrecompiledAir`, and tagged `MT4M` / `MT4A` blobs.
#[derive(Clone, Debug)]
pub struct DirectMslTranslator {
    pub default_entry_point: String,
}

impl Default for DirectMslTranslator {
    fn default() -> Self {
        Self {
            default_entry_point: "main0".to_string(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum TaggedShader<'a> {
    Msl { entry_point: &'a str, source: &'a str },
    Air { entry_point: &'a str, metallib: &'a [u8] },
}

impl DirectMslTranslator {
    pub fn new(default_entry_point: impl Into<String>) -> Self {
        Self {
            default_entry_point: default_entry_point.into(),
        }
    }

    /// Parses a tagged `MT4M` or `MT4A` container blob.
    pub fn parse_tagged_blob(bytes: &[u8]) -> Result<TaggedShader<'_>, ShaderError> {
        if bytes.len() < 8 {
            return Err(ShaderError::InvalidBlob("blob shorter than 8 bytes".into()));
        }
        let magic = &bytes[0..4];
        let entry_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if entry_len == 0 {
            return Err(ShaderError::InvalidBlob("entry_point length must be > 0".into()));
        }
        let entry_end = 8usize
            .checked_add(entry_len)
            .ok_or_else(|| ShaderError::InvalidBlob("entry_len overflow".into()))?;
        if entry_end > bytes.len() {
            return Err(ShaderError::InvalidBlob(
                "entry_point length exceeds blob size".into(),
            ));
        }
        let entry_point = core::str::from_utf8(&bytes[8..entry_end])
            .map_err(|_| ShaderError::InvalidUtf8("entry_point"))?;
        let payload = &bytes[entry_end..];
        if payload.is_empty() {
            return Err(ShaderError::InvalidBlob("shader payload is empty".into()));
        }
        if magic == MAGIC_MT4M {
            let source = core::str::from_utf8(payload)
                .map_err(|_| ShaderError::InvalidUtf8("MT4M MSL source"))?;
            Ok(TaggedShader::Msl { entry_point, source })
        } else if magic == MAGIC_MT4A {
            Ok(TaggedShader::Air {
                entry_point,
                metallib: payload,
            })
        } else {
            Err(ShaderError::InvalidBlob("unknown tagged magic".into()))
        }
    }

    /// Inspects raw `D3D12_SHADER_BYTECODE` bytes and translates `MT4M`, `MT4A`, `MTLB`, or raw MSL.
    pub fn translate_blob(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        if bytes.len() >= 4 && (&bytes[0..4] == MAGIC_MT4M || &bytes[0..4] == MAGIC_MT4A) {
            return match Self::parse_tagged_blob(bytes)? {
                TaggedShader::Msl { entry_point, source } => {
                    let content_hash = hash_sha256(&[b"MSL:", entry_point.as_bytes(), b"\0", source.as_bytes()]);
                    Ok(TranslatedShader {
                        metallib: Vec::new(),
                        msl_source: Some(source.to_string()),
                        entry_point: entry_point.to_string(),
                        so_entry_point: None,
                        content_hash,
                        stage_in_attributes: Vec::new(),
                        stage_out_vars: Vec::new(),
                        threads_per_threadgroup: [1, 1, 1],
                    })
                }
                TaggedShader::Air { entry_point, metallib } => {
                    let content_hash = hash_sha256(&[b"AIR:", entry_point.as_bytes(), b"\0", metallib]);
                    Ok(TranslatedShader {
                        metallib: metallib.to_vec(),
                        msl_source: None,
                        entry_point: entry_point.to_string(),
                        so_entry_point: None,
                        content_hash,
                        stage_in_attributes: Vec::new(),
                        stage_out_vars: Vec::new(),
                        threads_per_threadgroup: [1, 1, 1],
                    })
                }
            };
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"DXBC" {
            if is_dxil_container(bytes) {
                return self.translate(ShaderBytecode::Dxil(bytes), root_sig);
            }
            return self.translate(ShaderBytecode::Dxbc(bytes), root_sig);
        }
        if bytes.len() >= 4 && &bytes[0..4] == b"MTLB" {
            return self.translate(ShaderBytecode::PrecompiledAir(bytes), root_sig);
        }
        if let Ok(src) = core::str::from_utf8(bytes) {
            if !src.trim().is_empty() {
                return self.translate(ShaderBytecode::MslSource(src), root_sig);
            }
        }
        Err(ShaderError::InvalidBlob(
            "unrecognized shader bytecode format (expected MT4M, MT4A, MTLB, or MSL text)".into(),
        ))
    }
}

impl ShaderTranslator for DirectMslTranslator {
    fn translate(
        &self,
        input: ShaderBytecode<'_>,
        _root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        match input {
            ShaderBytecode::MslSource(src) => {
                if src.trim().is_empty() {
                    return Err(ShaderError::InvalidBlob("empty MSL source".into()));
                }
                let entry = self.default_entry_point.clone();
                let content_hash = hash_sha256(&[b"MSL:", entry.as_bytes(), b"\0", src.as_bytes()]);
                Ok(TranslatedShader {
                    metallib: Vec::new(),
                    msl_source: Some(src.to_string()),
                    entry_point: entry,
                    so_entry_point: None,
                    content_hash,
                    stage_in_attributes: Vec::new(),
                    stage_out_vars: Vec::new(),
                    threads_per_threadgroup: [1, 1, 1],
                })
            }
            ShaderBytecode::PrecompiledAir(bytes) => {
                if bytes.len() >= 4 && &bytes[0..4] == MAGIC_MT4A {
                    return match Self::parse_tagged_blob(bytes)? {
                        TaggedShader::Air { entry_point, metallib } => {
                            let content_hash =
                                hash_sha256(&[b"AIR:", entry_point.as_bytes(), b"\0", metallib]);
                            Ok(TranslatedShader {
                                metallib: metallib.to_vec(),
                                msl_source: None,
                                entry_point: entry_point.to_string(),
                                so_entry_point: None,
                                content_hash,
                                stage_in_attributes: Vec::new(),
                                stage_out_vars: Vec::new(),
                                threads_per_threadgroup: [1, 1, 1],
                            })
                        }
                        _ => unreachable!(),
                    };
                }
                if bytes.is_empty() {
                    return Err(ShaderError::InvalidBlob("empty precompiled AIR".into()));
                }
                let entry = self.default_entry_point.clone();
                let content_hash = hash_sha256(&[b"AIR:", entry.as_bytes(), b"\0", bytes]);
                Ok(TranslatedShader {
                    metallib: bytes.to_vec(),
                    msl_source: None,
                    entry_point: entry,
                    so_entry_point: None,
                    content_hash,
                    stage_in_attributes: Vec::new(),
                    stage_out_vars: Vec::new(),
                    threads_per_threadgroup: [1, 1, 1],
                })
            }
            ShaderBytecode::Dxil(_) => Err(ShaderError::UnsupportedBytecode(
                "DirectMslTranslator does not translate DXIL (use Phase 2 MetalIrConverterTranslator)",
            )),
            ShaderBytecode::Dxbc(_) => Err(ShaderError::UnsupportedBytecode(
                "DirectMslTranslator does not translate DXBC (use Phase 2 MetalIrConverterTranslator)",
            )),
        }
    }

    fn translate_blob(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        DirectMslTranslator::translate_blob(self, bytes, root_sig)
    }
}

/// Encodes an `MT4M` tagged container (`"MT4M" + entry_len + entry_utf8 + msl_utf8`).
pub fn encode_mt4m(entry_point: &str, msl_source: &str) -> Vec<u8> {
    let entry_bytes = entry_point.as_bytes();
    let src_bytes = msl_source.as_bytes();
    let mut out = Vec::with_capacity(8 + entry_bytes.len() + src_bytes.len());
    out.extend_from_slice(MAGIC_MT4M);
    out.extend_from_slice(&(entry_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(entry_bytes);
    out.extend_from_slice(src_bytes);
    out
}

/// Encodes an `MT4A` tagged container (`"MT4A" + entry_len + entry_utf8 + metallib_bytes`).
pub fn encode_mt4a(entry_point: &str, metallib: &[u8]) -> Vec<u8> {
    let entry_bytes = entry_point.as_bytes();
    let mut out = Vec::with_capacity(8 + entry_bytes.len() + metallib.len());
    out.extend_from_slice(MAGIC_MT4A);
    out.extend_from_slice(&(entry_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(entry_bytes);
    out.extend_from_slice(metallib);
    out
}
