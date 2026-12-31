//! Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, pure-Rust translator from Direct3D
//! DXBC Shader Model 4.0 / 5.0 / 5.1 (`SHDR` / `SHEX`) bytecode to Apple Metal Shading
//! Language (MSL 4).
//!
//! # Architecture
//!
//! - [`container::DxbcContainer`]: Parses the DXBC FourCC container, input/output
//!   signatures (`ISGN`/`ISG1`, `OSGN`/`OSG5`/`OSG1`), and shader token words.
//! - [`sm5::Sm5Program`]: Decodes Shader Model 4.0/5.0/5.1 declarations, register spaces,
//!   ALU, control flow, texture, UAV, atomic, and sync instructions.
//! - [`msl::emit_msl`]: Emits MSL 4 source targeting the Metal 4 bindless argument-buffer
//!   ABI (`[[buffer(2)]]` top-level root argument buffer + 24-byte descriptor entries).
//!
//! # Quick Start
//!
//! ```rust
//! use mt4_dxbc::{DxbcContainer, DxbcError, RootBindingPlan, translate_dxbc_to_msl};
//!
//! // Malformed blobs return a structured error without panicking.
//! let err = translate_dxbc_to_msl(b"NOT_DXBC", &RootBindingPlan::default()).unwrap_err();
//! assert!(matches!(err, DxbcError::InvalidContainer(_)));
//! assert!(DxbcContainer::parse(b"short").is_err());
//! ```
//!
//! A standalone CLI binary (`dxbc2msl`) is included in this crate:
//!
//! ```text
//! cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc --inspect
//! cargo run -p mt4-dxbc --bin dxbc2msl -- shader.dxbc -o shader.msl
//! ```

#![forbid(unsafe_code)]

pub mod container;
pub mod msl;
pub mod reflect;
pub mod sm5;
pub mod wgsl;

use core::fmt;

pub use container::{DxbcContainer, ShaderStage, SigComponentType, SigElement, SystemValue};
pub use reflect::{
    disassemble_dxbc, infer_root_binding_plan, reflect_dxbc, DxbcCbufferInfo, DxbcReflection,
    DxbcResourceInfo, DxbcSamplerInfo,
};
pub use sm5::Sm5Program;
pub use wgsl::{emit_wgsl, translate_dxbc_to_wgsl, WgslBinding, WgslBindingKind, WgslDxbcTranslation};

/// Base Metal vertex `[[attribute(N)]]` index matching Apple Metal Shader Converter ABI.
pub const STAGE_IN_ATTRIBUTE_START_INDEX: u32 = 11;

/// Target Metal resource-binding ABI for emitted MSL source.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum MslBindingModel {
    /// `mt4-core`'s Metal 4 bindless argument-buffer ABI (`[[buffer(2)]]` + 24-byte entries).
    #[default]
    Mt4Bindless,
    /// Direct Metal 3.1+/4 parameter bindings (`[[buffer(0..)]]`, `[[texture(0..)]]`,
    /// `[[sampler(0..)]]`, vertex `[[attribute(0..)]]`).
    Standalone,
}

/// Metal shader argument space assigned to a standalone binding.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum MslArgumentSpace {
    Buffer,
    Texture,
    Sampler,
}

/// Reflected mapping from a Direct3D shader register to a direct Metal argument slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StandaloneMslBinding {
    pub kind: DescType,
    pub shader_register: u32,
    pub register_space: u32,
    pub msl_space: MslArgumentSpace,
    pub msl_index: u32,
    pub msl_name: String,
}

/// Translation output produced under [`MslBindingModel::Standalone`].
///
/// Buffer arguments (`[[buffer(0..)]]`) start at index 0 in sorted order (CBVs, buffer SRVs,
/// buffer UAVs). Vertex stage-in attributes start at `[[attribute(0)]]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StandaloneDxbcTranslation {
    pub translation: DxbcTranslation,
    pub bindings: Vec<StandaloneMslBinding>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum DescType {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DescRangeBinding {
    pub kind: DescType,
    pub num_descriptors: u32,
    pub base_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RootParamBinding {
    DescriptorTable {
        ranges: Vec<DescRangeBinding>,
        visibility: u32,
    },
    Constants32Bit {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
        visibility: u32,
    },
    Descriptor {
        kind: DescType,
        shader_register: u32,
        register_space: u32,
        visibility: u32,
    },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StaticSamplerBinding {
    pub shader_register: u32,
    pub register_space: u32,
    pub visibility: u32,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RootBindingPlan {
    pub params: Vec<RootParamBinding>,
    pub static_samplers: Vec<StaticSamplerBinding>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxbcStageInAttr {
    pub name: String,
    pub attribute_index: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamOutputEntry {
    pub semantic_name: String,
    pub stream: u32,
    pub semantic_index: u32,
    pub start_component: u8,
    pub component_count: u8,
    pub output_slot: u8,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamOutputVertexElem {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub byte_offset: u32,
    pub per_instance: bool,
    pub step_rate: u32,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamOutputPlan {
    pub entries: Vec<StreamOutputEntry>,
    pub strides: [u32; 4],
    pub input_elements: Vec<StreamOutputVertexElem>,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum RtvFormatClass {
    #[default]
    Auto,
    Float,
    Uint,
    Sint,
    Unused,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageOutputVar {
    pub user_tag: String,
    pub format_class: RtvFormatClass,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PixelShaderOptions {
    pub rtv_formats: [RtvFormatClass; 8],
    pub sample_count: u32,
    pub vs_outputs: Option<Vec<StageOutputVar>>,
    pub dual_source_blending: bool,
}

impl Default for PixelShaderOptions {
    fn default() -> Self {
        Self {
            rtv_formats: [RtvFormatClass::Auto; 8],
            sample_count: 1,
            vs_outputs: None,
            dual_source_blending: false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxbcTranslation {
    pub msl_source: String,
    pub entry_point: String,
    pub so_entry_point: Option<String>,
    pub stage: ShaderStage,
    pub stage_in_attributes: Vec<DxbcStageInAttr>,
    pub stage_out_vars: Vec<StageOutputVar>,
    pub threads_per_threadgroup: [u32; 3],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DxbcError {
    InvalidContainer(String),
    DxilNotSupported,
    UnsupportedStage(ShaderStage),
    DecodeError(String),
    UnsupportedOpcode(u32, &'static str),
    EmitError(String),
}

impl fmt::Display for DxbcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContainer(m) => write!(f, "invalid DXBC container: {m}"),
            Self::DxilNotSupported => {
                write!(f, "DXIL/SM6 bytecode not supported by pure-Rust SM5 translator")
            }
            Self::UnsupportedStage(s) => write!(f, "unsupported DXBC shader stage: {s:?}"),
            Self::DecodeError(m) => write!(f, "SM5 decode error: {m}"),
            Self::UnsupportedOpcode(op, name) => {
                write!(f, "unsupported SM5 opcode {op} ({name})")
            }
            Self::EmitError(m) => write!(f, "MSL emit error: {m}"),
        }
    }
}

impl std::error::Error for DxbcError {}

/// Translates a raw DXBC SM4.0/SM5.0/SM5.1 container blob directly into MSL 4 source.
pub fn translate_dxbc_to_msl(
    bytes: &[u8],
    root_plan: &RootBindingPlan,
) -> Result<DxbcTranslation, DxbcError> {
    translate_dxbc_to_msl_with_so(bytes, root_plan, None)
}

/// Translates a DXBC container blob into MSL 4 source, optionally emitting a compute
/// StreamOutput entry point (`main_vs_so`) alongside `main_vs` for vertex shaders.
pub fn translate_dxbc_to_msl_with_so(
    bytes: &[u8],
    root_plan: &RootBindingPlan,
    so_plan: Option<&StreamOutputPlan>,
) -> Result<DxbcTranslation, DxbcError> {
    translate_dxbc_to_msl_with_options(bytes, root_plan, so_plan, None)
}

/// Translates a DXBC container blob into MSL 4 source with optional StreamOutput and
/// pixel-shader pipeline specialization (RTV format classes, sample count, VS outputs).
pub fn translate_dxbc_to_msl_with_options(
    bytes: &[u8],
    root_plan: &RootBindingPlan,
    so_plan: Option<&StreamOutputPlan>,
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<DxbcTranslation, DxbcError> {
    let container = DxbcContainer::parse(bytes)?;
    let program = Sm5Program::decode(container.shader_words())?;
    msl::emit_msl(&container, &program, root_plan, so_plan, ps_opts)
}

/// Translates a DXBC SM4.0/SM5.0/SM5.1 container directly to standalone Metal 3.1+/4 MSL
/// using direct `[[buffer(N)]]`, `[[texture(T)]]`, and `[[sampler(S)]]` parameters.
pub fn translate_dxbc_standalone(bytes: &[u8]) -> Result<StandaloneDxbcTranslation, DxbcError> {
    translate_dxbc_standalone_with_options(bytes, None)
}

/// Translates a DXBC container directly to standalone Metal 3.1+/4 MSL with optional
/// pixel-shader pipeline specialization (RTV format classes, sample count, VS outputs).
pub fn translate_dxbc_standalone_with_options(
    bytes: &[u8],
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<StandaloneDxbcTranslation, DxbcError> {
    let container = DxbcContainer::parse(bytes)?;
    let program = Sm5Program::decode(container.shader_words())?;
    msl::emit_msl_standalone(&container, &program, ps_opts)
}
