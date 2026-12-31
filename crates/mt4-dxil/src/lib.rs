//! Clean-room, zero-LLVM, `#![forbid(unsafe_code)]`, pure-Rust translator from DirectX
//! Intermediate Language (DXIL, LLVM 3.7 bitcode, Shader Model 6.0 through 6.6) directly to
//! Apple Metal Shading Language (MSL 4).
//!
//! # Architecture
//!
//! - [`bitstream`]: Bounds-checked LLVM 3.7 bitstream decoder (`BLOCKINFO`, scoped
//!   abbreviations, VBR, Fixed, Char6, Array, and Blob records).
//! - [`ir`]: LLVM 3.7 module IR decoder (`TYPE`, `CONSTANTS`, `METADATA`, `VALUE_SYMTAB`,
//!   and `FUNCTION` SSA blocks and instructions).
//! - [`dxil`]: DXBC `DXIL`/`ILDB` container reader and DXIL metadata model (`dx.entryPoints`,
//!   `dx.shaderModel`, `dx.resources`, and I/O signatures).
//! - [`msl`]: SSA and structured CFG to MSL 4 code generator sharing [`RootBindingPlan`]
//!   with `mt4-dxbc`.
//!
//! # Quick Start
//!
//! ```rust
//! use mt4_dxil::{DxilError, RootBindingPlan, translate_dxil_to_msl};
//!
//! // Invalid containers fail cleanly with a typed error.
//! let err = translate_dxil_to_msl(b"NOT_DXIL", &RootBindingPlan::default()).unwrap_err();
//! assert!(matches!(err, DxilError::InvalidContainer(_)));
//! ```
//!
//! A standalone CLI binary (`dxil2msl`) is included in this crate:
//!
//! ```text
//! cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil --inspect
//! cargo run -p mt4-dxil --bin dxil2msl -- shader.dxil -o shader.msl
//! ```

#![forbid(unsafe_code)]

pub mod bitstream;
pub(crate) mod cfg;
pub mod dxil;
pub mod ir;
pub mod msl;
pub mod reflect;
pub mod wgsl;

use core::fmt;

pub use mt4_dxbc::{
    DescRangeBinding, DescType, DxbcStageInAttr as DxilStageInAttr, MslArgumentSpace,
    MslBindingModel, PixelShaderOptions, RootBindingPlan, RootParamBinding, RtvFormatClass,
    ShaderStage, StageOutputVar, StandaloneMslBinding, StaticSamplerBinding, StreamOutputEntry,
    StreamOutputPlan, StreamOutputVertexElem, WgslBinding, WgslBindingKind,
    STAGE_IN_ATTRIBUTE_START_INDEX,
};
pub use reflect::{
    format_dxil_ir, infer_root_binding_plan, reflect_dxil, DxilReflection, DxilResourceInfo,
};
pub use wgsl::{emit_wgsl, translate_dxil_to_wgsl, WgslDxilTranslation};

/// Translation output produced under [`MslBindingModel::Standalone`].
///
/// Buffer arguments (`[[buffer(0..)]]`) start at index 0 in sorted order (CBVs, buffer SRVs,
/// buffer UAVs). Vertex stage-in attributes start at `[[attribute(0)]]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StandaloneDxilTranslation {
    pub translation: DxilTranslation,
    pub bindings: Vec<StandaloneMslBinding>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxilTranslation {
    pub msl_source: String,
    pub entry_point: String,
    pub so_entry_point: Option<String>,
    pub stage: ShaderStage,
    pub stage_in_attributes: Vec<DxilStageInAttr>,
    pub stage_out_vars: Vec<StageOutputVar>,
    pub threads_per_threadgroup: [u32; 3],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DxilError {
    InvalidContainer(String),
    BitstreamError(String),
    IrDecodeError(String),
    UnsupportedStage(ShaderStage),
    UnsupportedOp(String),
    EmitError(String),
}

impl fmt::Display for DxilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContainer(m) => write!(f, "invalid DXIL container: {m}"),
            Self::BitstreamError(m) => write!(f, "LLVM 3.7 bitstream error: {m}"),
            Self::IrDecodeError(m) => write!(f, "DXIL IR decode error: {m}"),
            Self::UnsupportedStage(s) => write!(f, "unsupported DXIL shader stage: {s:?}"),
            Self::UnsupportedOp(m) => write!(f, "unsupported DXIL operation: {m}"),
            Self::EmitError(m) => write!(f, "DXIL MSL emit error: {m}"),
        }
    }
}

impl std::error::Error for DxilError {}

/// Translates a DXBC-wrapped or raw LLVM 3.7 DXIL blob directly into MSL 4 source.
pub fn translate_dxil_to_msl(
    bytes: &[u8],
    root_plan: &RootBindingPlan,
) -> Result<DxilTranslation, DxilError> {
    translate_dxil_to_msl_with_so(bytes, root_plan, None)
}

/// Translates a DXIL blob into MSL 4 source, optionally emitting a compute StreamOutput
/// entry point (`main_vs_so`) alongside `main_vs` for vertex shaders.
pub fn translate_dxil_to_msl_with_so(
    bytes: &[u8],
    root_plan: &RootBindingPlan,
    so_plan: Option<&StreamOutputPlan>,
) -> Result<DxilTranslation, DxilError> {
    translate_dxil_to_msl_with_options(bytes, root_plan, so_plan, None)
}

/// Translates a DXIL blob into MSL 4 source with optional StreamOutput and
/// pixel-shader pipeline specialization (RTV format classes, sample count, VS outputs).
pub fn translate_dxil_to_msl_with_options(
    bytes: &[u8],
    root_plan: &RootBindingPlan,
    so_plan: Option<&StreamOutputPlan>,
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<DxilTranslation, DxilError> {
    let container = dxil::DxilContainer::parse(bytes)?;
    let module = ir::LlvmModule::parse(container.bitcode())?;
    let program = dxil::DxilProgram::from_module(&container, &module)?;
    msl::emit_msl(&program, root_plan, so_plan, ps_opts)
}

/// Translates a DXBC-wrapped or raw LLVM 3.7 DXIL blob directly to standalone Metal 3.1+/4 MSL
/// using direct `[[buffer(N)]]`, `[[texture(T)]]`, and `[[sampler(S)]]` parameters.
pub fn translate_dxil_standalone(bytes: &[u8]) -> Result<StandaloneDxilTranslation, DxilError> {
    translate_dxil_standalone_with_options(bytes, None)
}

/// Translates a DXIL blob directly to standalone Metal 3.1+/4 MSL with optional pixel-shader
/// pipeline specialization (RTV format classes, sample count, VS outputs).
pub fn translate_dxil_standalone_with_options(
    bytes: &[u8],
    ps_opts: Option<&PixelShaderOptions>,
) -> Result<StandaloneDxilTranslation, DxilError> {
    let container = dxil::DxilContainer::parse(bytes)?;
    let module = ir::LlvmModule::parse(container.bitcode())?;
    let program = dxil::DxilProgram::from_module(&container, &module)?;
    msl::emit_msl_standalone(&program, ps_opts)
}
