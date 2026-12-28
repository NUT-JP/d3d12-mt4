//! Clean-room, zero-LLVM, pure-Rust DXIL (SM6.0-6.6 LLVM 3.7 bitcode) to MSL 4 translator.

#![forbid(unsafe_code)]

pub mod bitstream;
pub mod dxil;
pub mod ir;
pub mod msl;

use core::fmt;

pub use mt4_dxbc::{
    DescRangeBinding, DescType, DxbcStageInAttr as DxilStageInAttr, RootBindingPlan,
    RootParamBinding, ShaderStage, StaticSamplerBinding, STAGE_IN_ATTRIBUTE_START_INDEX,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DxilTranslation {
    pub msl_source: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub stage_in_attributes: Vec<DxilStageInAttr>,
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
    let container = dxil::DxilContainer::parse(bytes)?;
    let module = ir::LlvmModule::parse(container.bitcode())?;
    let program = dxil::DxilProgram::from_module(&container, &module)?;
    msl::emit_msl(&program, root_plan)
}
