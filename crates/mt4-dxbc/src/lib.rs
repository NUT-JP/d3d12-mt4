//! Clean-room, zero-LLVM, pure-Rust DXBC Shader Model 4.0/5.0/5.1 to MSL 4 translator.

#![forbid(unsafe_code)]

pub mod container;
pub mod msl;
pub mod sm5;

use core::fmt;

pub use container::{DxbcContainer, ShaderStage, SigComponentType, SigElement, SystemValue};
pub use sm5::Sm5Program;

/// Base Metal vertex `[[attribute(N)]]` index matching Apple Metal Shader Converter ABI.
pub const STAGE_IN_ATTRIBUTE_START_INDEX: u32 = 11;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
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
pub struct DxbcTranslation {
    pub msl_source: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub stage_in_attributes: Vec<DxbcStageInAttr>,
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
    let container = DxbcContainer::parse(bytes)?;
    let program = Sm5Program::decode(container.shader_words())?;
    msl::emit_msl(&container, &program, root_plan)
}
