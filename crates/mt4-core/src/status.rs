//! NTSTATUS / HRESULT status codes and core error mapping.

use mt4_hal::HalError;
use mt4_ir::DecodeError;
use mt4_shader::ShaderError;

pub const STATUS_SUCCESS: i32 = 0;
pub const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
pub const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
pub const E_FAIL: i32 = 0x8000_4005_u32 as i32;
pub const E_OUTOFMEMORY: i32 = 0x8007_000E_u32 as i32;
pub const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
pub const DXGI_ERROR_INVALID_CALL: i32 = 0x887A_0001_u32 as i32;

#[derive(Debug, Clone)]
pub enum Mt4Error {
    InvalidArg(String),
    Fail(String),
    OutOfMemory(&'static str),
    NotImpl(&'static str),
    Hal(HalError),
    Ir(DecodeError),
    Shader(ShaderError),
}

impl Mt4Error {
    pub fn to_status(&self) -> i32 {
        match self {
            Self::InvalidArg(_) => E_INVALIDARG,
            Self::OutOfMemory(_) => E_OUTOFMEMORY,
            Self::NotImpl(_) => E_NOTIMPL,
            Self::Hal(HalError::InvalidArgument(_)) => E_INVALIDARG,
            Self::Hal(HalError::AllocationFailed(_)) => E_OUTOFMEMORY,
            Self::Ir(_) => E_INVALIDARG,
            Self::Shader(_) => E_INVALIDARG,
            Self::Fail(_) | Self::Hal(_) => E_FAIL,
        }
    }
}

impl core::fmt::Display for Mt4Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidArg(m) => write!(f, "E_INVALIDARG: {m}"),
            Self::Fail(m) => write!(f, "E_FAIL: {m}"),
            Self::OutOfMemory(m) => write!(f, "E_OUTOFMEMORY: {m}"),
            Self::NotImpl(m) => write!(f, "E_NOTIMPL: {m}"),
            Self::Hal(e) => write!(f, "HAL error: {e}"),
            Self::Ir(e) => write!(f, "IR error: {e}"),
            Self::Shader(e) => write!(f, "Shader error: {e}"),
        }
    }
}

impl std::error::Error for Mt4Error {}

impl From<HalError> for Mt4Error {
    fn from(e: HalError) -> Self {
        Self::Hal(e)
    }
}

impl From<DecodeError> for Mt4Error {
    fn from(e: DecodeError) -> Self {
        Self::Ir(e)
    }
}

impl From<ShaderError> for Mt4Error {
    fn from(e: ShaderError) -> Self {
        Self::Shader(e)
    }
}

pub type Mt4Result<T> = Result<T, Mt4Error>;
