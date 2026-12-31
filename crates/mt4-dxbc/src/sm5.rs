//! Clean-room Direct3D Shader Model 4.0 / 5.0 / 5.1 tokenized bytecode decoder.

use crate::container::ShaderStage;
use crate::DxbcError;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ResourceDim {
    Unknown = 0,
    Buffer = 1,
    Texture1D = 2,
    Texture2D = 3,
    Texture2DMS = 4,
    Texture3D = 5,
    TextureCube = 6,
    Texture1DArray = 7,
    Texture2DArray = 8,
    Texture2DMSArray = 9,
    TextureCubeArray = 10,
    RawBuffer = 11,
    StructuredBuffer = 12,
}

impl ResourceDim {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Buffer,
            2 => Self::Texture1D,
            3 => Self::Texture2D,
            4 => Self::Texture2DMS,
            5 => Self::Texture3D,
            6 => Self::TextureCube,
            7 => Self::Texture1DArray,
            8 => Self::Texture2DArray,
            9 => Self::Texture2DMSArray,
            10 => Self::TextureCubeArray,
            11 => Self::RawBuffer,
            12 => Self::StructuredBuffer,
            _ => Self::Unknown,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ReturnType {
    Unorm = 1,
    Snorm = 2,
    Sint = 3,
    Uint = 4,
    Float = 5,
    Mixed = 6,
    Double = 7,
    Unknown = 0,
}

impl ReturnType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Unorm,
            2 => Self::Snorm,
            3 => Self::Sint,
            4 => Self::Uint,
            5 => Self::Float,
            6 => Self::Mixed,
            7 => Self::Double,
            _ => Self::Unknown,
        }
    }

    pub fn is_uint(self) -> bool {
        self == Self::Uint
    }

    pub fn is_sint(self) -> bool {
        self == Self::Sint
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum InterpMode {
    Undefined = 0,
    Constant = 1,
    Linear = 2,
    LinearCentroid = 3,
    LinearNoPerspective = 4,
    LinearNoPerspectiveCentroid = 5,
    LinearSample = 6,
    LinearNoPerspectiveSample = 7,
}

impl InterpMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Constant,
            2 => Self::Linear,
            3 => Self::LinearCentroid,
            4 => Self::LinearNoPerspective,
            5 => Self::LinearNoPerspectiveCentroid,
            6 => Self::LinearSample,
            7 => Self::LinearNoPerspectiveSample,
            _ => Self::Undefined,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum OperandType {
    Temp = 0,
    Input = 1,
    Output = 2,
    IndexableTemp = 3,
    Immediate32 = 4,
    Immediate64 = 5,
    Sampler = 6,
    Resource = 7,
    ConstantBuffer = 8,
    ImmediateConstantBuffer = 9,
    Label = 10,
    InputPrimitiveId = 11,
    OutputDepth = 12,
    Null = 13,
    Rasterizer = 14,
    OutputCoverageMask = 15,
    Stream = 16,
    FunctionBody = 17,
    FunctionTable = 18,
    Interface = 19,
    FunctionInput = 20,
    FunctionOutput = 21,
    OutputControlPointId = 22,
    InputForkInstanceId = 23,
    InputJoinInstanceId = 24,
    InputControlPoint = 25,
    OutputControlPoint = 26,
    InputPatchConstant = 27,
    InputDomainPoint = 28,
    ThisPointer = 29,
    UnorderedAccessView = 30,
    ThreadGroupSharedMemory = 31,
    InputThreadId = 32,
    InputThreadGroupId = 33,
    InputThreadIdInGroup = 34,
    InputCoverageMask = 35,
    InputThreadIdInGroupFlattened = 36,
    InputGsInstanceId = 37,
    OutputDepthGreaterEqual = 38,
    OutputDepthLessEqual = 39,
    CycleCounter = 40,
    OutputStencilRef = 41,
    InnerCoverage = 42,
}

impl OperandType {
    fn from_u32(v: u32) -> Result<Self, DxbcError> {
        Ok(match v {
            0 => Self::Temp,
            1 => Self::Input,
            2 => Self::Output,
            3 => Self::IndexableTemp,
            4 => Self::Immediate32,
            5 => Self::Immediate64,
            6 => Self::Sampler,
            7 => Self::Resource,
            8 => Self::ConstantBuffer,
            9 => Self::ImmediateConstantBuffer,
            10 => Self::Label,
            11 => Self::InputPrimitiveId,
            12 => Self::OutputDepth,
            13 => Self::Null,
            14 => Self::Rasterizer,
            15 => Self::OutputCoverageMask,
            16 => Self::Stream,
            17 => Self::FunctionBody,
            18 => Self::FunctionTable,
            19 => Self::Interface,
            20 => Self::FunctionInput,
            21 => Self::FunctionOutput,
            22 => Self::OutputControlPointId,
            23 => Self::InputForkInstanceId,
            24 => Self::InputJoinInstanceId,
            25 => Self::InputControlPoint,
            26 => Self::OutputControlPoint,
            27 => Self::InputPatchConstant,
            28 => Self::InputDomainPoint,
            29 => Self::ThisPointer,
            30 => Self::UnorderedAccessView,
            31 => Self::ThreadGroupSharedMemory,
            32 => Self::InputThreadId,
            33 => Self::InputThreadGroupId,
            34 => Self::InputThreadIdInGroup,
            35 => Self::InputCoverageMask,
            36 => Self::InputThreadIdInGroupFlattened,
            37 => Self::InputGsInstanceId,
            38 => Self::OutputDepthGreaterEqual,
            39 => Self::OutputDepthLessEqual,
            40 => Self::CycleCounter,
            41 => Self::OutputStencilRef,
            42 => Self::InnerCoverage,
            other => {
                return Err(DxbcError::DecodeError(format!(
                    "unknown SM5 operand type {other}"
                )));
            }
        })
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Selection {
    None,
    Mask(u8),
    Swizzle([u8; 4]),
    Select1(u8),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum OperandModifier {
    None,
    Neg,
    Abs,
    AbsNeg,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OperandIndex {
    Imm(u32),
    Rel(Box<Operand>),
    ImmPlusRel(u32, Box<Operand>),
}

impl OperandIndex {
    pub fn as_imm(&self) -> Option<u32> {
        match self {
            Self::Imm(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Operand {
    pub kind: OperandType,
    pub num_components: u8,
    pub selection: Selection,
    pub modifier: OperandModifier,
    pub indices: Vec<OperandIndex>,
    pub imm32: [u32; 4],
}

impl Operand {
    pub fn write_mask(&self) -> u8 {
        if matches!(
            self.kind,
            OperandType::OutputDepth
                | OperandType::OutputDepthGreaterEqual
                | OperandType::OutputDepthLessEqual
                | OperandType::OutputCoverageMask
                | OperandType::OutputStencilRef
        ) {
            return 0x1;
        }
        match self.selection {
            Selection::Mask(m) => m & 0xF,
            Selection::Select1(c) => 1u8 << (c & 3),
            Selection::Swizzle(_) | Selection::None => {
                if self.num_components == 1 {
                    0x1
                } else {
                    0xF
                }
            }
        }
    }

    pub fn swizzle_lane(&self, lane: usize) -> usize {
        match self.selection {
            Selection::Swizzle(sw) => (sw[lane & 3] & 3) as usize,
            Selection::Select1(c) => (c & 3) as usize,
            Selection::Mask(_) | Selection::None => {
                if self.num_components == 1 {
                    0
                } else {
                    lane & 3
                }
            }
        }
    }

    pub fn first_selected_lane(&self) -> usize {
        match self.selection {
            Selection::Select1(c) => (c & 3) as usize,
            Selection::Swizzle(sw) => (sw[0] & 3) as usize,
            Selection::Mask(m) => {
                for i in 0..4 {
                    if (m & (1 << i)) != 0 {
                        return i;
                    }
                }
                0
            }
            Selection::None => 0,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Opcode {
    Add,
    And,
    Break,
    BreakC,
    Call,
    CallC,
    Case,
    Continue,
    ContinueC,
    Default,
    DerivRtx,
    DerivRty,
    DerivRtxCoarse,
    DerivRtxFine,
    DerivRtyCoarse,
    DerivRtyFine,
    Discard,
    Div,
    Dp2,
    Dp3,
    Dp4,
    Else,
    EndIf,
    EndLoop,
    EndSwitch,
    Eq,
    Exp,
    Frc,
    FtoI,
    FtoU,
    Ge,
    IAdd,
    If,
    IEq,
    IGe,
    ILt,
    IMad,
    IMax,
    IMin,
    IMul,
    INe,
    INeg,
    IShl,
    IShr,
    ItoF,
    Label,
    Ld,
    LdMs,
    Log,
    Loop,
    Lt,
    Mad,
    Min,
    Max,
    Mov,
    MovC,
    Mul,
    Ne,
    Nop,
    Not,
    Or,
    ResInfo,
    Ret,
    RetC,
    RoundNe,
    RoundNi,
    RoundPi,
    RoundZ,
    Rsq,
    Sample,
    SampleC,
    SampleCLz,
    SampleL,
    SampleD,
    SampleB,
    Sqrt,
    Switch,
    SinCos,
    UDiv,
    ULt,
    UGe,
    UMul,
    UMad,
    UMax,
    UMin,
    UShr,
    UtoF,
    Xor,
    Gather4,
    Gather4C,
    Gather4Po,
    Gather4PoC,
    BufInfo,
    Rcp,
    F32ToF16,
    F16ToF32,
    UAddC,
    USubB,
    CountBits,
    FirstBitHi,
    FirstBitLo,
    FirstBitShi,
    UBfe,
    IBfe,
    Bfi,
    BfRev,
    SwapC,
    LdUavTyped,
    StoreUavTyped,
    LdRaw,
    StoreRaw,
    LdStructured,
    StoreStructured,
    AtomicAnd,
    AtomicOr,
    AtomicXor,
    AtomicCmpStore,
    AtomicIAdd,
    AtomicIMax,
    AtomicIMin,
    AtomicUMax,
    AtomicUMin,
    ImmAtomicAlloc,
    ImmAtomicConsume,
    ImmAtomicIAdd,
    ImmAtomicAnd,
    ImmAtomicOr,
    ImmAtomicXor,
    ImmAtomicExch,
    ImmAtomicCmpExch,
    ImmAtomicIMax,
    ImmAtomicIMin,
    ImmAtomicUMax,
    ImmAtomicUMin,
    Sync,
    SamplePos,
    SampleInfo,
    Lod,
    Msad,
}

impl Opcode {
    fn from_raw(raw: u32) -> Result<Self, DxbcError> {
        Ok(match raw {
            0 => Self::Add,
            1 => Self::And,
            2 => Self::Break,
            3 => Self::BreakC,
            4 => Self::Call,
            5 => Self::CallC,
            6 => Self::Case,
            7 => Self::Continue,
            8 => Self::ContinueC,
            10 => Self::Default,
            11 => Self::DerivRtx,
            12 => Self::DerivRty,
            13 => Self::Discard,
            14 => Self::Div,
            15 => Self::Dp2,
            16 => Self::Dp3,
            17 => Self::Dp4,
            18 => Self::Else,
            21 => Self::EndIf,
            22 => Self::EndLoop,
            23 => Self::EndSwitch,
            24 => Self::Eq,
            25 => Self::Exp,
            26 => Self::Frc,
            27 => Self::FtoI,
            28 => Self::FtoU,
            29 => Self::Ge,
            30 => Self::IAdd,
            31 => Self::If,
            32 => Self::IEq,
            33 => Self::IGe,
            34 => Self::ILt,
            35 => Self::IMad,
            36 => Self::IMax,
            37 => Self::IMin,
            38 => Self::IMul,
            39 => Self::INe,
            40 => Self::INeg,
            41 => Self::IShl,
            42 => Self::IShr,
            43 => Self::ItoF,
            44 => Self::Label,
            45 => Self::Ld,
            46 => Self::LdMs,
            47 => Self::Log,
            48 => Self::Loop,
            49 => Self::Lt,
            50 => Self::Mad,
            51 => Self::Min,
            52 => Self::Max,
            54 => Self::Mov,
            55 => Self::MovC,
            56 => Self::Mul,
            57 => Self::Ne,
            58 => Self::Nop,
            59 => Self::Not,
            60 => Self::Or,
            61 => Self::ResInfo,
            62 => Self::Ret,
            63 => Self::RetC,
            64 => Self::RoundNe,
            65 => Self::RoundNi,
            66 => Self::RoundPi,
            67 => Self::RoundZ,
            68 => Self::Rsq,
            69 => Self::Sample,
            70 => Self::SampleC,
            71 => Self::SampleCLz,
            72 => Self::SampleL,
            73 => Self::SampleD,
            74 => Self::SampleB,
            75 => Self::Sqrt,
            76 => Self::Switch,
            77 => Self::SinCos,
            78 => Self::UDiv,
            79 => Self::ULt,
            80 => Self::UGe,
            81 => Self::UMul,
            82 => Self::UMad,
            83 => Self::UMax,
            84 => Self::UMin,
            85 => Self::UShr,
            86 => Self::UtoF,
            87 => Self::Xor,
            108 => Self::Lod,
            109 => Self::Gather4,
            110 => Self::SamplePos,
            111 => Self::SampleInfo,
            121 => Self::BufInfo,
            122 => Self::DerivRtxCoarse,
            123 => Self::DerivRtxFine,
            124 => Self::DerivRtyCoarse,
            125 => Self::DerivRtyFine,
            126 => Self::Gather4C,
            127 => Self::Gather4Po,
            128 => Self::Gather4PoC,
            129 => Self::Rcp,
            130 => Self::F32ToF16,
            131 => Self::F16ToF32,
            132 => Self::UAddC,
            133 => Self::USubB,
            134 => Self::CountBits,
            135 => Self::FirstBitHi,
            136 => Self::FirstBitLo,
            137 => Self::FirstBitShi,
            138 => Self::UBfe,
            139 => Self::IBfe,
            140 => Self::Bfi,
            141 => Self::BfRev,
            142 => Self::SwapC,
            163 => Self::LdUavTyped,
            164 => Self::StoreUavTyped,
            165 => Self::LdRaw,
            166 => Self::StoreRaw,
            167 => Self::LdStructured,
            168 => Self::StoreStructured,
            169 => Self::AtomicAnd,
            170 => Self::AtomicOr,
            171 => Self::AtomicXor,
            172 => Self::AtomicCmpStore,
            173 => Self::AtomicIAdd,
            174 => Self::AtomicIMax,
            175 => Self::AtomicIMin,
            176 => Self::AtomicUMax,
            177 => Self::AtomicUMin,
            178 => Self::ImmAtomicAlloc,
            179 => Self::ImmAtomicConsume,
            180 => Self::ImmAtomicIAdd,
            181 => Self::ImmAtomicAnd,
            182 => Self::ImmAtomicOr,
            183 => Self::ImmAtomicXor,
            184 => Self::ImmAtomicExch,
            185 => Self::ImmAtomicCmpExch,
            186 => Self::ImmAtomicIMax,
            187 => Self::ImmAtomicIMin,
            188 => Self::ImmAtomicUMax,
            189 => Self::ImmAtomicUMin,
            190 => Self::Sync,
            213 => Self::Msad,
            other => {
                return Err(DxbcError::UnsupportedOpcode(other, raw_opcode_name(other)));
            }
        })
    }
}

fn raw_opcode_name(raw: u32) -> &'static str {
    match raw {
        9 => "cut",
        19 => "emit",
        20 => "emitthencut",
        113..=116 => "hull_phase",
        117..=119 => "stream_emit_cut",
        120 => "interface_call",
        191..=202 | 210..=212 | 214..=217 => "double_precision",
        203..=205 => "eval_attrib",
        219..=234 => "tiled_feedback",
        _ => "unknown",
    }
}

#[derive(Clone, Debug)]
pub struct Instruction {
    pub opcode: Opcode,
    pub saturate: bool,
    pub test_nonzero: bool,
    pub precise_mask: u8,
    pub controls: u32,
    pub sample_offset: [i8; 3],
    pub operands: Vec<Operand>,
}

#[derive(Clone, Debug)]
pub struct CbDecl {
    pub id: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub space: u32,
    pub size_vec4s: u32,
}

#[derive(Clone, Debug)]
pub struct ResourceDecl {
    pub id: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub space: u32,
    pub dim: ResourceDim,
    pub return_type: ReturnType,
    pub byte_stride: u32,
    pub is_uav: bool,
    pub globally_coherent: bool,
}

#[derive(Clone, Debug)]
pub struct SamplerDecl {
    pub id: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub space: u32,
    pub is_comparison: bool,
}

#[derive(Clone, Debug)]
pub struct IndexableTempDecl {
    pub index: u32,
    pub vec4_count: u32,
    pub num_components: u32,
}

#[derive(Clone, Debug)]
pub struct TgsmDecl {
    pub index: u32,
    pub byte_size: u32,
    pub byte_stride: u32,
    pub is_structured: bool,
}

#[derive(Clone, Debug)]
pub struct InputDecl {
    pub kind: OperandType,
    pub register: Option<u32>,
    pub mask: u8,
    pub interp: InterpMode,
    pub sys_val: u32,
}

#[derive(Clone, Debug)]
pub struct OutputDecl {
    pub kind: OperandType,
    pub register: Option<u32>,
    pub mask: u8,
    pub sys_val: u32,
}

#[derive(Clone, Debug)]
pub struct Sm5Program {
    pub stage: ShaderStage,
    pub major_version: u8,
    pub minor_version: u8,
    pub temp_count: u32,
    pub indexable_temps: Vec<IndexableTempDecl>,
    pub thread_group: [u32; 3],
    pub cbuffers: Vec<CbDecl>,
    pub srvs: Vec<ResourceDecl>,
    pub uavs: Vec<ResourceDecl>,
    pub samplers: Vec<SamplerDecl>,
    pub tgsms: Vec<TgsmDecl>,
    pub inputs: Vec<InputDecl>,
    pub outputs: Vec<OutputDecl>,
    pub icb: Vec<[u32; 4]>,
    pub instructions: Vec<Instruction>,
}

const OPCODE_CUSTOMDATA: u32 = 53;
const CUSTOMDATA_IMMEDIATE_CONSTANT_BUFFER: u32 = 3;
const DCL_RESOURCE: u32 = 88;
const DCL_CONSTANT_BUFFER: u32 = 89;
const DCL_SAMPLER: u32 = 90;
const DCL_INDEX_RANGE: u32 = 91;
const DCL_INPUT_FIRST: u32 = 95;
const DCL_INPUT_SGV: u32 = 96;
const DCL_INPUT_SIV: u32 = 97;
const DCL_INPUT_PS: u32 = 98;
const DCL_INPUT_PS_SGV: u32 = 99;
const DCL_INPUT_PS_SIV: u32 = 100;
const DCL_OUTPUT_FIRST: u32 = 101;
const DCL_OUTPUT_SGV: u32 = 102;
const DCL_OUTPUT_SIV: u32 = 103;
const DCL_TEMPS: u32 = 104;
const DCL_INDEXABLE_TEMP: u32 = 105;
const DCL_GLOBAL_FLAGS: u32 = 106;
const DCL_THREAD_GROUP: u32 = 155;
const DCL_UAV_TYPED: u32 = 156;
const DCL_UAV_RAW: u32 = 157;
const DCL_UAV_STRUCTURED: u32 = 158;
const DCL_TGSM_RAW: u32 = 159;
const DCL_TGSM_STRUCTURED: u32 = 160;
const DCL_RESOURCE_RAW: u32 = 161;
const DCL_RESOURCE_STRUCTURED: u32 = 162;

impl Sm5Program {
    pub fn is_sm51(&self) -> bool {
        self.major_version > 5 || (self.major_version == 5 && self.minor_version >= 1)
    }

    pub fn decode(words: &[u32]) -> Result<Self, DxbcError> {
        if words.len() < 2 {
            return Err(DxbcError::DecodeError(
                "shader bytecode shorter than 2-word header".into(),
            ));
        }
        let ver = words[0];
        let minor_version = (ver & 0xF) as u8;
        let major_version = ((ver >> 4) & 0xF) as u8;
        let prog_type = (ver >> 16) & 0xFFFF;
        let stage = match prog_type {
            0 => ShaderStage::Pixel,
            1 => ShaderStage::Vertex,
            2 => ShaderStage::Geometry,
            3 => ShaderStage::Hull,
            4 => ShaderStage::Domain,
            5 => ShaderStage::Compute,
            other => {
                return Err(DxbcError::DecodeError(format!(
                    "unknown SM5 program type {other}"
                )));
            }
        };
        if !matches!(stage, ShaderStage::Compute | ShaderStage::Vertex | ShaderStage::Pixel) {
            return Err(DxbcError::UnsupportedStage(stage));
        }

        let declared_words = words[1] as usize;
        if declared_words < 2 || declared_words > words.len() {
            return Err(DxbcError::DecodeError(format!(
                "declared bytecode length {declared_words} invalid for buffer of {} words",
                words.len()
            )));
        }
        let stream = &words[..declared_words];
        let is_sm51 = major_version > 5 || (major_version == 5 && minor_version >= 1);

        let mut prog = Self {
            stage,
            major_version,
            minor_version,
            temp_count: 0,
            indexable_temps: Vec::new(),
            thread_group: [1, 1, 1],
            cbuffers: Vec::new(),
            srvs: Vec::new(),
            uavs: Vec::new(),
            samplers: Vec::new(),
            tgsms: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            icb: Vec::new(),
            instructions: Vec::new(),
        };

        let mut pc = 2usize;
        while pc < stream.len() {
            let tok = stream[pc];
            let raw_op = tok & 0x7FF;

            if raw_op == OPCODE_CUSTOMDATA {
                if pc + 1 >= stream.len() {
                    return Err(DxbcError::DecodeError("truncated CUSTOMDATA block".into()));
                }
                let cd_class = (tok >> 11) & 0x1F_FFFF;
                let cd_len = stream[pc + 1] as usize;
                if cd_len < 2 || pc + cd_len > stream.len() {
                    return Err(DxbcError::DecodeError(format!(
                        "invalid CUSTOMDATA length {cd_len} at word {pc}"
                    )));
                }
                if cd_class == CUSTOMDATA_IMMEDIATE_CONSTANT_BUFFER {
                    let payload = &stream[pc + 2..pc + cd_len];
                    if !payload.len().is_multiple_of(4) {
                        return Err(DxbcError::DecodeError(
                            "ICB customdata payload not multiple of 4 words".into(),
                        ));
                    }
                    for chunk in payload.chunks_exact(4) {
                        prog.icb.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                }
                pc += cd_len;
                continue;
            }

            let instr_len = ((tok >> 24) & 0x7F) as usize;
            if instr_len == 0 || pc + instr_len > stream.len() {
                return Err(DxbcError::DecodeError(format!(
                    "invalid instruction length {instr_len} for opcode {raw_op} at word {pc}"
                )));
            }
            let instr_words = &stream[pc..pc + instr_len];
            pc += instr_len;

            let controls = (tok >> 11) & 0x1FFF;
            let mut cur = 1usize;
            let mut extended = (tok & (1 << 31)) != 0;
            let mut sample_offset = [0i8; 3];
            while extended {
                if cur >= instr_words.len() {
                    return Err(DxbcError::DecodeError(
                        "truncated extended opcode token".into(),
                    ));
                }
                let ext = instr_words[cur];
                cur += 1;
                let ext_type = ext & 0x3F;
                if ext_type == 1 {
                    sample_offset[0] = sign_ext4((ext >> 9) & 0xF);
                    sample_offset[1] = sign_ext4((ext >> 13) & 0xF);
                    sample_offset[2] = sign_ext4((ext >> 17) & 0xF);
                }
                extended = (ext & (1 << 31)) != 0;
            }

            let body = &instr_words[cur..];

            match raw_op {
                DCL_RESOURCE => {
                    let dim = ResourceDim::from_u32(controls & 0x1F);
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let ret_tok = read_word(body, &mut pos, "dcl_resource return type")?;
                    let ret_ty = ReturnType::from_u32(ret_tok & 0xF);
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.srvs.push(ResourceDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        dim,
                        return_type: ret_ty,
                        byte_stride: 0,
                        is_uav: false,
                        globally_coherent: false,
                    });
                }
                DCL_CONSTANT_BUFFER => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    if is_sm51 && op.indices.len() == 3 {
                        let id = op_imm_idx(&op, 0)?;
                        let lo = op_imm_idx(&op, 1)?;
                        let hi = op_imm_idx(&op, 2)?;
                        let size_vec4s = read_word(body, &mut pos, "dcl_cb SM5.1 size")?;
                        let space = read_word(body, &mut pos, "dcl_cb SM5.1 space")?;
                        prog.cbuffers.push(CbDecl {
                            id,
                            lower_bound: lo,
                            upper_bound: hi,
                            space,
                            size_vec4s,
                        });
                    } else {
                        let id = op_imm_idx(&op, 0)?;
                        let size_vec4s = op.indices.get(1).and_then(OperandIndex::as_imm).unwrap_or(0);
                        prog.cbuffers.push(CbDecl {
                            id,
                            lower_bound: id,
                            upper_bound: id,
                            space: 0,
                            size_vec4s,
                        });
                    }
                }
                DCL_SAMPLER => {
                    let mode = controls & 0xF;
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.samplers.push(SamplerDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        is_comparison: mode == 1,
                    });
                }
                DCL_INDEX_RANGE | DCL_GLOBAL_FLAGS => {}
                DCL_INPUT_FIRST..=DCL_INPUT_PS_SIV => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let sys_val = if matches!(
                        raw_op,
                        DCL_INPUT_SGV | DCL_INPUT_SIV | DCL_INPUT_PS_SGV | DCL_INPUT_PS_SIV
                    ) {
                        read_word(body, &mut pos, "dcl_input sysval")?
                    } else {
                        0
                    };
                    let interp = if raw_op >= DCL_INPUT_PS {
                        InterpMode::from_u32(controls & 0xF)
                    } else {
                        InterpMode::Undefined
                    };
                    let reg = op.indices.first().and_then(OperandIndex::as_imm);
                    prog.inputs.push(InputDecl {
                        kind: op.kind,
                        register: reg,
                        mask: op.write_mask(),
                        interp,
                        sys_val,
                    });
                }
                DCL_OUTPUT_FIRST..=DCL_OUTPUT_SIV => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let sys_val = if matches!(raw_op, DCL_OUTPUT_SGV | DCL_OUTPUT_SIV) {
                        read_word(body, &mut pos, "dcl_output sysval")?
                    } else {
                        0
                    };
                    let reg = op.indices.first().and_then(OperandIndex::as_imm);
                    prog.outputs.push(OutputDecl {
                        kind: op.kind,
                        register: reg,
                        mask: op.write_mask(),
                        sys_val,
                    });
                }
                DCL_TEMPS => {
                    let mut pos = 0;
                    let count = read_word(body, &mut pos, "dcl_temps count")?;
                    if count > 4096 {
                        return Err(DxbcError::DecodeError(format!(
                            "dcl_temps count {count} exceeds SM5 limit 4096"
                        )));
                    }
                    prog.temp_count = count;
                }
                DCL_INDEXABLE_TEMP => {
                    let mut pos = 0;
                    let index = read_word(body, &mut pos, "dcl_indexableTemp idx")?;
                    let vec4_count = read_word(body, &mut pos, "dcl_indexableTemp size")?;
                    let num_components = read_word(body, &mut pos, "dcl_indexableTemp comps")?;
                    if vec4_count > 65_536 || num_components > 4 {
                        return Err(DxbcError::DecodeError(format!(
                            "dcl_indexableTemp size {vec4_count}x{num_components} exceeds limits"
                        )));
                    }
                    prog.indexable_temps.push(IndexableTempDecl {
                        index,
                        vec4_count,
                        num_components,
                    });
                }
                DCL_THREAD_GROUP => {
                    let mut pos = 0;
                    let x = read_word(body, &mut pos, "dcl_thread_group x")?;
                    let y = read_word(body, &mut pos, "dcl_thread_group y")?;
                    let z = read_word(body, &mut pos, "dcl_thread_group z")?;
                    prog.thread_group = [x.max(1), y.max(1), z.max(1)];
                }
                DCL_UAV_TYPED => {
                    let dim = ResourceDim::from_u32(controls & 0x1F);
                    let globally_coherent = (controls & 0x20) != 0;
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let ret_tok = read_word(body, &mut pos, "dcl_uav_typed return type")?;
                    let ret_ty = ReturnType::from_u32(ret_tok & 0xF);
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.uavs.push(ResourceDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        dim,
                        return_type: ret_ty,
                        byte_stride: 0,
                        is_uav: true,
                        globally_coherent,
                    });
                }
                DCL_UAV_RAW => {
                    let globally_coherent = (controls & 0x20) != 0;
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.uavs.push(ResourceDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        dim: ResourceDim::RawBuffer,
                        return_type: ReturnType::Uint,
                        byte_stride: 4,
                        is_uav: true,
                        globally_coherent,
                    });
                }
                DCL_UAV_STRUCTURED => {
                    let globally_coherent = (controls & 0x20) != 0;
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let stride = read_word(body, &mut pos, "dcl_uav_structured stride")?;
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.uavs.push(ResourceDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        dim: ResourceDim::StructuredBuffer,
                        return_type: ReturnType::Uint,
                        byte_stride: stride,
                        is_uav: true,
                        globally_coherent,
                    });
                }
                DCL_TGSM_RAW => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let index = op_imm_idx(&op, 0)?;
                    let byte_size = read_word(body, &mut pos, "dcl_tgsm_raw size")?;
                    if byte_size > 1_048_576 {
                        return Err(DxbcError::DecodeError(format!(
                            "dcl_tgsm_raw size {byte_size} exceeds limit 1048576"
                        )));
                    }
                    prog.tgsms.push(TgsmDecl {
                        index,
                        byte_size,
                        byte_stride: 4,
                        is_structured: false,
                    });
                }
                DCL_TGSM_STRUCTURED => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let index = op_imm_idx(&op, 0)?;
                    let byte_stride = read_word(body, &mut pos, "dcl_tgsm_structured stride")?;
                    let struct_count = read_word(body, &mut pos, "dcl_tgsm_structured count")?;
                    let byte_size = byte_stride
                        .checked_mul(struct_count)
                        .ok_or_else(|| DxbcError::DecodeError("TGSM size overflow".into()))?;
                    if byte_size > 1_048_576 {
                        return Err(DxbcError::DecodeError(format!(
                            "dcl_tgsm_structured size {byte_size} exceeds limit 1048576"
                        )));
                    }
                    prog.tgsms.push(TgsmDecl {
                        index,
                        byte_size,
                        byte_stride,
                        is_structured: true,
                    });
                }
                DCL_RESOURCE_RAW => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.srvs.push(ResourceDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        dim: ResourceDim::RawBuffer,
                        return_type: ReturnType::Uint,
                        byte_stride: 4,
                        is_uav: false,
                        globally_coherent: false,
                    });
                }
                DCL_RESOURCE_STRUCTURED => {
                    let mut pos = 0;
                    let op = decode_operand(body, &mut pos)?;
                    let stride = read_word(body, &mut pos, "dcl_resource_structured stride")?;
                    let (id, lo, hi, space) =
                        extract_binding_range(&op, body, &mut pos, is_sm51, false)?;
                    prog.srvs.push(ResourceDecl {
                        id,
                        lower_bound: lo,
                        upper_bound: hi,
                        space,
                        dim: ResourceDim::StructuredBuffer,
                        return_type: ReturnType::Uint,
                        byte_stride: stride,
                        is_uav: false,
                        globally_coherent: false,
                    });
                }
                _ => {
                    let opcode = Opcode::from_raw(raw_op)?;
                    let mut pos = 0;
                    let mut operands = Vec::new();
                    while pos < body.len() {
                        operands.push(decode_operand(body, &mut pos)?);
                    }
                    let saturate = (tok & (1 << 13)) != 0;
                    let test_nonzero = (tok & (1 << 18)) != 0;
                    let precise_mask = ((tok >> 19) & 0xF) as u8;
                    prog.instructions.push(Instruction {
                        opcode,
                        saturate,
                        test_nonzero,
                        precise_mask,
                        controls,
                        sample_offset,
                        operands,
                    });
                }
            }
        }

        Ok(prog)
    }
}

fn sign_ext4(v: u32) -> i8 {
    let n = (v & 0xF) as i8;
    if (n & 0x8) != 0 {
        n | !0xF
    } else {
        n
    }
}

fn read_word(words: &[u32], pos: &mut usize, ctx: &str) -> Result<u32, DxbcError> {
    let w = *words
        .get(*pos)
        .ok_or_else(|| DxbcError::DecodeError(format!("unexpected end of instruction reading {ctx}")))?;
    *pos += 1;
    Ok(w)
}

fn op_imm_idx(op: &Operand, i: usize) -> Result<u32, DxbcError> {
    op.indices
        .get(i)
        .and_then(OperandIndex::as_imm)
        .ok_or_else(|| {
            DxbcError::DecodeError(format!("expected immediate index[{i}] on {:?}", op.kind))
        })
}

fn extract_binding_range(
    op: &Operand,
    body: &[u32],
    pos: &mut usize,
    is_sm51: bool,
    _unused: bool,
) -> Result<(u32, u32, u32, u32), DxbcError> {
    if is_sm51 && op.indices.len() == 3 {
        let id = op_imm_idx(op, 0)?;
        let lo = op_imm_idx(op, 1)?;
        let hi = op_imm_idx(op, 2)?;
        let space = read_word(body, pos, "SM5.1 register space")?;
        Ok((id, lo, hi, space))
    } else {
        let id = op_imm_idx(op, 0)?;
        Ok((id, id, id, 0))
    }
}

fn decode_operand(words: &[u32], pos: &mut usize) -> Result<Operand, DxbcError> {
    let tok = read_word(words, pos, "operand token")?;
    let comp_enc = tok & 0x3;
    let num_components = match comp_enc {
        0 => 0,
        1 => 1,
        2 => 4,
        _ => {
            return Err(DxbcError::DecodeError(format!(
                "unsupported operand component count encoding {comp_enc}"
            )));
        }
    };
    let selection = if comp_enc == 2 {
        match (tok >> 2) & 0x3 {
            0 => Selection::Mask(((tok >> 4) & 0xF) as u8),
            1 => Selection::Swizzle([
                ((tok >> 4) & 0x3) as u8,
                ((tok >> 6) & 0x3) as u8,
                ((tok >> 8) & 0x3) as u8,
                ((tok >> 10) & 0x3) as u8,
            ]),
            2 => Selection::Select1(((tok >> 4) & 0x3) as u8),
            other => {
                return Err(DxbcError::DecodeError(format!(
                    "invalid 4-component selection mode {other}"
                )));
            }
        }
    } else {
        Selection::None
    };

    let kind = OperandType::from_u32((tok >> 12) & 0xFF)?;
    let index_dim = ((tok >> 20) & 0x3) as usize;
    let index_repr = [
        (tok >> 22) & 0x7,
        (tok >> 25) & 0x7,
        (tok >> 28) & 0x7,
    ];

    let mut modifier = OperandModifier::None;
    let mut extended = (tok & (1 << 31)) != 0;
    while extended {
        let ext = read_word(words, pos, "extended operand token")?;
        let ext_type = ext & 0x3F;
        if ext_type == 1 {
            modifier = match (ext >> 6) & 0xFF {
                0 => OperandModifier::None,
                1 => OperandModifier::Neg,
                2 => OperandModifier::Abs,
                3 => OperandModifier::AbsNeg,
                other => {
                    return Err(DxbcError::DecodeError(format!(
                        "unknown operand modifier {other}"
                    )));
                }
            };
        }
        extended = (ext & (1 << 31)) != 0;
    }

    let mut imm32 = [0u32; 4];
    if kind == OperandType::Immediate32 {
        if num_components == 1 {
            let v = read_word(words, pos, "imm32 scalar")?;
            imm32 = [v, v, v, v];
        } else if num_components == 4 {
            for slot in &mut imm32 {
                *slot = read_word(words, pos, "imm32 vec4")?;
            }
        }
    } else if kind == OperandType::Immediate64 {
        let count = if num_components == 1 { 2 } else { 8 };
        for _ in 0..count {
            let _ = read_word(words, pos, "imm64")?;
        }
        return Err(DxbcError::DecodeError(
            "64-bit double immediates are not supported".into(),
        ));
    }

    let mut indices = Vec::with_capacity(index_dim);
    for &repr in &index_repr[..index_dim] {
        let idx = match repr {
            0 => OperandIndex::Imm(read_word(words, pos, "operand imm32 index")?),
            2 => OperandIndex::Rel(Box::new(decode_operand(words, pos)?)),
            3 => {
                let imm = read_word(words, pos, "operand imm32+rel base")?;
                let rel = decode_operand(words, pos)?;
                OperandIndex::ImmPlusRel(imm, Box::new(rel))
            }
            other => {
                return Err(DxbcError::DecodeError(format!(
                    "unsupported operand index representation {other}"
                )));
            }
        };
        indices.push(idx);
    }

    Ok(Operand {
        kind,
        num_components,
        selection,
        modifier,
        indices,
        imm32,
    })
}
