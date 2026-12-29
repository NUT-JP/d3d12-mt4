use core::ops::{BitAnd, BitOr, BitOrAssign};

use mt4_sys::*;

/// Stages of GPU work (`MTLStages`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct Mt4Stages(pub u64);

impl Mt4Stages {
    pub const NONE: Self = Self(0);
    pub const VERTEX: Self = Self(MT4_STAGE_VERTEX);
    pub const FRAGMENT: Self = Self(MT4_STAGE_FRAGMENT);
    pub const TILE: Self = Self(MT4_STAGE_TILE);
    pub const OBJECT: Self = Self(MT4_STAGE_OBJECT);
    pub const MESH: Self = Self(MT4_STAGE_MESH);
    pub const RESOURCE_STATE: Self = Self(MT4_STAGE_RESOURCE_STATE);
    pub const DISPATCH: Self = Self(MT4_STAGE_DISPATCH);
    pub const BLIT: Self = Self(MT4_STAGE_BLIT);
    pub const ACCEL_STRUCT: Self = Self(MT4_STAGE_ACCEL_STRUCT);
    pub const MACHINE_LEARNING: Self = Self(MT4_STAGE_MACHINE_LEARNING);
    pub const ALL_RENDER: Self = Self(
        MT4_STAGE_VERTEX | MT4_STAGE_FRAGMENT | MT4_STAGE_TILE | MT4_STAGE_OBJECT | MT4_STAGE_MESH,
    );
    pub const ALL_COMPUTE: Self =
        Self(MT4_STAGE_DISPATCH | MT4_STAGE_BLIT | MT4_STAGE_ACCEL_STRUCT);
    pub const ALL: Self = Self(
        MT4_STAGE_VERTEX
            | MT4_STAGE_FRAGMENT
            | MT4_STAGE_TILE
            | MT4_STAGE_OBJECT
            | MT4_STAGE_MESH
            | MT4_STAGE_RESOURCE_STATE
            | MT4_STAGE_DISPATCH
            | MT4_STAGE_BLIT
            | MT4_STAGE_ACCEL_STRUCT
            | MT4_STAGE_MACHINE_LEARNING,
    );

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for Mt4Stages {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Mt4Stages {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Mt4Stages {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Render shader stages (`MTLRenderStages`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct Mt4RenderStages(pub u32);

impl Mt4RenderStages {
    pub const VERTEX: Self = Self(MT4_RENDER_STAGE_VERTEX);
    pub const FRAGMENT: Self = Self(MT4_RENDER_STAGE_FRAGMENT);
    pub const TILE: Self = Self(MT4_RENDER_STAGE_TILE);
    pub const OBJECT: Self = Self(MT4_RENDER_STAGE_OBJECT);
    pub const MESH: Self = Self(MT4_RENDER_STAGE_MESH);
    pub const ALL_GRAPHICS: Self = Self(MT4_RENDER_STAGE_VERTEX | MT4_RENDER_STAGE_FRAGMENT);
}

impl BitOr for Mt4RenderStages {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Memory visibility options for Metal 4 barriers (`MTL4VisibilityOptions`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct Mt4VisibilityOptions(pub u32);

impl Mt4VisibilityOptions {
    pub const NONE: Self = Self(MT4_VISIBILITY_NONE);
    pub const DEVICE: Self = Self(MT4_VISIBILITY_DEVICE);
    pub const RESOURCE_ALIAS: Self = Self(MT4_VISIBILITY_RESOURCE_ALIAS);
}

impl BitOr for Mt4VisibilityOptions {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Mt4PixelFormat(pub u32);

impl Mt4PixelFormat {
    pub const INVALID: Self = Self(0);
    pub const A8_UNORM: Self = Self(1);
    pub const R8_UNORM: Self = Self(10);
    pub const R8_SNORM: Self = Self(12);
    pub const R8_UINT: Self = Self(13);
    pub const R8_SINT: Self = Self(14);
    pub const R16_UNORM: Self = Self(20);
    pub const R16_SNORM: Self = Self(22);
    pub const R16_UINT: Self = Self(23);
    pub const R16_SINT: Self = Self(24);
    pub const R16_FLOAT: Self = Self(25);
    pub const RG8_UNORM: Self = Self(30);
    pub const RG8_SNORM: Self = Self(32);
    pub const RG8_UINT: Self = Self(33);
    pub const RG8_SINT: Self = Self(34);
    pub const R32_UINT: Self = Self(53);
    pub const R32_SINT: Self = Self(54);
    pub const R32_FLOAT: Self = Self(55);
    pub const RG16_UNORM: Self = Self(60);
    pub const RG16_SNORM: Self = Self(62);
    pub const RG16_UINT: Self = Self(63);
    pub const RG16_SINT: Self = Self(64);
    pub const RG16_FLOAT: Self = Self(65);
    pub const RGBA8_UNORM: Self = Self(70);
    pub const RGBA8_UNORM_SRGB: Self = Self(71);
    pub const RGBA8_SNORM: Self = Self(72);
    pub const RGBA8_UINT: Self = Self(73);
    pub const RGBA8_SINT: Self = Self(74);
    pub const BGRA8_UNORM: Self = Self(80);
    pub const BGRA8_UNORM_SRGB: Self = Self(81);
    pub const RGB10A2_UNORM: Self = Self(90);
    pub const RGB10A2_UINT: Self = Self(91);
    pub const RG11B10_FLOAT: Self = Self(92);
    pub const RGB9E5_FLOAT: Self = Self(93);
    pub const RG32_UINT: Self = Self(103);
    pub const RG32_SINT: Self = Self(104);
    pub const RG32_FLOAT: Self = Self(105);
    pub const RGBA16_UNORM: Self = Self(110);
    pub const RGBA16_SNORM: Self = Self(112);
    pub const RGBA16_UINT: Self = Self(113);
    pub const RGBA16_SINT: Self = Self(114);
    pub const RGBA16_FLOAT: Self = Self(115);
    pub const RGBA32_UINT: Self = Self(123);
    pub const RGBA32_SINT: Self = Self(124);
    pub const RGBA32_FLOAT: Self = Self(125);
    pub const BC1_RGBA: Self = Self(130);
    pub const BC1_RGBA_SRGB: Self = Self(131);
    pub const BC2_RGBA: Self = Self(132);
    pub const BC2_RGBA_SRGB: Self = Self(133);
    pub const BC3_RGBA: Self = Self(134);
    pub const BC3_RGBA_SRGB: Self = Self(135);
    pub const BC4_R_UNORM: Self = Self(140);
    pub const BC4_R_SNORM: Self = Self(141);
    pub const BC5_RG_UNORM: Self = Self(142);
    pub const BC5_RG_SNORM: Self = Self(143);
    pub const BC6H_RGB_FLOAT: Self = Self(150);
    pub const BC6H_RGB_UFLOAT: Self = Self(151);
    pub const BC7_RGBA_UNORM: Self = Self(152);
    pub const BC7_RGBA_UNORM_SRGB: Self = Self(153);
    pub const DEPTH16_UNORM: Self = Self(250);
    pub const DEPTH32_FLOAT: Self = Self(252);
    pub const STENCIL8: Self = Self(253);
    pub const DEPTH24_UNORM_STENCIL8: Self = Self(255);
    pub const DEPTH32_FLOAT_STENCIL8: Self = Self(260);
    pub const X32_STENCIL8: Self = Self(261);
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4StorageMode {
    Shared = 0,
    Private = 2,
    Memoryless = 3,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Mt4ResourceOptions(pub u32);

impl Mt4ResourceOptions {
    pub const STORAGE_MODE_SHARED: Self = Self(0 << 4);
    pub const STORAGE_MODE_PRIVATE: Self = Self(2 << 4);
    pub const CPU_CACHE_WRITE_COMBINED: Self = Self(1);
}

impl BitOr for Mt4ResourceOptions {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4TextureType {
    D1 = 0,
    D1Array = 1,
    D2 = 2,
    D2Array = 3,
    D2Multisample = 4,
    Cube = 5,
    CubeArray = 6,
    D3 = 7,
    D2MultisampleArray = 8,
    TextureBuffer = 9,
}

/// Blit copy options (`MTLBlitOption`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct Mt4BlitOption(pub u32);

impl Mt4BlitOption {
    pub const NONE: Self = Self(0);
    pub const DEPTH_FROM_DEPTH_STENCIL: Self = Self(1 << 0);
    pub const STENCIL_FROM_DEPTH_STENCIL: Self = Self(1 << 1);
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct Mt4TextureUsage(pub u32);

impl Mt4TextureUsage {
    pub const UNKNOWN: Self = Self(0);
    pub const SHADER_READ: Self = Self(1);
    pub const SHADER_WRITE: Self = Self(2);
    pub const RENDER_TARGET: Self = Self(4);
    pub const PIXEL_FORMAT_VIEW: Self = Self(16);
    pub const SHADER_ATOMIC: Self = Self(32);
}

impl BitOr for Mt4TextureUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4LoadAction {
    DontCare = 0,
    Load = 1,
    Clear = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4StoreAction {
    DontCare = 0,
    Store = 1,
    MultisampleResolve = 2,
    StoreAndMultisampleResolve = 3,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4PrimitiveType {
    Point = 0,
    Line = 1,
    LineStrip = 2,
    Triangle = 3,
    TriangleStrip = 4,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4IndexType {
    UInt16 = 0,
    UInt32 = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4CullMode {
    None = 0,
    Front = 1,
    Back = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4Winding {
    Clockwise = 0,
    CounterClockwise = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4DepthClipMode {
    Clip = 0,
    Clamp = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4TriangleFillMode {
    Fill = 0,
    Lines = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4CompareFunction {
    Never = 0,
    Less = 1,
    Equal = 2,
    LessEqual = 3,
    Greater = 4,
    NotEqual = 5,
    GreaterEqual = 6,
    Always = 7,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4StencilOperation {
    Keep = 0,
    Zero = 1,
    Replace = 2,
    IncrementClamp = 3,
    DecrementClamp = 4,
    Invert = 5,
    IncrementWrap = 6,
    DecrementWrap = 7,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4BlendFactor {
    Zero = 0,
    One = 1,
    SourceColor = 2,
    OneMinusSourceColor = 3,
    SourceAlpha = 4,
    OneMinusSourceAlpha = 5,
    DestinationColor = 6,
    OneMinusDestinationColor = 7,
    DestinationAlpha = 8,
    OneMinusDestinationAlpha = 9,
    SourceAlphaSaturated = 10,
    BlendColor = 11,
    OneMinusBlendColor = 12,
    BlendAlpha = 13,
    OneMinusBlendAlpha = 14,
    Source1Color = 15,
    OneMinusSource1Color = 16,
    Source1Alpha = 17,
    OneMinusSource1Alpha = 18,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4BlendOperation {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4VertexFormat {
    Invalid = 0,
    UChar2 = 1,
    UChar3 = 2,
    UChar4 = 3,
    Char2 = 4,
    Char3 = 5,
    Char4 = 6,
    UChar2Normalized = 7,
    UChar3Normalized = 8,
    UChar4Normalized = 9,
    Char2Normalized = 10,
    Char3Normalized = 11,
    Char4Normalized = 12,
    UShort2 = 13,
    UShort3 = 14,
    UShort4 = 15,
    Short2 = 16,
    Short3 = 17,
    Short4 = 18,
    UShort2Normalized = 19,
    UShort3Normalized = 20,
    UShort4Normalized = 21,
    Short2Normalized = 22,
    Short3Normalized = 23,
    Short4Normalized = 24,
    Half2 = 25,
    Half3 = 26,
    Half4 = 27,
    Float = 28,
    Float2 = 29,
    Float3 = 30,
    Float4 = 31,
    Int = 32,
    Int2 = 33,
    Int3 = 34,
    Int4 = 35,
    UInt = 36,
    UInt2 = 37,
    UInt3 = 38,
    UInt4 = 39,
    Int1010102Normalized = 40,
    UInt1010102Normalized = 41,
    UChar4NormalizedBgra = 42,
    UChar = 45,
    Char = 46,
    UCharNormalized = 47,
    CharNormalized = 48,
    UShort = 49,
    Short = 50,
    UShortNormalized = 51,
    ShortNormalized = 52,
    Half = 53,
    FloatRg11B10 = 54,
    FloatRgb9E5 = 55,
}

/// Sentinel stride for `VertexBufferLayoutDesc::stride` mapping to `MTLBufferLayoutStrideDynamic`.
pub const MT4_VERTEX_BUFFER_STRIDE_DYNAMIC: u32 = u32::MAX;

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4VertexStepFunction {
    Constant = 0,
    PerVertex = 1,
    PerInstance = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4PrimitiveTopologyClass {
    Unspecified = 0,
    Point = 1,
    Line = 2,
    Triangle = 3,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4SamplerFilter {
    Nearest = 0,
    Linear = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4SamplerMipFilter {
    NotMipmapped = 0,
    Nearest = 1,
    Linear = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4SamplerAddressMode {
    ClampToEdge = 0,
    MirrorClampToEdge = 1,
    Repeat = 2,
    MirrorRepeat = 3,
    ClampToZero = 4,
    ClampToBorderColor = 5,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4CounterHeapType {
    Invalid = 0,
    Timestamp = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4TimestampGranularity {
    Relaxed = 0,
    Precise = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4VisibilityResultMode {
    Disabled = 0,
    Boolean = 1,
    Counting = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4VisibilityResultType {
    Reset = 0,
    Accumulate = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4HeapType {
    Automatic = 0,
    Placement = 1,
    Sparse = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4CpuCacheMode {
    DefaultCache = 0,
    WriteCombined = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Mt4HazardTrackingMode {
    Default = 0,
    Untracked = 1,
    Tracked = 2,
}

#[derive(Clone, Debug)]
pub struct HeapDescriptor {
    pub size: u64,
    pub storage_mode: Mt4StorageMode,
    pub cpu_cache_mode: Mt4CpuCacheMode,
    pub hazard_tracking_mode: Mt4HazardTrackingMode,
    pub heap_type: Mt4HeapType,
}

impl Default for HeapDescriptor {
    fn default() -> Self {
        Self {
            size: 65536,
            storage_mode: Mt4StorageMode::Private,
            cpu_cache_mode: Mt4CpuCacheMode::DefaultCache,
            hazard_tracking_mode: Mt4HazardTrackingMode::Default,
            heap_type: Mt4HeapType::Placement,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct Mt4RenderEncoderOptions(pub u32);

impl Mt4RenderEncoderOptions {
    pub const NONE: Self = Self(MT4_RENDER_ENCODER_NONE);
    pub const SUSPENDING: Self = Self(MT4_RENDER_ENCODER_SUSPENDING);
    pub const RESUMING: Self = Self(MT4_RENDER_ENCODER_RESUMING);
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Mt4SerializerConfig(pub u32);

impl Mt4SerializerConfig {
    pub const CAPTURE_DESCRIPTORS: Self = Self(MT4_SERIALIZER_CAPTURE_DESCRIPTORS);
    pub const CAPTURE_BINARIES: Self = Self(MT4_SERIALIZER_CAPTURE_BINARIES);
}

impl BitOr for Mt4SerializerConfig {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[derive(Clone, Debug)]
pub struct TextureDescriptor {
    pub texture_type: Mt4TextureType,
    pub pixel_format: Mt4PixelFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mipmap_level_count: u32,
    pub sample_count: u32,
    pub array_length: u32,
    pub storage_mode: Mt4StorageMode,
    pub usage: Mt4TextureUsage,
}

impl Default for TextureDescriptor {
    fn default() -> Self {
        Self {
            texture_type: Mt4TextureType::D2,
            pixel_format: Mt4PixelFormat::RGBA8_UNORM,
            width: 1,
            height: 1,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: 1,
            array_length: 1,
            storage_mode: Mt4StorageMode::Private,
            usage: Mt4TextureUsage::SHADER_READ,
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub enum Mt4SamplerBorderColor {
    #[default]
    TransparentBlack = 0,
    OpaqueBlack = 1,
    OpaqueWhite = 2,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Mt4TextureSwizzle {
    Zero = 0,
    One = 1,
    Red = 2,
    Green = 3,
    Blue = 4,
    Alpha = 5,
}

#[derive(Clone, Debug)]
pub struct SamplerDescriptor {
    pub min_filter: Mt4SamplerFilter,
    pub mag_filter: Mt4SamplerFilter,
    pub mip_filter: Mt4SamplerMipFilter,
    pub s_address_mode: Mt4SamplerAddressMode,
    pub t_address_mode: Mt4SamplerAddressMode,
    pub r_address_mode: Mt4SamplerAddressMode,
    pub max_anisotropy: u32,
    pub compare_function: Mt4CompareFunction,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub border_color: Mt4SamplerBorderColor,
    pub support_argument_buffers: bool,
}

impl Default for SamplerDescriptor {
    fn default() -> Self {
        Self {
            min_filter: Mt4SamplerFilter::Linear,
            mag_filter: Mt4SamplerFilter::Linear,
            mip_filter: Mt4SamplerMipFilter::NotMipmapped,
            s_address_mode: Mt4SamplerAddressMode::ClampToEdge,
            t_address_mode: Mt4SamplerAddressMode::ClampToEdge,
            r_address_mode: Mt4SamplerAddressMode::ClampToEdge,
            max_anisotropy: 1,
            compare_function: Mt4CompareFunction::Never,
            lod_min_clamp: 0.0,
            lod_max_clamp: f32::MAX,
            border_color: Mt4SamplerBorderColor::TransparentBlack,
            support_argument_buffers: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ArgumentTableDescriptor {
    pub max_buffer_bind_count: u32,
    pub max_texture_bind_count: u32,
    pub max_sampler_state_bind_count: u32,
    pub initialize_bindings: bool,
    pub support_attribute_strides: bool,
    pub label: Option<String>,
}

impl Default for ArgumentTableDescriptor {
    fn default() -> Self {
        Self {
            max_buffer_bind_count: 31,
            max_texture_bind_count: 128,
            max_sampler_state_bind_count: 16,
            initialize_bindings: true,
            support_attribute_strides: true,
            label: None,
        }
    }
}
