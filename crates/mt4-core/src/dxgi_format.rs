//! Mapping from DXGI_FORMAT and D3D12 pipeline enums to `mt4-hal` Metal 4 enums.

use mt4_hal::{
    Mt4BlendFactor, Mt4BlendOperation, Mt4CompareFunction, Mt4CullMode, Mt4PixelFormat,
    Mt4PrimitiveTopologyClass, Mt4PrimitiveType, Mt4SamplerAddressMode, Mt4SamplerFilter,
    Mt4SamplerMipFilter, Mt4TriangleFillMode, Mt4VertexFormat,
};

pub fn dxgi_to_mt4_pixel_format(dxgi: u32) -> Option<Mt4PixelFormat> {
    match dxgi {
        0 => Some(Mt4PixelFormat::INVALID),
        1 | 2 => Some(Mt4PixelFormat::RGBA32_FLOAT), // R32G32B32A32_TYPELESS / FLOAT
        3 => Some(Mt4PixelFormat::RGBA32_UINT),      // R32G32B32A32_UINT
        4 => Some(Mt4PixelFormat::RGBA32_SINT),      // R32G32B32A32_SINT
        9 | 10 => Some(Mt4PixelFormat::RGBA16_FLOAT), // R16G16B16A16_TYPELESS / FLOAT
        11 => Some(Mt4PixelFormat::RGBA16_UNORM),    // R16G16B16A16_UNORM
        12 => Some(Mt4PixelFormat::RGBA16_UINT),     // R16G16B16A16_UINT
        13 => Some(Mt4PixelFormat::RGBA16_SNORM),    // R16G16B16A16_SNORM
        14 => Some(Mt4PixelFormat::RGBA16_SINT),     // R16G16B16A16_SINT
        15 | 16 => Some(Mt4PixelFormat::RG32_FLOAT), // R32G32_TYPELESS / FLOAT
        17 => Some(Mt4PixelFormat::RG32_UINT),       // R32G32_UINT
        18 => Some(Mt4PixelFormat::RG32_SINT),       // R32G32_SINT
        19..=21 => Some(Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8), // R32G8X24_TYPELESS / D32_FLOAT_S8X24_UINT / R32_FLOAT_X8X24_TYPELESS
        22 => Some(Mt4PixelFormat::X32_STENCIL8),    // X32_TYPELESS_G8X24_UINT
        23 | 24 => Some(Mt4PixelFormat::RGB10A2_UNORM), // R10G10B10A2_TYPELESS / UNORM
        25 => Some(Mt4PixelFormat::RGB10A2_UINT),    // R10G10B10A2_UINT
        26 => Some(Mt4PixelFormat::RG11B10_FLOAT),   // R11G11B10_FLOAT
        27 | 28 => Some(Mt4PixelFormat::RGBA8_UNORM), // R8G8B8A8_TYPELESS / UNORM
        29 => Some(Mt4PixelFormat::RGBA8_UNORM_SRGB), // R8G8B8A8_UNORM_SRGB
        30 => Some(Mt4PixelFormat::RGBA8_UINT),      // R8G8B8A8_UINT
        31 => Some(Mt4PixelFormat::RGBA8_SNORM),     // R8G8B8A8_SNORM
        32 => Some(Mt4PixelFormat::RGBA8_SINT),      // R8G8B8A8_SINT
        33 | 34 => Some(Mt4PixelFormat::RG16_FLOAT), // R16G16_TYPELESS / FLOAT
        35 => Some(Mt4PixelFormat::RG16_UNORM),      // R16G16_UNORM
        36 => Some(Mt4PixelFormat::RG16_UINT),       // R16G16_UINT
        37 => Some(Mt4PixelFormat::RG16_SNORM),      // R16G16_SNORM
        38 => Some(Mt4PixelFormat::RG16_SINT),       // R16G16_SINT
        39..=41 => Some(Mt4PixelFormat::DEPTH32_FLOAT), // R32_TYPELESS / D32_FLOAT / R32_FLOAT
        42 => Some(Mt4PixelFormat::R32_UINT),
        43 => Some(Mt4PixelFormat::R32_SINT),
        44..=46 => Some(Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8), // R24G8_TYPELESS / D24_UNORM_S8_UINT / R24_UNORM_X8_TYPELESS
        47 => Some(Mt4PixelFormat::X32_STENCIL8),    // X24_TYPELESS_G8_UINT
        48 | 49 => Some(Mt4PixelFormat::RG8_UNORM),  // R8G8_TYPELESS / UNORM
        50 => Some(Mt4PixelFormat::RG8_UINT),        // R8G8_UINT
        51 => Some(Mt4PixelFormat::RG8_SNORM),       // R8G8_SNORM
        52 => Some(Mt4PixelFormat::RG8_SINT),        // R8G8_SINT
        53 | 54 => Some(Mt4PixelFormat::R16_FLOAT),  // R16_TYPELESS / FLOAT
        55 => Some(Mt4PixelFormat::DEPTH16_UNORM),   // D16_UNORM
        56 => Some(Mt4PixelFormat::R16_UNORM),       // R16_UNORM
        57 => Some(Mt4PixelFormat::R16_UINT),        // R16_UINT
        58 => Some(Mt4PixelFormat::R16_SNORM),       // R16_SNORM
        59 => Some(Mt4PixelFormat::R16_SINT),        // R16_SINT
        60 | 61 => Some(Mt4PixelFormat::R8_UNORM),   // R8_TYPELESS / UNORM
        62 => Some(Mt4PixelFormat::R8_UINT),         // R8_UINT
        63 => Some(Mt4PixelFormat::R8_SNORM),        // R8_SNORM
        64 => Some(Mt4PixelFormat::R8_SINT),         // R8_SINT
        65 => Some(Mt4PixelFormat::A8_UNORM),        // A8_UNORM
        67 => Some(Mt4PixelFormat::RGB9E5_FLOAT),    // R9G9B9E5_SHAREDEXP
        70 | 71 => Some(Mt4PixelFormat::BC1_RGBA),   // BC1_TYPELESS / BC1_UNORM
        72 => Some(Mt4PixelFormat::BC1_RGBA_SRGB),   // BC1_UNORM_SRGB
        73 | 74 => Some(Mt4PixelFormat::BC2_RGBA),   // BC2_TYPELESS / BC2_UNORM
        75 => Some(Mt4PixelFormat::BC2_RGBA_SRGB),   // BC2_UNORM_SRGB
        76 | 77 => Some(Mt4PixelFormat::BC3_RGBA),   // BC3_TYPELESS / BC3_UNORM
        78 => Some(Mt4PixelFormat::BC3_RGBA_SRGB),   // BC3_UNORM_SRGB
        79 | 80 => Some(Mt4PixelFormat::BC4_R_UNORM), // BC4_TYPELESS / BC4_UNORM
        81 => Some(Mt4PixelFormat::BC4_R_SNORM),     // BC4_SNORM
        82 | 83 => Some(Mt4PixelFormat::BC5_RG_UNORM), // BC5_TYPELESS / BC5_UNORM
        84 => Some(Mt4PixelFormat::BC5_RG_SNORM),    // BC5_SNORM
        87 | 88 | 90 => Some(Mt4PixelFormat::BGRA8_UNORM), // B8G8R8A8_UNORM / B8G8R8X8_UNORM / TYPELESS
        91 | 93 => Some(Mt4PixelFormat::BGRA8_UNORM_SRGB), // B8G8R8A8_UNORM_SRGB / B8G8R8X8_UNORM_SRGB
        94 | 95 => Some(Mt4PixelFormat::BC6H_RGB_UFLOAT), // BC6H_TYPELESS / UF16
        96 => Some(Mt4PixelFormat::BC6H_RGB_FLOAT),  // BC6H_SF16
        97 | 98 => Some(Mt4PixelFormat::BC7_RGBA_UNORM), // BC7_TYPELESS / UNORM
        99 => Some(Mt4PixelFormat::BC7_RGBA_UNORM_SRGB), // BC7_UNORM_SRGB
        _ => None,
    }
}

pub fn dxgi_to_mt4_color_format(dxgi: u32) -> Option<Mt4PixelFormat> {
    match dxgi {
        39 | 41 => Some(Mt4PixelFormat::R32_FLOAT),
        _ => dxgi_to_mt4_pixel_format(dxgi),
    }
}

pub fn dxgi_to_mt4_depth_format(dxgi: u32) -> Option<Mt4PixelFormat> {
    match dxgi {
        19 | 20 | 21 | 22 | 44 | 45 | 46 | 47 => Some(Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8),
        39..=41 => Some(Mt4PixelFormat::DEPTH32_FLOAT),
        53 | 55 | 56 => Some(Mt4PixelFormat::DEPTH16_UNORM),
        _ => dxgi_to_mt4_pixel_format(dxgi),
    }
}

pub fn mt4_format_is_depth(fmt: Mt4PixelFormat) -> bool {
    matches!(
        fmt,
        Mt4PixelFormat::DEPTH16_UNORM
            | Mt4PixelFormat::DEPTH32_FLOAT
            | Mt4PixelFormat::DEPTH24_UNORM_STENCIL8
            | Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8
    )
}

pub fn mt4_format_has_stencil(fmt: Mt4PixelFormat) -> bool {
    matches!(
        fmt,
        Mt4PixelFormat::DEPTH24_UNORM_STENCIL8
            | Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8
            | Mt4PixelFormat::STENCIL8
            | Mt4PixelFormat::X32_STENCIL8
    )
}

pub fn mt4_format_is_integer(fmt: Mt4PixelFormat) -> bool {
    matches!(
        fmt.0,
        13 | 14 | 23 | 24 | 33 | 34 | 53 | 54 | 63 | 64 | 73 | 74 | 91 | 103 | 104 | 113 | 114 | 123 | 124
    )
}

/// Returns `(min, max)` bounds if `fmt` is an integer pixel format (UINT/SINT) so
/// D3D12 float `ClearRenderTargetView` colors are truncated and clamped cleanly.
pub fn mt4_format_integer_clear_bounds(fmt: Mt4PixelFormat) -> Option<(f64, f64)> {
    match fmt {
        Mt4PixelFormat::R8_UINT | Mt4PixelFormat::RG8_UINT | Mt4PixelFormat::RGBA8_UINT => {
            Some((0.0, 255.0))
        }
        Mt4PixelFormat::R8_SINT | Mt4PixelFormat::RG8_SINT | Mt4PixelFormat::RGBA8_SINT => {
            Some((-128.0, 127.0))
        }
        Mt4PixelFormat::R16_UINT | Mt4PixelFormat::RG16_UINT | Mt4PixelFormat::RGBA16_UINT => {
            Some((0.0, 65535.0))
        }
        Mt4PixelFormat::R16_SINT | Mt4PixelFormat::RG16_SINT | Mt4PixelFormat::RGBA16_SINT => {
            Some((-32768.0, 32767.0))
        }
        Mt4PixelFormat::RGB10A2_UINT => Some((0.0, 1023.0)),
        Mt4PixelFormat::R32_UINT | Mt4PixelFormat::RG32_UINT | Mt4PixelFormat::RGBA32_UINT => {
            Some((0.0, u32::MAX as f64))
        }
        Mt4PixelFormat::R32_SINT | Mt4PixelFormat::RG32_SINT | Mt4PixelFormat::RGBA32_SINT => {
            Some((i32::MIN as f64, i32::MAX as f64))
        }
        _ => None,
    }
}

pub fn mt4_integer_to_same_width_float(fmt: Mt4PixelFormat) -> Option<Mt4PixelFormat> {
    match fmt {
        Mt4PixelFormat::R8_UINT | Mt4PixelFormat::R8_SINT => Some(Mt4PixelFormat::R8_UNORM),
        Mt4PixelFormat::R16_UINT | Mt4PixelFormat::R16_SINT => Some(Mt4PixelFormat::R16_FLOAT),
        Mt4PixelFormat::RG8_UINT | Mt4PixelFormat::RG8_SINT => Some(Mt4PixelFormat::RG8_UNORM),
        Mt4PixelFormat::R32_UINT | Mt4PixelFormat::R32_SINT => Some(Mt4PixelFormat::R32_FLOAT),
        Mt4PixelFormat::RG16_UINT | Mt4PixelFormat::RG16_SINT => Some(Mt4PixelFormat::RG16_FLOAT),
        Mt4PixelFormat::RGBA8_UINT | Mt4PixelFormat::RGBA8_SINT => Some(Mt4PixelFormat::RGBA8_UNORM),
        Mt4PixelFormat::RGB10A2_UINT => Some(Mt4PixelFormat::RGB10A2_UNORM),
        Mt4PixelFormat::RG32_UINT | Mt4PixelFormat::RG32_SINT => Some(Mt4PixelFormat::RG32_FLOAT),
        Mt4PixelFormat::RGBA16_UINT | Mt4PixelFormat::RGBA16_SINT => Some(Mt4PixelFormat::RGBA16_FLOAT),
        Mt4PixelFormat::RGBA32_UINT | Mt4PixelFormat::RGBA32_SINT => Some(Mt4PixelFormat::RGBA32_FLOAT),
        _ => None,
    }
}

/// Returns `(block_width, block_height, bytes_per_block_or_pixel)`.
pub fn dxgi_block_info(dxgi: u32) -> (u32, u32, u32) {
    match dxgi {
        70..=72 | 79..=81 => (4, 4, 8),               // BC1, BC4
        73..=78 | 82..=84 | 94..=99 => (4, 4, 16),    // BC2, BC3, BC5, BC6H, BC7
        _ => (1, 1, dxgi_bytes_per_pixel(dxgi)),
    }
}

pub fn dxgi_bytes_per_pixel(dxgi: u32) -> u32 {
    match dxgi {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        87..=93 => 4,
        _ => 4,
    }
}

pub fn dxgi_to_mt4_vertex_format(dxgi: u32) -> Option<(Mt4VertexFormat, u32)> {
    match dxgi {
        2 => Some((Mt4VertexFormat::Float4, 16)), // R32G32B32A32_FLOAT
        3 => Some((Mt4VertexFormat::UInt4, 16)),  // R32G32B32A32_UINT
        6 => Some((Mt4VertexFormat::Float3, 12)), // R32G32B32_FLOAT
        7 => Some((Mt4VertexFormat::UInt3, 12)),  // R32G32B32_UINT
        16 => Some((Mt4VertexFormat::Float2, 8)), // R32G32_FLOAT
        17 => Some((Mt4VertexFormat::UInt2, 8)),  // R32G32_UINT
        28 => Some((Mt4VertexFormat::UChar4Normalized, 4)), // R8G8B8A8_UNORM
        41 => Some((Mt4VertexFormat::Float, 4)),  // R32_FLOAT
        42 => Some((Mt4VertexFormat::UInt, 4)),   // R32_UINT
        _ => None,
    }
}

pub fn d3d12_blend_to_mt4(b: u32) -> Mt4BlendFactor {
    match b {
        1 => Mt4BlendFactor::Zero,
        2 => Mt4BlendFactor::One,
        3 => Mt4BlendFactor::SourceColor,
        4 => Mt4BlendFactor::OneMinusSourceColor,
        5 => Mt4BlendFactor::SourceAlpha,
        6 => Mt4BlendFactor::OneMinusSourceAlpha,
        7 => Mt4BlendFactor::DestinationAlpha,
        8 => Mt4BlendFactor::OneMinusDestinationAlpha,
        9 => Mt4BlendFactor::DestinationColor,
        10 => Mt4BlendFactor::OneMinusDestinationColor,
        11 => Mt4BlendFactor::SourceAlphaSaturated,
        14 => Mt4BlendFactor::BlendColor,
        15 => Mt4BlendFactor::OneMinusBlendColor,
        _ => Mt4BlendFactor::One,
    }
}

pub fn d3d12_blend_op_to_mt4(op: u32) -> Mt4BlendOperation {
    match op {
        1 => Mt4BlendOperation::Add,
        2 => Mt4BlendOperation::Subtract,
        3 => Mt4BlendOperation::ReverseSubtract,
        4 => Mt4BlendOperation::Min,
        5 => Mt4BlendOperation::Max,
        _ => Mt4BlendOperation::Add,
    }
}

pub fn d3d12_cull_to_mt4(c: u32) -> Mt4CullMode {
    match c {
        1 => Mt4CullMode::None,
        2 => Mt4CullMode::Front,
        3 => Mt4CullMode::Back,
        _ => Mt4CullMode::Back,
    }
}

pub fn d3d12_fill_to_mt4(f: u32) -> Mt4TriangleFillMode {
    match f {
        2 => Mt4TriangleFillMode::Lines,
        3 => Mt4TriangleFillMode::Fill,
        _ => Mt4TriangleFillMode::Fill,
    }
}

pub fn d3d12_cmp_to_mt4(c: u32) -> Mt4CompareFunction {
    match c {
        1 => Mt4CompareFunction::Never,
        2 => Mt4CompareFunction::Less,
        3 => Mt4CompareFunction::Equal,
        4 => Mt4CompareFunction::LessEqual,
        5 => Mt4CompareFunction::Greater,
        6 => Mt4CompareFunction::NotEqual,
        7 => Mt4CompareFunction::GreaterEqual,
        8 => Mt4CompareFunction::Always,
        _ => Mt4CompareFunction::Less,
    }
}

pub fn d3d12_topology_type_to_mt4(t: u32) -> Mt4PrimitiveTopologyClass {
    match t {
        1 => Mt4PrimitiveTopologyClass::Point,
        2 => Mt4PrimitiveTopologyClass::Line,
        3 => Mt4PrimitiveTopologyClass::Triangle,
        _ => Mt4PrimitiveTopologyClass::Triangle,
    }
}

pub fn d3d12_topology_to_mt4(t: u32) -> Mt4PrimitiveType {
    match t {
        1 => Mt4PrimitiveType::Point,
        2 => Mt4PrimitiveType::Line,
        3 => Mt4PrimitiveType::LineStrip,
        4 => Mt4PrimitiveType::Triangle,
        5 => Mt4PrimitiveType::TriangleStrip,
        _ => Mt4PrimitiveType::Triangle,
    }
}

pub fn d3d12_address_mode_to_mt4(m: u32) -> Mt4SamplerAddressMode {
    match m {
        1 => Mt4SamplerAddressMode::Repeat,
        2 => Mt4SamplerAddressMode::MirrorRepeat,
        3 => Mt4SamplerAddressMode::ClampToEdge,
        4 => Mt4SamplerAddressMode::ClampToBorderColor,
        5 => Mt4SamplerAddressMode::MirrorClampToEdge,
        _ => Mt4SamplerAddressMode::ClampToEdge,
    }
}

pub fn d3d12_filter_to_mt4(
    filter: u32,
) -> (Mt4SamplerFilter, Mt4SamplerFilter, Mt4SamplerMipFilter, bool) {
    let min = if (filter & 0x10) != 0 {
        Mt4SamplerFilter::Linear
    } else {
        Mt4SamplerFilter::Nearest
    };
    let mag = if (filter & 0x4) != 0 {
        Mt4SamplerFilter::Linear
    } else {
        Mt4SamplerFilter::Nearest
    };
    let mip = if (filter & 0x1) != 0 {
        Mt4SamplerMipFilter::Linear
    } else {
        Mt4SamplerMipFilter::Nearest
    };
    let is_cmp = (filter & 0x80) != 0;
    (min, mag, mip, is_cmp)
}
