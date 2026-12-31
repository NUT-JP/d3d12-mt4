//! D3D12 committed resources (buffers & textures) backed by Metal 4 objects.

use core::any::Any;
use std::sync::Arc;

use mt4_hal::{
    Mt4Allocation, Mt4Buffer, Mt4Device, Mt4PixelFormat, Mt4ResourceOptions, Mt4StorageMode,
    Mt4Texture, Mt4TextureType, Mt4TextureUsage, TextureDescriptor,
};
use mt4_ir::{ResourceKind, ResourceLayoutInfo};
use mt4_wire::{
    UnixCreateCommittedResourceArgs, UnixCreatePlacedResourceArgs,
    UnixGetResourceAllocationInfoArgs,
};

use crate::dxgi_format::{
    dxgi_block_info, dxgi_to_mt4_color_format, dxgi_to_mt4_depth_format,
};
use crate::heap::{
    HeapState, D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
};
use crate::status::{Mt4Error, Mt4Result};

pub const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
pub const D3D12_HEAP_TYPE_UPLOAD: u32 = 2;
pub const D3D12_HEAP_TYPE_READBACK: u32 = 3;
pub const D3D12_HEAP_TYPE_CUSTOM: u32 = 4;

pub const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

pub const D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH: u32 = 0x200;

pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
pub const D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE: u32 = 0x8;
pub const D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS: u32 = 0x20;

pub enum ResourceBacking {
    Buffer {
        buffer: Mt4Buffer,
        gpu_va: u64,
        cpu_ptr_raw: usize,
        len: u64,
    },
    Texture {
        texture: Mt4Texture,
        width: u32,
        height: u32,
        depth_or_array: u16,
        mip_levels: u16,
        sample_count: u32,
        dxgi_format: u32,
        mt4_format: Mt4PixelFormat,
        dimension: u32,
    },
}

pub struct ResourceState {
    pub heap_type: u32,
    pub resource_flags: u32,
    pub backing: ResourceBacking,
    pub parent_heap: Option<Arc<HeapState>>,
}

unsafe impl Send for ResourceState {}
unsafe impl Sync for ResourceState {}

pub const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
pub const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
pub const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x10;
pub const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x20;
pub const D3D12_RESOURCE_STATE_STREAM_OUT: u32 = 0x100;
pub const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;
pub const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x1000;
pub const D3D12_RESOURCE_STATE_GENERIC_READ: u32 = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800;

fn validate_initial_state(heap_type: u32, resource_flags: u32, initial_state: u32) -> Mt4Result<()> {
    const WRITE_STATES: u32 = D3D12_RESOURCE_STATE_RENDER_TARGET
        | D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        | D3D12_RESOURCE_STATE_DEPTH_WRITE
        | D3D12_RESOURCE_STATE_STREAM_OUT
        | D3D12_RESOURCE_STATE_COPY_DEST
        | D3D12_RESOURCE_STATE_RESOLVE_DEST;

    if (initial_state & WRITE_STATES) != 0 && initial_state.count_ones() > 1 {
        return Err(Mt4Error::InvalidArg(format!(
            "initial_state {initial_state:#x} combines write state with other states"
        )));
    }
    if (initial_state & D3D12_RESOURCE_STATE_RENDER_TARGET) != 0
        && (resource_flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) == 0
    {
        return Err(Mt4Error::InvalidArg(
            "D3D12_RESOURCE_STATE_RENDER_TARGET requires ALLOW_RENDER_TARGET".into(),
        ));
    }
    if (initial_state & (D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_DEPTH_READ)) != 0
        && (resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) == 0
    {
        return Err(Mt4Error::InvalidArg(
            "DEPTH_WRITE/DEPTH_READ initial state requires ALLOW_DEPTH_STENCIL".into(),
        ));
    }
    if (initial_state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS) != 0
        && (resource_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0
    {
        return Err(Mt4Error::InvalidArg(
            "UNORDERED_ACCESS initial state requires ALLOW_UNORDERED_ACCESS".into(),
        ));
    }
    if heap_type == D3D12_HEAP_TYPE_UPLOAD
        && (initial_state & !D3D12_RESOURCE_STATE_GENERIC_READ) != 0
    {
        return Err(Mt4Error::InvalidArg(format!(
            "UPLOAD heap invalid initial_state {initial_state:#x}"
        )));
    }
    if heap_type == D3D12_HEAP_TYPE_READBACK
        && initial_state != 0
        && initial_state != D3D12_RESOURCE_STATE_COPY_DEST
    {
        return Err(Mt4Error::InvalidArg(format!(
            "READBACK heap invalid initial_state {initial_state:#x}"
        )));
    }
    Ok(())
}

#[inline]
fn format_supports_texture_atomics(fmt: Mt4PixelFormat) -> bool {
    // (R32Uint=53, R32Sint=54, RG32Uint=103, RG32Sint=104).
    fmt == Mt4PixelFormat::R32_UINT || matches!(fmt.0, 54 | 103 | 104)
}

#[inline]
fn compute_max_mip_levels(dim: u32, width: u32, height: u32, depth: u32, sample_count: u32) -> u32 {
    if sample_count > 1 {
        return 1;
    }
    let max_dim = match dim {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => width,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => width.max(height),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => width.max(height).max(depth),
        _ => 1,
    };
    if max_dim == 0 {
        1
    } else {
        32 - max_dim.leading_zeros()
    }
}

type ValidatedTextureParams = (u32, u32, u16, u16, u32, Mt4TextureType, u32, u32);

fn validate_texture_params(
    dim: u32,
    width: u64,
    height: u32,
    depth_or_array_raw: u16,
    mip_levels_raw: u16,
    sample_count_raw: u32,
) -> Mt4Result<ValidatedTextureParams> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(Mt4Error::InvalidArg(format!(
            "invalid texture dimensions width={width} height={height}"
        )));
    }
    if dim == D3D12_RESOURCE_DIMENSION_TEXTURE1D && height != 1 {
        return Err(Mt4Error::InvalidArg(format!(
            "TEXTURE1D height must be 1, got {height}"
        )));
    }
    if depth_or_array_raw == 0 {
        return Err(Mt4Error::InvalidArg("depth_or_array_size must be > 0".into()));
    }
    if depth_or_array_raw > 2048 {
        return Err(Mt4Error::InvalidArg(format!(
            "texture depth/array size {depth_or_array_raw} exceeds 2048"
        )));
    }
    if sample_count_raw == 0 {
        return Err(Mt4Error::InvalidArg(
            "texture SampleDesc.Count must be >= 1".into(),
        ));
    }
    let sample_count = sample_count_raw;
    if !matches!(sample_count, 1 | 2 | 4 | 8) {
        return Err(Mt4Error::InvalidArg(format!(
            "unsupported sample_count {sample_count}"
        )));
    }
    if sample_count > 1 && dim != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err(Mt4Error::InvalidArg(
            "multisample only supported for TEXTURE2D".into(),
        ));
    }
    let w = width as u32;
    let d_for_mips = if dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        depth_or_array_raw as u32
    } else {
        1
    };
    let max_mips = compute_max_mip_levels(dim, w, height, d_for_mips, sample_count);
    if sample_count > 1 && mip_levels_raw > 1 {
        return Err(Mt4Error::InvalidArg(
            "multisampled texture cannot have mip_levels > 1".into(),
        ));
    }
    let mip_levels = if mip_levels_raw == 0 {
        max_mips as u16
    } else {
        (mip_levels_raw as u32).min(max_mips) as u16
    };
    let (texture_type, depth, array_length) = match dim {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if depth_or_array_raw > 1 {
                (Mt4TextureType::D1Array, 1, depth_or_array_raw as u32)
            } else {
                (Mt4TextureType::D1, 1, 1)
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            if sample_count > 1 {
                if depth_or_array_raw > 1 {
                    (Mt4TextureType::D2MultisampleArray, 1, depth_or_array_raw as u32)
                } else {
                    (Mt4TextureType::D2Multisample, 1, 1)
                }
            } else if depth_or_array_raw > 1 {
                (Mt4TextureType::D2Array, 1, depth_or_array_raw as u32)
            } else {
                (Mt4TextureType::D2, 1, 1)
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            (Mt4TextureType::D3, depth_or_array_raw as u32, 1)
        }
        _ => unreachable!(),
    };
    Ok((w, height, depth_or_array_raw, mip_levels, sample_count, texture_type, depth, array_length))
}

impl ResourceState {
    pub fn create_committed(
        device: &Mt4Device,
        args: &UnixCreateCommittedResourceArgs,
    ) -> Mt4Result<Self> {
        let storage_mode = match args.heap_type {
            D3D12_HEAP_TYPE_DEFAULT => Mt4StorageMode::Private,
            D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK | D3D12_HEAP_TYPE_CUSTOM => {
                Mt4StorageMode::Shared
            }
            other => {
                return Err(Mt4Error::InvalidArg(format!("invalid heap_type {other}")));
            }
        };
        if (args.heap_flags & D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH) != 0
            && args.heap_type != D3D12_HEAP_TYPE_CUSTOM
        {
            return Err(Mt4Error::InvalidArg(
                "D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH is only valid on CUSTOM WRITE_BACK L0 heaps"
                    .into(),
            ));
        }
        validate_initial_state(args.heap_type, args.resource_flags, args.initial_state)?;

        match args.dimension {
            D3D12_RESOURCE_DIMENSION_BUFFER => {
                if args.width == 0 {
                    return Err(Mt4Error::InvalidArg(
                        "CreateCommittedResource buffer width must be > 0".into(),
                    ));
                }
                if args.height != 1 || args.depth_or_array_size != 1 || args.mip_levels > 1 {
                    return Err(Mt4Error::InvalidArg(
                        "buffer must have height=1, depth_or_array=1, mip_levels<=1".into(),
                    ));
                }
                if args.alignment != 0 && args.alignment != 65536 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "invalid buffer alignment {}",
                        args.alignment
                    )));
                }
                if args.has_clear_value != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "CreateCommittedResource buffer cannot specify pOptimizedClearValue".into(),
                    ));
                }
                if (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS))
                    != 0
                {
                    return Err(Mt4Error::InvalidArg(
                        "buffer has invalid resource flags (DS/SIMULTANEOUS_ACCESS)".into(),
                    ));
                }
                if (args.heap_type == D3D12_HEAP_TYPE_UPLOAD
                    || args.heap_type == D3D12_HEAP_TYPE_READBACK)
                    && (args.resource_flags
                        & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                            | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
                        != 0
                {
                    return Err(Mt4Error::InvalidArg(
                        "buffer on UPLOAD/READBACK heap cannot have ALLOW_UNORDERED_ACCESS or ALLOW_RENDER_TARGET".into(),
                    ));
                }
                let len = args.width;
                let opts = match storage_mode {
                    Mt4StorageMode::Shared => Mt4ResourceOptions::STORAGE_MODE_SHARED,
                    _ => Mt4ResourceOptions::STORAGE_MODE_PRIVATE,
                };
                // Pad underlying Metal allocation to 256B so linear/texture-buffer views always fit alignment.
                let alloc_len = len
                    .max(16)
                    .checked_next_multiple_of(256)
                    .ok_or_else(|| Mt4Error::InvalidArg("buffer size overflow".into()))?;
                let buffer = device.new_buffer(alloc_len, opts)?;
                let gpu_va = buffer.gpu_address();
                let cpu_ptr_raw = if storage_mode == Mt4StorageMode::Shared {
                    buffer.cpu_ptr().map_or(0, |p| p as usize)
                } else {
                    0
                };
                Ok(Self {
                    heap_type: args.heap_type,
                    resource_flags: args.resource_flags,
                    backing: ResourceBacking::Buffer {
                        buffer,
                        gpu_va,
                        cpu_ptr_raw,
                        len,
                    },
                    parent_heap: None,
                })
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                if args.heap_type == D3D12_HEAP_TYPE_UPLOAD
                    || args.heap_type == D3D12_HEAP_TYPE_READBACK
                {
                    return Err(Mt4Error::InvalidArg(
                        "textures cannot be created on UPLOAD or READBACK heaps".into(),
                    ));
                }
                let is_rt_ds = (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    != 0;
                if args.has_clear_value != 0 && !is_rt_ds {
                    return Err(Mt4Error::InvalidArg(
                        "pOptimizedClearValue only allowed for RT or DS textures".into(),
                    ));
                }
                let (w, h, depth_or_array, mip_levels, sample_count, texture_type, depth, array_length) =
                    validate_texture_params(
                        args.dimension,
                        args.width,
                        args.height,
                        args.depth_or_array_size,
                        args.mip_levels,
                        args.sample_count,
                    )?;
                let (bw, bh, bpp) = dxgi_block_info(args.format);
                if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && bw > 1 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "block-compressed format {} unsupported for TEXTURE1D",
                        args.format
                    )));
                }
                if args.alignment == 4096 {
                    // D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: only valid for non-MSAA textures <= 64 KB.
                    let est_blocks = w.div_ceil(bw) as u64
                        * h.div_ceil(bh) as u64
                        * (depth_or_array as u64);
                    let est_bytes = est_blocks.saturating_mul(bpp as u64);
                    if sample_count > 1 || est_bytes > 65536 {
                        return Err(Mt4Error::InvalidArg(format!(
                            "texture {w}x{h}x{depth_or_array} est={est_bytes}B too large for 4KB small alignment"
                        )));
                    }
                } else if args.alignment != 0
                    && args.alignment != 65536
                    && args.alignment != 4_194_304
                {
                    return Err(Mt4Error::InvalidArg(format!(
                        "invalid texture alignment {}",
                        args.alignment
                    )));
                }
                let mt4_format = if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
                {
                    dxgi_to_mt4_depth_format(args.format)
                } else {
                    dxgi_to_mt4_color_format(args.format)
                }
                .filter(|&f| f != Mt4PixelFormat::INVALID)
                .ok_or_else(|| {
                    Mt4Error::InvalidArg(format!("unsupported DXGI_FORMAT {}", args.format))
                })?;

                let mut usage = Mt4TextureUsage::PIXEL_FORMAT_VIEW;
                if (args.resource_flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0 {
                    usage = usage | Mt4TextureUsage::SHADER_READ;
                }
                if (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    != 0
                {
                    usage = usage | Mt4TextureUsage::RENDER_TARGET;
                }
                if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                    usage = usage | Mt4TextureUsage::SHADER_WRITE;
                    if format_supports_texture_atomics(mt4_format) {
                        usage = usage | Mt4TextureUsage::SHADER_ATOMIC;
                    }
                }

                let desc = TextureDescriptor {
                    texture_type,
                    pixel_format: mt4_format,
                    width: w,
                    height: h,
                    depth,
                    mipmap_level_count: mip_levels as u32,
                    sample_count,
                    array_length,
                    storage_mode,
                    usage,
                };
                let texture = device.new_texture(&desc)?;
                Ok(Self {
                    heap_type: args.heap_type,
                    resource_flags: args.resource_flags,
                    backing: ResourceBacking::Texture {
                        texture,
                        width: desc.width,
                        height: desc.height,
                        depth_or_array,
                        mip_levels,
                        sample_count,
                        dxgi_format: args.format,
                        mt4_format,
                        dimension: args.dimension,
                    },
                    parent_heap: None,
                })
            }
            other => Err(Mt4Error::InvalidArg(format!(
                "invalid resource dimension {other}"
            ))),
        }
    }

    pub fn create_placed(
        device: &Mt4Device,
        heap: &Arc<HeapState>,
        args: &UnixCreatePlacedResourceArgs,
    ) -> Mt4Result<Self> {
        let storage_mode = heap.storage_mode;
        match args.dimension {
            D3D12_RESOURCE_DIMENSION_BUFFER => {
                if (heap.heap_flags & D3D12_HEAP_FLAG_DENY_BUFFERS) != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "CreatePlacedResource buffer denied by D3D12_HEAP_FLAG_DENY_BUFFERS".into(),
                    ));
                }
                if args.width == 0 {
                    return Err(Mt4Error::InvalidArg(
                        "CreatePlacedResource buffer width must be > 0".into(),
                    ));
                }
                if args.has_clear_value != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "CreatePlacedResource buffer cannot specify pOptimizedClearValue".into(),
                    ));
                }
                if (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS))
                    != 0
                {
                    return Err(Mt4Error::InvalidArg(
                        "placed buffer has invalid resource flags (DS/SIMULTANEOUS_ACCESS)"
                            .into(),
                    ));
                }
                if (heap.heap_type == D3D12_HEAP_TYPE_UPLOAD
                    || heap.heap_type == D3D12_HEAP_TYPE_READBACK)
                    && (args.resource_flags
                        & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                            | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
                        != 0
                {
                    return Err(Mt4Error::InvalidArg(
                        "placed buffer on UPLOAD/READBACK heap cannot have ALLOW_UNORDERED_ACCESS or ALLOW_RENDER_TARGET"
                            .into(),
                    ));
                }
                if !args.heap_offset.is_multiple_of(65536) {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed buffer offset {:#x} not 64KB-aligned",
                        args.heap_offset
                    )));
                }
                let len = args.width;
                if args.heap_offset.saturating_add(len) > heap.size_in_bytes {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed buffer [{:#x}..{:#x}) exceeds logical heap size {:#x}",
                        args.heap_offset,
                        args.heap_offset.saturating_add(len),
                        heap.size_in_bytes
                    )));
                }
                let opts = match storage_mode {
                    Mt4StorageMode::Shared => Mt4ResourceOptions::STORAGE_MODE_SHARED,
                    _ => Mt4ResourceOptions::STORAGE_MODE_PRIVATE,
                };
                let sa = device.heap_buffer_size_and_align(len, opts);
                let align = sa.align.max(1);
                if !args.heap_offset.is_multiple_of(align) {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed buffer offset {:#x} not aligned to {:#x}",
                        args.heap_offset, align
                    )));
                }
                let req_size = sa.size.max(len);
                if args.heap_offset.saturating_add(req_size) > heap.hal.size() {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed buffer [{:#x}..{:#x}) exceeds heap size {:#x}",
                        args.heap_offset,
                        args.heap_offset.saturating_add(req_size),
                        heap.hal.size()
                    )));
                }
                let buffer = heap.hal.new_buffer_at_offset(len, opts, args.heap_offset)?;
                let gpu_va = buffer.gpu_address();
                let cpu_ptr_raw = if storage_mode == Mt4StorageMode::Shared {
                    buffer.cpu_ptr().map_or(0, |p| p as usize)
                } else {
                    0
                };
                Ok(Self {
                    heap_type: heap.heap_type,
                    resource_flags: args.resource_flags,
                    backing: ResourceBacking::Buffer {
                        buffer,
                        gpu_va,
                        cpu_ptr_raw,
                        len,
                    },
                    parent_heap: Some(heap.clone()),
                })
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                if args.width == 0 || args.height == 0 || args.width > u32::MAX as u64 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "CreatePlacedResource invalid texture dimensions width={} height={}",
                        args.width, args.height
                    )));
                }
                let is_rt_ds = (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    != 0;
                if is_rt_ds && (heap.heap_flags & D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES) != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "placed RT/DS texture denied by heap flags".into(),
                    ));
                }
                if !is_rt_ds && (heap.heap_flags & D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES) != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "placed non-RT/DS texture denied by heap flags".into(),
                    ));
                }

                if !is_rt_ds && args.has_clear_value != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "placed texture pOptimizedClearValue only allowed for RT/DS".into(),
                    ));
                }
                if heap.heap_type == D3D12_HEAP_TYPE_UPLOAD
                    || heap.heap_type == D3D12_HEAP_TYPE_READBACK
                {
                    return Err(Mt4Error::InvalidArg(
                        "placed textures cannot be on UPLOAD or READBACK heaps".into(),
                    ));
                }
                let (w, h, depth_or_array, mip_levels, sample_count, texture_type, depth, array_length) =
                    validate_texture_params(
                        args.dimension,
                        args.width,
                        args.height,
                        args.depth_or_array_size,
                        args.mip_levels,
                        args.sample_count,
                    )?;
                let effective_alignment = if args.alignment != 0 {
                    args.alignment
                } else if sample_count > 1 {
                    4_194_304
                } else {
                    65536
                };
                if effective_alignment > heap.alignment {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed texture alignment {:#x} exceeds heap alignment {:#x}",
                        effective_alignment, heap.alignment
                    )));
                }
                let (bw, bh, bpp) = dxgi_block_info(args.format);
                if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && bw > 1 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "block-compressed format {} unsupported for TEXTURE1D",
                        args.format
                    )));
                }
                if args.alignment == 4096 {
                    // D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: only valid for non-MSAA textures <= 64 KB.
                    let est_blocks = w.div_ceil(bw) as u64
                        * h.div_ceil(bh) as u64
                        * (depth_or_array as u64);
                    let est_bytes = est_blocks.saturating_mul(bpp as u64);
                    if sample_count > 1 || est_bytes > 65536 {
                        return Err(Mt4Error::InvalidArg(format!(
                            "texture {w}x{h}x{depth_or_array} est={est_bytes}B too large for 4KB small alignment"
                        )));
                    }
                } else if args.alignment != 0
                    && args.alignment != 65536
                    && args.alignment != 4_194_304
                {
                    return Err(Mt4Error::InvalidArg(format!(
                        "invalid texture alignment {}",
                        args.alignment
                    )));
                }
                let mt4_format = if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
                {
                    dxgi_to_mt4_depth_format(args.format)
                } else {
                    dxgi_to_mt4_color_format(args.format)
                }
                .filter(|&f| f != Mt4PixelFormat::INVALID)
                .ok_or_else(|| {
                    Mt4Error::InvalidArg(format!("unsupported DXGI_FORMAT {}", args.format))
                })?;

                let mut usage = Mt4TextureUsage::PIXEL_FORMAT_VIEW;
                if (args.resource_flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0 {
                    usage = usage | Mt4TextureUsage::SHADER_READ;
                }
                if (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    != 0
                {
                    usage = usage | Mt4TextureUsage::RENDER_TARGET;
                }
                if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                    usage = usage | Mt4TextureUsage::SHADER_WRITE;
                    if format_supports_texture_atomics(mt4_format) {
                        usage = usage | Mt4TextureUsage::SHADER_ATOMIC;
                    }
                }

                let desc = TextureDescriptor {
                    texture_type,
                    pixel_format: mt4_format,
                    width: w,
                    height: h,
                    depth,
                    mipmap_level_count: mip_levels as u32,
                    sample_count,
                    array_length,
                    storage_mode,
                    usage,
                };
                let sa = device.heap_texture_size_and_align(&desc);
                let align = sa.align.max(effective_alignment).max(1);
                if !args.heap_offset.is_multiple_of(align) {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed texture offset {:#x} not aligned to {:#x}",
                        args.heap_offset, align
                    )));
                }
                let logical_min = {
                    let mut total = 0u64;
                    let slices = if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1u64
                    } else {
                        depth_or_array as u64
                    };
                    for m in 0..(mip_levels as u32) {
                        let mw = (w >> m).max(1) as u64;
                        let mh = (h >> m).max(1) as u64;
                        let md = if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                            (depth >> m).max(1) as u64
                        } else {
                            1u64
                        };
                        let blocks_x = mw.div_ceil(bw as u64);
                        let blocks_y = mh.div_ceil(bh as u64);
                        total = total.saturating_add(
                            blocks_x
                                .saturating_mul(blocks_y)
                                .saturating_mul(md)
                                .saturating_mul(bpp as u64),
                        );
                    }
                    total
                        .saturating_mul(slices)
                        .saturating_mul(sample_count as u64)
                };
                if args.heap_offset.saturating_add(logical_min) > heap.size_in_bytes {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed texture logical range [{:#x}..{:#x}) exceeds logical heap size {:#x}",
                        args.heap_offset,
                        args.heap_offset.saturating_add(logical_min),
                        heap.size_in_bytes
                    )));
                }
                if args.heap_offset.saturating_add(sa.size) > heap.hal.size() {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed texture [{:#x}..{:#x}) exceeds heap size {:#x}",
                        args.heap_offset,
                        args.heap_offset.saturating_add(sa.size),
                        heap.hal.size()
                    )));
                }
                let texture = heap.hal.new_texture_at_offset(&desc, args.heap_offset)?;
                Ok(Self {
                    heap_type: heap.heap_type,
                    resource_flags: args.resource_flags,
                    backing: ResourceBacking::Texture {
                        texture,
                        width: desc.width,
                        height: desc.height,
                        depth_or_array,
                        mip_levels,
                        sample_count,
                        dxgi_format: args.format,
                        mt4_format,
                        dimension: args.dimension,
                    },
                    parent_heap: Some(heap.clone()),
                })
            }
            other => Err(Mt4Error::InvalidArg(format!(
                "invalid resource dimension {other}"
            ))),
        }
    }

    pub fn query_allocation_info(
        device: &Mt4Device,
        args: &UnixGetResourceAllocationInfoArgs,
    ) -> (u64, u64) {
        const INVALID: (u64, u64) = (u64::MAX, 65536);
        match args.dimension {
            D3D12_RESOURCE_DIMENSION_BUFFER => {
                if args.alignment != 0 && args.alignment != 65536 {
                    return INVALID;
                }
                let len = args.width.max(1);
                let sa_priv = device
                    .heap_buffer_size_and_align(len, Mt4ResourceOptions::STORAGE_MODE_PRIVATE);
                let sa_shared = device
                    .heap_buffer_size_and_align(len, Mt4ResourceOptions::STORAGE_MODE_SHARED);
                let align = 65536u64.max(sa_priv.align).max(sa_shared.align);
                let size = len
                    .max(sa_priv.size)
                    .max(sa_shared.size)
                    .checked_next_multiple_of(align)
                    .unwrap_or(u64::MAX);
                if size == u64::MAX {
                    return INVALID;
                }
                (size, align)
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                let Ok((
                    w,
                    h,
                    depth_or_array,
                    mip_levels,
                    sample_count,
                    texture_type,
                    depth,
                    array_length,
                )) = validate_texture_params(
                    args.dimension,
                    args.width,
                    args.height,
                    args.depth_or_array_size,
                    args.mip_levels,
                    args.sample_count,
                )
                else {
                    return INVALID;
                };
                if args.alignment != 0
                    && args.alignment != 4096
                    && args.alignment != 65536
                    && args.alignment != 4_194_304
                {
                    return INVALID;
                }
                let (bw, bh, bpp) = dxgi_block_info(args.format);
                if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && bw > 1 {
                    return INVALID;
                }
                if args.alignment == 4096 {
                    let est_blocks = w.div_ceil(bw) as u64
                        * h.div_ceil(bh) as u64
                        * (depth_or_array as u64);
                    let est_bytes = est_blocks.saturating_mul(bpp as u64);
                    if sample_count > 1 || est_bytes > 65536 {
                        return INVALID;
                    }
                }
                let effective_alignment = if args.alignment != 0 {
                    args.alignment
                } else if sample_count > 1 {
                    4_194_304
                } else {
                    65536
                };

                let mt4_format =
                    if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 {
                        dxgi_to_mt4_depth_format(args.format)
                    } else {
                        dxgi_to_mt4_color_format(args.format)
                    };
                let Some(mt4_format) = mt4_format.filter(|&f| f != Mt4PixelFormat::INVALID) else {
                    return INVALID;
                };

                let mut usage = Mt4TextureUsage::PIXEL_FORMAT_VIEW;
                if (args.resource_flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0 {
                    usage = usage | Mt4TextureUsage::SHADER_READ;
                }
                if (args.resource_flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    != 0
                {
                    usage = usage | Mt4TextureUsage::RENDER_TARGET;
                }
                if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                    usage = usage | Mt4TextureUsage::SHADER_WRITE;
                    if format_supports_texture_atomics(mt4_format) {
                        usage = usage | Mt4TextureUsage::SHADER_ATOMIC;
                    }
                }

                let desc = TextureDescriptor {
                    texture_type,
                    pixel_format: mt4_format,
                    width: w,
                    height: h,
                    depth,
                    mipmap_level_count: mip_levels as u32,
                    sample_count,
                    array_length,
                    storage_mode: Mt4StorageMode::Private,
                    usage,
                };
                let sa = device.heap_texture_size_and_align(&desc);
                let align = effective_alignment.max(sa.align).max(1);

                let logical_min = {
                    let mut total = 0u64;
                    let slices = if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1u64
                    } else {
                        depth_or_array as u64
                    };
                    for m in 0..(mip_levels as u32) {
                        let mw = (w >> m).max(1) as u64;
                        let mh = (h >> m).max(1) as u64;
                        let md = if args.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                            (depth >> m).max(1) as u64
                        } else {
                            1u64
                        };
                        let blocks_x = mw.div_ceil(bw as u64);
                        let blocks_y = mh.div_ceil(bh as u64);
                        total = total.saturating_add(
                            blocks_x
                                .saturating_mul(blocks_y)
                                .saturating_mul(md)
                                .saturating_mul(bpp as u64),
                        );
                    }
                    total
                        .saturating_mul(slices)
                        .saturating_mul(sample_count as u64)
                };
                let size = logical_min
                    .max(sa.size)
                    .max(1)
                    .checked_next_multiple_of(align)
                    .unwrap_or(u64::MAX);
                if size == u64::MAX {
                    return INVALID;
                }
                (size, align)
            }
            _ => INVALID,
        }
    }

    pub fn from_swapchain_texture(
        texture: Mt4Texture,
        width: u32,
        height: u32,
        dxgi_format: u32,
        mt4_format: Mt4PixelFormat,
    ) -> Self {
        Self {
            heap_type: D3D12_HEAP_TYPE_DEFAULT,
            resource_flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            backing: ResourceBacking::Texture {
                texture,
                width,
                height,
                depth_or_array: 1,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format,
                mt4_format,
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            },
            parent_heap: None,
        }
    }

    pub fn gpu_va(&self) -> u64 {
        match &self.backing {
            ResourceBacking::Buffer { gpu_va, .. } => *gpu_va,
            ResourceBacking::Texture { .. } => 0,
        }
    }

    pub fn initial_cpu_ptr(&self) -> u64 {
        match &self.backing {
            ResourceBacking::Buffer { cpu_ptr_raw, .. } => *cpu_ptr_raw as u64,
            ResourceBacking::Texture { .. } => 0,
        }
    }

    pub fn map(&self) -> Mt4Result<u64> {
        if self.heap_type == D3D12_HEAP_TYPE_DEFAULT {
            return Err(Mt4Error::InvalidArg(
                "cannot Map D3D12_HEAP_TYPE_DEFAULT resource".into(),
            ));
        }
        match &self.backing {
            ResourceBacking::Buffer { cpu_ptr_raw, .. } if *cpu_ptr_raw != 0 => {
                Ok(*cpu_ptr_raw as u64)
            }
            _ => Err(Mt4Error::InvalidArg(
                "resource does not support CPU Map".into(),
            )),
        }
    }

    pub fn allocation_raw(&self) -> usize {
        match &self.backing {
            ResourceBacking::Buffer { buffer, .. } => buffer.allocation_raw() as usize,
            ResourceBacking::Texture { texture, .. } => texture.allocation_raw() as usize,
        }
    }

    pub fn as_buffer(&self) -> Option<&Mt4Buffer> {
        match &self.backing {
            ResourceBacking::Buffer { buffer, .. } => Some(buffer),
            _ => None,
        }
    }

    pub fn logical_buffer_len(&self) -> Option<u64> {
        match &self.backing {
            ResourceBacking::Buffer { len, .. } => Some(*len),
            _ => None,
        }
    }

    pub fn as_texture(&self) -> Option<&Mt4Texture> {
        match &self.backing {
            ResourceBacking::Texture { texture, .. } => Some(texture),
            _ => None,
        }
    }

    pub fn sample_count(&self) -> u32 {
        match &self.backing {
            ResourceBacking::Texture { sample_count, .. } => (*sample_count).max(1),
            ResourceBacking::Buffer { .. } => 1,
        }
    }

    pub fn into_keep_alive(self) -> Box<dyn Any + Send + Sync> {
        Box::new(self)
    }

    pub fn layout_info(&self) -> ResourceLayoutInfo {
        match &self.backing {
            ResourceBacking::Buffer { len, .. } => ResourceLayoutInfo {
                kind: ResourceKind::Buffer,
                width: (*len).min(u32::MAX as u64) as u32,
                height: 1,
                depth_or_array: 1,
                mip_levels: 1,
                pixel_format: 0,
            },
            ResourceBacking::Texture {
                width,
                height,
                depth_or_array,
                mip_levels,
                dxgi_format,
                dimension,
                ..
            } => ResourceLayoutInfo {
                kind: match *dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D => ResourceKind::Texture1D,
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => ResourceKind::Texture2D,
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => ResourceKind::Texture3D,
                    _ => ResourceKind::Unknown,
                },
                width: *width,
                height: *height,
                depth_or_array: *depth_or_array,
                mip_levels: *mip_levels,
                pixel_format: *dxgi_format,
            },
        }
    }
}
