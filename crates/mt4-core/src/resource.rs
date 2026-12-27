//! D3D12 committed resources (buffers & textures) backed by Metal 4 objects.

use core::any::Any;
use std::sync::Arc;

use mt4_hal::{
    Mt4Allocation, Mt4Buffer, Mt4Device, Mt4PixelFormat, Mt4ResourceOptions, Mt4StorageMode,
    Mt4Texture, Mt4TextureType, Mt4TextureUsage, TextureDescriptor,
};
use mt4_ir::{ResourceKind, ResourceLayoutInfo};
use mt4_wire::{UnixCreateCommittedResourceArgs, UnixCreatePlacedResourceArgs};

use crate::dxgi_format::{dxgi_to_mt4_color_format, dxgi_to_mt4_pixel_format};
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

pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
pub const D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE: u32 = 0x8;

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

#[inline]
fn format_supports_texture_atomics(fmt: Mt4PixelFormat) -> bool {
    // Metal supports MTLTextureUsageShaderAtomic only on 32-bit/64-bit integer formats
    // (R32Uint=53, R32Sint=54, RG32Uint=103, RG32Sint=104).
    fmt == Mt4PixelFormat::R32_UINT || matches!(fmt.0, 54 | 103 | 104)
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

        match args.dimension {
            D3D12_RESOURCE_DIMENSION_BUFFER => {
                if args.width == 0 {
                    return Err(Mt4Error::InvalidArg(
                        "CreateCommittedResource buffer width must be > 0".into(),
                    ));
                }
                let len = args.width;
                let opts = match storage_mode {
                    Mt4StorageMode::Shared => Mt4ResourceOptions::STORAGE_MODE_SHARED,
                    _ => Mt4ResourceOptions::STORAGE_MODE_PRIVATE,
                };
                let buffer = device.new_buffer(len, opts)?;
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
                if args.width == 0 || args.height == 0 || args.width > u32::MAX as u64 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "CreateCommittedResource invalid texture dimensions width={} height={}",
                        args.width, args.height
                    )));
                }
                let mt4_format = if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
                {
                    dxgi_to_mt4_pixel_format(args.format)
                } else {
                    dxgi_to_mt4_color_format(args.format)
                }
                .ok_or_else(|| {
                    Mt4Error::InvalidArg(format!("unsupported DXGI_FORMAT {}", args.format))
                })?;

                let depth_or_array = args.depth_or_array_size.max(1);
                let mip_levels = if args.mip_levels == 0 {
                    1
                } else {
                    args.mip_levels
                };
                let sample_count = args.sample_count.max(1);

                let (texture_type, depth, array_length) = match args.dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                        if depth_or_array > 1 {
                            (Mt4TextureType::D1Array, 1, depth_or_array as u32)
                        } else {
                            (Mt4TextureType::D1, 1, 1)
                        }
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                        if sample_count > 1 {
                            (Mt4TextureType::D2Multisample, 1, depth_or_array as u32)
                        } else if depth_or_array > 1 {
                            (Mt4TextureType::D2Array, 1, depth_or_array as u32)
                        } else {
                            (Mt4TextureType::D2, 1, 1)
                        }
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                        (Mt4TextureType::D3, depth_or_array as u32, 1)
                    }
                    _ => unreachable!(),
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
                    width: args.width as u32,
                    height: args.height,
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
                let len = args.width;
                let opts = match storage_mode {
                    Mt4StorageMode::Shared => Mt4ResourceOptions::STORAGE_MODE_SHARED,
                    _ => Mt4ResourceOptions::STORAGE_MODE_PRIVATE,
                };
                let sa = device.heap_buffer_size_and_align(len, opts);
                let align = sa.align.max(1);
                if args.heap_offset % align != 0 {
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

                let mt4_format = if (args.resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
                {
                    dxgi_to_mt4_pixel_format(args.format)
                } else {
                    dxgi_to_mt4_color_format(args.format)
                }
                .ok_or_else(|| {
                    Mt4Error::InvalidArg(format!("unsupported DXGI_FORMAT {}", args.format))
                })?;

                let depth_or_array = args.depth_or_array_size.max(1);
                let mip_levels = if args.mip_levels == 0 {
                    1
                } else {
                    args.mip_levels
                };
                let sample_count = args.sample_count.max(1);
                let (texture_type, depth, array_length) = match args.dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                        if depth_or_array > 1 {
                            (Mt4TextureType::D1Array, 1, depth_or_array as u32)
                        } else {
                            (Mt4TextureType::D1, 1, 1)
                        }
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                        if sample_count > 1 {
                            (Mt4TextureType::D2Multisample, 1, depth_or_array as u32)
                        } else if depth_or_array > 1 {
                            (Mt4TextureType::D2Array, 1, depth_or_array as u32)
                        } else {
                            (Mt4TextureType::D2, 1, 1)
                        }
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                        (Mt4TextureType::D3, depth_or_array as u32, 1)
                    }
                    _ => unreachable!(),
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
                    width: args.width as u32,
                    height: args.height,
                    depth,
                    mipmap_level_count: mip_levels as u32,
                    sample_count,
                    array_length,
                    storage_mode,
                    usage,
                };
                let sa = device.heap_texture_size_and_align(&desc);
                let align = sa.align.max(1);
                if args.heap_offset % align != 0 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "placed texture offset {:#x} not aligned to {:#x}",
                        args.heap_offset, align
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

    pub fn as_texture(&self) -> Option<&Mt4Texture> {
        match &self.backing {
            ResourceBacking::Texture { texture, .. } => Some(texture),
            _ => None,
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
