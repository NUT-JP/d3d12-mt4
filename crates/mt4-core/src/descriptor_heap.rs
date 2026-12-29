//! D3D12 descriptor heaps (RTV, DSV, CBV_SRV_UAV, SAMPLER), packed bindless GPU table,
//! `CreateView`, and `CopyDescriptorsSimple`.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use mt4_hal::{
    Mt4Allocation, Mt4Buffer, Mt4Device, Mt4PixelFormat, Mt4ResourceOptions, Mt4SamplerState,
    Mt4Texture, Mt4TextureType, Mt4TextureUsage, SamplerDescriptor,
};
use mt4_wire::UnixCreateViewArgs;

use crate::dxgi_format::{
    d3d12_address_mode_to_mt4, d3d12_cmp_to_mt4, d3d12_filter_to_mt4, dxgi_bytes_per_pixel,
    dxgi_to_mt4_color_format, dxgi_to_mt4_depth_format, dxgi_to_mt4_pixel_format,
};
use crate::resource::{
    ResourceBacking, ResourceState, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};
use crate::status::{Mt4Error, Mt4Result};

pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: u32 = 3;

pub const D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE: u32 = 0x1;

/// Fixed descriptor slot stride across all heap types (24 bytes, matching Apple `IRDescriptorTableEntry`).
pub const DESCRIPTOR_STRIDE: u32 = 24;
const WORDS_PER_SLOT: usize = DESCRIPTOR_STRIDE as usize / 8;

pub const VIEW_KIND_CBV: u32 = 0;
pub const VIEW_KIND_SRV: u32 = 1;
pub const VIEW_KIND_UAV: u32 = 2;
pub const VIEW_KIND_RTV: u32 = 3;
pub const VIEW_KIND_DSV: u32 = 4;
pub const VIEW_KIND_SAMPLER: u32 = 5;

const D3D12_BUFFER_SRV_FLAG_RAW: u32 = 0x1;

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DescriptorKind {
    Empty = 0,
    Cbv = 1,
    SrvBuffer = 2,
    SrvTexture = 3,
    UavBuffer = 4,
    UavTexture = 5,
    Sampler = 6,
    Rtv = 7,
    Dsv = 8,
}

impl DescriptorKind {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Empty),
            1 => Some(Self::Cbv),
            2 => Some(Self::SrvBuffer),
            3 => Some(Self::SrvTexture),
            4 => Some(Self::UavBuffer),
            5 => Some(Self::UavTexture),
            6 => Some(Self::Sampler),
            7 => Some(Self::Rtv),
            8 => Some(Self::Dsv),
            _ => None,
        }
    }
}

/// Packed 24-byte Apple `IRDescriptorTableEntry` stored in shader-visible `StorageModeShared` heaps.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IrDescriptorTableEntry {
    /// `MTLGPUAddress` for buffer/CBV views, or `MTLResourceID._impl` for samplers.
    pub gpu_va: u64,
    /// `MTLResourceID._impl` for texture views / typed buffer views (`0` for raw/structured buffers, CBVs, samplers).
    pub texture_view_id: u64,
    /// Apple Metal Shader Converter descriptor metadata:
    /// - CBV: `SizeInBytes`
    /// - Raw/Structured Buffer SRV/UAV: clamped byte length
    /// - Texture SRV: `resource_min_lod_clamp` f32 bits (0 when <= 0)
    /// - Sampler: `sampler_mip_lod_bias` f32 bits (0 when 0.0)
    pub metadata: u64,
}

pub type BindlessDescriptorRecord = IrDescriptorTableEntry;

const _: () = assert!(core::mem::size_of::<IrDescriptorTableEntry>() == DESCRIPTOR_STRIDE as usize);
const _: () = assert!(core::mem::align_of::<IrDescriptorTableEntry>() == 8);

impl IrDescriptorTableEntry {
    pub fn from_entry(entry: &DescriptorEntry) -> Self {
        match entry.kind {
            DescriptorKind::Empty => Self {
                gpu_va: 0,
                texture_view_id: 0,
                metadata: 0,
            },
            DescriptorKind::Cbv => Self {
                gpu_va: entry.gpu_va,
                texture_view_id: 0,
                metadata: entry.width as u64,
            },
            DescriptorKind::SrvBuffer | DescriptorKind::UavBuffer => Self {
                gpu_va: entry.gpu_va,
                texture_view_id: entry.resource_id,
                metadata: entry.metadata,
            },
            DescriptorKind::SrvTexture | DescriptorKind::UavTexture => Self {
                gpu_va: 0,
                texture_view_id: entry.resource_id,
                metadata: entry.metadata,
            },
            DescriptorKind::Sampler => Self {
                gpu_va: entry.resource_id,
                texture_view_id: 0,
                metadata: entry.metadata,
            },
            DescriptorKind::Rtv | DescriptorKind::Dsv => Self {
                gpu_va: entry.snapshot_id,
                texture_view_id: entry.resource_id,
                metadata: entry.metadata,
            },
        }
    }

    #[inline]
    pub const fn to_words(self) -> [u64; WORDS_PER_SLOT] {
        [self.gpu_va, self.texture_view_id, self.metadata]
    }

    #[inline]
    pub const fn from_words(words: [u64; WORDS_PER_SLOT]) -> Self {
        Self {
            gpu_va: words[0],
            texture_view_id: words[1],
            metadata: words[2],
        }
    }
}

#[derive(Clone)]
pub struct DescriptorEntry {
    pub kind: DescriptorKind,
    pub resource: Option<Arc<ResourceState>>,
    pub texture: Option<Mt4Texture>,
    pub texture_type: Option<Mt4TextureType>,
    pub sampler: Option<Mt4SamplerState>,
    pub gpu_va: u64,
    pub resource_id: u64,
    pub format: u32,
    pub mip_level: u32,
    pub array_slice: u32,
    pub array_size: u32,
    pub width: u32,
    pub height: u32,
    pub metadata: u64,
    pub snapshot_id: u64,
}

impl Default for DescriptorEntry {
    fn default() -> Self {
        Self {
            kind: DescriptorKind::Empty,
            resource: None,
            texture: None,
            texture_type: None,
            sampler: None,
            gpu_va: 0,
            resource_id: 0,
            format: 0,
            mip_level: 0,
            array_slice: 0,
            array_size: 0,
            width: 0,
            height: 0,
            metadata: 0,
            snapshot_id: 0,
        }
    }
}

pub struct DescriptorHeapState {
    pub heap_type: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub gpu_buffer: Option<Mt4Buffer>,
    cpu_backing: Option<Box<[u64]>>,
    pub cpu_start: u64,
    pub gpu_start: u64,
    pub stride: u32,
    pub entries: RwLock<Vec<DescriptorEntry>>,
}

unsafe impl Send for DescriptorHeapState {}
unsafe impl Sync for DescriptorHeapState {}

impl DescriptorHeapState {
    pub fn new(
        device: &Mt4Device,
        heap_type: u32,
        num_descriptors: u32,
        flags: u32,
    ) -> Mt4Result<Self> {
        if heap_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
            return Err(Mt4Error::InvalidArg(format!(
                "invalid descriptor heap type {heap_type}"
            )));
        }
        if num_descriptors == 0 {
            return Err(Mt4Error::InvalidArg(
                "CreateDescriptorHeap NumDescriptors must be > 0".into(),
            ));
        }
        if (flags & !D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 {
            return Err(Mt4Error::InvalidArg(format!(
                "CreateDescriptorHeap invalid flags {flags:#x}"
            )));
        }
        let is_shader_visible_req = (flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
        if is_shader_visible_req
            && (heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV
                || heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
        {
            return Err(Mt4Error::InvalidArg(
                "RTV and DSV descriptor heaps cannot be SHADER_VISIBLE".into(),
            ));
        }
        let count = num_descriptors;
        let byte_len = (count as u64)
            .checked_mul(DESCRIPTOR_STRIDE as u64)
            .ok_or_else(|| Mt4Error::InvalidArg("descriptor heap size overflow".into()))?;
        let shader_visible = is_shader_visible_req;

        let (gpu_buffer, cpu_backing, cpu_start, gpu_start) = if shader_visible {
            let buf = device.new_buffer(byte_len, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
            let cpu = buf
                .cpu_ptr()
                .ok_or(Mt4Error::OutOfMemory("descriptor heap cpu_ptr"))?;
            unsafe { core::ptr::write_bytes(cpu, 0, byte_len as usize) };
            let gpu = buf.gpu_address();
            (Some(buf), None, cpu as u64, gpu)
        } else {
            let word_count = (count as usize) * (DESCRIPTOR_STRIDE as usize / 8);
            let mut boxed = vec![0u64; word_count].into_boxed_slice();
            let cpu = boxed.as_mut_ptr() as u64;
            (None, Some(boxed), cpu, 0)
        };

        let entries = vec![DescriptorEntry::default(); count as usize];
        Ok(Self {
            heap_type,
            num_descriptors,
            flags,
            gpu_buffer,
            cpu_backing,
            cpu_start,
            gpu_start,
            stride: DESCRIPTOR_STRIDE,
            entries: RwLock::new(entries),
        })
    }

    #[inline]
    pub fn is_shader_visible(&self) -> bool {
        self.gpu_buffer.is_some() && self.gpu_start != 0
    }

    #[inline]
    pub fn gpu_address(&self) -> u64 {
        self.gpu_start
    }

    #[inline]
    pub fn cpu_address(&self) -> u64 {
        self.cpu_start
    }

    #[inline]
    pub fn cpu_end(&self) -> u64 {
        self.cpu_start + (self.num_descriptors.max(1) as u64) * (self.stride as u64)
    }

    #[inline]
    pub fn gpu_end(&self) -> u64 {
        if self.gpu_start == 0 {
            0
        } else {
            self.gpu_start + (self.num_descriptors.max(1) as u64) * (self.stride as u64)
        }
    }

    pub fn cpu_slot_index(&self, cpu_ptr: u64) -> Option<usize> {
        if cpu_ptr < self.cpu_start || cpu_ptr >= self.cpu_end() {
            return None;
        }
        let off = cpu_ptr - self.cpu_start;
        if !off.is_multiple_of(self.stride as u64) {
            return None;
        }
        Some((off / (self.stride as u64)) as usize)
    }

    pub fn gpu_slot_index(&self, gpu_ptr: u64) -> Option<usize> {
        if self.gpu_start == 0 || gpu_ptr < self.gpu_start || gpu_ptr >= self.gpu_end() {
            return None;
        }
        let off = gpu_ptr - self.gpu_start;
        if !off.is_multiple_of(self.stride as u64) {
            return None;
        }
        Some((off / (self.stride as u64)) as usize)
    }

    pub fn allocation_raw(&self) -> usize {
        self.gpu_buffer
            .as_ref()
            .map_or(0, |b| b.allocation_raw() as usize)
    }

    fn slot_base_ptr(&self, index: usize) -> Option<*mut u64> {
        let base = if let Some(buf) = &self.gpu_buffer {
            buf.cpu_ptr()? as *mut u64
        } else if self.cpu_backing.is_some() {
            self.cpu_start as *mut u64
        } else {
            return None;
        };
        if !(base as usize).is_multiple_of(8) {
            return None;
        }
        Some(unsafe { base.add(index * WORDS_PER_SLOT) })
    }

    fn write_raw_slot(&self, index: usize, entry: &DescriptorEntry) {
        let Some(slot_ptr) = self.slot_base_ptr(index) else {
            return;
        };
        let record = IrDescriptorTableEntry::from_entry(entry);
        let words = record.to_words();
        // Write 24-byte record via 3 release-ordered 64-bit atomic stores for coherent UMA visibility.
        for (i, w) in words.iter().enumerate() {
            unsafe {
                AtomicU64::from_ptr(slot_ptr.add(i)).store(*w, Ordering::Release);
            }
        }
    }

    pub fn read_raw_record(&self, index: usize) -> Option<IrDescriptorTableEntry> {
        let entries = self.entries.read().unwrap();
        if index >= entries.len() {
            return None;
        }
        let slot_ptr = self.slot_base_ptr(index)?;
        let mut words = [0u64; WORDS_PER_SLOT];
        for (i, w) in words.iter_mut().enumerate() {
            *w = unsafe { AtomicU64::from_ptr(slot_ptr.add(i)).load(Ordering::Acquire) };
        }
        Some(IrDescriptorTableEntry::from_words(words))
    }

    pub fn write_slot(&self, index: usize, entry: DescriptorEntry) -> Mt4Result<()> {
        let _ = self.swap_slot(index, entry)?;
        Ok(())
    }

    pub fn swap_slot(
        &self,
        index: usize,
        entry: DescriptorEntry,
    ) -> Mt4Result<Option<DescriptorEntry>> {
        let mut entries = self.entries.write().unwrap();
        if index >= entries.len() {
            return Err(Mt4Error::InvalidArg("descriptor index out of range".into()));
        }
        self.write_raw_slot(index, &entry);
        let prev = core::mem::replace(&mut entries[index], entry);
        Ok(Some(prev))
    }

    pub fn drain_textures(&self) -> Vec<Mt4Texture> {
        let mut entries = self.entries.write().unwrap();
        let mut out = Vec::new();
        for e in entries.iter_mut() {
            if let Some(t) = e.texture.take() {
                out.push(t);
            }
        }
        out
    }

    pub fn get_slot(&self, index: usize) -> Option<DescriptorEntry> {
        self.entries.read().unwrap().get(index).cloned()
    }

    /// Creates a view directly into `slot_index` of this heap.
    pub fn create_view(
        &self,
        device: &Mt4Device,
        slot_index: usize,
        args: &UnixCreateViewArgs,
        resource: Option<Arc<ResourceState>>,
    ) -> Mt4Result<()> {
        let entry = build_descriptor_entry(device, args, resource)?;
        self.write_slot(slot_index, entry)
    }

    /// Atomically copies `num` descriptors from `src[src_start..]` into `self[dst_start..]`,
    /// supporting CPU-only <-> shader-visible GPU heaps and overlapping same-heap copies.
    pub fn copy_from(
        &self,
        dst_start: usize,
        src: &DescriptorHeapState,
        src_start: usize,
        num: usize,
    ) -> Mt4Result<(Vec<usize>, Vec<Mt4Texture>)> {
        if self.heap_type != src.heap_type {
            return Err(Mt4Error::InvalidArg(format!(
                "CopyDescriptorsSimple heap type mismatch: dst={}, src={}",
                self.heap_type, src.heap_type
            )));
        }
        if num == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let dst_end = dst_start
            .checked_add(num)
            .ok_or_else(|| Mt4Error::InvalidArg("CopyDescriptorsSimple dst range overflow".into()))?;
        let src_end = src_start
            .checked_add(num)
            .ok_or_else(|| Mt4Error::InvalidArg("CopyDescriptorsSimple src range overflow".into()))?;

        let mut added_vraws = Vec::new();
        let mut displaced_textures = Vec::new();

        if core::ptr::eq(self, src) {
            let mut entries = self.entries.write().unwrap();
            if src_end > entries.len() || dst_end > entries.len() {
                return Err(Mt4Error::InvalidArg(
                    "CopyDescriptorsSimple same-heap range out of bounds".into(),
                ));
            }
            let snapshot = entries[src_start..src_end].to_vec();
            for (i, entry) in snapshot.into_iter().enumerate() {
                let dst_idx = dst_start + i;
                if let Some(tex) = &entry.texture {
                    let vraw = mt4_hal::Mt4Allocation::allocation_raw(tex) as usize;
                    if vraw != 0 {
                        added_vraws.push(vraw);
                    }
                }
                self.write_raw_slot(dst_idx, &entry);
                let prev = core::mem::replace(&mut entries[dst_idx], entry);
                if let Some(old_tex) = prev.texture {
                    displaced_textures.push(old_tex);
                }
            }
            return Ok((added_vraws, displaced_textures));
        }

        // Snapshot source entries first without holding two heap locks concurrently (prevents AB/BA deadlock).
        let snapshot = {
            let src_entries = src.entries.read().unwrap();
            if src_end > src_entries.len() {
                return Err(Mt4Error::InvalidArg(
                    "CopyDescriptorsSimple src range out of bounds".into(),
                ));
            }
            src_entries[src_start..src_end].to_vec()
        };

        let mut dst_entries = self.entries.write().unwrap();
        if dst_end > dst_entries.len() {
            return Err(Mt4Error::InvalidArg(
                "CopyDescriptorsSimple dst range out of bounds".into(),
            ));
        }
        for (i, entry) in snapshot.into_iter().enumerate() {
            let dst_idx = dst_start + i;
            if let Some(tex) = &entry.texture {
                let vraw = mt4_hal::Mt4Allocation::allocation_raw(tex) as usize;
                if vraw != 0 {
                    added_vraws.push(vraw);
                }
            }
            self.write_raw_slot(dst_idx, &entry);
            let prev = core::mem::replace(&mut dst_entries[dst_idx], entry);
            if let Some(old_tex) = prev.texture {
                displaced_textures.push(old_tex);
            }
        }
        Ok((added_vraws, displaced_textures))
    }
}

/// Copies `num` contiguous descriptors from `src_heap[src_start..]` to `dst_heap[dst_start..]`.
pub fn copy_descriptors_simple(
    dst_heap: &DescriptorHeapState,
    dst_start: usize,
    src_heap: &DescriptorHeapState,
    src_start: usize,
    num: usize,
) -> Mt4Result<(Vec<usize>, Vec<Mt4Texture>)> {
    dst_heap.copy_from(dst_start, src_heap, src_start, num)
}

fn resolve_base_texture_type(
    dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Mt4TextureType {
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if depth_or_array > 1 {
                Mt4TextureType::D1Array
            } else {
                Mt4TextureType::D1
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            if sample_count > 1 {
                if depth_or_array > 1 {
                    Mt4TextureType::D2MultisampleArray
                } else {
                    Mt4TextureType::D2Multisample
                }
            } else if depth_or_array > 1 {
                Mt4TextureType::D2Array
            } else {
                Mt4TextureType::D2
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Mt4TextureType::D3,
        _ => Mt4TextureType::D2,
    }
}

fn srv_dimension_to_mt4(
    view_dimension: u32,
    res_dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Mt4Result<Mt4TextureType> {
    match view_dimension {
        0 => Ok(resolve_base_texture_type(res_dimension, depth_or_array, sample_count)),
        2 => Ok(Mt4TextureType::D1),
        3 => Ok(Mt4TextureType::D1Array),
        4 => Ok(Mt4TextureType::D2),
        5 => Ok(Mt4TextureType::D2Array),
        6 => Ok(Mt4TextureType::D2Multisample),
        7 => Ok(Mt4TextureType::D2MultisampleArray),
        8 => Ok(Mt4TextureType::D3),
        9 => Ok(Mt4TextureType::Cube),
        10 => Ok(Mt4TextureType::CubeArray),
        other => Err(Mt4Error::InvalidArg(format!(
            "invalid SRV view_dimension {other}"
        ))),
    }
}

fn uav_dimension_to_mt4(
    view_dimension: u32,
    res_dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Mt4Result<Mt4TextureType> {
    match view_dimension {
        0 => Ok(resolve_base_texture_type(res_dimension, depth_or_array, sample_count)),
        2 => Ok(Mt4TextureType::D1),
        3 => Ok(Mt4TextureType::D1Array),
        4 => Ok(Mt4TextureType::D2),
        5 => Ok(Mt4TextureType::D2Array),
        8 => Ok(Mt4TextureType::D3),
        other => Err(Mt4Error::InvalidArg(format!(
            "invalid UAV view_dimension {other}"
        ))),
    }
}

fn rtv_dimension_to_mt4(
    view_dimension: u32,
    res_dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Mt4Result<Mt4TextureType> {
    match view_dimension {
        0 => Ok(resolve_base_texture_type(res_dimension, depth_or_array, sample_count)),
        2 => Ok(Mt4TextureType::D1),
        3 => Ok(Mt4TextureType::D1Array),
        4 => Ok(Mt4TextureType::D2),
        5 => Ok(Mt4TextureType::D2Array),
        6 => Ok(Mt4TextureType::D2Multisample),
        7 => Ok(Mt4TextureType::D2MultisampleArray),
        8 => Ok(Mt4TextureType::D3),
        other => Err(Mt4Error::InvalidArg(format!(
            "invalid RTV view_dimension {other}"
        ))),
    }
}

fn dsv_dimension_to_mt4(
    view_dimension: u32,
    res_dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Mt4Result<Mt4TextureType> {
    match view_dimension {
        0 => Ok(resolve_base_texture_type(res_dimension, depth_or_array, sample_count)),
        1 => Ok(Mt4TextureType::D1),
        2 => Ok(Mt4TextureType::D1Array),
        3 => Ok(Mt4TextureType::D2),
        4 => Ok(Mt4TextureType::D2Array),
        5 => Ok(Mt4TextureType::D2Multisample),
        6 => Ok(Mt4TextureType::D2MultisampleArray),
        other => Err(Mt4Error::InvalidArg(format!(
            "invalid DSV view_dimension {other}"
        ))),
    }
}

fn d3d12_float_border_to_mt4(c: [f32; 4]) -> mt4_hal::Mt4SamplerBorderColor {
    if c[3] == 0.0 && c[0] == 0.0 && c[1] == 0.0 && c[2] == 0.0 {
        mt4_hal::Mt4SamplerBorderColor::TransparentBlack
    } else if c[0] > 0.5 && c[1] > 0.5 && c[2] > 0.5 {
        mt4_hal::Mt4SamplerBorderColor::OpaqueWhite
    } else {
        mt4_hal::Mt4SamplerBorderColor::OpaqueBlack
    }
}

fn d3d12_shader4_component_mapping_to_swizzle(
    mapping: u32,
    is_stencil_green: bool,
) -> Option<[mt4_hal::Mt4TextureSwizzle; 4]> {
    if !is_stencil_green && (mapping == 0 || (mapping & 0xFFF) == 0x688) {
        return None;
    }
    let effective = if mapping == 0 { 0x688 } else { mapping };
    let map_ch = |v: u32| -> mt4_hal::Mt4TextureSwizzle {
        if is_stencil_green {
            match v & 7 {
                1 => mt4_hal::Mt4TextureSwizzle::Red,
                3 | 5 => mt4_hal::Mt4TextureSwizzle::One,
                _ => mt4_hal::Mt4TextureSwizzle::Zero,
            }
        } else {
            match v & 7 {
                0 => mt4_hal::Mt4TextureSwizzle::Red,
                1 => mt4_hal::Mt4TextureSwizzle::Green,
                2 => mt4_hal::Mt4TextureSwizzle::Blue,
                3 => mt4_hal::Mt4TextureSwizzle::Alpha,
                4 => mt4_hal::Mt4TextureSwizzle::Zero,
                5 => mt4_hal::Mt4TextureSwizzle::One,
                _ => mt4_hal::Mt4TextureSwizzle::Zero,
            }
        }
    };
    Some([
        map_ch(effective),
        map_ch(effective >> 3),
        map_ch(effective >> 6),
        map_ch(effective >> 9),
    ])
}

pub fn build_descriptor_entry(
    device: &Mt4Device,
    args: &UnixCreateViewArgs,
    resource: Option<Arc<ResourceState>>,
) -> Mt4Result<DescriptorEntry> {
    match args.kind {
        VIEW_KIND_SAMPLER => {
            let (min_filter, mag_filter, mip_filter, is_cmp) =
                d3d12_filter_to_mt4(args.sampler_filter);
            let sd = SamplerDescriptor {
                min_filter,
                mag_filter,
                mip_filter,
                s_address_mode: d3d12_address_mode_to_mt4(args.sampler_addr[0]),
                t_address_mode: d3d12_address_mode_to_mt4(args.sampler_addr[1]),
                r_address_mode: d3d12_address_mode_to_mt4(args.sampler_addr[2]),
                max_anisotropy: args.sampler_max_aniso.max(1),
                compare_function: if is_cmp {
                    d3d12_cmp_to_mt4(args.sampler_cmp_func)
                } else {
                    mt4_hal::Mt4CompareFunction::Never
                },
                lod_min_clamp: args.sampler_min_lod,
                lod_max_clamp: args.sampler_max_lod.max(args.sampler_min_lod),
                border_color: d3d12_float_border_to_mt4(args.sampler_border_color),
                support_argument_buffers: true,
            };
            let samp = device.new_sampler_state(&sd)?;
            let resource_id = samp.gpu_resource_id();
            let metadata = if args.sampler_mip_lod_bias != 0.0 {
                args.sampler_mip_lod_bias.to_bits() as u64
            } else {
                0
            };
            Ok(DescriptorEntry {
                kind: DescriptorKind::Sampler,
                resource: None,
                texture: None,
                texture_type: None,
                sampler: Some(samp),
                gpu_va: 0,
                resource_id,
                format: 0,
                mip_level: 0,
                array_slice: 0,
                array_size: 0,
                width: 0,
                height: 0,
                metadata,
                snapshot_id: 0,
            })
        }
        VIEW_KIND_CBV => {
            let gpu_va = if let Some(res) = &resource {
                if res.as_buffer().is_none() {
                    return Err(Mt4Error::InvalidArg(
                        "CBV requires a buffer resource".into(),
                    ));
                }
                res.gpu_va().saturating_add(args.buffer_first_elem)
            } else if args.buffer_first_elem != 0 {
                args.buffer_first_elem
            } else {
                args.counter_offset
            };
            Ok(DescriptorEntry {
                kind: DescriptorKind::Cbv,
                resource,
                texture: None,
                texture_type: None,
                sampler: None,
                gpu_va,
                resource_id: 0,
                format: 0,
                mip_level: 0,
                array_slice: 0,
                array_size: 0,
                width: args.cbv_size_bytes,
                height: 1,
                metadata: args.cbv_size_bytes as u64,
                snapshot_id: 0,
            })
        }
        VIEW_KIND_SRV | VIEW_KIND_UAV => {
            let Some(res) = resource else {
                let kind = match (args.kind, args.view_dimension) {
                    (VIEW_KIND_SRV, 1) => DescriptorKind::SrvBuffer,
                    (VIEW_KIND_SRV, _) => DescriptorKind::SrvTexture,
                    (_, 1) => DescriptorKind::UavBuffer,
                    _ => DescriptorKind::UavTexture,
                };
                return Ok(DescriptorEntry {
                    kind,
                    ..Default::default()
                });
            };
            match &res.backing {
                ResourceBacking::Buffer { buffer, gpu_va, len, .. } => {
                    if args.view_dimension > 1 {
                        return Err(Mt4Error::InvalidArg(format!(
                            "buffer SRV/UAV has incompatible texture view_dimension {}",
                            args.view_dimension
                        )));
                    }
                    let is_raw = (args.buffer_flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
                    let elem_stride = if args.buffer_stride != 0 {
                        args.buffer_stride
                    } else if is_raw {
                        4
                    } else if args.format != 0 {
                        dxgi_bytes_per_pixel(args.format)
                    } else {
                        1
                    };
                    let byte_offset = args
                        .buffer_first_elem
                        .checked_mul(elem_stride as u64)
                        .ok_or_else(|| Mt4Error::InvalidArg("buffer view offset overflow".into()))?;
                    if *len > 0 && byte_offset > *len {
                        return Err(Mt4Error::InvalidArg(format!(
                            "buffer view offset {byte_offset} exceeds buffer len {len}"
                        )));
                    }
                    let va = gpu_va.saturating_add(byte_offset);
                    let rem_bytes = len.saturating_sub(byte_offset);
                    let req_bytes = if args.buffer_num_elems > 0 {
                        (args.buffer_num_elems as u64)
                            .saturating_mul(elem_stride as u64)
                            .min(rem_bytes)
                    } else {
                        rem_bytes
                    };

                    // Typed buffer SRV/UAV (Buffer<T> / RWBuffer<T>): create a Metal TextureBuffer
                    // so `libmetalirconverter` shaders access it via `texture_view_id`.
                    let is_typed = args.format != 0 && !is_raw && args.buffer_stride == 0;
                    let (tex_buf, resource_id, metadata) = if is_typed {
                        if let Some(mt4_fmt) = dxgi_to_mt4_color_format(args.format)
                            .filter(|&f| f != Mt4PixelFormat::INVALID)
                        {
                            let elem_count = if args.buffer_num_elems > 0 {
                                args.buffer_num_elems
                            } else {
                                (rem_bytes / (elem_stride.max(1) as u64))
                                    .min(u32::MAX as u64) as u32
                            };
                            let aligned_off = byte_offset & !15u64;
                            let pad_bytes = byte_offset - aligned_off;
                            let pad_elems = (pad_bytes / (elem_stride.max(1) as u64)) as u32;
                            let tex_width = elem_count.saturating_add(pad_elems).max(1);
                            let mut usage = Mt4TextureUsage::SHADER_READ;
                            if args.kind == VIEW_KIND_UAV {
                                usage = usage | Mt4TextureUsage::SHADER_WRITE;
                                if matches!(mt4_fmt.0, 53 | 54) {
                                    usage = usage | Mt4TextureUsage::SHADER_ATOMIC;
                                }
                            }
                            let bpr = tex_width
                                .saturating_mul(elem_stride.max(1))
                                .max(16);
                            if let Ok(tb) = buffer.new_texture_buffer(
                                mt4_fmt,
                                tex_width,
                                aligned_off,
                                bpr,
                                usage,
                            ) {
                                let rid = tb.gpu_resource_id();
                                // Apple Metal Shader Converter IRDescriptorTableSetBufferView:
                                // bits [31:0] = byte size, bits [47:32] = typed buffer padding elems,
                                // bit [63] = 1 (typed buffer flag).
                                let meta = (1u64 << 63)
                                    | (((pad_elems as u64) & 0xFFFF) << 32)
                                    | req_bytes.min(u32::MAX as u64);
                                (Some(tb), rid, meta)
                            } else {
                                (None, 0, req_bytes.min(u32::MAX as u64))
                            }
                        } else {
                            (None, 0, req_bytes.min(u32::MAX as u64))
                        }
                    } else {
                        (None, 0, req_bytes.min(u32::MAX as u64))
                    };

                    let kind = if args.kind == VIEW_KIND_SRV {
                        DescriptorKind::SrvBuffer
                    } else {
                        DescriptorKind::UavBuffer
                    };
                    Ok(DescriptorEntry {
                        kind,
                        resource: Some(res.clone()),
                        texture: tex_buf,
                        texture_type: None,
                        sampler: None,
                        gpu_va: va,
                        resource_id,
                        format: args.format,
                        mip_level: 0,
                        array_slice: 0,
                        array_size: 0,
                        width: args.buffer_num_elems,
                        height: elem_stride,
                        metadata,
                        snapshot_id: 0,
                    })
                }
                ResourceBacking::Texture {
                    texture,
                    width,
                    height,
                    dxgi_format,
                    mt4_format,
                    mip_levels,
                    depth_or_array,
                    sample_count,
                    dimension,
                } => {
                    if args.view_dimension == 1 {
                        return Err(Mt4Error::InvalidArg(
                            "texture SRV/UAV cannot use BUFFER view_dimension".into(),
                        ));
                    }
                    let target_tex_type = if args.kind == VIEW_KIND_SRV {
                        srv_dimension_to_mt4(
                            args.view_dimension,
                            *dimension,
                            *depth_or_array,
                            *sample_count,
                        )?
                    } else {
                        uav_dimension_to_mt4(
                            args.view_dimension,
                            *dimension,
                            *depth_or_array,
                            *sample_count,
                        )?
                    };
                    let base_tex_type =
                        resolve_base_texture_type(*dimension, *depth_or_array, *sample_count);

                    let target_fmt = if args.format != 0 && args.format != *dxgi_format {
                        if *mt4_format == Mt4PixelFormat::DEPTH16_UNORM
                            && matches!(args.format, 55 | 56)
                        {
                            Mt4PixelFormat::DEPTH16_UNORM
                        } else if *mt4_format == Mt4PixelFormat::DEPTH32_FLOAT
                            && matches!(args.format, 40 | 41)
                        {
                            Mt4PixelFormat::DEPTH32_FLOAT
                        } else if *mt4_format == Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8 {
                            match args.format {
                                20 | 21 | 45 | 46 => Mt4PixelFormat::DEPTH32_FLOAT_STENCIL8,
                                22 | 47 => Mt4PixelFormat::X32_STENCIL8,
                                _ => dxgi_to_mt4_color_format(args.format)
                                    .or_else(|| dxgi_to_mt4_pixel_format(args.format))
                                    .unwrap_or(*mt4_format),
                            }
                        } else {
                            dxgi_to_mt4_color_format(args.format)
                                .or_else(|| dxgi_to_mt4_pixel_format(args.format))
                                .unwrap_or(*mt4_format)
                        }
                    } else {
                        *mt4_format
                    };
                    let mip_start = args.tex_most_detailed_mip;
                    if mip_start >= (*mip_levels as u32).max(1) {
                        return Err(Mt4Error::InvalidArg(format!(
                            "texture view mip_start {mip_start} >= mip_levels {mip_levels}"
                        )));
                    }
                    let mip_count = if args.kind == VIEW_KIND_UAV {
                        1
                    } else if args.tex_mip_levels == 0 || args.tex_mip_levels == u32::MAX {
                        (*mip_levels as u32).saturating_sub(mip_start).max(1)
                    } else {
                        args.tex_mip_levels
                    };
                    let slice_start = args.tex_first_array_slice;
                    if slice_start >= (*depth_or_array as u32).max(1) {
                        return Err(Mt4Error::InvalidArg(format!(
                            "texture view slice_start {slice_start} >= array_size {depth_or_array}"
                        )));
                    }
                    let slice_count = if args.tex_array_size == 0 || args.tex_array_size == u32::MAX {
                        (*depth_or_array as u32).saturating_sub(slice_start).max(1)
                    } else {
                        args.tex_array_size
                    };

                    let view_mip_count = mip_count
                        .min((*mip_levels as u32).saturating_sub(mip_start).max(1));
                    let (view_slice_start, view_slice_count, slice_mismatch) =
                        if target_tex_type == Mt4TextureType::D3 {
                            // Metal 3D textures always have arrayLength == 1; FirstWSlice/WSize are
                            // preserved in DescriptorEntry for software ClearUAV range handling.
                            (0u32, 1u32, false)
                        } else {
                            let clamped = slice_count.min(
                                (*depth_or_array as u32).saturating_sub(slice_start).max(1),
                            );
                            (
                                slice_start,
                                clamped,
                                slice_start != 0 || clamped != *depth_or_array as u32,
                            )
                        };

                    let is_stencil_green = target_fmt == Mt4PixelFormat::X32_STENCIL8;
                    let custom_swizzle = if args.kind == VIEW_KIND_SRV {
                        d3d12_shader4_component_mapping_to_swizzle(
                            args.shader_4_comp_mapping,
                            is_stencil_green,
                        )
                    } else {
                        None
                    };
                    let view_tex = if let Some(swz) = custom_swizzle {
                        texture.new_view_swizzled(
                            target_fmt,
                            target_tex_type,
                            (mip_start, view_mip_count),
                            (view_slice_start, view_slice_count),
                            swz,
                        )?
                    } else if target_fmt != *mt4_format
                        || target_tex_type != base_tex_type
                        || mip_start != 0
                        || view_mip_count != *mip_levels as u32
                        || slice_mismatch
                    {
                        texture.new_view(
                            target_fmt,
                            target_tex_type,
                            mip_start,
                            view_mip_count,
                            view_slice_start,
                            view_slice_count,
                        )?
                    } else {
                        texture.clone()
                    };
                    let rid = view_tex.gpu_resource_id();
                    let kind = if args.kind == VIEW_KIND_SRV {
                        DescriptorKind::SrvTexture
                    } else {
                        DescriptorKind::UavTexture
                    };
                    let metadata =
                        if args.kind == VIEW_KIND_SRV && args.resource_min_lod_clamp > 0.0 {
                            args.resource_min_lod_clamp.to_bits() as u64
                        } else {
                            0
                        };
                    Ok(DescriptorEntry {
                        kind,
                        resource: Some(res.clone()),
                        texture: Some(view_tex),
                        texture_type: Some(target_tex_type),
                        sampler: None,
                        gpu_va: 0,
                        resource_id: rid,
                        format: if args.format != 0 { args.format } else { *dxgi_format },
                        mip_level: mip_start,
                        array_slice: slice_start,
                        array_size: if args.tex_array_size == u32::MAX {
                            u32::MAX
                        } else {
                            slice_count
                        },
                        width: (*width >> mip_start).max(1),
                        height: (*height >> mip_start).max(1),
                        metadata,
                        snapshot_id: 0,
                    })
                }
            }
        }
        VIEW_KIND_RTV | VIEW_KIND_DSV => {
            let Some(res) = resource else {
                return Ok(DescriptorEntry {
                    kind: if args.kind == VIEW_KIND_RTV {
                        DescriptorKind::Rtv
                    } else {
                        DescriptorKind::Dsv
                    },
                    ..Default::default()
                });
            };
            match &res.backing {
                ResourceBacking::Texture {
                    texture,
                    width,
                    height,
                    dxgi_format,
                    mt4_format,
                    mip_levels,
                    depth_or_array,
                    sample_count,
                    dimension,
                } => {
                    let target_tex_type = if args.kind == VIEW_KIND_RTV {
                        rtv_dimension_to_mt4(
                            args.view_dimension,
                            *dimension,
                            *depth_or_array,
                            *sample_count,
                        )?
                    } else {
                        dsv_dimension_to_mt4(
                            args.view_dimension,
                            *dimension,
                            *depth_or_array,
                            *sample_count,
                        )?
                    };
                    let base_tex_type =
                        resolve_base_texture_type(*dimension, *depth_or_array, *sample_count);

                    let mip = args.tex_most_detailed_mip;
                    if mip >= (*mip_levels as u32).max(1) {
                        return Err(Mt4Error::InvalidArg(format!(
                            "RTV/DSV mip_slice {mip} >= mip_levels {mip_levels}"
                        )));
                    }
                    let is_3d = target_tex_type == Mt4TextureType::D3;
                    let max_slices = if is_3d {
                        ((*depth_or_array as u32) >> mip).max(1)
                    } else {
                        (*depth_or_array as u32).max(1)
                    };
                    let slice = args.tex_first_array_slice;
                    if slice >= max_slices {
                        return Err(Mt4Error::InvalidArg(format!(
                            "RTV/DSV array_slice {slice} >= max_slices {max_slices}"
                        )));
                    }
                    let is_array_view = matches!(
                        target_tex_type,
                        Mt4TextureType::D1Array
                            | Mt4TextureType::D2Array
                            | Mt4TextureType::D2MultisampleArray
                            | Mt4TextureType::D3
                    );
                    let array_size = if is_array_view {
                        if args.tex_array_size == u32::MAX {
                            u32::MAX
                        } else {
                            args.tex_array_size.max(1)
                        }
                    } else {
                        1
                    };
                    let view_slice_start = if is_3d { 0 } else { slice };
                    let view_slice_count = if is_3d {
                        1
                    } else if is_array_view {
                        if args.tex_array_size == u32::MAX {
                            (*depth_or_array as u32).saturating_sub(slice).max(1)
                        } else {
                            args.tex_array_size.max(1)
                        }
                    } else {
                        1
                    };

                    let target_fmt = if args.format != 0 && args.format != *dxgi_format {
                        if args.kind == VIEW_KIND_DSV {
                            dxgi_to_mt4_depth_format(args.format).unwrap_or(*mt4_format)
                        } else {
                            dxgi_to_mt4_color_format(args.format).unwrap_or(*mt4_format)
                        }
                    } else {
                        *mt4_format
                    };
                    let need_view = target_fmt != *mt4_format
                        || target_tex_type != base_tex_type
                        || mip != 0
                        || (is_3d && *mip_levels > 1)
                        || (!is_3d
                            && (view_slice_start != 0
                                || view_slice_count != *depth_or_array as u32));
                    let view_tex = if need_view {
                        texture.new_view(
                            target_fmt,
                            target_tex_type,
                            mip,
                            1,
                            view_slice_start,
                            view_slice_count,
                        )?
                    } else {
                        texture.clone()
                    };
                    let rid = view_tex.gpu_resource_id();
                    Ok(DescriptorEntry {
                        kind: if args.kind == VIEW_KIND_RTV {
                            DescriptorKind::Rtv
                        } else {
                            DescriptorKind::Dsv
                        },
                        resource: Some(res.clone()),
                        texture: Some(view_tex),
                        texture_type: None,
                        sampler: None,
                        gpu_va: 0,
                        resource_id: rid,
                        format: if args.format != 0 { args.format } else { *dxgi_format },
                        mip_level: mip,
                        array_slice: slice,
                        array_size,
                        width: (*width >> mip).max(1),
                        height: (*height >> mip).max(1),
                        metadata: if args.kind == VIEW_KIND_DSV {
                            args.dsv_flags as u64
                        } else {
                            0
                        },
                        snapshot_id: 0,
                    })
                }
                ResourceBacking::Buffer { .. } => Err(Mt4Error::InvalidArg(
                    "RTV/DSV on buffer resource unsupported".into(),
                )),
            }
        }
        other => Err(Mt4Error::InvalidArg(format!("unknown view kind {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use mt4_hal::Mt4Device;
    use mt4_wire::UnixCreateCommittedResourceArgs;

    use super::*;
    use crate::resource::{
        D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };

    fn empty_view_args(kind: u32) -> UnixCreateViewArgs {
        UnixCreateViewArgs {
            device: 0,
            kind,
            format: 0,
            resource: 0,
            dest_cpu_ptr: 0,
            counter_resource: 0,
            counter_offset: 0,
            buffer_first_elem: 0,
            buffer_num_elems: 0,
            buffer_stride: 0,
            buffer_flags: 0,
            cbv_size_bytes: 0,
            view_dimension: 0,
            shader_4_comp_mapping: 0,
            tex_most_detailed_mip: 0,
            tex_mip_levels: 0,
            tex_first_array_slice: 0,
            tex_array_size: 0,
            tex_plane_slice: 0,
            resource_min_lod_clamp: 0.0,
            sampler_filter: 0,
            sampler_addr: [1, 1, 1],
            sampler_mip_lod_bias: 0.0,
            sampler_max_aniso: 1,
            sampler_cmp_func: 1,
            sampler_min_lod: 0.0,
            sampler_max_lod: 1000.0,
            sampler_border_color: [0.0; 4],
            dsv_flags: 0,
        }
    }

    fn make_buffer_res(dev: &Mt4Device, size: u64, uav: bool) -> Arc<ResourceState> {
        let args = UnixCreateCommittedResourceArgs {
            device: 0,
            heap_type: if uav {
                D3D12_HEAP_TYPE_CUSTOM
            } else {
                D3D12_HEAP_TYPE_UPLOAD
            },
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: if uav {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                0
            },
            alignment: 0,
            width: size,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            initial_state: 0,
            has_clear_value: 0,
            clear_format: 0,
            clear_depth: 0.0,
            clear_color: [0.0; 4],
            clear_stencil: 0,
            _pad: [0; 7],
            out_resource: 0,
            out_gpu_va: 0,
            out_cpu_ptr: 0,
        };
        Arc::new(ResourceState::create_committed(dev, &args).unwrap())
    }

    fn make_tex_res(dev: &Mt4Device, format: u32, flags: u32, array_len: u16) -> Arc<ResourceState> {
        let args = UnixCreateCommittedResourceArgs {
            device: 0,
            heap_type: D3D12_HEAP_TYPE_DEFAULT,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            resource_flags: flags,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: array_len,
            mip_levels: 2,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            initial_state: 0,
            has_clear_value: 0,
            clear_format: 0,
            clear_depth: 0.0,
            clear_color: [0.0; 4],
            clear_stencil: 0,
            _pad: [0; 7],
            out_resource: 0,
            out_gpu_va: 0,
            out_cpu_ptr: 0,
        };
        Arc::new(ResourceState::create_committed(dev, &args).unwrap())
    }

    #[test]
    fn bindless_gpu_buffer_write_and_copy_descriptors_simple() {
        let dev = Mt4Device::create_system_default().unwrap();

        let cpu_heap = DescriptorHeapState::new(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, 0)
            .unwrap();
        assert!(!cpu_heap.is_shader_visible());
        assert_eq!(cpu_heap.gpu_start, 0);

        let gpu_heap = DescriptorHeapState::new(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        )
        .unwrap();
        assert!(gpu_heap.is_shader_visible());
        assert_ne!(gpu_heap.gpu_start, 0);

        let buf_res = make_buffer_res(&dev, 1024, true);
        let rtv_tex_res = make_tex_res(
            &dev,
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            2,
        );
        let uav_tex_res = make_tex_res(
            &dev,
            42, // DXGI_FORMAT_R32_UINT (valid with MTLTextureUsageShaderAtomic)
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            2,
        );

        // Slot 0: CBV using BufferLocation + SizeInBytes
        let mut cbv = empty_view_args(VIEW_KIND_CBV);
        cbv.buffer_first_elem = buf_res.gpu_va() + 256;
        cbv.cbv_size_bytes = 256;
        cpu_heap.create_view(&dev, 0, &cbv, None).unwrap();

        // Slot 1: SRV structured buffer
        let mut srv_buf = empty_view_args(VIEW_KIND_SRV);
        srv_buf.view_dimension = 1; // D3D12_SRV_DIMENSION_BUFFER
        srv_buf.buffer_first_elem = 4;
        srv_buf.buffer_num_elems = 16;
        srv_buf.buffer_stride = 32;
        cpu_heap
            .create_view(&dev, 1, &srv_buf, Some(buf_res.clone()))
            .unwrap();

        // Slot 2: UAV texture slice 1, mip 1
        let mut uav_tex = empty_view_args(VIEW_KIND_UAV);
        uav_tex.format = 42;
        uav_tex.view_dimension = 5; // D3D12_UAV_DIMENSION_TEXTURE2DARRAY
        uav_tex.tex_most_detailed_mip = 1;
        uav_tex.tex_first_array_slice = 1;
        uav_tex.tex_array_size = 1;
        cpu_heap
            .create_view(&dev, 2, &uav_tex, Some(uav_tex_res))
            .unwrap();

        // Slot 3: SRV texture2D array
        let mut srv_tex = empty_view_args(VIEW_KIND_SRV);
        srv_tex.format = 28;
        srv_tex.view_dimension = 5; // D3D12_SRV_DIMENSION_TEXTURE2DARRAY
        srv_tex.tex_most_detailed_mip = 0;
        srv_tex.tex_mip_levels = 2;
        srv_tex.tex_first_array_slice = 0;
        srv_tex.tex_array_size = 2;
        cpu_heap
            .create_view(&dev, 3, &srv_tex, Some(rtv_tex_res.clone()))
            .unwrap();

        // Slot 4: UAV raw buffer
        let mut uav_buf = empty_view_args(VIEW_KIND_UAV);
        uav_buf.view_dimension = 1; // D3D12_UAV_DIMENSION_BUFFER
        uav_buf.buffer_flags = D3D12_BUFFER_SRV_FLAG_RAW;
        uav_buf.buffer_first_elem = 8;
        uav_buf.buffer_num_elems = 32;
        cpu_heap
            .create_view(&dev, 4, &uav_buf, Some(buf_res.clone()))
            .unwrap();

        // Copy CPU heap [0..5] -> shader-visible GPU heap [2..7]
        copy_descriptors_simple(&gpu_heap, 2, &cpu_heap, 0, 5).unwrap();

        // Verify shared StorageModeShared GPU buffer bytes match 24-byte IRDescriptorTableEntry exactly.
        assert_eq!(DESCRIPTOR_STRIDE, 24);
        assert_eq!(gpu_heap.stride, 24);

        let rec_cbv = gpu_heap.read_raw_record(2).unwrap();
        assert_eq!(rec_cbv.gpu_va, buf_res.gpu_va() + 256);
        assert_eq!(rec_cbv.texture_view_id, 0);
        assert_eq!(rec_cbv.metadata, 256);

        let rec_srv = gpu_heap.read_raw_record(3).unwrap();
        assert_eq!(rec_srv.gpu_va, buf_res.gpu_va() + 4 * 32);
        assert_eq!(rec_srv.texture_view_id, 0);
        assert_eq!(rec_srv.metadata, 16 * 32);

        let rec_uav = gpu_heap.read_raw_record(4).unwrap();
        assert_eq!(rec_uav.gpu_va, 0);
        assert_ne!(rec_uav.texture_view_id, 0);
        assert_eq!(rec_uav.metadata, 0);
        assert_eq!(gpu_heap.get_slot(4).unwrap().width, 8); // 16 >> 1
        assert_eq!(gpu_heap.get_slot(4).unwrap().mip_level, 1);
        assert_eq!(gpu_heap.get_slot(4).unwrap().array_slice, 1);

        let rec_srv_tex = gpu_heap.read_raw_record(5).unwrap();
        assert_eq!(rec_srv_tex.gpu_va, 0);
        assert_ne!(rec_srv_tex.texture_view_id, 0);
        assert_eq!(gpu_heap.get_slot(5).unwrap().width, 16);

        let rec_uav_buf = gpu_heap.read_raw_record(6).unwrap();
        assert_eq!(rec_uav_buf.gpu_va, buf_res.gpu_va() + 8 * 4);
        assert_eq!(rec_uav_buf.texture_view_id, 0);
        assert_eq!(rec_uav_buf.metadata, 32 * 4);

        // Verify raw GPU memory directly via Mt4Buffer::as_slice() at 24-byte stride
        let raw_slice = unsafe { gpu_heap.gpu_buffer.as_ref().unwrap().as_slice().unwrap() };
        let slot2_bytes = &raw_slice[2 * 24..3 * 24];
        assert_eq!(
            u64::from_le_bytes(slot2_bytes[0..8].try_into().unwrap()),
            buf_res.gpu_va() + 256
        );
        assert_eq!(
            u64::from_le_bytes(slot2_bytes[8..16].try_into().unwrap()),
            0
        );
        assert_eq!(
            u64::from_le_bytes(slot2_bytes[16..24].try_into().unwrap()),
            256
        );

        // Overlapping same-heap copy [2..4] -> [3..5]
        copy_descriptors_simple(&gpu_heap, 3, &gpu_heap, 2, 2).unwrap();
        assert_eq!(gpu_heap.get_slot(3).unwrap().kind, DescriptorKind::Cbv);
        assert_eq!(gpu_heap.get_slot(4).unwrap().kind, DescriptorKind::SrvBuffer);
        assert_eq!(gpu_heap.read_raw_record(3).unwrap().gpu_va, buf_res.gpu_va() + 256);
        assert_eq!(gpu_heap.read_raw_record(4).unwrap().gpu_va, buf_res.gpu_va() + 4 * 32);

        // Mismatched heap types and OOB copies must fail with InvalidArg
        let samp_heap = DescriptorHeapState::new(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        )
        .unwrap();
        assert!(matches!(
            copy_descriptors_simple(&samp_heap, 0, &gpu_heap, 0, 1),
            Err(Mt4Error::InvalidArg(_))
        ));
        assert!(matches!(
            copy_descriptors_simple(&gpu_heap, 6, &cpu_heap, 0, 3),
            Err(Mt4Error::InvalidArg(_))
        ));

        // Sampler, RTV, and DSV views
        let mut samp_args = empty_view_args(VIEW_KIND_SAMPLER);
        samp_args.sampler_filter = 0x15;
        samp_heap.create_view(&dev, 0, &samp_args, None).unwrap();
        let rec_samp = samp_heap.read_raw_record(0).unwrap();
        assert_eq!(samp_heap.get_slot(0).unwrap().kind, DescriptorKind::Sampler);
        assert_ne!(rec_samp.gpu_va, 0);
        assert_eq!(rec_samp.texture_view_id, 0);

        let rtv_heap = DescriptorHeapState::new(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4, 0).unwrap();
        let mut rtv_args = empty_view_args(VIEW_KIND_RTV);
        rtv_args.format = 28;
        rtv_args.view_dimension = 5; // TEXTURE2DARRAY
        rtv_args.tex_most_detailed_mip = 1;
        rtv_args.tex_first_array_slice = 1;
        rtv_args.tex_array_size = 1;
        rtv_heap.create_view(&dev, 0, &rtv_args, Some(rtv_tex_res)).unwrap();
        assert_eq!(rtv_heap.get_slot(0).unwrap().width, 8);

        let dsv_tex = make_tex_res(&dev, 40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, 1);
        let dsv_heap = DescriptorHeapState::new(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 4, 0).unwrap();
        let mut dsv_args = empty_view_args(VIEW_KIND_DSV);
        dsv_args.format = 40; // DXGI_FORMAT_D32_FLOAT
        dsv_args.view_dimension = 3; // D3D12_DSV_DIMENSION_TEXTURE2D
        dsv_heap.create_view(&dev, 0, &dsv_args, Some(dsv_tex)).unwrap();
        assert_eq!(dsv_heap.get_slot(0).unwrap().kind, DescriptorKind::Dsv);
    }
}
