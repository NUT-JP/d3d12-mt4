//! D3D12 explicit memory heaps (`ID3D12Heap`) backed by Metal `MTLHeap`.

use mt4_hal::{
    HeapDescriptor, Mt4Allocation, Mt4CpuCacheMode, Mt4Device, Mt4HazardTrackingMode, Mt4Heap,
    Mt4HeapType, Mt4StorageMode,
};
use mt4_wire::UnixCreateHeapArgs;

use crate::resource::{
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD,
};
use crate::status::{Mt4Error, Mt4Result};

pub const D3D12_HEAP_FLAG_DENY_BUFFERS: u32 = 0x4;
pub const D3D12_HEAP_FLAG_ALLOW_DISPLAY: u32 = 0x8;
pub const D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES: u32 = 0x40;
pub const D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES: u32 = 0x80;
pub const D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH: u32 = 0x200;

pub const D3D12_CPU_PAGE_PROPERTY_UNKNOWN: u32 = 0;
pub const D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE: u32 = 1;
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE: u32 = 2;
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_BACK: u32 = 3;

pub struct HeapState {
    pub hal: Mt4Heap,
    pub heap_type: u32,
    pub heap_flags: u32,
    pub size_in_bytes: u64,
    pub alignment: u64,
    pub storage_mode: Mt4StorageMode,
}

unsafe impl Send for HeapState {}
unsafe impl Sync for HeapState {}

impl HeapState {
    pub fn create(device: &Mt4Device, args: &UnixCreateHeapArgs) -> Mt4Result<Self> {
        if args.size_in_bytes == 0 {
            return Err(Mt4Error::InvalidArg("CreateHeap size_in_bytes must be > 0".into()));
        }
        if args.alignment != 0 && args.alignment != 65536 && args.alignment != 4_194_304 {
            return Err(Mt4Error::InvalidArg(format!(
                "CreateHeap invalid alignment {}",
                args.alignment
            )));
        }
        if (args.heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY) != 0 {
            return Err(Mt4Error::InvalidArg(
                "CreateHeap does not support D3D12_HEAP_FLAG_ALLOW_DISPLAY".into(),
            ));
        }
        if (args.heap_flags & D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH) != 0
            && (args.heap_type != D3D12_HEAP_TYPE_CUSTOM
                || args.cpu_page_property != D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                || args.memory_pool != 1)
        {
            return Err(Mt4Error::InvalidArg(
                "D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH is only valid on CUSTOM WRITE_BACK L0 heaps"
                    .into(),
            ));
        }
        let all_deny = D3D12_HEAP_FLAG_DENY_BUFFERS
            | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES
            | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES;
        if (args.heap_flags & all_deny) == all_deny {
            return Err(Mt4Error::InvalidArg(
                "CreateHeap cannot deny all resource classes".into(),
            ));
        }

        let storage_mode = match args.heap_type {
            D3D12_HEAP_TYPE_DEFAULT => {
                if args.cpu_page_property != D3D12_CPU_PAGE_PROPERTY_UNKNOWN || args.memory_pool != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "non-CUSTOM heap requires UNKNOWN CPUPageProperty and MemoryPool".into(),
                    ));
                }
                Mt4StorageMode::Private
            }
            D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK => {
                if args.cpu_page_property != D3D12_CPU_PAGE_PROPERTY_UNKNOWN || args.memory_pool != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "non-CUSTOM heap requires UNKNOWN CPUPageProperty and MemoryPool".into(),
                    ));
                }
                Mt4StorageMode::Shared
            }
            D3D12_HEAP_TYPE_CUSTOM => {
                // Apple Silicon is a UMA architecture: only D3D12_MEMORY_POOL_L0 (1) is supported.
                if args.cpu_page_property == D3D12_CPU_PAGE_PROPERTY_UNKNOWN
                    || args.cpu_page_property > D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                    || args.memory_pool != 1
                {
                    return Err(Mt4Error::InvalidArg(
                        "CUSTOM heap requires valid CPUPageProperty (1..=3) and MemoryPool L0 (1) on UMA".into(),
                    ));
                }
                if args.cpu_page_property == D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE {
                    Mt4StorageMode::Private
                } else {
                    Mt4StorageMode::Shared
                }
            }
            other => {
                return Err(Mt4Error::InvalidArg(format!("invalid heap_type {other}")));
            }
        };

        let expanded_size = args
            .size_in_bytes
            .checked_add(args.size_in_bytes / 2)
            .ok_or_else(|| Mt4Error::InvalidArg("heap size_in_bytes overflow".into()))?;
        let aligned_size = expanded_size
            .max(65536)
            .checked_next_multiple_of(65536)
            .ok_or_else(|| Mt4Error::InvalidArg("heap aligned size overflow".into()))?;

        let desc = HeapDescriptor {
            size: aligned_size,
            storage_mode,
            cpu_cache_mode: Mt4CpuCacheMode::DefaultCache,
            hazard_tracking_mode: Mt4HazardTrackingMode::Default,
            heap_type: Mt4HeapType::Placement,
        };

        let hal = device.new_heap(&desc)?;
        let alignment = if args.alignment == 0 {
            65536
        } else {
            args.alignment
        };

        Ok(Self {
            hal,
            heap_type: args.heap_type,
            heap_flags: args.heap_flags,
            size_in_bytes: args.size_in_bytes,
            alignment,
            storage_mode,
        })
    }

    pub fn allocation_raw(&self) -> usize {
        self.hal.allocation_raw() as usize
    }
}
