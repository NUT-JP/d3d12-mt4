//! D3D12 `ID3D12QueryHeap` (`TIMESTAMP`, `OCCLUSION`, `BINARY_OCCLUSION`)
//! backed by Metal 4 `MTL4CounterHeap` and `visibilityResultBuffer`.

use mt4_hal::{
    Mt4Allocation, Mt4Buffer, Mt4CounterHeap, Mt4CounterHeapType, Mt4Device, Mt4ResourceOptions,
};

use crate::status::{Mt4Error, Mt4Result};

pub const D3D12_QUERY_HEAP_TYPE_OCCLUSION: u32 = 0;
pub const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS: u32 = 2;
pub const D3D12_QUERY_HEAP_TYPE_SO_STATISTICS: u32 = 3;
pub const D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP: u32 = 5;

pub const D3D12_QUERY_TYPE_OCCLUSION: u32 = 0;
pub const D3D12_QUERY_TYPE_BINARY_OCCLUSION: u32 = 1;
pub const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;

/// Apple AGX `MTL4CounterHeap` supports up to 4096 entries per heap; larger D3D12
/// timestamp query heaps are transparently chunked across multiple counter heaps.
pub const MAX_COUNTER_HEAP_CHUNK: u32 = 4096;

pub enum QueryHeapBacking {
    Timestamp(Vec<Mt4CounterHeap>),
    VisibilityBuffer(Mt4Buffer),
}

pub struct QueryHeapState {
    pub heap_type: u32,
    pub count: u32,
    pub backing: QueryHeapBacking,
}

unsafe impl Send for QueryHeapState {}
unsafe impl Sync for QueryHeapState {}

impl QueryHeapState {
    pub fn create(device: &Mt4Device, heap_type: u32, count: u32) -> Mt4Result<Self> {
        if count == 0 {
            return Err(Mt4Error::InvalidArg("QueryHeap Count must be > 0".into()));
        }
        let backing = match heap_type {
            D3D12_QUERY_HEAP_TYPE_TIMESTAMP | D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP => {
                let mut chunks = Vec::new();
                let mut remaining = count;
                while remaining > 0 {
                    let chunk_len = remaining.min(MAX_COUNTER_HEAP_CHUNK);
                    chunks.push(device.new_counter_heap(Mt4CounterHeapType::Timestamp, chunk_len)?);
                    remaining -= chunk_len;
                }
                QueryHeapBacking::Timestamp(chunks)
            }
            D3D12_QUERY_HEAP_TYPE_OCCLUSION
            | D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
            | D3D12_QUERY_HEAP_TYPE_SO_STATISTICS => {
                let byte_len = (count as u64).saturating_mul(8).max(8);
                let buf = device.new_buffer(byte_len, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)?;
                QueryHeapBacking::VisibilityBuffer(buf)
            }
            other => {
                return Err(Mt4Error::InvalidArg(format!(
                    "unsupported D3D12_QUERY_HEAP_TYPE {other}"
                )));
            }
        };

        Ok(Self {
            heap_type,
            count,
            backing,
        })
    }

    pub fn counter_heap(&self) -> Option<&Mt4CounterHeap> {
        match &self.backing {
            QueryHeapBacking::Timestamp(chunks) => chunks.first(),
            _ => None,
        }
    }

    pub fn counter_heap_slot(&self, index: u32) -> Option<(&Mt4CounterHeap, u32)> {
        match &self.backing {
            QueryHeapBacking::Timestamp(chunks) => {
                if index >= self.count {
                    return None;
                }
                let chunk_idx = (index / MAX_COUNTER_HEAP_CHUNK) as usize;
                let local_idx = index % MAX_COUNTER_HEAP_CHUNK;
                chunks.get(chunk_idx).map(|ch| (ch, local_idx))
            }
            _ => None,
        }
    }

    pub fn counter_heap_chunks(&self) -> Option<&[Mt4CounterHeap]> {
        match &self.backing {
            QueryHeapBacking::Timestamp(chunks) => Some(chunks.as_slice()),
            _ => None,
        }
    }

    pub fn visibility_buffer(&self) -> Option<&Mt4Buffer> {
        match &self.backing {
            QueryHeapBacking::VisibilityBuffer(buf) => Some(buf),
            _ => None,
        }
    }

    pub fn allocation_raw(&self) -> usize {
        match &self.backing {
            QueryHeapBacking::VisibilityBuffer(buf) => buf.allocation_raw() as usize,
            QueryHeapBacking::Timestamp(_) => 0,
        }
    }
}
