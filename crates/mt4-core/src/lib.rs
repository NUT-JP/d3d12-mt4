//! Native `aarch64-apple-darwin` D3D12-to-Metal 4 translation engine (`mt4-core`).

pub mod command_allocator;
pub mod command_list;
pub mod command_queue;
pub mod command_signature;
pub mod descriptor_heap;
pub mod device;
pub mod dxgi_format;
pub mod fence;
pub mod handle_table;
pub mod heap;
pub mod pso_cache;
pub mod query_heap;
pub mod residency;
pub mod resource;
pub mod retire;
pub mod root_signature;
pub mod status;
pub mod swapchain;

use core::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use mt4_hal::Mt4Device;
use mt4_wire::{
    ChunkSlice, CommandAllocatorTag, CommandListTag, CommandQueueTag, CommandSignatureTag,
    DescriptorHeapTag, DeviceTag, FenceTag, Handle, HeapTag, IndirectArgumentWire,
    InputElementWire, Mt4ObjectKind, Mt4UnixOp, PipelineStateTag, QueryHeapTag, ResourceTag,
    RootSignatureTag, SwapChainTag, UnixCloseCommandListArgs, UnixCopyDescriptorsSimpleArgs,
    UnixCreateCommandAllocatorArgs, UnixCreateCommandListArgs, UnixCreateCommandQueueArgs,
    UnixCreateCommandSignatureArgs, UnixCreateCommittedResourceArgs,
    UnixCreateComputePipelineStateArgs, UnixCreateDescriptorHeapArgs, UnixCreateDeviceArgs,
    UnixCreateFenceArgs, UnixCreateGraphicsPipelineStateArgs, UnixCreateHeapArgs,
    UnixCreatePlacedResourceArgs, UnixCreateQueryHeapArgs, UnixCreateRootSignatureArgs,
    UnixCreateSwapChainForHwndArgs, UnixCreateViewArgs, UnixDestroyObjectArgs,
    UnixExecuteCommandListsArgs, UnixFenceGetCompletedValueArgs, UnixFenceSignalCpuArgs,
    UnixGetResourceAllocationInfoArgs, UnixInitArgs, UnixMapResourceArgs,
    UnixQueryAdapterInfoArgs, UnixQueueSignalWaitArgs,
    UnixResetCommandAllocatorArgs, UnixResetCommandListArgs,
    UnixSwapChainGetCurrentBackBufferIndexArgs, UnixSwapChainPresentArgs,
    UnixSwapChainResizeBuffersArgs, UnixUnmapResourceArgs, UnixWaitForFenceArgs,
    MT4_WIRE_ABI_VERSION,
};

pub use command_allocator::CommandAllocatorState;
pub use command_list::{CmdListPhase, CommandListState};
pub use command_queue::CommandQueueState;
pub use command_signature::{
    CommandSignatureState, IndirectActionKind, IndirectArgEntry, IndirectArgKind,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
};
pub use descriptor_heap::{
    build_descriptor_entry, BindlessDescriptorRecord, DescriptorEntry, DescriptorHeapState,
    DescriptorKind, IrDescriptorTableEntry, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, DESCRIPTOR_STRIDE,
    VIEW_KIND_CBV, VIEW_KIND_DSV, VIEW_KIND_RTV, VIEW_KIND_SAMPLER, VIEW_KIND_SRV, VIEW_KIND_UAV,
};
pub use device::{DeviceState, ObjectTables};
pub use fence::FenceState;
pub use heap::{
    HeapState, D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
};
pub use pso_cache::PipelineState;
pub use query_heap::{
    QueryHeapState, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_TIMESTAMP,
};
pub use resource::{
    ResourceState, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
};
pub use root_signature::{parse_serialized_root_signature, serialize_v1_rts0, RootSignatureState};
pub use status::{
    Mt4Error, Mt4Result, DXGI_ERROR_INVALID_CALL, E_FAIL, E_INVALIDARG, E_NOINTERFACE,
    E_NOTIMPL, E_OUTOFMEMORY, STATUS_SUCCESS,
};
pub use swapchain::{MetalLayerProvider, MetalViewSurface, SwapChainState};

/// Top-level D3D12 engine owning all handles, Metal 4 devices, and resources.
pub struct Mt4Engine {
    tables: Arc<ObjectTables>,
    layer_provider: Option<Arc<dyn MetalLayerProvider>>,
    default_pso_cache_dir: Option<std::path::PathBuf>,
}

impl Default for Mt4Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Mt4Engine {
    pub fn new() -> Self {
        Self {
            tables: Arc::new(ObjectTables::new()),
            layer_provider: None,
            default_pso_cache_dir: None,
        }
    }

    pub fn with_layer_provider(layer_provider: Arc<dyn MetalLayerProvider>) -> Self {
        Self {
            tables: Arc::new(ObjectTables::new()),
            layer_provider: Some(layer_provider),
            default_pso_cache_dir: None,
        }
    }

    pub fn with_layer_provider_and_cache_dir(
        layer_provider: Arc<dyn MetalLayerProvider>,
        cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        Self {
            tables: Arc::new(ObjectTables::new()),
            layer_provider: Some(layer_provider),
            default_pso_cache_dir: cache_dir,
        }
    }

    pub fn tables(&self) -> &Arc<ObjectTables> {
        &self.tables
    }

    pub fn query_adapter_info(&self) -> Mt4Result<(String, u64, u32, i32)> {
        let dev = Mt4Device::create_system_default()?;
        let name = dev.name();
        let vram = dev.recommended_max_working_set_size();
        let reg = dev.registry_id();
        let luid_low = (reg & 0xFFFF_FFFF) as u32;
        let luid_high = ((reg >> 32) as i32).max(1);
        Ok((name, vram, luid_low, luid_high))
    }

    pub fn create_device(&self) -> Mt4Result<Handle<DeviceTag>> {
        let hal = Mt4Device::create_system_default()?;
        let env_dir = std::env::var_os("MT4_PSO_CACHE_DIR").filter(|v| !v.is_empty());
        let state = if let Some(val) = env_dir {
            let off = val == "0" || val.eq_ignore_ascii_case("off");
            let dir = (!off).then(|| std::path::PathBuf::from(val));
            Arc::new(DeviceState::with_pso_cache_dir(
                hal,
                self.tables.clone(),
                self.layer_provider.clone(),
                dir.as_deref(),
            )?)
        } else if let Some(dir) = &self.default_pso_cache_dir {
            Arc::new(DeviceState::with_pso_cache_dir(
                hal,
                self.tables.clone(),
                self.layer_provider.clone(),
                Some(dir.as_path()),
            )?)
        } else {
            Arc::new(DeviceState::new(
                hal,
                self.tables.clone(),
                self.layer_provider.clone(),
            )?)
        };
        Ok(self.tables.devices.insert(state))
    }

    pub fn create_device_with_pso_cache_dir(
        &self,
        cache_dir: Option<&Path>,
    ) -> Mt4Result<Handle<DeviceTag>> {
        let hal = Mt4Device::create_system_default()?;
        let state = Arc::new(DeviceState::with_pso_cache_dir(
            hal,
            self.tables.clone(),
            self.layer_provider.clone(),
            cache_dir,
        )?);
        Ok(self.tables.devices.insert(state))
    }

    pub fn get_device(&self, h: Handle<DeviceTag>) -> Mt4Result<Arc<DeviceState>> {
        self.tables
            .devices
            .get(h)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Device handle".into()))
    }

    pub fn destroy_object(&self, handle: u64, kind: u32) -> Mt4Result<()> {
        if handle == 0 {
            return Ok(());
        }
        match kind {
            x if x == Mt4ObjectKind::Device as u32 => {
                if let Some(dev) = self.tables.devices.remove(Handle::from_raw(handle)) {
                    dev.collect_retired();
                }
            }
            x if x == Mt4ObjectKind::CommandQueue as u32 => {
                if let Some(q) = self.tables.queues.remove(Handle::from_raw(handle)) {
                    let trackers = q.device.queue_trackers();
                    q.device.retirement.retire(&trackers, Box::new(q.clone()));
                }
            }
            x if x == Mt4ObjectKind::CommandAllocator as u32 => {
                if let Some(a) = self.tables.allocators.remove(Handle::from_raw(handle)) {
                    let trackers = a.device.queue_trackers();
                    a.device.retirement.retire(&trackers, Box::new(a.clone()));
                }
            }
            x if x == Mt4ObjectKind::CommandList as u32 => {
                if let Some(l) = self.tables.lists.remove(Handle::from_raw(handle)) {
                    l.mark_destroyed();
                    let trackers = l.device.queue_trackers();
                    l.device.retirement.retire(&trackers, Box::new(l.clone()));
                }
            }
            x if x == Mt4ObjectKind::Resource as u32 => {
                if let Some(r) = self.tables.resources.remove(Handle::from_raw(handle)) {
                    let raw = r.allocation_raw();
                    let devices = self.tables.devices.snapshot();
                    for dev in &devices {
                        let owns = dev.resolve_resource_handle(&r).is_some()
                            || (raw != 0 && dev.residency.active_ref_count(raw) > 0);
                        dev.unregister_resource_va(&r);
                        if owns || devices.len() == 1 {
                            let trackers = dev.queue_trackers();
                            if raw != 0 {
                                dev.residency
                                    .retire_allocation(&trackers, raw, Box::new(r.clone()));
                            } else {
                                dev.retirement.retire(&trackers, Box::new(r.clone()));
                            }
                        }
                    }
                }
            }
            x if x == Mt4ObjectKind::DescriptorHeap as u32 => {
                if let Some(heap) = self.tables.descriptor_heaps.remove(Handle::from_raw(handle)) {
                    let raw = heap.allocation_raw();
                    let devices = self.tables.devices.snapshot();
                    for dev in &devices {
                        let owns = dev.resolve_cpu_heap(heap.cpu_start).is_some()
                            || (raw != 0 && dev.residency.active_ref_count(raw) > 0);
                        dev.unregister_descriptor_heap(&heap);
                        if owns || devices.len() == 1 {
                            let trackers = dev.queue_trackers();
                            for view_tex in heap.drain_textures() {
                                let vraw = mt4_hal::Mt4Allocation::allocation_raw(&view_tex) as usize;
                                if vraw != 0 {
                                    dev.residency.retire_allocation(
                                        &trackers,
                                        vraw,
                                        Box::new(view_tex),
                                    );
                                }
                            }
                            if raw != 0 {
                                dev.residency
                                    .retire_allocation(&trackers, raw, Box::new(heap.clone()));
                            } else {
                                dev.retirement.retire(&trackers, Box::new(heap.clone()));
                            }
                        }
                    }
                }
            }
            x if x == Mt4ObjectKind::RootSignature as u32 => {
                if let Some(rs) = self.tables.root_signatures.remove(Handle::from_raw(handle)) {
                    for dev in self.tables.devices.snapshot() {
                        let trackers = dev.queue_trackers();
                        dev.retirement.retire(&trackers, Box::new(rs.clone()));
                    }
                }
            }
            x if x == Mt4ObjectKind::PipelineState as u32 => {
                if let Some(pso) = self.tables.pipelines.remove(Handle::from_raw(handle)) {
                    for dev in self.tables.devices.snapshot() {
                        dev.unmark_ir_pipeline(handle);
                        let trackers = dev.queue_trackers();
                        dev.retirement.retire(&trackers, Box::new(pso.clone()));
                    }
                }
            }
            x if x == Mt4ObjectKind::Fence as u32 => {
                if let Some(fence) = self.tables.fences.remove(Handle::from_raw(handle)) {
                    // D3D12 contract: releasing the final fence reference unblocks all
                    // pending GPU queue waits and CPU event waiters on that fence.
                    fence.destroy_signal_max();
                }
            }
            x if x == Mt4ObjectKind::SwapChain as u32 => {
                self.tables.swapchains.remove(Handle::from_raw(handle));
            }
            x if x == Mt4ObjectKind::Heap as u32 => {
                if let Some(heap) = self.tables.heaps.remove(Handle::from_raw(handle)) {
                    let raw = heap.allocation_raw();
                    let devices = self.tables.devices.snapshot();
                    for dev in &devices {
                        let owns = raw != 0 && dev.residency.active_ref_count(raw) > 0;
                        if owns || devices.len() == 1 {
                            let trackers = dev.queue_trackers();
                            if raw != 0 {
                                dev.residency
                                    .retire_allocation(&trackers, raw, Box::new(heap.clone()));
                            } else {
                                dev.retirement.retire(&trackers, Box::new(heap.clone()));
                            }
                        }
                    }
                }
            }
            x if x == Mt4ObjectKind::CommandSignature as u32 => {
                if let Some(sig) = self
                    .tables
                    .command_signatures
                    .remove(Handle::from_raw(handle))
                {
                    for dev in self.tables.devices.snapshot() {
                        let trackers = dev.queue_trackers();
                        dev.retirement.retire(&trackers, Box::new(sig.clone()));
                    }
                }
            }
            x if x == Mt4ObjectKind::QueryHeap as u32 => {
                if let Some(qh) = self.tables.query_heaps.remove(Handle::from_raw(handle)) {
                    let raw = qh.allocation_raw();
                    let dev_count = self.tables.devices.snapshot().len();
                    for dev in self.tables.devices.snapshot() {
                        let trackers = dev.queue_trackers();
                        if raw != 0 && (dev.residency.active_ref_count(raw) > 0 || dev_count == 1) {
                            dev.residency
                                .retire_allocation(&trackers, raw, Box::new(qh.clone()));
                        } else {
                            dev.retirement.retire(&trackers, Box::new(qh.clone()));
                        }
                    }
                }
            }
            other => {
                return Err(Mt4Error::InvalidArg(format!("unknown object kind {other}")));
            }
        }
        Ok(())
    }

    pub fn create_command_queue(
        &self,
        dev: Handle<DeviceTag>,
        queue_type: u32,
        priority: i32,
        flags: u32,
    ) -> Mt4Result<Handle<CommandQueueTag>> {
        let device = self.get_device(dev)?;
        let q = Arc::new(CommandQueueState::new(device, queue_type, priority, flags)?);
        Ok(self.tables.queues.insert(q))
    }

    pub fn create_command_allocator(
        &self,
        dev: Handle<DeviceTag>,
        list_type: u32,
    ) -> Mt4Result<Handle<CommandAllocatorTag>> {
        let device = self.get_device(dev)?;
        let alloc = Arc::new(CommandAllocatorState::new(device, list_type)?);
        Ok(self.tables.allocators.insert(alloc))
    }

    pub fn reset_command_allocator(&self, alloc: Handle<CommandAllocatorTag>) -> Mt4Result<()> {
        let a = self
            .tables
            .allocators
            .get(alloc)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandAllocator handle".into()))?;
        a.reset()
    }

    pub fn create_command_list(
        &self,
        dev: Handle<DeviceTag>,
        list_type: u32,
        alloc: Handle<CommandAllocatorTag>,
        _initial_pso: Handle<PipelineStateTag>,
    ) -> Mt4Result<Handle<CommandListTag>> {
        let device = self.get_device(dev)?;
        let allocator = self
            .tables
            .allocators
            .get(alloc)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandAllocator handle".into()))?;
        if list_type > 3 {
            return Err(Mt4Error::InvalidArg(format!(
                "invalid CommandList type {list_type}"
            )));
        }
        if allocator.list_type != list_type {
            return Err(Mt4Error::InvalidArg(format!(
                "CommandList type {list_type} != CommandAllocator type {}",
                allocator.list_type
            )));
        }
        let list = Arc::new(CommandListState::new(device, list_type, allocator)?);
        Ok(self.tables.lists.insert(list))
    }

    pub fn reset_command_list(
        &self,
        list: Handle<CommandListTag>,
        alloc: Handle<CommandAllocatorTag>,
        _initial_pso: Handle<PipelineStateTag>,
    ) -> Mt4Result<()> {
        let l = self
            .tables
            .lists
            .get(list)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandList handle".into()))?;
        let allocator = self
            .tables
            .allocators
            .get(alloc)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandAllocator handle".into()))?;
        l.reset(allocator)
    }

    pub fn close_command_list(
        &self,
        list: Handle<CommandListTag>,
        chunks: &[&[u8]],
    ) -> Mt4Result<()> {
        let l = self
            .tables
            .lists
            .get(list)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandList handle".into()))?;
        l.close(chunks)
    }

    pub fn execute_command_lists(
        &self,
        queue: Handle<CommandQueueTag>,
        lists: &[Handle<CommandListTag>],
    ) -> Mt4Result<()> {
        let q = self
            .tables
            .queues
            .get(queue)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandQueue handle".into()))?;
        let mut resolved = Vec::with_capacity(lists.len());
        for &lh in lists {
            let l = self
                .tables
                .lists
                .get(lh)
                .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandList handle in batch".into()))?;
            resolved.push(l);
        }
        q.execute_command_lists(&resolved)
    }

    pub fn create_committed_resource(
        &self,
        args: &UnixCreateCommittedResourceArgs,
    ) -> Mt4Result<(Handle<ResourceTag>, u64, u64)> {
        let device = self.get_device(Handle::from_raw(args.device))?;
        let res = Arc::new(ResourceState::create_committed(&device.hal, args)?);
        let gpu_va = res.gpu_va();
        let cpu_ptr = res.initial_cpu_ptr();
        device.register_resource_va(&res);
        device.residency.commit_pending();
        let handle = self.tables.resources.insert(res.clone());
        device.register_resource_handle(&res, handle.raw());
        Ok((handle, gpu_va, cpu_ptr))
    }

    pub fn create_heap(&self, args: &UnixCreateHeapArgs) -> Mt4Result<Handle<HeapTag>> {
        let device = self.get_device(Handle::from_raw(args.device))?;
        let heap = Arc::new(HeapState::create(&device.hal, args)?);
        device.residency.add_allocation(&heap.hal);
        device.residency.commit_pending();
        Ok(self.tables.heaps.insert(heap))
    }

    pub fn create_placed_resource(
        &self,
        args: &UnixCreatePlacedResourceArgs,
    ) -> Mt4Result<(Handle<ResourceTag>, u64, u64)> {
        let device = self.get_device(Handle::from_raw(args.device))?;
        let heap = self
            .tables
            .heaps
            .get(Handle::from_raw(args.heap))
            .ok_or_else(|| Mt4Error::InvalidArg("CreatePlacedResource invalid Heap handle".into()))?;
        let res = Arc::new(ResourceState::create_placed(&device.hal, &heap, args)?);
        let gpu_va = res.gpu_va();
        let cpu_ptr = res.initial_cpu_ptr();
        device.register_resource_va(&res);
        device.residency.commit_pending();
        let handle = self.tables.resources.insert(res.clone());
        device.register_resource_handle(&res, handle.raw());
        Ok((handle, gpu_va, cpu_ptr))
    }

    pub fn create_command_signature(
        &self,
        dev: Handle<DeviceTag>,
        rs: Handle<RootSignatureTag>,
        byte_stride: u32,
        node_mask: u32,
        args: &[IndirectArgumentWire],
    ) -> Mt4Result<Handle<CommandSignatureTag>> {
        let _device = self.get_device(dev)?;
        let root_sig = if rs.is_null() {
            None
        } else {
            Some(
                self.tables
                    .root_signatures
                    .get(rs)
                    .ok_or_else(|| Mt4Error::InvalidArg("invalid RootSignature handle".into()))?,
            )
        };
        let sig = Arc::new(CommandSignatureState::from_wire(
            byte_stride,
            node_mask,
            root_sig,
            args,
        )?);
        Ok(self.tables.command_signatures.insert(sig))
    }

    pub fn create_query_heap(
        &self,
        dev: Handle<DeviceTag>,
        query_type: u32,
        count: u32,
    ) -> Mt4Result<Handle<QueryHeapTag>> {
        let device = self.get_device(dev)?;
        let qh = Arc::new(QueryHeapState::create(&device.hal, query_type, count)?);
        if let Some(vis_buf) = qh.visibility_buffer() {
            device.residency.add_allocation(vis_buf);
            device.residency.commit_pending();
        }
        Ok(self.tables.query_heaps.insert(qh))
    }

    pub fn map_resource(&self, res: Handle<ResourceTag>) -> Mt4Result<u64> {
        let r = self
            .tables
            .resources
            .get(res)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Resource handle".into()))?;
        r.map()
    }

    pub fn create_fence(
        &self,
        dev: Handle<DeviceTag>,
        initial_value: u64,
        flags: u32,
    ) -> Mt4Result<Handle<FenceTag>> {
        let device = self.get_device(dev)?;
        let f = Arc::new(FenceState::new(&device.hal, initial_value, flags)?);
        Ok(self.tables.fences.insert(f))
    }

    pub fn fence_completed_value(&self, fence: Handle<FenceTag>) -> Mt4Result<u64> {
        let f = self
            .tables
            .fences
            .get(fence)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Fence handle".into()))?;
        Ok(f.completed_value())
    }

    pub fn wait_for_fence(
        &self,
        fence: Handle<FenceTag>,
        value: u64,
        timeout_ms: u64,
    ) -> Mt4Result<bool> {
        let f = self
            .tables
            .fences
            .get(fence)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Fence handle".into()))?;
        Ok(f.wait(value, timeout_ms))
    }

    pub fn fence_signal_cpu(&self, fence: Handle<FenceTag>, value: u64) -> Mt4Result<()> {
        let f = self
            .tables
            .fences
            .get(fence)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Fence handle".into()))?;
        f.signal_cpu(value);
        Ok(())
    }

    pub fn queue_signal(
        &self,
        queue: Handle<CommandQueueTag>,
        fence: Handle<FenceTag>,
        value: u64,
    ) -> Mt4Result<()> {
        let q = self
            .tables
            .queues
            .get(queue)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandQueue handle".into()))?;
        let f = self
            .tables
            .fences
            .get(fence)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Fence handle".into()))?;
        q.signal(&f, value);
        Ok(())
    }

    pub fn queue_wait(
        &self,
        queue: Handle<CommandQueueTag>,
        fence: Handle<FenceTag>,
        value: u64,
    ) -> Mt4Result<()> {
        let q = self
            .tables
            .queues
            .get(queue)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandQueue handle".into()))?;
        let f = self
            .tables
            .fences
            .get(fence)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid Fence handle".into()))?;
        q.wait(&f, value)?;
        Ok(())
    }

    pub fn create_descriptor_heap(
        &self,
        dev: Handle<DeviceTag>,
        heap_type: u32,
        num_descriptors: u32,
        flags: u32,
    ) -> Mt4Result<(Handle<DescriptorHeapTag>, u64, u64, u32)> {
        let device = self.get_device(dev)?;
        let heap = Arc::new(DescriptorHeapState::new(
            &device.hal,
            heap_type,
            num_descriptors,
            flags,
        )?);
        let cpu_start = heap.cpu_start;
        let gpu_start = heap.gpu_start;
        let stride = heap.stride;
        device.register_descriptor_heap(&heap);
        device.residency.commit_pending();
        let handle = self.tables.descriptor_heaps.insert(heap);
        Ok((handle, cpu_start, gpu_start, stride))
    }

    pub fn create_view(&self, args: &UnixCreateViewArgs) -> Mt4Result<()> {
        let device = self.get_device(Handle::from_raw(args.device))?;
        let (heap, slot_idx) = device
            .resolve_cpu_heap(args.dest_cpu_ptr)
            .ok_or_else(|| Mt4Error::InvalidArg("CreateView dest_cpu_ptr invalid".into()))?;
        let resource = if args.resource != 0 {
            let res = self
                .tables
                .resources
                .get(Handle::from_raw(args.resource))
                .ok_or_else(|| Mt4Error::InvalidArg("CreateView invalid resource".into()))?;
            device.register_resource_handle(&res, args.resource);
            Some(res)
        } else {
            None
        };
        let mut entry = build_descriptor_entry(&device.hal, args, resource)?;
        if args.kind == crate::descriptor_heap::VIEW_KIND_UAV && args.counter_resource != 0 {
            if entry.kind != DescriptorKind::UavBuffer || entry.resource_id != 0 {
                return Err(Mt4Error::InvalidArg(
                    "CreateView UAV counter_resource is only valid for non-typed buffer UAVs"
                        .into(),
                ));
            }
            let counter_res = self
                .tables
                .resources
                .get(Handle::from_raw(args.counter_resource))
                .ok_or_else(|| {
                    Mt4Error::InvalidArg("CreateView invalid counter_resource".into())
                })?;
            let cbuf = counter_res.as_buffer().ok_or_else(|| {
                Mt4Error::InvalidArg("CreateView UAV counter_resource must be a buffer".into())
            })?;
            let counter_va = counter_res.gpu_va();
            if counter_va == 0 {
                return Err(Mt4Error::InvalidArg(
                    "CreateView UAV counter_resource has null GPU VA".into(),
                ));
            }
            if !args.counter_offset.is_multiple_of(4) {
                return Err(Mt4Error::InvalidArg(format!(
                    "CreateView UAV counter_offset {} must be 4-byte aligned",
                    args.counter_offset
                )));
            }
            let end = args.counter_offset.checked_add(4).ok_or_else(|| {
                Mt4Error::InvalidArg("CreateView UAV counter_offset overflow".into())
            })?;
            if end > cbuf.len() {
                return Err(Mt4Error::InvalidArg(format!(
                    "CreateView UAV counter_offset {} exceeds counter buffer size {}",
                    args.counter_offset,
                    cbuf.len()
                )));
            }
            let final_va = counter_va.checked_add(args.counter_offset).ok_or_else(|| {
                Mt4Error::InvalidArg("CreateView UAV counter GPU VA overflow".into())
            })?;
            device.register_resource_handle(&counter_res, args.counter_resource);
            entry.resource_id = final_va;
        }
        let new_vraw = entry
            .texture
            .as_ref()
            .map_or(0, |tex| mt4_hal::Mt4Allocation::allocation_raw(tex) as usize);
        if matches!(entry.kind, DescriptorKind::Rtv | DescriptorKind::Dsv) {
            let snap_id = device.record_view_snapshot(entry.clone());
            entry.snapshot_id = snap_id;
        }
        let prev = heap.swap_slot(slot_idx, entry)?;
        if new_vraw != 0 {
            device.residency.add_raw_allocation(new_vraw);
        }
        if let Some(old_tex) = prev.and_then(|p| p.texture) {
            let old_raw = mt4_hal::Mt4Allocation::allocation_raw(&old_tex) as usize;
            if old_raw != 0 {
                device.residency.retire_allocation(
                    &device.queue_trackers(),
                    old_raw,
                    Box::new(old_tex),
                );
            }
        }
        Ok(())
    }

    pub fn copy_descriptors_simple(
        &self,
        args: &UnixCopyDescriptorsSimpleArgs,
    ) -> Mt4Result<()> {
        if args.num == 0 {
            return Ok(());
        }
        let device = self.get_device(Handle::from_raw(args.device))?;
        let (dst_heap, dst_start) = device
            .resolve_cpu_heap(args.dst_cpu)
            .ok_or_else(|| Mt4Error::InvalidArg("CopyDescriptorsSimple invalid dst_cpu".into()))?;
        let (src_heap, src_start) = device
            .resolve_cpu_heap(args.src_cpu)
            .ok_or_else(|| Mt4Error::InvalidArg("CopyDescriptorsSimple invalid src_cpu".into()))?;
        if dst_heap.heap_type != args.heap_type || src_heap.heap_type != args.heap_type {
            return Err(Mt4Error::InvalidArg(format!(
                "CopyDescriptorsSimple heap_type mismatch: args={}, dst={}, src={}",
                args.heap_type, dst_heap.heap_type, src_heap.heap_type
            )));
        }
        let (added_vraws, displaced_textures) = descriptor_heap::copy_descriptors_simple(
            &dst_heap,
            dst_start,
            &src_heap,
            src_start,
            args.num as usize,
        )?;
        for vraw in added_vraws {
            device.residency.add_raw_allocation(vraw);
        }
        if !displaced_textures.is_empty() {
            let trackers = device.queue_trackers();
            for old_tex in displaced_textures {
                let old_raw = mt4_hal::Mt4Allocation::allocation_raw(&old_tex) as usize;
                if old_raw != 0 {
                    device
                        .residency
                        .retire_allocation(&trackers, old_raw, Box::new(old_tex));
                }
            }
        }
        Ok(())
    }

    pub fn create_root_signature(
        &self,
        dev: Handle<DeviceTag>,
        blob: &[u8],
    ) -> Mt4Result<Handle<RootSignatureTag>> {
        let device = self.get_device(dev)?;
        let rs = Arc::new(RootSignatureState::from_blob(&device.hal, blob)?);
        Ok(self.tables.root_signatures.insert(rs))
    }

    pub fn create_compute_pipeline_state(
        &self,
        dev: Handle<DeviceTag>,
        rs: Handle<RootSignatureTag>,
        cs_bytes: &[u8],
        args: &UnixCreateComputePipelineStateArgs,
    ) -> Mt4Result<Handle<PipelineStateTag>> {
        let device = self.get_device(dev)?;
        let root_sig = if rs.is_null() {
            let embedded = RootSignatureState::from_blob(&device.hal, cs_bytes)
                .map_err(|e| Mt4Error::InvalidArg(format!("missing embedded root signature: {e}")))?;
            Arc::new(embedded)
        } else {
            self.tables
                .root_signatures
                .get(rs)
                .ok_or_else(|| Mt4Error::InvalidArg("invalid RootSignature handle".into()))?
        };
        let pso = device
            .pso_cache
            .create_compute_pso(&device.hal, root_sig, cs_bytes, args)?;
        let handle = self.tables.pipelines.insert(pso);
        if is_ir_shader_blob(cs_bytes) {
            device.mark_ir_pipeline(handle.raw());
        }
        Ok(handle)
    }

    pub fn create_graphics_pipeline_state(
        &self,
        dev: Handle<DeviceTag>,
        rs: Handle<RootSignatureTag>,
        vs_bytes: &[u8],
        ps_bytes: Option<&[u8]>,
        input_elements: &[InputElementWire],
        args: &UnixCreateGraphicsPipelineStateArgs,
    ) -> Mt4Result<Handle<PipelineStateTag>> {
        self.create_graphics_pipeline_state_with_so(
            dev,
            rs,
            vs_bytes,
            ps_bytes,
            input_elements,
            &[],
            args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_graphics_pipeline_state_with_so(
        &self,
        dev: Handle<DeviceTag>,
        rs: Handle<RootSignatureTag>,
        vs_bytes: &[u8],
        ps_bytes: Option<&[u8]>,
        input_elements: &[InputElementWire],
        so_entries: &[mt4_wire::SoDeclarationEntryWire],
        args: &UnixCreateGraphicsPipelineStateArgs,
    ) -> Mt4Result<Handle<PipelineStateTag>> {
        let device = self.get_device(dev)?;
        let root_sig = if rs.is_null() {
            let embedded = RootSignatureState::from_blob(&device.hal, vs_bytes)
                .or_else(|e| {
                    if let Some(ps) = ps_bytes {
                        RootSignatureState::from_blob(&device.hal, ps)
                    } else {
                        Err(e)
                    }
                })
                .map_err(|e| {
                    Mt4Error::InvalidArg(format!("missing embedded root signature: {e}"))
                })?;
            Arc::new(embedded)
        } else {
            self.tables
                .root_signatures
                .get(rs)
                .ok_or_else(|| Mt4Error::InvalidArg("invalid RootSignature handle".into()))?
        };
        let pso = device.pso_cache.create_graphics_pso_with_so(
            &device.hal,
            root_sig,
            vs_bytes,
            ps_bytes,
            input_elements,
            so_entries,
            args,
        )?;
        let handle = self.tables.pipelines.insert(pso);
        if is_ir_shader_blob(vs_bytes) || ps_bytes.is_some_and(is_ir_shader_blob) {
            device.mark_ir_pipeline(handle.raw());
        }
        Ok(handle)
    }

    pub fn create_swap_chain_for_hwnd(
        &self,
        queue: Handle<CommandQueueTag>,
        hwnd: u64,
        width: u32,
        height: u32,
        format: u32,
        buffer_count: u32,
    ) -> Mt4Result<(Handle<SwapChainTag>, [u64; 4])> {
        let q = self
            .tables
            .queues
            .get(queue)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid CommandQueue handle".into()))?;
        let sc = Arc::new(SwapChainState::new(
            q,
            hwnd,
            width,
            height,
            format,
            buffer_count,
        )?);
        let buffers = sc.backbuffer_raw_handles();
        let handle = self.tables.swapchains.insert(sc);
        Ok((handle, buffers))
    }

    pub fn swap_chain_present(
        &self,
        swapchain: Handle<SwapChainTag>,
        sync_interval: u32,
        flags: u32,
    ) -> Mt4Result<()> {
        let sc = self
            .tables
            .swapchains
            .get(swapchain)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid SwapChain handle".into()))?;
        sc.present(sync_interval, flags)
    }

    pub fn swap_chain_resize_buffers(
        &self,
        swapchain: Handle<SwapChainTag>,
        buffer_count: u32,
        width: u32,
        height: u32,
        format: u32,
    ) -> Mt4Result<[u64; 4]> {
        let sc = self
            .tables
            .swapchains
            .get(swapchain)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid SwapChain handle".into()))?;
        sc.resize_buffers(buffer_count, width, height, format)
    }

    pub fn swap_chain_get_current_back_buffer_index(
        &self,
        swapchain: Handle<SwapChainTag>,
    ) -> Mt4Result<u32> {
        let sc = self
            .tables
            .swapchains
            .get(swapchain)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid SwapChain handle".into()))?;
        Ok(sc.current_back_buffer_index())
    }

    /// Raw Wine unixlib dispatcher covering all `Mt4UnixOp` 0..=29.
    ///
    /// # Safety
    /// `args` must point to the valid `#[repr(C)]` struct corresponding to `op`.
    pub unsafe fn dispatch_unix_op(&self, op: u32, args: *mut c_void) -> i32 {
        if args.is_null() {
            return E_INVALIDARG;
        }
        let res = match op {
            x if x == Mt4UnixOp::Init as u32 => self.unix_init(&mut *(args as *mut UnixInitArgs)),
            x if x == Mt4UnixOp::CreateDevice as u32 => {
                self.unix_create_device(&mut *(args as *mut UnixCreateDeviceArgs))
            }
            x if x == Mt4UnixOp::DestroyObject as u32 => {
                let a = &*(args as *const UnixDestroyObjectArgs);
                self.destroy_object(a.handle, a.kind)
            }
            x if x == Mt4UnixOp::CreateCommandQueue as u32 => {
                let a = &mut *(args as *mut UnixCreateCommandQueueArgs);
                self.create_command_queue(
                    Handle::from_raw(a.device),
                    a.queue_type,
                    a.priority,
                    a.flags,
                )
                .map(|h| a.out_queue = h.raw())
            }
            x if x == Mt4UnixOp::CreateCommandAllocator as u32 => {
                let a = &mut *(args as *mut UnixCreateCommandAllocatorArgs);
                self.create_command_allocator(Handle::from_raw(a.device), a.list_type)
                    .map(|h| a.out_alloc = h.raw())
            }
            x if x == Mt4UnixOp::ResetCommandAllocator as u32 => {
                let a = &*(args as *const UnixResetCommandAllocatorArgs);
                self.reset_command_allocator(Handle::from_raw(a.alloc))
            }
            x if x == Mt4UnixOp::CreateCommandList as u32 => {
                let a = &mut *(args as *mut UnixCreateCommandListArgs);
                self.create_command_list(
                    Handle::from_raw(a.device),
                    a.list_type,
                    Handle::from_raw(a.alloc),
                    Handle::from_raw(a.initial_pso),
                )
                .map(|h| a.out_list = h.raw())
            }
            x if x == Mt4UnixOp::ResetCommandList as u32 => {
                let a = &*(args as *const UnixResetCommandListArgs);
                self.reset_command_list(
                    Handle::from_raw(a.list),
                    Handle::from_raw(a.alloc),
                    Handle::from_raw(a.initial_pso),
                )
            }
            x if x == Mt4UnixOp::CloseCommandList as u32 => {
                let a = &*(args as *const UnixCloseCommandListArgs);
                self.unix_close_command_list(a)
            }
            x if x == Mt4UnixOp::ExecuteCommandLists as u32 => {
                let a = &*(args as *const UnixExecuteCommandListsArgs);
                self.unix_execute_command_lists(a)
            }
            x if x == Mt4UnixOp::CreateCommittedResource as u32 => {
                let a = &mut *(args as *mut UnixCreateCommittedResourceArgs);
                self.create_committed_resource(a).map(|(h, va, cpu)| {
                    a.out_resource = h.raw();
                    a.out_gpu_va = va;
                    a.out_cpu_ptr = cpu;
                })
            }
            x if x == Mt4UnixOp::MapResource as u32 => {
                let a = &mut *(args as *mut UnixMapResourceArgs);
                self.map_resource(Handle::from_raw(a.resource))
                    .map(|ptr| a.out_cpu_ptr = ptr)
            }
            x if x == Mt4UnixOp::UnmapResource as u32 => {
                let a = &*(args as *const UnixUnmapResourceArgs);
                if self.tables.resources.get(Handle::from_raw(a.resource)).is_some() {
                    Ok(())
                } else {
                    Err(Mt4Error::InvalidArg("invalid Resource handle".into()))
                }
            }
            x if x == Mt4UnixOp::CreateFence as u32 => {
                let a = &mut *(args as *mut UnixCreateFenceArgs);
                self.create_fence(Handle::from_raw(a.device), a.initial_value, a.flags)
                    .map(|h| a.out_fence = h.raw())
            }
            x if x == Mt4UnixOp::FenceGetCompletedValue as u32 => {
                let a = &mut *(args as *mut UnixFenceGetCompletedValueArgs);
                self.fence_completed_value(Handle::from_raw(a.fence))
                    .map(|v| a.out_value = v)
            }
            x if x == Mt4UnixOp::WaitForFence as u32 => {
                let a = &mut *(args as *mut UnixWaitForFenceArgs);
                self.wait_for_fence(Handle::from_raw(a.fence), a.value, a.timeout_ms)
                    .map(|ok| a.out_timed_out = if ok { 0 } else { 1 })
            }
            x if x == Mt4UnixOp::FenceSignalCpu as u32 => {
                let a = &*(args as *const UnixFenceSignalCpuArgs);
                self.fence_signal_cpu(Handle::from_raw(a.fence), a.value)
            }
            x if x == Mt4UnixOp::QueueSignal as u32 => {
                let a = &*(args as *const UnixQueueSignalWaitArgs);
                self.queue_signal(
                    Handle::from_raw(a.queue),
                    Handle::from_raw(a.fence),
                    a.value,
                )
            }
            x if x == Mt4UnixOp::QueueWait as u32 => {
                let a = &*(args as *const UnixQueueSignalWaitArgs);
                self.queue_wait(
                    Handle::from_raw(a.queue),
                    Handle::from_raw(a.fence),
                    a.value,
                )
            }
            x if x == Mt4UnixOp::CreateDescriptorHeap as u32 => {
                let a = &mut *(args as *mut UnixCreateDescriptorHeapArgs);
                self.create_descriptor_heap(
                    Handle::from_raw(a.device),
                    a.heap_type,
                    a.num_descriptors,
                    a.flags,
                )
                .map(|(h, cpu, gpu, stride)| {
                    a.out_heap = h.raw();
                    a.out_cpu_start = cpu;
                    a.out_gpu_start = gpu;
                    a.out_stride = stride;
                })
            }
            x if x == Mt4UnixOp::CreateView as u32 => {
                self.create_view(&*(args as *const UnixCreateViewArgs))
            }
            x if x == Mt4UnixOp::CopyDescriptorsSimple as u32 => {
                self.copy_descriptors_simple(&*(args as *const UnixCopyDescriptorsSimpleArgs))
            }
            x if x == Mt4UnixOp::CreateRootSignature as u32 => {
                let a = &mut *(args as *mut UnixCreateRootSignatureArgs);
                if a.blob_ptr.is_null() && a.blob_len > 0 {
                    Err(Mt4Error::InvalidArg("null root signature blob_ptr".into()))
                } else {
                    let blob = if a.blob_len == 0 {
                        &[]
                    } else {
                        core::slice::from_raw_parts(a.blob_ptr, a.blob_len as usize)
                    };
                    self.create_root_signature(Handle::from_raw(a.device), blob)
                        .map(|h| a.out_rs = h.raw())
                }
            }
            x if x == Mt4UnixOp::CreateGraphicsPipelineState as u32 => {
                let a = &mut *(args as *mut UnixCreateGraphicsPipelineStateArgs);
                self.unix_create_graphics_pso(a)
            }
            x if x == Mt4UnixOp::CreateComputePipelineState as u32 => {
                let a = &mut *(args as *mut UnixCreateComputePipelineStateArgs);
                self.unix_create_compute_pso(a)
            }
            x if x == Mt4UnixOp::CreateSwapChainForHwnd as u32 => {
                let a = &mut *(args as *mut UnixCreateSwapChainForHwndArgs);
                self.create_swap_chain_for_hwnd(
                    Handle::from_raw(a.queue),
                    a.hwnd,
                    a.width,
                    a.height,
                    a.format,
                    a.buffer_count,
                )
                .map(|(h, bufs)| {
                    a.out_swapchain = h.raw();
                    a.out_buffers = bufs;
                })
            }
            x if x == Mt4UnixOp::SwapChainPresent as u32 => {
                let a = &*(args as *const UnixSwapChainPresentArgs);
                self.swap_chain_present(Handle::from_raw(a.swapchain), a.sync_interval, a.flags)
            }
            x if x == Mt4UnixOp::SwapChainResizeBuffers as u32 => {
                let a = &mut *(args as *mut UnixSwapChainResizeBuffersArgs);
                self.swap_chain_resize_buffers(
                    Handle::from_raw(a.swapchain),
                    a.buffer_count,
                    a.width,
                    a.height,
                    a.format,
                )
                .map(|bufs| a.out_buffers = bufs)
            }
            x if x == Mt4UnixOp::QueryAdapterInfo as u32 => {
                self.unix_query_adapter_info(&mut *(args as *mut UnixQueryAdapterInfoArgs))
            }
            x if x == Mt4UnixOp::SwapChainGetCurrentBackBufferIndex as u32 => {
                let a = &mut *(args as *mut UnixSwapChainGetCurrentBackBufferIndexArgs);
                self.swap_chain_get_current_back_buffer_index(Handle::from_raw(a.swapchain))
                    .map(|idx| a.out_index = idx)
            }
            x if x == Mt4UnixOp::CreateHeap as u32 => {
                let a = &mut *(args as *mut UnixCreateHeapArgs);
                self.create_heap(a).map(|h| a.out_heap = h.raw())
            }
            x if x == Mt4UnixOp::CreatePlacedResource as u32 => {
                let a = &mut *(args as *mut UnixCreatePlacedResourceArgs);
                self.create_placed_resource(a).map(|(h, va, cpu)| {
                    a.out_resource = h.raw();
                    a.out_gpu_va = va;
                    a.out_cpu_ptr = cpu;
                })
            }
            x if x == Mt4UnixOp::CreateCommandSignature as u32 => {
                let a = &mut *(args as *mut UnixCreateCommandSignatureArgs);
                self.unix_create_command_signature(a)
            }
            x if x == Mt4UnixOp::CreateQueryHeap as u32 => {
                let a = &mut *(args as *mut UnixCreateQueryHeapArgs);
                self.create_query_heap(Handle::from_raw(a.device), a.query_type, a.count)
                    .map(|h| a.out_query_heap = h.raw())
            }
            x if x == Mt4UnixOp::GetResourceAllocationInfo as u32 => {
                let a = &mut *(args as *mut UnixGetResourceAllocationInfoArgs);
                self.get_device(Handle::from_raw(a.device)).map(|dev| {
                    let (sz, align) = ResourceState::query_allocation_info(&dev.hal, a);
                    a.out_size_in_bytes = sz;
                    a.out_alignment = align;
                })
            }
            _ => Err(Mt4Error::NotImpl("unknown Mt4UnixOp")),
        };

        match res {
            Ok(()) => STATUS_SUCCESS,
            Err(e) => {
                if std::env::var_os("MT4_LOG_ERRORS").is_some() {
                    eprintln!("[mt4-core] unix_op {op} failed: {e}");
                }
                e.to_status()
            }
        }
    }

    fn unix_init(&self, args: &mut UnixInitArgs) -> Mt4Result<()> {
        if args.abi_version != MT4_WIRE_ABI_VERSION {
            return Err(Mt4Error::InvalidArg(format!(
                "ABI version mismatch: got {}, expected {}",
                args.abi_version, MT4_WIRE_ABI_VERSION
            )));
        }
        let (name, vram, luid_low, luid_high) = self.query_adapter_info()?;
        args.out_metal4_supported = 1;
        write_utf8_fixed(&name, &mut args.out_adapter_name);
        args.out_vram_bytes = vram;
        args.out_luid_low = luid_low;
        args.out_luid_high = luid_high;
        Ok(())
    }

    fn unix_create_device(&self, args: &mut UnixCreateDeviceArgs) -> Mt4Result<()> {
        let h = self.create_device()?;
        args.out_device = h.raw();
        Ok(())
    }

    fn unix_query_adapter_info(&self, args: &mut UnixQueryAdapterInfoArgs) -> Mt4Result<()> {
        if args.adapter_index != 0 {
            return Err(Mt4Error::InvalidArg("adapter_index != 0 unsupported".into()));
        }
        let (name, vram, luid_low, luid_high) = self.query_adapter_info()?;
        write_utf8_fixed(&name, &mut args.out_name_utf8);
        args.out_luid_low = luid_low;
        args.out_luid_high = luid_high;
        args.out_vram_bytes = vram;
        Ok(())
    }

    unsafe fn unix_close_command_list(&self, a: &UnixCloseCommandListArgs) -> Mt4Result<()> {
        let slices: &[ChunkSlice] = if a.chunk_count == 0 {
            &[]
        } else {
            if a.chunks_ptr.is_null() {
                return Err(Mt4Error::InvalidArg("null chunks_ptr".into()));
            }
            core::slice::from_raw_parts(a.chunks_ptr, a.chunk_count as usize)
        };
        let mut byte_chunks = Vec::with_capacity(slices.len());
        for s in slices {
            if s.len == 0 {
                byte_chunks.push(&[][..]);
            } else {
                if s.ptr.is_null() {
                    return Err(Mt4Error::InvalidArg("null ChunkSlice ptr".into()));
                }
                byte_chunks.push(core::slice::from_raw_parts(s.ptr, s.len as usize));
            }
        }
        self.close_command_list(Handle::from_raw(a.list), &byte_chunks)
    }

    unsafe fn unix_execute_command_lists(
        &self,
        a: &UnixExecuteCommandListsArgs,
    ) -> Mt4Result<()> {
        let raw_lists: &[u64] = if a.count == 0 {
            &[]
        } else {
            if a.lists_ptr.is_null() {
                return Err(Mt4Error::InvalidArg("null lists_ptr".into()));
            }
            core::slice::from_raw_parts(a.lists_ptr, a.count as usize)
        };
        let handles: Vec<Handle<CommandListTag>> =
            raw_lists.iter().map(|&r| Handle::from_raw(r)).collect();
        self.execute_command_lists(Handle::from_raw(a.queue), &handles)
    }

    unsafe fn unix_create_compute_pso(
        &self,
        a: &mut UnixCreateComputePipelineStateArgs,
    ) -> Mt4Result<()> {
        if a.cs_ptr.is_null() || a.cs_len == 0 {
            return Err(Mt4Error::InvalidArg("null compute shader bytecode".into()));
        }
        let cs = core::slice::from_raw_parts(a.cs_ptr, a.cs_len as usize);
        let h = self.create_compute_pipeline_state(
            Handle::from_raw(a.device),
            Handle::from_raw(a.root_signature),
            cs,
            a,
        )?;
        a.out_pso = h.raw();
        Ok(())
    }

    unsafe fn unix_create_graphics_pso(
        &self,
        a: &mut UnixCreateGraphicsPipelineStateArgs,
    ) -> Mt4Result<()> {
        if a.vs_ptr.is_null() || a.vs_len == 0 {
            return Err(Mt4Error::InvalidArg("null vertex shader bytecode".into()));
        }
        let vs = core::slice::from_raw_parts(a.vs_ptr, a.vs_len as usize);
        let ps = if !a.ps_ptr.is_null() && a.ps_len > 0 {
            Some(core::slice::from_raw_parts(a.ps_ptr, a.ps_len as usize))
        } else {
            None
        };
        let elems = if a.num_input_elements == 0 {
            &[]
        } else {
            if a.input_elements_ptr.is_null() {
                return Err(Mt4Error::InvalidArg("null input_elements_ptr".into()));
            }
            core::slice::from_raw_parts(a.input_elements_ptr, a.num_input_elements as usize)
        };
        let so_entries = if a.num_so_entries == 0 {
            &[]
        } else {
            if a.so_entries_ptr.is_null() || a.num_so_entries > 128 {
                return Err(Mt4Error::InvalidArg("invalid so_entries_ptr/num_so_entries".into()));
            }
            core::slice::from_raw_parts(a.so_entries_ptr, a.num_so_entries as usize)
        };
        let h = self.create_graphics_pipeline_state_with_so(
            Handle::from_raw(a.device),
            Handle::from_raw(a.root_signature),
            vs,
            ps,
            elems,
            so_entries,
            a,
        )?;
        a.out_pso = h.raw();
        Ok(())
    }

    unsafe fn unix_create_command_signature(
        &self,
        a: &mut UnixCreateCommandSignatureArgs,
    ) -> Mt4Result<()> {
        let args = if a.num_arguments == 0 {
            &[]
        } else {
            if a.args_ptr.is_null() {
                return Err(Mt4Error::InvalidArg("null args_ptr".into()));
            }
            core::slice::from_raw_parts(a.args_ptr, a.num_arguments as usize)
        };
        let h = self.create_command_signature(
            Handle::from_raw(a.device),
            Handle::from_raw(a.root_signature),
            a.byte_stride,
            a.node_mask,
            args,
        )?;
        a.out_cmd_sig = h.raw();
        Ok(())
    }
}

fn write_utf8_fixed(s: &str, dst: &mut [u8]) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    let bytes = s.as_bytes();
    let copy_len = bytes.len().min(dst.len() - 1);
    dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
}

fn is_ir_shader_blob(bytes: &[u8]) -> bool {
    if bytes.len() >= 4
        && (&bytes[0..4] == mt4_shader::MAGIC_MT4M
            || &bytes[0..4] == mt4_shader::MAGIC_MT4A
            || &bytes[0..4] == b"MTLB")
    {
        return false;
    }
    mt4_shader::is_dxil_container(bytes) || (bytes.len() >= 4 && &bytes[0..4] == b"DXBC")
}
