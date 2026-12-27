//! D3D12 CommandList with pooled `Mt4CommandBuffer`s and parallel worker-thread `Close()`.

use std::sync::{Arc, Mutex};

use mt4_hal::{
    ArgumentTableDescriptor, ColorAttachmentPassDesc, DepthAttachmentPassDesc, Mt4Allocation,
    Mt4ArgumentTable, Mt4BlitOption, Mt4Buffer, Mt4CommandBuffer, Mt4ComputeEncoder,
    Mt4ComputePipeline, Mt4IndexType, Mt4LoadAction, Mt4Origin, Mt4PixelFormat, Mt4PrimitiveType,
    Mt4RenderEncoder, Mt4RenderStages, Mt4ResourceOptions, Mt4ScissorRect, Mt4Size, Mt4Stages,
    Mt4StoreAction, Mt4TimestampGranularity, Mt4Viewport, Mt4VisibilityOptions,
    Mt4VisibilityResultMode, Mt4VisibilityResultType, RenderPassDesc, StencilAttachmentPassDesc,
};
use mt4_ir::{
    compile_command_stream, BarrierScope, CompiledComputePass, CompiledPass, CompiledRenderPass,
    ComputeCmd, ComputeStateSnapshot, GraphicsStateSnapshot, LoadAction, Mt4Barrier, RenderCmd,
    RootBindingValue, StoreAction,
};
use mt4_wire::{
    CmdExecuteIndirect, CommandSignatureTag, Handle, PipelineStateTag, QueryHeapTag, ResourceTag,
    RootSignatureTag, ScissorWire, TEXTURE_COPY_PLACED_FOOTPRINT, TEXTURE_COPY_SUBRESOURCE_INDEX,
};

use crate::command_allocator::CommandAllocatorState;
use crate::command_signature::{CommandSignatureState, IndirectActionKind};
use crate::descriptor_heap::DescriptorKind;
use crate::device::DeviceState;
use crate::dxgi_format::{
    d3d12_topology_to_mt4, mt4_format_has_stencil, mt4_format_integer_clear_bounds,
    mt4_format_is_depth,
};
use crate::pso_cache::PipelineState;
use crate::query_heap::{
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_TIMESTAMP,
    MAX_COUNTER_HEAP_CHUNK,
};
use crate::resource::ResourceState;
use crate::retire::QueueTracker;
use crate::root_signature::{
    ArgumentTableSlotPlan, RootParamSlotKind, RootSignatureState, MAX_SAMPLER_SLOTS,
    MAX_TEXTURE_SLOTS,
};
use crate::status::{Mt4Error, Mt4Result};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CmdListPhase {
    Recording,
    Closed,
}

const SCRATCH_CHUNK_BYTES: usize = 64 * 1024;

pub struct EncoderScratch {
    device: Arc<DeviceState>,
    arg_tables: Vec<Mt4ArgumentTable>,
    arg_cursor: usize,
    scratch_buffers: Vec<Mt4Buffer>,
    scratch_cursor: usize,
    scratch_offset: usize,
}

impl Drop for EncoderScratch {
    fn drop(&mut self) {
        let trackers = self.device.queue_trackers();
        for buf in self.scratch_buffers.drain(..) {
            let raw = buf.allocation_raw() as usize;
            if raw != 0 {
                self.device
                    .residency
                    .retire_allocation(&trackers, raw, Box::new(buf));
            }
        }
    }
}

impl EncoderScratch {
    fn new(device: Arc<DeviceState>) -> Self {
        Self {
            device,
            arg_tables: Vec::new(),
            arg_cursor: 0,
            scratch_buffers: Vec::new(),
            scratch_cursor: 0,
            scratch_offset: 0,
        }
    }

    fn reset(&mut self) {
        self.arg_cursor = 0;
        self.scratch_cursor = 0;
        self.scratch_offset = 0;
    }

    fn alloc_bytes(&mut self, device: &DeviceState, bytes: &[u8]) -> Mt4Result<u64> {
        let byte_len = bytes.len().max(4);
        let aligned_len = (byte_len + 15) & !15;

        loop {
            if self.scratch_cursor < self.scratch_buffers.len() {
                let buf = &self.scratch_buffers[self.scratch_cursor];
                let cap = buf.len() as usize;
                if self.scratch_offset + aligned_len <= cap {
                    let ptr = buf
                        .cpu_ptr()
                        .ok_or(Mt4Error::Fail("scratch buffer missing cpu_ptr".into()))?;
                    unsafe {
                        if !bytes.is_empty() {
                            core::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                ptr.add(self.scratch_offset),
                                bytes.len(),
                            );
                        }
                        if aligned_len > bytes.len() {
                            core::ptr::write_bytes(
                                ptr.add(self.scratch_offset + bytes.len()),
                                0,
                                aligned_len - bytes.len(),
                            );
                        }
                    }
                    let va = buf.gpu_address() + self.scratch_offset as u64;
                    self.scratch_offset += aligned_len;
                    return Ok(va);
                }
                self.scratch_cursor += 1;
                self.scratch_offset = 0;
            } else {
                let alloc_bytes = aligned_len.max(SCRATCH_CHUNK_BYTES) as u64;
                let buf = device
                    .hal
                    .new_buffer(alloc_bytes, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
                device.residency.add_allocation(&buf);
                self.scratch_buffers.push(buf);
            }
        }
    }

    fn alloc_constants(&mut self, device: &DeviceState, words: &[u32]) -> Mt4Result<u64> {
        let byte_slice = unsafe {
            core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4)
        };
        self.alloc_bytes(device, byte_slice)
    }

    fn alloc_zeroed(&mut self, device: &DeviceState, byte_len: usize) -> Mt4Result<u64> {
        let aligned_len = (byte_len.max(16) + 15) & !15;
        loop {
            if self.scratch_cursor < self.scratch_buffers.len() {
                let buf = &self.scratch_buffers[self.scratch_cursor];
                let cap = buf.len() as usize;
                if self.scratch_offset + aligned_len <= cap {
                    let ptr = buf
                        .cpu_ptr()
                        .ok_or(Mt4Error::Fail("scratch buffer missing cpu_ptr".into()))?;
                    unsafe {
                        core::ptr::write_bytes(ptr.add(self.scratch_offset), 0, aligned_len);
                    }
                    let va = buf.gpu_address() + self.scratch_offset as u64;
                    self.scratch_offset += aligned_len;
                    return Ok(va);
                }
                self.scratch_cursor += 1;
                self.scratch_offset = 0;
            } else {
                let alloc_bytes = aligned_len.max(SCRATCH_CHUNK_BYTES) as u64;
                let buf = device
                    .hal
                    .new_buffer(alloc_bytes, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
                device.residency.add_allocation(&buf);
                self.scratch_buffers.push(buf);
            }
        }
    }

    fn alloc_temp_buffer(&mut self, device: &DeviceState, byte_len: u64) -> Mt4Result<Mt4Buffer> {
        let len = byte_len.max(256);
        let buf = device
            .hal
            .new_buffer(len, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)?;
        device.residency.add_allocation(&buf);
        self.scratch_buffers.push(buf.clone());
        Ok(buf)
    }

    fn next_arg_table(&mut self, device: &DeviceState) -> Mt4Result<&mut Mt4ArgumentTable> {
        if self.arg_cursor >= self.arg_tables.len() {
            let table = device.hal.new_argument_table(&ArgumentTableDescriptor {
                max_buffer_bind_count: 31,
                max_texture_bind_count: 128,
                max_sampler_state_bind_count: 16,
                initialize_bindings: true,
                support_attribute_strides: true,
                label: None,
            })?;
            self.arg_tables.push(table);
        }
        let idx = self.arg_cursor;
        self.arg_cursor += 1;
        Ok(&mut self.arg_tables[idx])
    }
}

pub struct PooledEncoderBundle {
    pub cmd_buf: Mt4CommandBuffer,
    pub(crate) committed: bool,
    scratch: EncoderScratch,
    in_flight: Vec<(Arc<QueueTracker>, u64)>,
}

impl PooledEncoderBundle {
    fn new(device: &Arc<DeviceState>) -> Mt4Result<Self> {
        let cmd_buf = device.hal.new_command_buffer()?;
        Ok(Self {
            cmd_buf,
            committed: false,
            scratch: EncoderScratch::new(device.clone()),
            in_flight: Vec::new(),
        })
    }

    pub fn is_idle(&self) -> bool {
        self.in_flight
            .iter()
            .all(|(q, epoch)| q.is_epoch_complete(*epoch))
    }

    pub fn tag_in_flight(&mut self, tracker: &Arc<QueueTracker>, epoch: u64) {
        if let Some((_, e)) = self.in_flight.iter_mut().find(|(q, _)| q.id == tracker.id) {
            if epoch > *e {
                *e = epoch;
            }
        } else {
            self.in_flight.push((tracker.clone(), epoch));
        }
    }

    fn reset_for_encode(&mut self) {
        self.committed = false;
        self.scratch.reset();
        self.in_flight.clear();
    }
}

#[derive(Default)]
struct ArgState {
    buffer_vas: [Option<u64>; 16],
    root_constants: [Option<Vec<u32>>; 16],
    vb_views: [Option<(u64, u32)>; 15],
    textures: Vec<(u32, u64)>,
    samplers: Vec<(u32, u64)>,
    is_ir_pso: bool,
    dirty: bool,
}

impl ArgState {
    fn set_ir_pso(&mut self, is_ir: bool) {
        if self.is_ir_pso != is_ir {
            self.is_ir_pso = is_ir;
            self.dirty = true;
        }
    }

    fn set_buffer(&mut self, slot: u32, va: u64) {
        if (slot as usize) < 16 {
            self.buffer_vas[slot as usize] = Some(va);
            self.dirty = true;
        }
    }

    fn set_vb(&mut self, ia_slot: u32, va: u64, stride: u32) -> Mt4Result<()> {
        let _ = ArgumentTableSlotPlan::vertex_buffer_slot(ia_slot)?;
        self.vb_views[ia_slot as usize] = Some((va, stride));
        self.dirty = true;
        Ok(())
    }

    fn set_texture(&mut self, slot: u32, rid: u64) {
        if slot >= MAX_TEXTURE_SLOTS {
            return;
        }
        if let Some(entry) = self.textures.iter_mut().find(|(s, _)| *s == slot) {
            entry.1 = rid;
        } else {
            self.textures.push((slot, rid));
        }
        self.dirty = true;
    }

    fn set_sampler(&mut self, slot: u32, rid: u64) {
        if slot >= MAX_SAMPLER_SLOTS {
            return;
        }
        if let Some(entry) = self.samplers.iter_mut().find(|(s, _)| *s == slot) {
            entry.1 = rid;
        } else {
            self.samplers.push((slot, rid));
        }
        self.dirty = true;
    }

    fn apply_root_signature(&mut self, rs: &RootSignatureState) {
        for (reg, samp) in &rs.static_samplers {
            self.set_sampler(*reg, samp.gpu_resource_id());
        }
    }

    fn apply_root_binding(
        &mut self,
        device: &DeviceState,
        scratch: &mut EncoderScratch,
        rs: Option<&RootSignatureState>,
        root_param: u32,
        val: &RootBindingValue,
    ) -> Mt4Result<()> {
        let buf_slot = match rs {
            Some(rs_state) => rs_state.slot_plan.root_buffer_slot(root_param)?,
            None => {
                if root_param >= 16 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "root parameter {root_param} exceeds 0..=15"
                    )));
                }
                root_param
            }
        };

        match val {
            RootBindingValue::Constants { dest_offset, words } => {
                let start = *dest_offset as usize;
                let end = start
                    .checked_add(words.len())
                    .filter(|&e| *dest_offset <= 64 && e <= 64)
                    .ok_or_else(|| {
                        Mt4Error::InvalidArg(format!(
                            "SetRoot32BitConstants dest_offset={} + len={} exceeds 64 DWORD limit",
                            dest_offset,
                            words.len()
                        ))
                    })?;
                let slot_words = self.root_constants[buf_slot as usize].get_or_insert_with(Vec::new);
                if slot_words.len() < end {
                    slot_words.resize(end, 0);
                }
                slot_words[start..end].copy_from_slice(words);
                let va = scratch.alloc_constants(device, slot_words)?;
                self.set_buffer(buf_slot, va);
            }
            RootBindingValue::CbvSrvUav { gpu_va, .. } => {
                self.set_buffer(buf_slot, *gpu_va);
            }
            RootBindingValue::DescriptorTable { base_gpu_ptr } => {
                self.set_buffer(buf_slot, *base_gpu_ptr);
                if let Some((heap, start_slot)) = device.resolve_gpu_heap(*base_gpu_ptr) {
                    if let Some(rs_state) = rs {
                        if let Ok(ranges) = rs_state.slot_plan.descriptor_table_ranges(root_param) {
                            for r in ranges {
                                let base_off = r.offset_in_descriptors;
                                let max_slots = if r.is_unbounded {
                                    (heap.num_descriptors as usize)
                                        .saturating_sub(start_slot + base_off as usize)
                                } else {
                                    r.num_descriptors as usize
                                };
                                let count = max_slots.min(256);
                                for i in 0..count {
                                    let slot = (start_slot as u32)
                                        .saturating_add(base_off)
                                        .saturating_add(i as u32);
                                    if let Some(entry) = heap.get_slot(slot as usize) {
                                        if entry.resource_id != 0 {
                                            let reg = r.metal_slot_base + i as u32;
                                            match entry.kind {
                                                DescriptorKind::SrvTexture
                                                | DescriptorKind::UavTexture => {
                                                    if reg < MAX_TEXTURE_SLOTS {
                                                        self.set_texture(reg, entry.resource_id);
                                                    }
                                                }
                                                DescriptorKind::Sampler => {
                                                    if reg < MAX_SAMPLER_SLOTS {
                                                        self.set_sampler(reg, entry.resource_id);
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                            return Ok(());
                        }
                    }
                    // Fallback when root signature wasn't set: inspect first slot.
                    if let Some(entry) = heap.get_slot(start_slot) {
                        if entry.resource_id != 0 {
                            match entry.kind {
                                DescriptorKind::SrvTexture | DescriptorKind::UavTexture => {
                                    self.set_texture(0, entry.resource_id);
                                }
                                DescriptorKind::Sampler => {
                                    self.set_sampler(0, entry.resource_id);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn build_ir_top_level_arg_buffer_bytes(&self, rs: &RootSignatureState) -> Vec<u8> {
        let mut buf = Vec::<u8>::new();
        for param in &rs.slot_plan.root_params {
            let slot_idx = param.buffer_slot as usize;
            match &param.kind {
                RootParamSlotKind::Constants32Bit {
                    num_32bit_values, ..
                } => {
                    let align_pad = (4 - (buf.len() % 4)) % 4;
                    buf.resize(buf.len() + align_pad, 0);
                    let words = self.root_constants[slot_idx].as_deref().unwrap_or(&[]);
                    for i in 0..(*num_32bit_values as usize) {
                        let w = words.get(i).copied().unwrap_or(0);
                        buf.extend_from_slice(&w.to_le_bytes());
                    }
                }
                RootParamSlotKind::Descriptor { .. }
                | RootParamSlotKind::DescriptorTable { .. } => {
                    let align_pad = (8 - (buf.len() % 8)) % 8;
                    buf.resize(buf.len() + align_pad, 0);
                    let addr = self.buffer_vas[slot_idx].unwrap_or(0);
                    buf.extend_from_slice(&addr.to_le_bytes());
                }
            }
        }
        buf
    }

    fn build_ir_top_level_arg_buffer(
        &self,
        device: &DeviceState,
        scratch: &mut EncoderScratch,
        rs: &RootSignatureState,
    ) -> Mt4Result<Option<u64>> {
        if rs.slot_plan.root_params.is_empty() {
            return Ok(None);
        }
        let buf = self.build_ir_top_level_arg_buffer_bytes(rs);
        if buf.is_empty() {
            return Ok(None);
        }
        let va = scratch.alloc_bytes(device, &buf)?;
        Ok(Some(va))
    }

    fn populate_argument_table_with_top_va<'a>(
        &self,
        device: &DeviceState,
        scratch: &'a mut EncoderScratch,
        top_va: u64,
        include_vbs: bool,
    ) -> Mt4Result<&'a mut Mt4ArgumentTable> {
        let table = scratch.next_arg_table(device)?;
        table.set_address(top_va, 2);
        if include_vbs {
            for (i, vb) in self.vb_views.iter().enumerate() {
                if let Some((addr, stride)) = vb {
                    let vb_slot = ArgumentTableSlotPlan::vertex_buffer_slot(i as u32)?;
                    table.set_address_with_stride(*addr, *stride, vb_slot);
                }
            }
        }
        for (slot, rid) in &self.textures {
            table.set_texture_id(*rid, *slot);
        }
        for (slot, rid) in &self.samplers {
            table.set_sampler_id(*rid, *slot);
        }
        Ok(table)
    }

    fn clear_indirect_modified_root_state(
        &mut self,
        device: &DeviceState,
        scratch: &mut EncoderScratch,
        rs: Option<&RootSignatureState>,
        sig: &CommandSignatureState,
    ) -> Mt4Result<()> {
        let mut modified = false;
        for arg in &sig.arguments {
            match arg.kind {
                crate::command_signature::IndirectArgKind::Constant {
                    root_param,
                    dest_offset,
                    num_32bit,
                } => {
                    let slot = match rs {
                        Some(r) => r.slot_plan.root_buffer_slot(root_param)?,
                        None => root_param,
                    } as usize;
                    if slot < 16 {
                        let slot_words = self.root_constants[slot].get_or_insert_with(Vec::new);
                        let end = (dest_offset as usize).saturating_add(num_32bit as usize).min(64);
                        if slot_words.len() < end {
                            slot_words.resize(end, 0);
                        }
                        for w in &mut slot_words[(dest_offset as usize).min(end)..end] {
                            *w = 0;
                        }
                        let va = scratch.alloc_constants(device, slot_words)?;
                        self.set_buffer(slot as u32, va);
                        modified = true;
                    }
                }
                crate::command_signature::IndirectArgKind::Cbv { root_param }
                | crate::command_signature::IndirectArgKind::Srv { root_param }
                | crate::command_signature::IndirectArgKind::Uav { root_param } => {
                    let slot = match rs {
                        Some(r) => r.slot_plan.root_buffer_slot(root_param)?,
                        None => root_param,
                    };
                    if slot < 16 {
                        self.set_buffer(slot, 0);
                        modified = true;
                    }
                }
                _ => {}
            }
        }
        if modified {
            self.dirty = true;
        }
        Ok(())
    }

    fn populate_argument_table<'a>(
        &self,
        device: &DeviceState,
        scratch: &'a mut EncoderScratch,
        rs: Option<&RootSignatureState>,
        include_vbs: bool,
    ) -> Mt4Result<&'a mut Mt4ArgumentTable> {
        let ir_top_ab = if self.is_ir_pso {
            if let Some(rs_state) = rs {
                self.build_ir_top_level_arg_buffer(device, scratch, rs_state)?
            } else {
                None
            }
        } else {
            None
        };

        let table = scratch.next_arg_table(device)?;
        if self.is_ir_pso {
            if let Some(top_va) = ir_top_ab {
                // `libmetalirconverter` reads IRRootSignature from [[buffer(2)]].
                table.set_address(top_va, 2);
            } else if let Some(va) = self.buffer_vas[0] {
                table.set_address(va, 2);
            }
        } else {
            for (i, va) in self.buffer_vas.iter().enumerate() {
                if let Some(addr) = va {
                    table.set_address(*addr, i as u32);
                }
            }
        }

        if include_vbs {
            for (i, vb) in self.vb_views.iter().enumerate() {
                if let Some((addr, stride)) = vb {
                    let vb_slot = ArgumentTableSlotPlan::vertex_buffer_slot(i as u32)?;
                    table.set_address_with_stride(*addr, *stride, vb_slot);
                }
            }
        }

        for (slot, rid) in &self.textures {
            table.set_texture_id(*rid, *slot);
        }
        for (slot, rid) in &self.samplers {
            table.set_sampler_id(*rid, *slot);
        }
        Ok(table)
    }

    fn flush_to_compute(
        &mut self,
        device: &DeviceState,
        scratch: &mut EncoderScratch,
        rs: Option<&RootSignatureState>,
        enc: &mut Mt4ComputeEncoder<'_>,
    ) -> Mt4Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let table = self.populate_argument_table(device, scratch, rs, false)?;
        enc.set_argument_table(Some(table));
        self.dirty = false;
        Ok(())
    }

    fn flush_to_render(
        &mut self,
        device: &DeviceState,
        scratch: &mut EncoderScratch,
        rs: Option<&RootSignatureState>,
        enc: &mut Mt4RenderEncoder<'_>,
    ) -> Mt4Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let table = self.populate_argument_table(device, scratch, rs, true)?;
        enc.set_argument_table(Some(table), Mt4RenderStages::ALL_GRAPHICS);
        self.dirty = false;
        Ok(())
    }
}

pub struct CommandListInner {
    pub allocator: Arc<CommandAllocatorState>,
    pub phase: CmdListPhase,
    pub active_bundle: Option<PooledEncoderBundle>,
    pub pool: Vec<PooledEncoderBundle>,
    compiled_passes: Option<Vec<CompiledPass>>,
}

pub struct CommandListState {
    pub device: Arc<DeviceState>,
    pub list_type: u32,
    pub inner: Mutex<CommandListInner>,
}

impl CommandListState {
    pub fn new(
        device: Arc<DeviceState>,
        list_type: u32,
        allocator: Arc<CommandAllocatorState>,
    ) -> Mt4Result<Self> {
        if !allocator.try_acquire_open() {
            return Err(Mt4Error::InvalidArg(
                "CommandAllocator is already in use by an open recording CommandList".into(),
            ));
        }
        Ok(Self {
            device,
            list_type,
            inner: Mutex::new(CommandListInner {
                allocator,
                phase: CmdListPhase::Recording,
                active_bundle: None,
                pool: Vec::new(),
                compiled_passes: None,
            }),
        })
    }

    pub fn mark_destroyed(&self) {
        let mut guard = self.inner.lock().unwrap();
        if guard.phase == CmdListPhase::Recording {
            guard.phase = CmdListPhase::Closed;
            guard.allocator.dec_open();
        }
    }

    pub fn pool_len(&self) -> usize {
        self.inner.lock().unwrap().pool.len()
    }

    pub fn phase(&self) -> CmdListPhase {
        self.inner.lock().unwrap().phase
    }

    pub fn reset(&self, new_allocator: Arc<CommandAllocatorState>) -> Mt4Result<()> {
        if new_allocator.list_type != self.list_type {
            return Err(Mt4Error::InvalidArg(format!(
                "CommandList::reset allocator type {} != list type {}",
                new_allocator.list_type, self.list_type
            )));
        }
        let mut guard = self.inner.lock().unwrap();
        if guard.phase != CmdListPhase::Closed {
            return Err(Mt4Error::Fail(
                "CommandList::reset called while command list is still open/recording".into(),
            ));
        }
        if !new_allocator.try_acquire_open() {
            return Err(Mt4Error::InvalidArg(
                "CommandList::reset allocator is already in use by an open recording CommandList"
                    .into(),
            ));
        }
        if let Some(old_bundle) = guard.active_bundle.take() {
            guard.pool.push(old_bundle);
        }
        guard.compiled_passes = None;
        guard.allocator = new_allocator;
        guard.phase = CmdListPhase::Recording;
        Ok(())
    }

    /// Compiles IR and encodes `MTL4CommandBuffer` directly on the calling worker thread.
    /// Completely lock-free across distinct `CommandListState` and `CommandAllocatorState` instances;
    /// scratch constant allocations only queue into `device.residency.add_allocation` (deferred commit
    /// happens at `CommandQueueState::execute_command_lists`).
    pub fn close(&self, chunks: &[&[u8]]) -> Mt4Result<()> {
        let passes = compile_command_stream(chunks, self.device.as_ref())?;

        let mut guard = self.inner.lock().unwrap();
        if guard.phase != CmdListPhase::Recording {
            return Err(Mt4Error::InvalidArg(
                "CloseCommandList called on already closed CommandList".into(),
            ));
        }

        let mut bundle = acquire_bundle(&self.device, &mut guard.pool)?;
        let encode_res =
            encode_passes_into_bundle(&self.device, &passes, &mut bundle, &guard.allocator);
        if let Err(e) = encode_res {
            guard.pool.push(bundle);
            return Err(e);
        }

        guard.compiled_passes = Some(passes);
        guard.active_bundle = Some(bundle);
        guard.phase = CmdListPhase::Closed;
        guard.allocator.dec_open();
        Ok(())
    }

    pub(crate) fn re_encode_locked(&self, guard: &mut CommandListInner) -> Mt4Result<()> {
        let passes = guard
            .compiled_passes
            .as_ref()
            .ok_or_else(|| Mt4Error::Fail("closed CommandList missing compiled passes".into()))?;
        if let Some(old_bundle) = guard.active_bundle.take() {
            guard.pool.push(old_bundle);
        }
        let mut bundle = acquire_bundle(&self.device, &mut guard.pool)?;
        if let Err(e) = encode_passes_into_bundle(&self.device, passes, &mut bundle, &guard.allocator)
        {
            guard.pool.push(bundle);
            return Err(e);
        }
        guard.active_bundle = Some(bundle);
        Ok(())
    }
}

impl Drop for CommandListState {
    fn drop(&mut self) {
        if let Ok(guard) = self.inner.get_mut() {
            if guard.phase == CmdListPhase::Recording {
                guard.allocator.dec_open();
            }
        }
    }
}

fn acquire_bundle(
    device: &Arc<DeviceState>,
    pool: &mut Vec<PooledEncoderBundle>,
) -> Mt4Result<PooledEncoderBundle> {
    let idle_idx = pool.iter().position(|b| b.is_idle());
    let mut bundle = match idle_idx {
        Some(idx) => pool.swap_remove(idx),
        None => PooledEncoderBundle::new(device)?,
    };
    bundle.reset_for_encode();
    Ok(bundle)
}

fn encode_passes_into_bundle(
    device: &Arc<DeviceState>,
    passes: &[CompiledPass],
    bundle: &mut PooledEncoderBundle,
    allocator: &Arc<CommandAllocatorState>,
) -> Mt4Result<()> {
    let mut alloc_guard = allocator.inner.lock().unwrap();
    bundle.cmd_buf.begin(&mut alloc_guard.hal);
    bundle
        .cmd_buf
        .use_residency_set(device.residency.residency_set());

    let res = (|| -> Mt4Result<()> {
        for pass in passes {
            match pass {
                CompiledPass::Compute(cp) => {
                    encode_compute_pass(device, &mut bundle.cmd_buf, &mut bundle.scratch, cp)?;
                }
                CompiledPass::Render(rp) => {
                    encode_render_pass(device, &mut bundle.cmd_buf, &mut bundle.scratch, rp)?;
                }
                CompiledPass::WriteTimestamp { query_heap, index } => {
                    let qh = device
                        .tables
                        .query_heaps
                        .get(Handle::<QueryHeapTag>::from_raw(*query_heap))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("EndQuery invalid QueryHeap".into())
                        })?;
                    let (ch, local_idx) = qh.counter_heap_slot(*index).ok_or_else(|| {
                        Mt4Error::InvalidArg(
                            "TIMESTAMP query requires valid index in TIMESTAMP QueryHeap".into(),
                        )
                    })?;
                    bundle.cmd_buf.write_timestamp(ch, local_idx);
                }
                CompiledPass::ResolveSubresource(r) => {
                    let src_res = device
                        .tables
                        .resources
                        .get(Handle::<ResourceTag>::from_raw(r.src))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("ResolveSubresource invalid src".into())
                        })?;
                    let dst_res = device
                        .tables
                        .resources
                        .get(Handle::<ResourceTag>::from_raw(r.dst))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("ResolveSubresource invalid dst".into())
                        })?;
                    let src_tex = src_res.as_texture().ok_or_else(|| {
                        Mt4Error::InvalidArg("ResolveSubresource src not texture".into())
                    })?;
                    let dst_tex = dst_res.as_texture().ok_or_else(|| {
                        Mt4Error::InvalidArg("ResolveSubresource dst not texture".into())
                    })?;
                    let src_info = src_res.layout_info();
                    let dst_info = dst_res.layout_info();
                    let src_mips = (src_info.mip_levels as u32).max(1);
                    let dst_mips = (dst_info.mip_levels as u32).max(1);
                    let src_arr = (src_info.depth_or_array as u32).max(1);
                    let dst_arr = (dst_info.depth_or_array as u32).max(1);
                    let src_level = r.src_subresource % src_mips;
                    let src_slice = (r.src_subresource / src_mips) % src_arr;
                    let dst_level = r.dst_subresource % dst_mips;
                    let dst_slice = (r.dst_subresource / dst_mips) % dst_arr;
                    bundle.cmd_buf.resolve_multisample_texture(
                        src_tex, src_level, src_slice, dst_tex, dst_level, dst_slice,
                    )?;
                }
            }
        }
        Ok(())
    })();

    bundle.cmd_buf.end();
    res
}

fn to_hal_stages(s: mt4_ir::Mt4Stages) -> Mt4Stages {
    Mt4Stages(s.0)
}

fn to_hal_vis(vis: bool) -> Mt4VisibilityOptions {
    if vis {
        Mt4VisibilityOptions::DEVICE
    } else {
        Mt4VisibilityOptions::NONE
    }
}

fn emit_compute_barrier(enc: &mut Mt4ComputeEncoder<'_>, b: &Mt4Barrier) {
    let after = to_hal_stages(b.after_stages);
    let before = to_hal_stages(b.before_stages);
    let vis = to_hal_vis(b.visibility_device);
    match b.scope {
        BarrierScope::IntraEncoder => enc.barrier_after_encoder_stages(after, before, vis),
        BarrierScope::AfterQueue => enc.barrier_after_queue_stages(after, before, vis),
        BarrierScope::BeforeQueue => enc.barrier_after_stages(after, before, vis),
    }
}

fn emit_render_barrier(enc: &mut Mt4RenderEncoder<'_>, b: &Mt4Barrier) {
    let after = to_hal_stages(b.after_stages);
    let before = to_hal_stages(b.before_stages);
    let vis = to_hal_vis(b.visibility_device);
    match b.scope {
        BarrierScope::IntraEncoder => enc.barrier_after_encoder_stages(after, before, vis),
        BarrierScope::AfterQueue => enc.barrier_after_queue_stages(after, before, vis),
        BarrierScope::BeforeQueue => enc.barrier_after_stages(after, before, vis),
    }
}

fn validate_indirect_arg_buffer(
    device: &DeviceState,
    sig: &CommandSignatureState,
    ind: &CmdExecuteIndirect,
) -> Mt4Result<u64> {
    let arg_res = device
        .tables
        .resources
        .get(Handle::<ResourceTag>::from_raw(ind.arg_buf))
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect invalid arg_buf".into()))?;
    let arg_buf = arg_res
        .as_buffer()
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect arg_buf is not a buffer".into()))?;
    let arg_base_va = arg_res.gpu_va();
    if arg_base_va == 0 {
        return Err(Mt4Error::InvalidArg(
            "ExecuteIndirect arg_buf has no GPU VA".into(),
        ));
    }
    let arg_va = arg_base_va
        .checked_add(ind.arg_off)
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect arg_off VA overflow".into()))?;
    if ind.max_count > 0 {
        let span = (ind.max_count as u64)
            .checked_mul(sig.byte_stride as u64)
            .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect arg span overflow".into()))?;
        let end_off = ind
            .arg_off
            .checked_add(span)
            .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect arg_off + span overflow".into()))?;
        if end_off > arg_buf.len() {
            return Err(Mt4Error::InvalidArg(format!(
                "ExecuteIndirect arg range [{}..{}) exceeds buffer len {}",
                ind.arg_off,
                end_off,
                arg_buf.len()
            )));
        }
        let action_base = arg_va
            .checked_add(sig.action_offset as u64)
            .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect action VA overflow".into()))?;
        let last_off = ((ind.max_count - 1) as u64)
            .checked_mul(sig.byte_stride as u64)
            .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect stride overflow".into()))?;
        action_base
            .checked_add(last_off)
            .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect last entry VA overflow".into()))?;
    } else if ind.arg_off > arg_buf.len() {
        return Err(Mt4Error::InvalidArg(format!(
            "ExecuteIndirect arg_off {} exceeds buffer len {}",
            ind.arg_off,
            arg_buf.len()
        )));
    }
    Ok(arg_va)
}

fn resolve_indirect_clamp(
    device: &DeviceState,
    scratch: &mut EncoderScratch,
    enc: &mut Mt4ComputeEncoder<'_>,
    sig: &CommandSignatureState,
    ind: &CmdExecuteIndirect,
) -> Mt4Result<u64> {
    let arg_va = validate_indirect_arg_buffer(device, sig, ind)?;
    let cnt_res = device
        .tables
        .resources
        .get(Handle::<ResourceTag>::from_raw(ind.count_buf))
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect invalid count_buf".into()))?;
    let cnt_buf = cnt_res
        .as_buffer()
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect count_buf is not a buffer".into()))?;
    let cnt_base_va = cnt_res.gpu_va();
    if cnt_base_va == 0 {
        return Err(Mt4Error::InvalidArg(
            "ExecuteIndirect count_buf has no GPU VA".into(),
        ));
    }
    let cnt_end = ind
        .count_off
        .checked_add(4)
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect count_off overflow".into()))?;
    if cnt_end > cnt_buf.len() {
        return Err(Mt4Error::InvalidArg(format!(
            "ExecuteIndirect count_off range [{}..{}) exceeds count_buf len {}",
            ind.count_off,
            cnt_end,
            cnt_buf.len()
        )));
    }
    let cnt_va = cnt_base_va
        .checked_add(ind.count_off)
        .ok_or_else(|| Mt4Error::InvalidArg("ExecuteIndirect count_off VA overflow".into()))?;

    let max_cnt = ind.max_count.max(1);
    let dst_va = scratch.alloc_zeroed(device, (max_cnt as usize) * 32)?;
    let action_kind: u32 = match sig.action {
        IndirectActionKind::Draw => 0,
        IndirectActionKind::DrawIndexed => 1,
        IndirectActionKind::Dispatch => 2,
    };
    let params = [
        ind.max_count,
        sig.byte_stride / 4,
        sig.action_offset / 4,
        action_kind,
    ];
    let params_va = scratch.alloc_constants(device, &params)?;

    let clamp_pso = device.indirect_clamp_pso()?;
    let table = scratch.next_arg_table(device)?;
    table.set_address(params_va, 0);
    table.set_address(arg_va, 1);
    table.set_address(cnt_va, 2);
    table.set_address(dst_va, 3);

    enc.set_pipeline_state(clamp_pso);
    enc.set_argument_table(Some(table));
    let groups = ((max_cnt as u64) + 63) / 64;
    enc.dispatch_threadgroups(
        Mt4Size {
            width: groups.max(1),
            height: 1,
            depth: 1,
        },
        Mt4Size {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    Ok(dst_va)
}

fn ir_root_param_byte_offset(rs: &RootSignatureState, target_param: u32) -> Option<usize> {
    let mut off = 0usize;
    for param in &rs.slot_plan.root_params {
        match &param.kind {
            RootParamSlotKind::Constants32Bit {
                num_32bit_values, ..
            } => {
                off = (off + 3) & !3;
                if param.param_index == target_param {
                    return Some(off);
                }
                off += (*num_32bit_values as usize) * 4;
            }
            RootParamSlotKind::Descriptor { .. } | RootParamSlotKind::DescriptorTable { .. } => {
                off = (off + 7) & !7;
                if param.param_index == target_param {
                    return Some(off);
                }
                off += 8;
            }
        }
    }
    None
}

fn resolve_indirect_patch_top_abs(
    device: &DeviceState,
    scratch: &mut EncoderScratch,
    enc: &mut Mt4ComputeEncoder<'_>,
    args: &ArgState,
    rs: Option<&RootSignatureState>,
    sig: &CommandSignatureState,
    arg_va: u64,
    max_count: u32,
) -> Mt4Result<Option<(u64, u64)>> {
    if !args.is_ir_pso || !sig.has_root_state_args() || max_count == 0 {
        return Ok(None);
    }
    let Some(rs_state) = rs else {
        return Ok(None);
    };
    let base_bytes = args.build_ir_top_level_arg_buffer_bytes(rs_state);
    if base_bytes.is_empty() {
        return Ok(None);
    }

    let mut ops_words: Vec<u32> = Vec::new();
    for a in &sig.arguments {
        match a.kind {
            crate::command_signature::IndirectArgKind::Constant {
                root_param,
                dest_offset,
                num_32bit,
            } => {
                if let Some(p_off) = ir_root_param_byte_offset(rs_state, root_param) {
                    let dst_byte = p_off + (dest_offset as usize) * 4;
                    if dst_byte + (num_32bit as usize) * 4 <= base_bytes.len() {
                        ops_words.push(a.offset_in_struct / 4);
                        ops_words.push((dst_byte / 4) as u32);
                        ops_words.push(num_32bit);
                        ops_words.push(0);
                    }
                }
            }
            crate::command_signature::IndirectArgKind::Cbv { root_param }
            | crate::command_signature::IndirectArgKind::Srv { root_param }
            | crate::command_signature::IndirectArgKind::Uav { root_param } => {
                if let Some(p_off) = ir_root_param_byte_offset(rs_state, root_param) {
                    if p_off + 8 <= base_bytes.len() {
                        ops_words.push(a.offset_in_struct / 4);
                        ops_words.push((p_off / 4) as u32);
                        ops_words.push(2);
                        ops_words.push(0);
                    }
                }
            }
            _ => {}
        }
    }
    let num_ops = (ops_words.len() / 4) as u32;
    if num_ops == 0 {
        return Ok(None);
    }

    let top_stride = (base_bytes.len().max(16) + 15) & !15;
    let mut init_blob = vec![0u8; top_stride * (max_count as usize)];
    for i in 0..(max_count as usize) {
        init_blob[i * top_stride..i * top_stride + base_bytes.len()].copy_from_slice(&base_bytes);
    }
    let dst_va = scratch.alloc_bytes(device, &init_blob)?;
    let ops_va = scratch.alloc_constants(device, &ops_words)?;
    let hdr = [
        max_count,
        sig.byte_stride / 4,
        (top_stride / 4) as u32,
        num_ops,
    ];
    let hdr_va = scratch.alloc_constants(device, &hdr)?;

    let patch_pso = device.indirect_patch_pso()?;
    let table = scratch.next_arg_table(device)?;
    table.set_address(hdr_va, 0);
    table.set_address(ops_va, 1);
    table.set_address(arg_va, 2);
    table.set_address(dst_va, 3);

    enc.set_pipeline_state(patch_pso);
    enc.set_argument_table(Some(table));
    let groups = ((max_count as u64) + 63) / 64;
    enc.dispatch_threadgroups(
        Mt4Size {
            width: groups.max(1),
            height: 1,
            depth: 1,
        },
        Mt4Size {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some((dst_va, top_stride as u64)))
}

fn encode_compute_pass(
    device: &DeviceState,
    cmd_buf: &mut Mt4CommandBuffer,
    scratch: &mut EncoderScratch,
    cp: &CompiledComputePass,
) -> Mt4Result<()> {
    let mut args = ArgState::default();
    let mut cur_rs: Option<Arc<RootSignatureState>> = None;
    let mut cur_pso: Option<Mt4ComputePipeline> = None;
    let mut cur_tg: [u32; 3] = [1, 1, 1];
    let mut initialized_snapshot = false;
    let mut need_post_resolve_barrier = false;

    let mut idx = 0usize;
    while idx < cp.commands.len() {
        if let ComputeCmd::ResolveQueryData(r) = &cp.commands[idx] {
            if r.query_type == D3D12_QUERY_TYPE_TIMESTAMP {
                let qh = device
                    .tables
                    .query_heaps
                    .get(Handle::<QueryHeapTag>::from_raw(r.query_heap))
                    .ok_or_else(|| {
                        Mt4Error::InvalidArg("ResolveQueryData invalid QueryHeap".into())
                    })?;
                let chunks = qh.counter_heap_chunks().ok_or_else(|| {
                    Mt4Error::InvalidArg("ResolveQueryData TIMESTAMP on non-timestamp heap".into())
                })?;
                let dst_res = device
                    .tables
                    .resources
                    .get(Handle::<ResourceTag>::from_raw(r.dst_resource))
                    .ok_or_else(|| {
                        Mt4Error::InvalidArg("ResolveQueryData invalid dst resource".into())
                    })?;
                let dst_buf = dst_res.as_buffer().ok_or_else(|| {
                    Mt4Error::InvalidArg("ResolveQueryData dst not buffer".into())
                })?;
                let mut cur_idx = r.start_index;
                let mut rem = r.count;
                let mut dst_off = r.aligned_dst_offset;
                while rem > 0 {
                    let chunk_idx = (cur_idx / MAX_COUNTER_HEAP_CHUNK) as usize;
                    let local_start = cur_idx % MAX_COUNTER_HEAP_CHUNK;
                    let take = rem.min(MAX_COUNTER_HEAP_CHUNK - local_start);
                    let Some(ch) = chunks.get(chunk_idx) else {
                        break;
                    };
                    cmd_buf.resolve_counter_heap(
                        ch,
                        local_start,
                        take,
                        dst_buf,
                        dst_off,
                        None,
                        None,
                    );
                    cur_idx += take;
                    rem -= take;
                    dst_off = dst_off.saturating_add((take as u64) * 8);
                }
                need_post_resolve_barrier = true;
                idx += 1;
                continue;
            }
        }

        let mut enc = cmd_buf.compute_encoder()?;
        if !initialized_snapshot {
            initialized_snapshot = true;
            if let Some(h) = cp.initial_state.pipeline {
                if let Some(pso) = device
                    .tables
                    .pipelines
                    .get(Handle::<PipelineStateTag>::from_raw(h))
                {
                    if let PipelineState::Compute(c) = pso.as_ref() {
                        cur_pso = Some(c.pso.clone());
                        cur_tg = c.threads_per_threadgroup;
                    }
                }
            }
            apply_compute_snapshot(
                device,
                scratch,
                &mut enc,
                &mut args,
                &mut cur_rs,
                &cp.initial_state,
            )?;
        } else {
            if need_post_resolve_barrier {
                enc.barrier_after_queue_stages(
                    Mt4Stages::BLIT,
                    Mt4Stages::ALL_COMPUTE,
                    Mt4VisibilityOptions::DEVICE,
                );
            }
            if let Some(pso) = &cur_pso {
                enc.set_pipeline_state(pso);
            }
            args.dirty = true;
        }
        need_post_resolve_barrier = false;

        while idx < cp.commands.len() {
            let cmd = &cp.commands[idx];
            if matches!(
                cmd,
                ComputeCmd::ResolveQueryData(r) if r.query_type == D3D12_QUERY_TYPE_TIMESTAMP
            ) {
                break;
            }
            idx += 1;

            match cmd {
                ComputeCmd::Barrier(b) => emit_compute_barrier(&mut enc, b),
                ComputeCmd::SetPipelineState(h) => {
                    if let Some(pso) =
                        device.tables.pipelines.get(Handle::<PipelineStateTag>::from_raw(*h))
                    {
                        if let PipelineState::Compute(c) = pso.as_ref() {
                            enc.set_pipeline_state(&c.pso);
                            cur_pso = Some(c.pso.clone());
                            cur_tg = c.threads_per_threadgroup;
                            args.set_ir_pso(device.is_ir_pipeline(*h));
                        } else {
                            cur_pso = None;
                            cur_tg = [1, 1, 1];
                        }
                    } else {
                        cur_pso = None;
                        cur_tg = [1, 1, 1];
                    }
                }
                ComputeCmd::SetRootSignature(h) => {
                    cur_rs = device
                        .tables
                        .root_signatures
                        .get(Handle::<RootSignatureTag>::from_raw(*h));
                    if let Some(rs) = &cur_rs {
                        args.apply_root_signature(rs);
                    }
                }
                ComputeCmd::SetDescriptorHeaps(_) => {}
                ComputeCmd::SetRoot32BitConstants {
                    root_param,
                    dest_offset,
                    words,
                } => {
                    args.apply_root_binding(
                        device,
                        scratch,
                        cur_rs.as_deref(),
                        *root_param,
                        &RootBindingValue::Constants {
                            dest_offset: *dest_offset,
                            words: words.clone(),
                        },
                    )?;
                }
                ComputeCmd::SetRootDescriptorTable {
                    root_param,
                    base_gpu_ptr,
                } => {
                    args.apply_root_binding(
                        device,
                        scratch,
                        cur_rs.as_deref(),
                        *root_param,
                        &RootBindingValue::DescriptorTable {
                            base_gpu_ptr: *base_gpu_ptr,
                        },
                    )?;
                }
                ComputeCmd::SetRootCbvSrvUav {
                    root_param,
                    kind,
                    gpu_va,
                } => {
                    args.apply_root_binding(
                        device,
                        scratch,
                        cur_rs.as_deref(),
                        *root_param,
                        &RootBindingValue::CbvSrvUav {
                            kind: *kind,
                            gpu_va: *gpu_va,
                        },
                    )?;
                }
                ComputeCmd::Dispatch(d) => {
                    if cur_pso.is_none() {
                        return Err(Mt4Error::InvalidArg(
                            "Dispatch called without bound compute PSO".into(),
                        ));
                    }
                    args.flush_to_compute(device, scratch, cur_rs.as_deref(), &mut enc)?;
                    enc.dispatch_threadgroups(
                        Mt4Size {
                            width: d.x.max(1) as u64,
                            height: d.y.max(1) as u64,
                            depth: d.z.max(1) as u64,
                        },
                        Mt4Size {
                            width: cur_tg[0].max(1) as u64,
                            height: cur_tg[1].max(1) as u64,
                            depth: cur_tg[2].max(1) as u64,
                        },
                    );
                }
                ComputeCmd::ExecuteIndirect(ind) => {
                    if cur_pso.is_none() {
                        return Err(Mt4Error::InvalidArg(
                            "ExecuteIndirect (compute) called without bound compute PSO".into(),
                        ));
                    }
                    let sig = device
                        .tables
                        .command_signatures
                        .get(Handle::<CommandSignatureTag>::from_raw(ind.cmd_sig_handle))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("ExecuteIndirect invalid CommandSignature".into())
                        })?;
                    if sig.action != IndirectActionKind::Dispatch {
                        return Err(Mt4Error::InvalidArg(
                            "ExecuteIndirect in compute pass requires DISPATCH CommandSignature".into(),
                        ));
                    }
                    let arg_va = validate_indirect_arg_buffer(device, &sig, ind)?;
                    if ind.max_count == 0 {
                        continue;
                    }
                    let tg_size = Mt4Size {
                        width: cur_tg[0].max(1) as u64,
                        height: cur_tg[1].max(1) as u64,
                        depth: cur_tg[2].max(1) as u64,
                    };
                    let mut ran_helper = false;
                    let patched_top = resolve_indirect_patch_top_abs(
                        device,
                        scratch,
                        &mut enc,
                        &args,
                        cur_rs.as_deref(),
                        &sig,
                        arg_va,
                        ind.max_count,
                    )?;
                    if patched_top.is_some() {
                        ran_helper = true;
                    }
                    let (base_va, stride) = if ind.count_buf != 0 {
                        let clamped_va = resolve_indirect_clamp(device, scratch, &mut enc, &sig, ind)?;
                        ran_helper = true;
                        (clamped_va, 32u64)
                    } else {
                        let base = arg_va
                            .checked_add(sig.action_offset as u64)
                            .ok_or_else(|| {
                                Mt4Error::InvalidArg("ExecuteIndirect action VA overflow".into())
                            })?;
                        (base, sig.byte_stride as u64)
                    };
                    if ran_helper {
                        enc.barrier_after_encoder_stages(
                            Mt4Stages::DISPATCH,
                            Mt4Stages::DISPATCH,
                            Mt4VisibilityOptions::DEVICE,
                        );
                        if let Some(pso) = &cur_pso {
                            enc.set_pipeline_state(pso);
                        }
                        args.dirty = true;
                    }
                    if let Some((top_abs_va, top_stride)) = patched_top {
                        for i in 0..ind.max_count {
                            let entry_top_va = top_abs_va + (i as u64) * top_stride;
                            let table = args.populate_argument_table_with_top_va(
                                device,
                                scratch,
                                entry_top_va,
                                false,
                            )?;
                            enc.set_argument_table(Some(table));
                            let addr = base_va
                                .checked_add((i as u64) * stride)
                                .ok_or_else(|| {
                                    Mt4Error::InvalidArg(
                                        "ExecuteIndirect entry VA overflow".into(),
                                    )
                                })?;
                            enc.dispatch_threadgroups_indirect(addr, tg_size);
                        }
                        args.dirty = true;
                    } else {
                        args.flush_to_compute(device, scratch, cur_rs.as_deref(), &mut enc)?;
                        for i in 0..ind.max_count {
                            let addr = base_va
                                .checked_add((i as u64) * stride)
                                .ok_or_else(|| {
                                    Mt4Error::InvalidArg(
                                        "ExecuteIndirect entry VA overflow".into(),
                                    )
                                })?;
                            enc.dispatch_threadgroups_indirect(addr, tg_size);
                        }
                    }
                    if sig.has_root_state_args() {
                        args.clear_indirect_modified_root_state(
                            device,
                            scratch,
                            cur_rs.as_deref(),
                            &sig,
                        )?;
                    }
                }
                ComputeCmd::CopyBufferRegion(c) => {
                    let dst = device
                        .tables
                        .resources
                        .get(Handle::<ResourceTag>::from_raw(c.dst))
                        .ok_or_else(|| Mt4Error::InvalidArg("CopyBufferRegion invalid dst".into()))?;
                    let src = device
                        .tables
                        .resources
                        .get(Handle::<ResourceTag>::from_raw(c.src))
                        .ok_or_else(|| Mt4Error::InvalidArg("CopyBufferRegion invalid src".into()))?;
                    let dst_buf = dst
                        .as_buffer()
                        .ok_or_else(|| Mt4Error::InvalidArg("CopyBufferRegion dst not buffer".into()))?;
                    let src_buf = src
                        .as_buffer()
                        .ok_or_else(|| Mt4Error::InvalidArg("CopyBufferRegion src not buffer".into()))?;
                    enc.copy_buffer_to_buffer(src_buf, c.src_off, dst_buf, c.dst_off, c.num_bytes);
                }
                ComputeCmd::CopyTextureRegion(c) => {
                    encode_copy_texture_region(device, scratch, &mut enc, c)?;
                }
                ComputeCmd::ClearUnorderedAccessView {
                    resource,
                    cpu_handle,
                    values,
                    is_float: _,
                    rects,
                } => {
                    encode_clear_uav(
                        device,
                        scratch,
                        &mut enc,
                        *resource,
                        *cpu_handle,
                        *values,
                        rects,
                    )?;
                    if let Some(pso) = &cur_pso {
                        enc.set_pipeline_state(pso);
                    }
                    args.dirty = true;
                }
                ComputeCmd::WriteTimestamp { query_heap, index } => {
                    let qh = device
                        .tables
                        .query_heaps
                        .get(Handle::<QueryHeapTag>::from_raw(*query_heap))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("EndQuery invalid QueryHeap".into())
                        })?;
                    let (ch, local_idx) = qh.counter_heap_slot(*index).ok_or_else(|| {
                        Mt4Error::InvalidArg(
                            "TIMESTAMP query requires valid index in TIMESTAMP QueryHeap".into(),
                        )
                    })?;
                    enc.write_timestamp(Mt4TimestampGranularity::Precise, ch, local_idx);
                }
                ComputeCmd::ResolveQueryData(r) => {
                    let qh = device
                        .tables
                        .query_heaps
                        .get(Handle::<QueryHeapTag>::from_raw(r.query_heap))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("ResolveQueryData invalid QueryHeap".into())
                        })?;
                    let dst_res = device
                        .tables
                        .resources
                        .get(Handle::<ResourceTag>::from_raw(r.dst_resource))
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("ResolveQueryData invalid dst resource".into())
                        })?;
                    let dst_buf = dst_res.as_buffer().ok_or_else(|| {
                        Mt4Error::InvalidArg("ResolveQueryData dst not buffer".into())
                    })?;
                    if r.query_type == D3D12_QUERY_TYPE_OCCLUSION
                        || r.query_type == D3D12_QUERY_TYPE_BINARY_OCCLUSION
                    {
                        let vis_buf = qh.visibility_buffer().ok_or_else(|| {
                            Mt4Error::InvalidArg("OCCLUSION resolve on non-occlusion QueryHeap".into())
                        })?;
                        let src_off = (r.start_index as u64).saturating_mul(8);
                        let bytes = (r.count as u64).saturating_mul(8);
                        if bytes > 0 {
                            enc.barrier_after_queue_stages(
                                Mt4Stages::FRAGMENT,
                                Mt4Stages::BLIT,
                                Mt4VisibilityOptions::DEVICE,
                            );
                            enc.copy_buffer_to_buffer(
                                vis_buf,
                                src_off,
                                dst_buf,
                                r.aligned_dst_offset,
                                bytes,
                            );
                        }
                    } else {
                        let bytes = (r.count as u64).saturating_mul(8);
                        if bytes > 0 {
                            enc.fill_buffer(dst_buf, r.aligned_dst_offset, bytes, 0);
                        }
                    }
                }
            }
        }
        enc.end();
    }

    Ok(())
}

fn apply_compute_snapshot(
    device: &DeviceState,
    scratch: &mut EncoderScratch,
    enc: &mut Mt4ComputeEncoder<'_>,
    args: &mut ArgState,
    cur_rs: &mut Option<Arc<RootSignatureState>>,
    snap: &ComputeStateSnapshot,
) -> Mt4Result<()> {
    if let Some(h) = snap.root_signature {
        *cur_rs = device
            .tables
            .root_signatures
            .get(Handle::<RootSignatureTag>::from_raw(h));
        if let Some(rs) = cur_rs.as_ref() {
            args.apply_root_signature(rs);
        }
    }
    if let Some(h) = snap.pipeline {
        if let Some(pso) = device.tables.pipelines.get(Handle::<PipelineStateTag>::from_raw(h)) {
            if let PipelineState::Compute(c) = pso.as_ref() {
                enc.set_pipeline_state(&c.pso);
                args.set_ir_pso(device.is_ir_pipeline(h));
            }
        }
    }
    for (param, val) in &snap.root_bindings {
        args.apply_root_binding(device, scratch, cur_rs.as_deref(), *param, val)?;
    }
    Ok(())
}

fn encode_clear_uav(
    device: &DeviceState,
    scratch: &mut EncoderScratch,
    enc: &mut Mt4ComputeEncoder<'_>,
    resource_handle: u64,
    cpu_handle: u64,
    values: [u32; 4],
    rects: &[ScissorWire],
) -> Mt4Result<()> {
    let res = device
        .tables
        .resources
        .get(Handle::<ResourceTag>::from_raw(resource_handle))
        .ok_or_else(|| Mt4Error::InvalidArg("ClearUnorderedAccessView invalid resource".into()))?;
    let Some(buf) = res.as_buffer() else {
        // Texture UAV clear: no-op fallback if not a buffer for now.
        return Ok(());
    };
    let desc_entry = device.resolve_cpu_descriptor(cpu_handle);
    let (base_va, fmt, total_elems, elem_stride) = if let Some(entry) = desc_entry {
        let va = if entry.gpu_va != 0 {
            entry.gpu_va
        } else {
            res.gpu_va()
        };
        let stride = entry.height.max(4);
        let elems = if entry.width > 0 {
            entry.width
        } else {
            (buf.len() / (stride as u64)).min(u32::MAX as u64) as u32
        };
        (va, entry.format, elems, stride)
    } else {
        let elems = (buf.len() / 4).min(u32::MAX as u64) as u32;
        (res.gpu_va(), 0, elems, 4)
    };
    if base_va == 0 || total_elems == 0 {
        return Ok(());
    }

    let (stride_u32, num_comps, packed_vals) = match fmt {
        1..=4 => (4u32, 4u32, values),
        15..=18 => (2u32, 2u32, [values[0], values[1], 0, 0]),
        27..=32 => {
            let p = (values[0] & 0xff)
                | ((values[1] & 0xff) << 8)
                | ((values[2] & 0xff) << 16)
                | ((values[3] & 0xff) << 24);
            (1u32, 1u32, [p, 0, 0, 0])
        }
        _ => {
            let su32 = (elem_stride / 4).max(1);
            (su32, su32.min(4), values)
        }
    };

    let clear_pso = device.clear_uav_buf_pso()?;
    enc.set_pipeline_state(clear_pso);

    let ranges: Vec<(u32, u32)> = if rects.is_empty() {
        vec![(0, total_elems)]
    } else {
        rects
            .iter()
            .filter_map(|r| {
                let s = r.left.max(0) as u32;
                let e = (r.right.max(0) as u32).min(total_elems);
                (e > s).then_some((s, e - s))
            })
            .collect()
    };

    for (start_elem, count) in ranges {
        if count == 0 {
            continue;
        }
        let params: [u32; 8] = [
            start_elem,
            count,
            stride_u32,
            num_comps,
            packed_vals[0],
            packed_vals[1],
            packed_vals[2],
            packed_vals[3],
        ];
        let params_va = scratch.alloc_constants(device, &params)?;
        let table = scratch.next_arg_table(device)?;
        table.set_address(params_va, 0);
        table.set_address(base_va, 1);
        enc.set_argument_table(Some(table));
        let groups = ((count as u64) + 63) / 64;
        enc.dispatch_threadgroups(
            Mt4Size {
                width: groups.max(1),
                height: 1,
                depth: 1,
            },
            Mt4Size {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}

fn encode_copy_texture_region(
    device: &DeviceState,
    scratch: &mut EncoderScratch,
    enc: &mut Mt4ComputeEncoder<'_>,
    c: &mt4_wire::CmdCopyTextureRegion,
) -> Mt4Result<()> {
    let dst_res = device
        .tables
        .resources
        .get(Handle::<ResourceTag>::from_raw(c.dst))
        .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion invalid dst".into()))?;
    let src_res = device
        .tables
        .resources
        .get(Handle::<ResourceTag>::from_raw(c.src))
        .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion invalid src".into()))?;

    let decompose_subresource = |res: &ResourceState, tex: &mt4_hal::Mt4Texture, sub: u32| -> (u32, u32, u32) {
        let info = res.layout_info();
        let mips = (info.mip_levels as u32).max(1);
        let slices = if info.kind == mt4_ir::ResourceKind::Texture3D {
            1
        } else {
            (info.depth_or_array as u32).max(1)
        };
        let subs_per_plane = mips.saturating_mul(slices).max(1);
        let has_two_planes = mt4_format_has_stencil(tex.pixel_format())
            && mt4_format_is_depth(tex.pixel_format());
        let plane = if has_two_planes {
            sub / subs_per_plane
        } else {
            0
        };
        let in_plane = if has_two_planes {
            sub % subs_per_plane
        } else {
            sub
        };
        (plane, in_plane % mips, in_plane / mips)
    };

    let blit_option_for_plane = |fmt: Mt4PixelFormat, plane: u32| -> Mt4BlitOption {
        if mt4_format_is_depth(fmt) && mt4_format_has_stencil(fmt) {
            if plane == 1 {
                Mt4BlitOption::STENCIL_FROM_DEPTH_STENCIL
            } else {
                Mt4BlitOption::DEPTH_FROM_DEPTH_STENCIL
            }
        } else {
            Mt4BlitOption::NONE
        }
    };

    match (c.src_kind, c.dst_kind) {
        (TEXTURE_COPY_PLACED_FOOTPRINT, TEXTURE_COPY_SUBRESOURCE_INDEX) => {
            let src_buf = src_res
                .as_buffer()
                .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion src not buffer".into()))?;
            let dst_tex = dst_res
                .as_texture()
                .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion dst not texture".into()))?;
            let (dst_plane, dst_level, dst_slice) =
                decompose_subresource(&dst_res, dst_tex, c.dst_subresource);
            let copy_w = if c.has_src_box != 0 { c.width } else { c.footprint_width }.max(1);
            let copy_h = if c.has_src_box != 0 { c.height } else { c.footprint_height }.max(1);
            let copy_d = if c.has_src_box != 0 { c.depth } else { c.footprint_depth }.max(1);
            let bytes_per_image = c
                .footprint_row_pitch
                .saturating_mul(copy_h.max(c.footprint_height));
            let opt = blit_option_for_plane(dst_tex.pixel_format(), dst_plane);
            if opt != Mt4BlitOption::NONE {
                enc.copy_buffer_to_texture_with_options(
                    src_buf,
                    c.footprint_offset,
                    c.footprint_row_pitch,
                    bytes_per_image,
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    dst_tex,
                    dst_slice,
                    dst_level,
                    Mt4Origin {
                        x: c.dst_x as u64,
                        y: c.dst_y as u64,
                        z: c.dst_z as u64,
                    },
                    opt,
                );
            } else {
                enc.copy_buffer_to_texture(
                    src_buf,
                    c.footprint_offset,
                    c.footprint_row_pitch,
                    bytes_per_image,
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    dst_tex,
                    dst_slice,
                    dst_level,
                    Mt4Origin {
                        x: c.dst_x as u64,
                        y: c.dst_y as u64,
                        z: c.dst_z as u64,
                    },
                );
            }
        }
        (TEXTURE_COPY_SUBRESOURCE_INDEX, TEXTURE_COPY_PLACED_FOOTPRINT) => {
            let src_tex = src_res
                .as_texture()
                .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion src not texture".into()))?;
            let dst_buf = dst_res
                .as_buffer()
                .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion dst not buffer".into()))?;
            let (src_plane, src_level, src_slice) =
                decompose_subresource(&src_res, src_tex, c.src_subresource);
            let copy_w = if c.has_src_box != 0 {
                c.width
            } else if c.footprint_width > 0 {
                c.footprint_width
            } else {
                (src_tex.width() >> src_level).max(1)
            };
            let copy_h = if c.has_src_box != 0 {
                c.height
            } else if c.footprint_height > 0 {
                c.footprint_height
            } else {
                (src_tex.height() >> src_level).max(1)
            };
            let copy_d = if c.has_src_box != 0 {
                c.depth
            } else if c.footprint_depth > 0 {
                c.footprint_depth
            } else {
                (src_tex.depth() >> src_level).max(1)
            };
            let bytes_per_image = c
                .footprint_row_pitch
                .saturating_mul(copy_h.max(c.footprint_height));
            let opt = blit_option_for_plane(src_tex.pixel_format(), src_plane);
            if opt != Mt4BlitOption::NONE {
                enc.copy_texture_to_buffer_with_options(
                    src_tex,
                    src_slice,
                    src_level,
                    Mt4Origin {
                        x: c.src_x as u64,
                        y: c.src_y as u64,
                        z: c.src_z as u64,
                    },
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    dst_buf,
                    c.footprint_offset,
                    c.footprint_row_pitch,
                    bytes_per_image,
                    opt,
                );
            } else {
                enc.copy_texture_to_buffer(
                    src_tex,
                    src_slice,
                    src_level,
                    Mt4Origin {
                        x: c.src_x as u64,
                        y: c.src_y as u64,
                        z: c.src_z as u64,
                    },
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    dst_buf,
                    c.footprint_offset,
                    c.footprint_row_pitch,
                    bytes_per_image,
                );
            }
        }
        (TEXTURE_COPY_SUBRESOURCE_INDEX, TEXTURE_COPY_SUBRESOURCE_INDEX) => {
            let src_tex = src_res
                .as_texture()
                .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion src not texture".into()))?;
            let dst_tex = dst_res
                .as_texture()
                .ok_or_else(|| Mt4Error::InvalidArg("CopyTextureRegion dst not texture".into()))?;
            let (src_plane, src_level, src_slice) =
                decompose_subresource(&src_res, src_tex, c.src_subresource);
            let (dst_plane, dst_level, dst_slice) =
                decompose_subresource(&dst_res, dst_tex, c.dst_subresource);
            let copy_w = if c.has_src_box != 0 {
                c.width
            } else {
                (src_tex.width() >> src_level).max(1)
            };
            let copy_h = if c.has_src_box != 0 {
                c.height
            } else {
                (src_tex.height() >> src_level).max(1)
            };
            let copy_d = if c.has_src_box != 0 {
                c.depth
            } else {
                (src_tex.depth() >> src_level).max(1)
            };
            let src_fmt = src_tex.pixel_format();
            let dst_fmt = dst_tex.pixel_format();
            if src_fmt != dst_fmt
                && (mt4_format_is_depth(src_fmt) || mt4_format_is_depth(dst_fmt))
            {
                let src_opt = blit_option_for_plane(src_fmt, src_plane);
                let dst_opt = blit_option_for_plane(dst_fmt, dst_plane);
                let bpp: u32 = if src_opt == Mt4BlitOption::STENCIL_FROM_DEPTH_STENCIL
                    || dst_opt == Mt4BlitOption::STENCIL_FROM_DEPTH_STENCIL
                {
                    1
                } else if src_fmt == Mt4PixelFormat::DEPTH16_UNORM
                    || dst_fmt == Mt4PixelFormat::DEPTH16_UNORM
                {
                    2
                } else {
                    4
                };
                let row_pitch = (copy_w.saturating_mul(bpp) + 255) & !255;
                let bytes_per_image = row_pitch.saturating_mul(copy_h);
                let total_bytes = (bytes_per_image as u64).saturating_mul(copy_d as u64);
                let tmp_buf = scratch.alloc_temp_buffer(device, total_bytes)?;
                enc.copy_texture_to_buffer_with_options(
                    src_tex,
                    src_slice,
                    src_level,
                    Mt4Origin {
                        x: c.src_x as u64,
                        y: c.src_y as u64,
                        z: c.src_z as u64,
                    },
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    &tmp_buf,
                    0,
                    row_pitch,
                    bytes_per_image,
                    src_opt,
                );
                enc.barrier_after_encoder_stages(
                    Mt4Stages::BLIT,
                    Mt4Stages::BLIT,
                    Mt4VisibilityOptions::NONE,
                );
                enc.copy_buffer_to_texture_with_options(
                    &tmp_buf,
                    0,
                    row_pitch,
                    bytes_per_image,
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    dst_tex,
                    dst_slice,
                    dst_level,
                    Mt4Origin {
                        x: c.dst_x as u64,
                        y: c.dst_y as u64,
                        z: c.dst_z as u64,
                    },
                    dst_opt,
                );
            } else {
                enc.copy_texture_to_texture(
                    src_tex,
                    src_slice,
                    src_level,
                    Mt4Origin {
                        x: c.src_x as u64,
                        y: c.src_y as u64,
                        z: c.src_z as u64,
                    },
                    Mt4Size {
                        width: copy_w as u64,
                        height: copy_h as u64,
                        depth: copy_d as u64,
                    },
                    dst_tex,
                    dst_slice,
                    dst_level,
                    Mt4Origin {
                        x: c.dst_x as u64,
                        y: c.dst_y as u64,
                        z: c.dst_z as u64,
                    },
                );
            }
        }
        _ => {
            return Err(Mt4Error::InvalidArg(
                "CopyTextureRegion buffer-to-buffer footprint unsupported".into(),
            ));
        }
    }
    Ok(())
}

fn to_hal_load(l: LoadAction) -> Mt4LoadAction {
    match l {
        LoadAction::DontCare => Mt4LoadAction::DontCare,
        LoadAction::Load => Mt4LoadAction::Load,
        LoadAction::Clear => Mt4LoadAction::Clear,
    }
}

fn to_hal_store(s: StoreAction) -> Mt4StoreAction {
    match s {
        StoreAction::DontCare => Mt4StoreAction::DontCare,
        StoreAction::Store => Mt4StoreAction::Store,
    }
}

fn encode_render_pass(
    device: &DeviceState,
    cmd_buf: &mut Mt4CommandBuffer,
    scratch: &mut EncoderScratch,
    rp: &CompiledRenderPass,
) -> Mt4Result<()> {
    let resolve_view_slices = |entry: &crate::descriptor_heap::DescriptorEntry| -> u32 {
        let is_3d = entry
            .resource
            .as_ref()
            .is_some_and(|r| r.layout_info().kind == mt4_ir::ResourceKind::Texture3D);
        if entry.array_size == u32::MAX {
            entry.resource.as_ref().map_or(1, |r| {
                let total = if is_3d {
                    ((r.layout_info().depth_or_array as u32) >> entry.mip_level).max(1)
                } else {
                    r.layout_info().depth_or_array as u32
                };
                total.saturating_sub(entry.array_slice).max(1)
            })
        } else {
            entry.array_size.max(1)
        }
    };

    let mut max_array_len: u32 = 1;
    let mut color_textures = Vec::with_capacity(rp.color_attachments.len());
    let mut has_3d_rtv_offset_or_multi = false;
    for ca in &rp.color_attachments {
        let entry = device
            .resolve_cpu_descriptor(ca.rtv_handle)
            .ok_or_else(|| Mt4Error::InvalidArg("invalid RTV descriptor handle".into()))?;
        let is_3d = entry
            .resource
            .as_ref()
            .is_some_and(|r| r.layout_info().kind == mt4_ir::ResourceKind::Texture3D);
        let slices = resolve_view_slices(&entry);
        if is_3d {
            if entry.array_slice > 0 || slices > 1 {
                has_3d_rtv_offset_or_multi = true;
            }
        } else {
            max_array_len = max_array_len.max(slices);
        }
        let tex = entry
            .texture
            .ok_or_else(|| Mt4Error::InvalidArg("RTV descriptor has no texture".into()))?;
        color_textures.push((tex, ca, is_3d, entry.array_slice, slices));
    }

    let depth_tex = match &rp.depth_attachment {
        Some(da) => {
            let entry = device
                .resolve_cpu_descriptor(da.dsv_handle)
                .ok_or_else(|| Mt4Error::InvalidArg("invalid DSV descriptor handle".into()))?;
            let slices = resolve_view_slices(&entry);
            max_array_len = max_array_len.max(slices);
            let tex = entry
                .texture
                .ok_or_else(|| Mt4Error::InvalidArg("DSV descriptor has no texture".into()))?;
            Some((tex, da))
        }
        None => None,
    };

    let stencil_tex = match &rp.stencil_attachment {
        Some(sa) => {
            let entry = device
                .resolve_cpu_descriptor(sa.dsv_handle)
                .ok_or_else(|| Mt4Error::InvalidArg("invalid DSV descriptor handle".into()))?;
            let slices = resolve_view_slices(&entry);
            max_array_len = max_array_len.max(slices);
            let tex = entry
                .texture
                .ok_or_else(|| Mt4Error::InvalidArg("DSV descriptor has no texture".into()))?;
            if mt4_format_has_stencil(tex.pixel_format()) {
                Some((tex, sa))
            } else {
                None
            }
        }
        None => None,
    };

    let rt_w = if rp.render_target_width > 0 {
        rp.render_target_width
    } else if let Some((tex, _, _, _, _)) = color_textures.first() {
        tex.width()
    } else if let Some((tex, _)) = &depth_tex {
        tex.width()
    } else if let Some((tex, _)) = &stencil_tex {
        tex.width()
    } else {
        1
    };
    let rt_h = if rp.render_target_height > 0 {
        rp.render_target_height
    } else if let Some((tex, _, _, _, _)) = color_textures.first() {
        tex.height()
    } else if let Some((tex, _)) = &depth_tex {
        tex.height()
    } else if let Some((tex, _)) = &stencil_tex {
        tex.height()
    } else {
        1
    };

    // Fast path for clear-only 3D RTVs with FirstWSlice > 0 or WSize > 1:
    // Metal cannot combine depthPlane > 0 with renderTargetArrayLength, so issue
    // one zero-draw clear pass per requested W slice (preserving any pass barriers).
    if rp.commands.iter().all(|c| matches!(c, RenderCmd::Barrier(_)))
        && has_3d_rtv_offset_or_multi
        && depth_tex.is_none()
        && stencil_tex.is_none()
        && color_textures.len() == 1
    {
        let (tex, ca, _is_3d, first_w, w_size) = &color_textures[0];
        let clear_color = if let Some((min_v, max_v)) =
            mt4_format_integer_clear_bounds(tex.pixel_format())
        {
            [
                (ca.clear_color[0] as f64).trunc().clamp(min_v, max_v),
                (ca.clear_color[1] as f64).trunc().clamp(min_v, max_v),
                (ca.clear_color[2] as f64).trunc().clamp(min_v, max_v),
                (ca.clear_color[3] as f64).trunc().clamp(min_v, max_v),
            ]
        } else {
            [
                ca.clear_color[0] as f64,
                ca.clear_color[1] as f64,
                ca.clear_color[2] as f64,
                ca.clear_color[3] as f64,
            ]
        };
        let total = *w_size;
        for (idx, z) in (*first_w..(*first_w + total)).enumerate() {
            let slice_pass = RenderPassDesc {
                color_attachments: vec![ColorAttachmentPassDesc {
                    texture: tex,
                    level: 0,
                    slice: 0,
                    depth_plane: z,
                    load_action: to_hal_load(ca.load_action),
                    store_action: to_hal_store(ca.store_action),
                    clear_color,
                }],
                depth_attachment: None,
                stencil_attachment: None,
                render_target_width: rt_w,
                render_target_height: rt_h,
                render_target_array_length: 0,
                default_raster_sample_count: 0,
                visibility_result_buffer: None,
                visibility_result_type: Mt4VisibilityResultType::Accumulate,
                support_color_attachment_mapping: false,
            };
            let mut enc = cmd_buf.render_encoder(&slice_pass)?;
            if idx == 0 {
                for cmd in &rp.commands {
                    if let RenderCmd::Barrier(b) = cmd {
                        if matches!(b.scope, mt4_ir::BarrierScope::AfterQueue) {
                            emit_render_barrier(&mut enc, b);
                        }
                    }
                }
            }
            if idx + 1 == total as usize {
                for cmd in &rp.commands {
                    if let RenderCmd::Barrier(b) = cmd {
                        if !matches!(b.scope, mt4_ir::BarrierScope::AfterQueue) {
                            emit_render_barrier(&mut enc, b);
                        }
                    }
                }
            }
            enc.end();
        }
        return Ok(());
    }

    // Pre-pass: zero any occlusion visibility slots, clamp ExecuteIndirect count_bufs,
    // and patch per-entry IR top-level arg buffers for indirect root constants/descriptors.
    let mut prepass_clamped_vas: Vec<Option<u64>> = vec![None; rp.commands.len()];
    let mut prepass_patched_top_abs: Vec<Option<(u64, u64)>> = vec![None; rp.commands.len()];
    let mut need_prepass_blit_barrier = false;
    let mut need_prepass_dispatch_barrier = false;

    let vis_qh = match rp.visibility_query_heap {
        Some(qh_raw) => Some(
            device
                .tables
                .query_heaps
                .get(Handle::<QueryHeapTag>::from_raw(qh_raw))
                .ok_or_else(|| Mt4Error::InvalidArg("invalid QueryHeap for occlusion query".into()))?,
        ),
        None => None,
    };

    let has_indirect_prepass = rp.commands.iter().any(|c| match c {
        RenderCmd::ExecuteIndirect(ind) if ind.max_count > 0 => {
            if ind.count_buf != 0 {
                return true;
            }
            device
                .tables
                .command_signatures
                .get(Handle::<CommandSignatureTag>::from_raw(ind.cmd_sig_handle))
                .is_some_and(|s| s.has_root_state_args())
        }
        _ => false,
    });

    if !rp.visibility_zero_slots.is_empty() || has_indirect_prepass {
        let mut pre_enc = cmd_buf.compute_encoder()?;
        for &(qh_raw, slot_idx) in &rp.visibility_zero_slots {
            if let Some(qh) = device
                .tables
                .query_heaps
                .get(Handle::<QueryHeapTag>::from_raw(qh_raw))
            {
                if let Some(vis_buf) = qh.visibility_buffer() {
                    pre_enc.fill_buffer(vis_buf, (slot_idx as u64) * 8, 8, 0);
                    need_prepass_blit_barrier = true;
                }
            }
        }
        if has_indirect_prepass {
            // Lightweight mirror of graphics root state to seed indirect top-level arg buffers.
            let mut pre_args = ArgState::default();
            let mut pre_rs: Option<Arc<RootSignatureState>> = rp
                .initial_state
                .root_signature
                .and_then(|h| {
                    device
                        .tables
                        .root_signatures
                        .get(Handle::<RootSignatureTag>::from_raw(h))
                });
            if let Some(rs) = pre_rs.as_ref() {
                pre_args.apply_root_signature(rs);
            }
            if let Some(h) = rp.initial_state.pipeline {
                pre_args.set_ir_pso(device.is_ir_pipeline(h));
            }
            for (param, val) in &rp.initial_state.root_bindings {
                let _ = pre_args.apply_root_binding(device, scratch, pre_rs.as_deref(), *param, val);
            }
            for (cmd_idx, cmd) in rp.commands.iter().enumerate() {
                match cmd {
                    RenderCmd::SetPipelineState(h) => {
                        pre_args.set_ir_pso(device.is_ir_pipeline(*h));
                    }
                    RenderCmd::SetRootSignature(h) => {
                        pre_rs = device
                            .tables
                            .root_signatures
                            .get(Handle::<RootSignatureTag>::from_raw(*h));
                        if let Some(rs) = pre_rs.as_ref() {
                            pre_args.apply_root_signature(rs);
                        }
                    }
                    RenderCmd::SetRoot32BitConstants {
                        root_param,
                        dest_offset,
                        words,
                    } => {
                        let _ = pre_args.apply_root_binding(
                            device,
                            scratch,
                            pre_rs.as_deref(),
                            *root_param,
                            &RootBindingValue::Constants {
                                dest_offset: *dest_offset,
                                words: words.clone(),
                            },
                        );
                    }
                    RenderCmd::SetRootDescriptorTable {
                        root_param,
                        base_gpu_ptr,
                    } => {
                        let _ = pre_args.apply_root_binding(
                            device,
                            scratch,
                            pre_rs.as_deref(),
                            *root_param,
                            &RootBindingValue::DescriptorTable {
                                base_gpu_ptr: *base_gpu_ptr,
                            },
                        );
                    }
                    RenderCmd::SetRootCbvSrvUav {
                        root_param,
                        kind,
                        gpu_va,
                    } => {
                        let _ = pre_args.apply_root_binding(
                            device,
                            scratch,
                            pre_rs.as_deref(),
                            *root_param,
                            &RootBindingValue::CbvSrvUav {
                                kind: *kind,
                                gpu_va: *gpu_va,
                            },
                        );
                    }
                    RenderCmd::ExecuteIndirect(ind) if ind.max_count > 0 => {
                        let sig = device
                            .tables
                            .command_signatures
                            .get(Handle::<CommandSignatureTag>::from_raw(ind.cmd_sig_handle))
                            .ok_or_else(|| {
                                Mt4Error::InvalidArg("ExecuteIndirect invalid CommandSignature".into())
                            })?;
                        if sig.has_root_state_args() && ind.max_count <= 256 {
                            let arg_va = validate_indirect_arg_buffer(device, &sig, ind)?;
                            if let Some(patched) = resolve_indirect_patch_top_abs(
                                device,
                                scratch,
                                &mut pre_enc,
                                &pre_args,
                                pre_rs.as_deref(),
                                &sig,
                                arg_va,
                                ind.max_count,
                            )? {
                                prepass_patched_top_abs[cmd_idx] = Some(patched);
                                need_prepass_dispatch_barrier = true;
                            }
                            let _ = pre_args.clear_indirect_modified_root_state(
                                device,
                                scratch,
                                pre_rs.as_deref(),
                                &sig,
                            );
                        }
                        if ind.count_buf != 0 {
                            let clamped_va =
                                resolve_indirect_clamp(device, scratch, &mut pre_enc, &sig, ind)?;
                            prepass_clamped_vas[cmd_idx] = Some(clamped_va);
                            need_prepass_dispatch_barrier = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        pre_enc.end();
    }

    let vis_buf_ref = vis_qh.as_ref().and_then(|qh| qh.visibility_buffer());

    let pass_desc = RenderPassDesc {
        color_attachments: color_textures
            .iter()
            .map(|(tex, ca, is_3d, first_slice, _slices)| {
                let clear_color = if let Some((min_v, max_v)) =
                    mt4_format_integer_clear_bounds(tex.pixel_format())
                {
                    [
                        (ca.clear_color[0] as f64).trunc().clamp(min_v, max_v),
                        (ca.clear_color[1] as f64).trunc().clamp(min_v, max_v),
                        (ca.clear_color[2] as f64).trunc().clamp(min_v, max_v),
                        (ca.clear_color[3] as f64).trunc().clamp(min_v, max_v),
                    ]
                } else {
                    [
                        ca.clear_color[0] as f64,
                        ca.clear_color[1] as f64,
                        ca.clear_color[2] as f64,
                        ca.clear_color[3] as f64,
                    ]
                };
                ColorAttachmentPassDesc {
                    texture: tex,
                    level: 0,
                    slice: 0,
                    depth_plane: if *is_3d { *first_slice } else { 0 },
                    load_action: to_hal_load(ca.load_action),
                    store_action: to_hal_store(ca.store_action),
                    clear_color,
                }
            })
            .collect(),
        depth_attachment: depth_tex.as_ref().map(|(tex, da)| DepthAttachmentPassDesc {
            texture: tex,
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: to_hal_load(da.load_action),
            store_action: to_hal_store(da.store_action),
            clear_depth: da.clear_depth as f64,
        }),
        stencil_attachment: stencil_tex.as_ref().map(|(tex, sa)| StencilAttachmentPassDesc {
            texture: tex,
            level: 0,
            slice: 0,
            depth_plane: 0,
            load_action: to_hal_load(sa.load_action),
            store_action: to_hal_store(sa.store_action),
            clear_stencil: sa.clear_stencil,
        }),
        render_target_width: rt_w,
        render_target_height: rt_h,
        render_target_array_length: if max_array_len > 1 { max_array_len } else { 0 },
        default_raster_sample_count: if color_textures.is_empty()
            && depth_tex.is_none()
            && stencil_tex.is_none()
        {
            1
        } else {
            0
        },
        visibility_result_buffer: vis_buf_ref,
        visibility_result_type: Mt4VisibilityResultType::Accumulate,
        support_color_attachment_mapping: false,
    };

    let mut enc = cmd_buf.render_encoder(&pass_desc)?;
    if need_prepass_blit_barrier || need_prepass_dispatch_barrier {
        let mut after_stages = Mt4Stages::NONE;
        let mut before_stages = Mt4Stages::NONE;
        if need_prepass_blit_barrier {
            after_stages |= Mt4Stages::BLIT;
            before_stages |= Mt4Stages::FRAGMENT;
        }
        if need_prepass_dispatch_barrier {
            after_stages |= Mt4Stages::DISPATCH;
            before_stages |= Mt4Stages::VERTEX | Mt4Stages::FRAGMENT;
        }
        enc.barrier_after_queue_stages(after_stages, before_stages, Mt4VisibilityOptions::DEVICE);
    }
    let mut args = ArgState::default();
    let mut cur_rs: Option<Arc<RootSignatureState>> = None;
    let mut prim_type = Mt4PrimitiveType::Triangle;
    let mut index_buf: Option<(u64, u32, u32)> = None;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BoundGfxPso {
        None,
        Graphics,
        WrongKind,
    }
    let mut pso_state = BoundGfxPso::None;

    let mut has_pso = false;
    let mut wrong_pso_kind = false;
    apply_graphics_snapshot(
        device,
        scratch,
        &mut enc,
        &mut args,
        &mut cur_rs,
        &mut prim_type,
        &mut index_buf,
        &mut has_pso,
        &mut wrong_pso_kind,
        rt_w,
        rt_h,
        &rp.initial_state,
    )?;
    if has_pso {
        pso_state = BoundGfxPso::Graphics;
    } else if wrong_pso_kind {
        pso_state = BoundGfxPso::WrongKind;
    }

    for (cmd_idx, cmd) in rp.commands.iter().enumerate() {
        match cmd {
            RenderCmd::Barrier(b) => emit_render_barrier(&mut enc, b),
            RenderCmd::SetPipelineState(h) => {
                if let Some(pso) =
                    device.tables.pipelines.get(Handle::<PipelineStateTag>::from_raw(*h))
                {
                    if let PipelineState::Graphics(g) = pso.as_ref() {
                        enc.set_pipeline_state(&g.pso);
                        enc.set_cull_mode(g.cull_mode);
                        enc.set_triangle_fill_mode(g.fill_mode);
                        enc.set_front_facing_winding(g.winding);
                        enc.set_depth_clip_mode(g.depth_clip);
                        enc.set_depth_stencil_state(g.depth_stencil_state.as_ref());
                        args.set_ir_pso(device.is_ir_pipeline(*h));
                        pso_state = BoundGfxPso::Graphics;
                    } else {
                        pso_state = BoundGfxPso::WrongKind;
                    }
                } else {
                    pso_state = BoundGfxPso::None;
                }
            }
            RenderCmd::SetRootSignature(h) => {
                cur_rs = device
                    .tables
                    .root_signatures
                    .get(Handle::<RootSignatureTag>::from_raw(*h));
                if let Some(rs) = &cur_rs {
                    args.apply_root_signature(rs);
                }
            }
            RenderCmd::SetDescriptorHeaps(_) => {}
            RenderCmd::SetRoot32BitConstants {
                root_param,
                dest_offset,
                words,
            } => {
                args.apply_root_binding(
                    device,
                    scratch,
                    cur_rs.as_deref(),
                    *root_param,
                    &RootBindingValue::Constants {
                        dest_offset: *dest_offset,
                        words: words.clone(),
                    },
                )?;
            }
            RenderCmd::SetRootDescriptorTable {
                root_param,
                base_gpu_ptr,
            } => {
                args.apply_root_binding(
                    device,
                    scratch,
                    cur_rs.as_deref(),
                    *root_param,
                    &RootBindingValue::DescriptorTable {
                        base_gpu_ptr: *base_gpu_ptr,
                    },
                )?;
            }
            RenderCmd::SetRootCbvSrvUav {
                root_param,
                kind,
                gpu_va,
            } => {
                args.apply_root_binding(
                    device,
                    scratch,
                    cur_rs.as_deref(),
                    *root_param,
                    &RootBindingValue::CbvSrvUav {
                        kind: *kind,
                        gpu_va: *gpu_va,
                    },
                )?;
            }
            RenderCmd::SetPrimitiveTopology(t) => {
                prim_type = d3d12_topology_to_mt4(*t);
            }
            RenderCmd::SetVertexBuffers { start_slot, views } => {
                for (i, v) in views.iter().enumerate() {
                    args.set_vb(start_slot + i as u32, v.gpu_va, v.stride_bytes)?;
                }
            }
            RenderCmd::SetIndexBuffer {
                gpu_va,
                size_bytes,
                format,
            } => {
                index_buf = Some((*gpu_va, *size_bytes, *format));
            }
            RenderCmd::SetViewports(vps) => {
                let hal_vps: Vec<Mt4Viewport> = vps
                    .iter()
                    .map(|v| Mt4Viewport {
                        origin_x: v.x as f64,
                        origin_y: v.y as f64,
                        width: v.w as f64,
                        height: v.h as f64,
                        z_near: v.min_z as f64,
                        z_far: v.max_z as f64,
                    })
                    .collect();
                enc.set_viewports(&hal_vps);
            }
            RenderCmd::SetScissorRects(rects) => {
                let mut hal_rects = Vec::with_capacity(rects.len());
                for r in rects {
                    hal_rects.push(scissor_to_hal(r)?);
                }
                enc.set_scissor_rects(&hal_rects);
            }
            RenderCmd::SetBlendFactor(c) => {
                enc.set_blend_color(c[0], c[1], c[2], c[3]);
            }
            RenderCmd::SetStencilRef(v) => {
                enc.set_stencil_reference_value(*v);
            }
            RenderCmd::DrawInstanced(d) => {
                if pso_state == BoundGfxPso::WrongKind {
                    return Err(Mt4Error::InvalidArg(
                        "DrawInstanced requires a graphics pipeline state".into(),
                    ));
                }
                if pso_state != BoundGfxPso::Graphics || d.vertex_count == 0 || d.instance_count == 0
                {
                    continue;
                }
                args.flush_to_render(device, scratch, cur_rs.as_deref(), &mut enc)?;
                enc.draw_primitives(
                    prim_type,
                    d.start_vertex,
                    d.vertex_count,
                    d.instance_count,
                    d.start_instance,
                );
            }
            RenderCmd::DrawIndexedInstanced(d) => {
                if pso_state == BoundGfxPso::WrongKind {
                    return Err(Mt4Error::InvalidArg(
                        "DrawIndexedInstanced requires a graphics pipeline state".into(),
                    ));
                }
                if pso_state != BoundGfxPso::Graphics || d.index_count == 0 || d.instance_count == 0
                {
                    continue;
                }
                let (ib_va, ib_len, ib_fmt) = index_buf.ok_or_else(|| {
                    Mt4Error::InvalidArg("DrawIndexedInstanced without index buffer".into())
                })?;
                let (idx_type, elem_bytes) = if ib_fmt == 57 {
                    (Mt4IndexType::UInt16, 2u32)
                } else {
                    (Mt4IndexType::UInt32, 4u32)
                };
                let byte_off = d.start_index.saturating_mul(elem_bytes);
                let addr = ib_va.saturating_add(byte_off as u64);
                let rem_len = ib_len.saturating_sub(byte_off);
                args.flush_to_render(device, scratch, cur_rs.as_deref(), &mut enc)?;
                enc.draw_indexed_primitives(
                    prim_type,
                    d.index_count,
                    idx_type,
                    addr,
                    rem_len,
                    d.instance_count,
                    d.base_vertex,
                    d.start_instance,
                );
            }
            RenderCmd::ExecuteIndirect(ind) => {
                if pso_state != BoundGfxPso::Graphics {
                    return Err(Mt4Error::InvalidArg(
                        "ExecuteIndirect (render) called without bound graphics PSO".into(),
                    ));
                }
                let sig = device
                    .tables
                    .command_signatures
                    .get(Handle::<CommandSignatureTag>::from_raw(ind.cmd_sig_handle))
                    .ok_or_else(|| {
                        Mt4Error::InvalidArg("ExecuteIndirect invalid CommandSignature".into())
                    })?;
                if sig.action == IndirectActionKind::Dispatch {
                    return Err(Mt4Error::InvalidArg(
                        "ExecuteIndirect DISPATCH inside render pass unsupported".into(),
                    ));
                }
                let arg_va = validate_indirect_arg_buffer(device, &sig, ind)?;
                if ind.max_count == 0 {
                    continue;
                }
                let patched_top = prepass_patched_top_abs[cmd_idx];
                if patched_top.is_none() {
                    args.flush_to_render(device, scratch, cur_rs.as_deref(), &mut enc)?;
                }
                let (base_va, stride) = if let Some(clamped_va) = prepass_clamped_vas[cmd_idx] {
                    (clamped_va, 32u64)
                } else {
                    let base = arg_va
                        .checked_add(sig.action_offset as u64)
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg("ExecuteIndirect action VA overflow".into())
                        })?;
                    (base, sig.byte_stride as u64)
                };

                match sig.action {
                    IndirectActionKind::Draw => {
                        for i in 0..ind.max_count {
                            if let Some((top_abs_va, top_stride)) = patched_top {
                                let table = args.populate_argument_table_with_top_va(
                                    device,
                                    scratch,
                                    top_abs_va + (i as u64) * top_stride,
                                    true,
                                )?;
                                enc.set_argument_table(Some(table), Mt4RenderStages::VERTEX | Mt4RenderStages::FRAGMENT);
                            }
                            let addr = base_va
                                .checked_add((i as u64) * stride)
                                .ok_or_else(|| {
                                    Mt4Error::InvalidArg(
                                        "ExecuteIndirect entry VA overflow".into(),
                                    )
                                })?;
                            enc.draw_primitives_indirect(prim_type, addr);
                        }
                    }
                    IndirectActionKind::DrawIndexed => {
                        let (ib_va, ib_len, ib_fmt) = index_buf.ok_or_else(|| {
                            Mt4Error::InvalidArg(
                                "ExecuteIndirect DrawIndexed without index buffer".into(),
                            )
                        })?;
                        let idx_type = if ib_fmt == 57 {
                            Mt4IndexType::UInt16
                        } else {
                            Mt4IndexType::UInt32
                        };
                        for i in 0..ind.max_count {
                            if let Some((top_abs_va, top_stride)) = patched_top {
                                let table = args.populate_argument_table_with_top_va(
                                    device,
                                    scratch,
                                    top_abs_va + (i as u64) * top_stride,
                                    true,
                                )?;
                                enc.set_argument_table(Some(table), Mt4RenderStages::VERTEX | Mt4RenderStages::FRAGMENT);
                            }
                            let addr = base_va
                                .checked_add((i as u64) * stride)
                                .ok_or_else(|| {
                                    Mt4Error::InvalidArg(
                                        "ExecuteIndirect entry VA overflow".into(),
                                    )
                                })?;
                            enc.draw_indexed_primitives_indirect(
                                prim_type, idx_type, ib_va, ib_len, addr,
                            );
                        }
                    }
                    IndirectActionKind::Dispatch => unreachable!(),
                }
                if patched_top.is_some() {
                    args.dirty = true;
                }
                if sig.has_root_state_args() {
                    args.clear_indirect_modified_root_state(
                        device,
                        scratch,
                        cur_rs.as_deref(),
                        &sig,
                    )?;
                }
            }
            RenderCmd::BeginVisibilityQuery {
                query_heap: _,
                boolean,
                index,
            } => {
                let mode = if *boolean {
                    Mt4VisibilityResultMode::Boolean
                } else {
                    Mt4VisibilityResultMode::Counting
                };
                enc.set_visibility_result_mode(mode, (*index as u64).saturating_mul(8));
            }
            RenderCmd::EndVisibilityQuery { .. } => {
                enc.set_visibility_result_mode(Mt4VisibilityResultMode::Disabled, 0);
            }
            RenderCmd::WriteTimestamp { query_heap, index } => {
                let qh = device
                    .tables
                    .query_heaps
                    .get(Handle::<QueryHeapTag>::from_raw(*query_heap))
                    .ok_or_else(|| {
                        Mt4Error::InvalidArg("EndQuery invalid QueryHeap".into())
                    })?;
                let (ch, local_idx) = qh.counter_heap_slot(*index).ok_or_else(|| {
                    Mt4Error::InvalidArg(
                        "TIMESTAMP query requires valid index in TIMESTAMP QueryHeap".into(),
                    )
                })?;
                enc.write_timestamp(
                    Mt4TimestampGranularity::Precise,
                    Mt4RenderStages::ALL_GRAPHICS,
                    ch,
                    local_idx,
                );
            }
        }
    }

    enc.end();
    Ok(())
}

fn scissor_to_hal(r: &ScissorWire) -> Mt4Result<Mt4ScissorRect> {
    let w = r
        .right
        .checked_sub(r.left)
        .ok_or_else(|| Mt4Error::InvalidArg("scissor rect width overflow".into()))?;
    let h = r
        .bottom
        .checked_sub(r.top)
        .ok_or_else(|| Mt4Error::InvalidArg("scissor rect height overflow".into()))?;
    if w < 0 || h < 0 {
        return Err(Mt4Error::InvalidArg(format!(
            "scissor rect inverted bounds left={} right={} top={} bottom={}",
            r.left, r.right, r.top, r.bottom
        )));
    }
    Ok(Mt4ScissorRect {
        x: r.left.max(0) as u64,
        y: r.top.max(0) as u64,
        width: w as u64,
        height: h as u64,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_graphics_snapshot(
    device: &DeviceState,
    scratch: &mut EncoderScratch,
    enc: &mut Mt4RenderEncoder<'_>,
    args: &mut ArgState,
    cur_rs: &mut Option<Arc<RootSignatureState>>,
    prim_type: &mut Mt4PrimitiveType,
    index_buf: &mut Option<(u64, u32, u32)>,
    has_pso: &mut bool,
    wrong_pso_kind: &mut bool,
    rt_w: u32,
    rt_h: u32,
    snap: &GraphicsStateSnapshot,
) -> Mt4Result<()> {
    if let Some(h) = snap.root_signature {
        *cur_rs = device
            .tables
            .root_signatures
            .get(Handle::<RootSignatureTag>::from_raw(h));
        if let Some(rs) = cur_rs.as_ref() {
            args.apply_root_signature(rs);
        }
    }
    if let Some(h) = snap.pipeline {
        if let Some(pso) = device.tables.pipelines.get(Handle::<PipelineStateTag>::from_raw(h)) {
            if let PipelineState::Graphics(g) = pso.as_ref() {
                enc.set_pipeline_state(&g.pso);
                enc.set_cull_mode(g.cull_mode);
                enc.set_triangle_fill_mode(g.fill_mode);
                enc.set_front_facing_winding(g.winding);
                enc.set_depth_clip_mode(g.depth_clip);
                enc.set_depth_stencil_state(g.depth_stencil_state.as_ref());
                args.set_ir_pso(device.is_ir_pipeline(h));
                *has_pso = true;
            } else {
                *wrong_pso_kind = true;
            }
        }
    }
    if let Some(t) = snap.primitive_topology {
        *prim_type = d3d12_topology_to_mt4(t);
    }
    if snap.viewports.is_empty() {
        enc.set_viewport(Mt4Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: rt_w as f64,
            height: rt_h as f64,
            z_near: 0.0,
            z_far: 1.0,
        });
    } else {
        let hal_vps: Vec<Mt4Viewport> = snap
            .viewports
            .iter()
            .map(|v| Mt4Viewport {
                origin_x: v.x as f64,
                origin_y: v.y as f64,
                width: v.w as f64,
                height: v.h as f64,
                z_near: v.min_z as f64,
                z_far: v.max_z as f64,
            })
            .collect();
        enc.set_viewports(&hal_vps);
    }
    if snap.scissors.is_empty() {
        enc.set_scissor_rect(Mt4ScissorRect {
            x: 0,
            y: 0,
            width: rt_w as u64,
            height: rt_h as u64,
        });
    } else {
        let mut hal_rects = Vec::with_capacity(snap.scissors.len());
        for r in &snap.scissors {
            hal_rects.push(scissor_to_hal(r)?);
        }
        enc.set_scissor_rects(&hal_rects);
    }
    if let Some(c) = snap.blend_factor {
        enc.set_blend_color(c[0], c[1], c[2], c[3]);
    }
    if let Some(sr) = snap.stencil_ref {
        enc.set_stencil_reference_value(sr);
    }
    for (slot, view) in &snap.vertex_buffers {
        args.set_vb(*slot, view.gpu_va, view.stride_bytes)?;
    }
    if let Some(ib) = snap.index_buffer {
        *index_buf = Some(ib);
    }
    for (param, val) in &snap.root_bindings {
        args.apply_root_binding(device, scratch, cur_rs.as_deref(), *param, val)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;
    use std::sync::Barrier;

    use mt4_hal::Mt4Device;
    use mt4_shader::{encode_mt4m, RootDescriptorType, RootParameter, RootSignatureLayout};
    use mt4_wire::{
        CmdClearRenderTargetView, CmdCopyBufferRegion, CmdCopyTextureRegion, CmdDispatch,
        CmdDrawInstanced, CmdHeader, CmdOmSetRenderTargets, CmdOp, CmdResourceBarrier,
        CmdSetHandle, CmdSetRoot32BitConstants, CmdSetRootCbvSrvUav, LegacyBarrierWire,
        UnixCreateCommittedResourceArgs, UnixCreateComputePipelineStateArgs,
        UnixCreateGraphicsPipelineStateArgs, UnixCreateViewArgs,
    };

    use crate::command_queue::CommandQueueState;
    use crate::descriptor_heap::{
        DescriptorHeapState, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, VIEW_KIND_RTV,
    };
    use crate::device::ObjectTables;
    use crate::fence::FenceState;
    use crate::resource::{
        D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };

    fn push_cmd<T: Copy>(buf: &mut Vec<u8>, op: CmdOp, payload: &T) {
        let total = size_of::<CmdHeader>() + size_of::<T>();
        assert_eq!(total % 8, 0);
        let hdr = CmdHeader {
            op: op as u16,
            flags: 0,
            byte_len: total as u32,
        };
        unsafe {
            buf.extend_from_slice(core::slice::from_raw_parts(
                &hdr as *const _ as *const u8,
                size_of::<CmdHeader>(),
            ));
            buf.extend_from_slice(core::slice::from_raw_parts(
                payload as *const _ as *const u8,
                size_of::<T>(),
            ));
        }
    }

    fn push_cmd_tail<T: Copy, E: Copy>(buf: &mut Vec<u8>, op: CmdOp, payload: &T, tail: &[E]) {
        let raw_len = size_of::<CmdHeader>() + size_of::<T>() + core::mem::size_of_val(tail);
        let padded = (raw_len + 7) & !7;
        let hdr = CmdHeader {
            op: op as u16,
            flags: 0,
            byte_len: padded as u32,
        };
        unsafe {
            buf.extend_from_slice(core::slice::from_raw_parts(
                &hdr as *const _ as *const u8,
                size_of::<CmdHeader>(),
            ));
            buf.extend_from_slice(core::slice::from_raw_parts(
                payload as *const _ as *const u8,
                size_of::<T>(),
            ));
            buf.extend_from_slice(core::slice::from_raw_parts(
                tail.as_ptr() as *const u8,
                core::mem::size_of_val(tail),
            ));
        }
        buf.resize(buf.len() + (padded - raw_len), 0);
    }

    fn make_buffer(
        device: &Arc<DeviceState>,
        heap_type: u32,
        flags: u32,
        byte_len: u64,
    ) -> (Handle<ResourceTag>, Arc<ResourceState>) {
        let args = UnixCreateCommittedResourceArgs {
            device: 0,
            heap_type,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            resource_flags: flags,
            alignment: 0,
            width: byte_len,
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
        let res = Arc::new(ResourceState::create_committed(&device.hal, &args).unwrap());
        device.register_resource_va(&res);
        let h = device.tables.resources.insert(res.clone());
        (h, res)
    }

    fn make_rt_tex(
        device: &Arc<DeviceState>,
        w: u32,
        h: u32,
    ) -> (Handle<ResourceTag>, Arc<ResourceState>) {
        let args = UnixCreateCommittedResourceArgs {
            device: 0,
            heap_type: D3D12_HEAP_TYPE_DEFAULT,
            heap_flags: 0,
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            resource_flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            alignment: 0,
            width: w as u64,
            height: h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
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
        let res = Arc::new(ResourceState::create_committed(&device.hal, &args).unwrap());
        device.register_resource_va(&res);
        let handle = device.tables.resources.insert(res.clone());
        (handle, res)
    }

    #[test]
    fn parallel_close_n8_threads_compute_and_render_on_gpu() {
        const N: usize = 8;
        const ELEM_COUNT: usize = 256;
        const ROUNDS: u32 = 4;

        let hal = Mt4Device::create_system_default().expect("Metal 4 device");
        let tables = Arc::new(ObjectTables::new());
        let device = Arc::new(DeviceState::new(hal, tables.clone(), None).unwrap());
        let queue = Arc::new(CommandQueueState::new(device.clone(), 0, 0, 0).unwrap());
        let fence = Arc::new(FenceState::new(&device.hal, 0, 0).unwrap());

        // Compute pipeline using root constants (allocates from EncoderScratch!) + root UAV
        let cs_rs_layout = RootSignatureLayout {
            params: vec![
                RootParameter::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 2,
                    visibility: 0,
                },
                RootParameter::Descriptor {
                    kind: RootDescriptorType::Uav,
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    visibility: 0,
                },
            ],
            static_samplers: Vec::new(),
            flags: 0,
        };
        let cs_rs = Arc::new(
            RootSignatureState::from_layout(&device.hal, cs_rs_layout).unwrap(),
        );
        let cs_rs_handle = tables.root_signatures.insert(cs_rs.clone());

        // Graphics pipeline (fullscreen triangle from vertex_id, solid color from root constants)
        let gfx_rs_layout = RootSignatureLayout {
            params: vec![RootParameter::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: 0,
            }],
            static_samplers: Vec::new(),
            flags: 0,
        };
        let gfx_rs = Arc::new(
            RootSignatureState::from_layout(&device.hal, gfx_rs_layout).unwrap(),
        );
        let gfx_rs_handle = tables.root_signatures.insert(gfx_rs.clone());

        let msl = r#"
#include <metal_stdlib>
using namespace metal;

struct WorkerParams {
    uint worker_id;
    uint round_seed;
};

kernel void fill_worker(
    constant WorkerParams &p [[buffer(0)]],
    device uint *out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 256u) return;
    out_buf[gid] = (p.worker_id << 16) ^ p.round_seed ^ gid;
}

struct VsOut {
    float4 pos [[position]];
};

vertex VsOut vs_tri(uint vid [[vertex_id]]) {
    VsOut out;
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    out.pos = float4(pos, 0.0, 1.0);
    return out;
}

struct ColorConst { float4 rgba; };
fragment float4 fs_solid(constant ColorConst &c [[buffer(0)]]) {
    return c.rgba;
}
"#;
        let cs_blob = encode_mt4m("fill_worker", msl);
        let vs_blob = encode_mt4m("vs_tri", msl);
        let ps_blob = encode_mt4m("fs_solid", msl);

        let cs_pso = device
            .pso_cache
            .create_compute_pso(
                &device.hal,
                cs_rs,
                &cs_blob,
                &UnixCreateComputePipelineStateArgs {
                    device: 0,
                    root_signature: cs_rs_handle.raw(),
                    cs_ptr: cs_blob.as_ptr(),
                    cs_len: cs_blob.len() as u32,
                    node_mask: 0,
                    out_pso: 0,
                },
            )
            .unwrap();
        let cs_pso_handle = tables.pipelines.insert(cs_pso);

        let gfx_args = UnixCreateGraphicsPipelineStateArgs {
            device: 0,
            root_signature: gfx_rs_handle.raw(),
            vs_ptr: vs_blob.as_ptr(),
            vs_len: vs_blob.len() as u32,
            _pad_vs: 0,
            ps_ptr: ps_blob.as_ptr(),
            ps_len: ps_blob.len() as u32,
            _pad_ps: 0,
            input_elements_ptr: core::ptr::null(),
            num_input_elements: 0,
            primitive_topology_type: 3, // TRIANGLE
            num_render_targets: 1,
            dsv_format: 0,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            sample_count: 1,
            sample_quality: 0,
            sample_mask: u32::MAX,
            cull_mode: 1,
            fill_mode: 3,
            front_counter_clockwise: 0,
            depth_clip_enable: 1,
            depth_enable: 0,
            depth_write_mask: 0,
            depth_func: 2,
            stencil_enable: 0,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            has_stream_output: 0,
            _pad_st: [0; 1],
            blend_enable: [0; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            render_target_write_mask: [0x0f; 8],
            out_pso: 0,
        };
        let gfx_pso = device
            .pso_cache
            .create_graphics_pso(&device.hal, gfx_rs, &vs_blob, Some(&ps_blob), &[], &gfx_args)
            .unwrap();
        let gfx_pso_handle = tables.pipelines.insert(gfx_pso);

        // RTV descriptor heap for all N workers
        let rtv_heap = Arc::new(
            DescriptorHeapState::new(&device.hal, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, N as u32, 0)
                .unwrap(),
        );
        device.register_descriptor_heap(&rtv_heap);

        struct WorkerCtx {
            alloc: Arc<CommandAllocatorState>,
            list: Arc<CommandListState>,
            uav_h: Handle<ResourceTag>,
            uav_va: u64,
            buf_rb_h: Handle<ResourceTag>,
            buf_rb_cpu: u64,
            rt_h: Handle<ResourceTag>,
            rt_cpu_desc: u64,
            tex_rb_h: Handle<ResourceTag>,
            tex_rb_cpu: u64,
        }

        let mut workers = Vec::with_capacity(N);
        for i in 0..N {
            let alloc = Arc::new(CommandAllocatorState::new(device.clone(), 0).unwrap());
            let list = Arc::new(CommandListState::new(device.clone(), 0, alloc.clone()).unwrap());
            let (uav_h, uav_res) = make_buffer(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                (ELEM_COUNT * 4) as u64,
            );
            let uav_va = uav_res.gpu_va();
            let (buf_rb_h, buf_rb_res) =
                make_buffer(&device, D3D12_HEAP_TYPE_READBACK, 0, (ELEM_COUNT * 4) as u64);
            let buf_rb_cpu = buf_rb_res.map().unwrap();

            let (rt_h, rt_res) = make_rt_tex(&device, 4, 4);
            let rt_cpu_desc = rtv_heap.cpu_start + (i as u64) * (rtv_heap.stride as u64);
            let view_args = UnixCreateViewArgs {
                device: 0,
                kind: VIEW_KIND_RTV,
                format: 28,
                resource: rt_h.raw(),
                dest_cpu_ptr: rt_cpu_desc,
                counter_resource: 0,
                counter_offset: 0,
                buffer_first_elem: 0,
                buffer_num_elems: 0,
                buffer_stride: 0,
                buffer_flags: 0,
                cbv_size_bytes: 0,
                view_dimension: 4,
                shader_4_comp_mapping: 0,
                tex_most_detailed_mip: 0,
                tex_mip_levels: 1,
                tex_first_array_slice: 0,
                tex_array_size: 1,
                tex_plane_slice: 0,
                resource_min_lod_clamp: 0.0,
                sampler_filter: 0,
                sampler_addr: [0; 3],
                sampler_mip_lod_bias: 0.0,
                sampler_max_aniso: 1,
                sampler_cmp_func: 0,
                sampler_min_lod: 0.0,
                sampler_max_lod: 0.0,
                sampler_border_color: [0.0; 4],
                _pad: 0,
            };
            let entry =
                crate::descriptor_heap::build_descriptor_entry(&device.hal, &view_args, Some(rt_res))
                    .unwrap();
            rtv_heap.write_slot(i, entry).unwrap();

            let (tex_rb_h, tex_rb_res) = make_buffer(&device, D3D12_HEAP_TYPE_READBACK, 0, 256);
            let tex_rb_cpu = tex_rb_res.map().unwrap();

            workers.push(WorkerCtx {
                alloc,
                list,
                uav_h,
                uav_va,
                buf_rb_h,
                buf_rb_cpu,
                rt_h,
                rt_cpu_desc,
                tex_rb_h,
                tex_rb_cpu,
            });
        }

        for round in 1..=ROUNDS {
            let round_seed = round * 0x0101_0000;
            let barrier = Arc::new(Barrier::new(N));

            std::thread::scope(|s| {
                for (wid, w) in workers.iter().enumerate() {
                    let b = barrier.clone();
                    let list = w.list.clone();
                    let cs_rs_raw = cs_rs_handle.raw();
                    let cs_pso_raw = cs_pso_handle.raw();
                    let gfx_rs_raw = gfx_rs_handle.raw();
                    let gfx_pso_raw = gfx_pso_handle.raw();
                    let uav_h = w.uav_h.raw();
                    let uav_va = w.uav_va;
                    let buf_rb_h = w.buf_rb_h.raw();
                    let rt_h = w.rt_h.raw();
                    let rt_cpu_desc = w.rt_cpu_desc;
                    let tex_rb_h = w.tex_rb_h.raw();

                    s.spawn(move || {
                        let mut pod = Vec::new();
                        // Compute -> IntraEncoder -> CopyBufferRegion
                        push_cmd(&mut pod, CmdOp::SetComputeRootSignature, &CmdSetHandle { handle: cs_rs_raw });
                        push_cmd(&mut pod, CmdOp::SetPipelineState, &CmdSetHandle { handle: cs_pso_raw });
                        push_cmd_tail(
                            &mut pod,
                            CmdOp::SetComputeRoot32BitConstants,
                            &CmdSetRoot32BitConstants {
                                root_param: 0,
                                num_32bit: 2,
                                dest_offset: 0,
                                _pad: 0,
                            },
                            &[wid as u32, round_seed],
                        );
                        push_cmd(
                            &mut pod,
                            CmdOp::SetComputeRootCbvSrvUav,
                            &CmdSetRootCbvSrvUav {
                                root_param: 1,
                                kind: 2,
                                gpu_va: uav_va,
                            },
                        );
                        push_cmd(
                            &mut pod,
                            CmdOp::Dispatch,
                            &CmdDispatch {
                                x: ELEM_COUNT as u32,
                                y: 1,
                                z: 1,
                                _pad: 0,
                            },
                        );
                        push_cmd_tail(
                            &mut pod,
                            CmdOp::ResourceBarrier,
                            &CmdResourceBarrier { count: 1, _pad: 0 },
                            &[LegacyBarrierWire {
                                kind: 0,
                                flags: 0,
                                resource: uav_h,
                                resource_after: 0,
                                subresource: 0,
                                state_before: 0x8,
                                state_after: 0x800,
                                _pad: 0,
                            }],
                        );
                        push_cmd(
                            &mut pod,
                            CmdOp::CopyBufferRegion,
                            &CmdCopyBufferRegion {
                                dst: buf_rb_h,
                                dst_off: 0,
                                src: uav_h,
                                src_off: 0,
                                num_bytes: (ELEM_COUNT * 4) as u64,
                            },
                        );

                        // Render pass with folded clear + root constants -> CopyTextureRegion
                        push_cmd(
                            &mut pod,
                            CmdOp::ClearRenderTargetView,
                            &CmdClearRenderTargetView {
                                rtv_handle: rt_cpu_desc,
                                color: [0.0, 0.0, 0.0, 1.0],
                            },
                        );
                        push_cmd(
                            &mut pod,
                            CmdOp::OmSetRenderTargets,
                            &CmdOmSetRenderTargets {
                                num_rtvs: 1,
                                has_dsv: 0,
                                rtv_handles: [rt_cpu_desc, 0, 0, 0, 0, 0, 0, 0],
                                dsv_handle: 0,
                            },
                        );
                        push_cmd(&mut pod, CmdOp::SetGraphicsRootSignature, &CmdSetHandle { handle: gfx_rs_raw });
                        push_cmd(&mut pod, CmdOp::SetPipelineState, &CmdSetHandle { handle: gfx_pso_raw });
                        let r_f = ((wid + 1) as f32) / 10.0;
                        let g_f = (round as f32) / 5.0;
                        let color_words = [
                            r_f.to_bits(),
                            g_f.to_bits(),
                            0.5f32.to_bits(),
                            1.0f32.to_bits(),
                        ];
                        push_cmd_tail(
                            &mut pod,
                            CmdOp::SetGraphicsRoot32BitConstants,
                            &CmdSetRoot32BitConstants {
                                root_param: 0,
                                num_32bit: 4,
                                dest_offset: 0,
                                _pad: 0,
                            },
                            &color_words,
                        );
                        push_cmd(
                            &mut pod,
                            CmdOp::DrawInstanced,
                            &CmdDrawInstanced {
                                vertex_count: 3,
                                instance_count: 1,
                                start_vertex: 0,
                                start_instance: 0,
                            },
                        );
                        push_cmd_tail(
                            &mut pod,
                            CmdOp::ResourceBarrier,
                            &CmdResourceBarrier { count: 1, _pad: 0 },
                            &[LegacyBarrierWire {
                                kind: 0,
                                flags: 0,
                                resource: rt_h,
                                resource_after: 0,
                                subresource: 0,
                                state_before: 0x4,
                                state_after: 0x800,
                                _pad: 0,
                            }],
                        );
                        push_cmd(
                            &mut pod,
                            CmdOp::CopyTextureRegion,
                            &CmdCopyTextureRegion {
                                dst: tex_rb_h,
                                src: rt_h,
                                dst_subresource: 0,
                                src_subresource: 0,
                                dst_x: 0,
                                dst_y: 0,
                                dst_z: 0,
                                src_x: 0,
                                src_y: 0,
                                src_z: 0,
                                width: 4,
                                height: 4,
                                depth: 1,
                                has_src_box: 0,
                                dst_kind: TEXTURE_COPY_PLACED_FOOTPRINT,
                                src_kind: TEXTURE_COPY_SUBRESOURCE_INDEX,
                                footprint_offset: 0,
                                footprint_row_pitch: 16,
                                footprint_format: 28,
                                footprint_width: 4,
                                footprint_height: 4,
                                footprint_depth: 1,
                                _pad_end: 0,
                            },
                        );

                        // Synchronize all N=8 workers right before Close()
                        b.wait();
                        list.close(&[&pod]).expect("parallel close");
                        assert_eq!(list.phase(), CmdListPhase::Closed);
                    });
                }
            });

            let lists: Vec<Arc<CommandListState>> = workers.iter().map(|w| w.list.clone()).collect();
            queue.execute_command_lists(&lists).unwrap();
            queue.signal(&fence, round as u64);
            assert!(fence.wait(round as u64, 5_000));

            for (wid, w) in workers.iter().enumerate() {
                let got = unsafe {
                    core::slice::from_raw_parts(w.buf_rb_cpu as *const u32, ELEM_COUNT)
                };
                for (idx, &val) in got.iter().enumerate() {
                    let expected = ((wid as u32) << 16) ^ round_seed ^ (idx as u32);
                    assert_eq!(
                        val, expected,
                        "round {round} worker {wid} idx {idx}: got {val:#x}, expected {expected:#x}"
                    );
                }

                let px = unsafe { core::slice::from_raw_parts(w.tex_rb_cpu as *const u8, 4 * 4 * 4) };
                let exp_r = ((((wid + 1) as f32) / 10.0) * 255.0).round() as u8;
                let exp_g = (((round as f32) / 5.0) * 255.0).round() as u8;
                let exp_b = (0.5f32 * 255.0).round() as u8;
                for p in 0..16 {
                    let base = p * 4;
                    assert!(
                        px[base].abs_diff(exp_r) <= 1
                            && px[base + 1].abs_diff(exp_g) <= 1
                            && px[base + 2].abs_diff(exp_b) <= 1
                            && px[base + 3] == 255,
                        "round {round} worker {wid} pixel {p} mismatch: {:?} vs [{exp_r},{exp_g},{exp_b},255]",
                        &px[base..base + 4]
                    );
                }

                w.alloc.reset().unwrap();
                w.list.reset(w.alloc.clone()).unwrap();
                assert_eq!(w.list.phase(), CmdListPhase::Recording);
            }
        }
        assert!(device.residency.allocation_count() > 0);
    }

    #[test]
    fn root_constants_dest_offset_bounds_in_command_list() {
        let hal = Mt4Device::create_system_default().unwrap();
        let tables = Arc::new(ObjectTables::new());
        let device = Arc::new(DeviceState::new(hal, tables, None).unwrap());
        let mut scratch = EncoderScratch::new(device.clone());
        let mut args = ArgState::default();

        assert!(matches!(
            args.apply_root_binding(
                &device,
                &mut scratch,
                None,
                0,
                &RootBindingValue::Constants {
                    dest_offset: 64,
                    words: vec![1],
                },
            ),
            Err(Mt4Error::InvalidArg(_))
        ));
        assert!(matches!(
            args.apply_root_binding(
                &device,
                &mut scratch,
                None,
                0,
                &RootBindingValue::Constants {
                    dest_offset: u32::MAX,
                    words: vec![1],
                },
            ),
            Err(Mt4Error::InvalidArg(_))
        ));
        assert!(args
            .apply_root_binding(
                &device,
                &mut scratch,
                None,
                0,
                &RootBindingValue::Constants {
                    dest_offset: 63,
                    words: vec![7],
                },
            )
            .is_ok());
    }
}
